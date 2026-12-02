// Package mht is track-oriented multi-hypothesis tracking (MHT).
//
// GNN and JPDA settle each scan's association immediately. When targets stay
// close for several scans that decision is often wrong, and once made it
// cannot be undone. MHT keeps, for every track, several association histories
// alive (which detection, or none, it took at each recent scan), each with its
// own Gaussian estimate and score, and chooses the best mutually consistent set
// of histories across all tracks every scan. A decision becomes final only N
// scans later (N-scan pruning), once later detections have had their say.
//
// The score of a history is the sum of Blackman's log-likelihood ratios (see
// association.PDAHypothesiser.HypothesiseLog). Choosing the best consistent set
// is a multi-dimensional assignment problem; this package solves it exactly,
// cluster by cluster, by branch and bound (or by 2D assignment when a cluster's
// problem only involves the current scan). The formulation and the pruning are
// those of Stone Soup's multi-frame assignment (MFADataAssociator), which is the
// numerical reference; Stone Soup solves it approximately by Lagrangian
// relaxation.
//
// Associator implements association.DataAssociator, so it drops into
// tracker.Config.Associator. It is stateful: it remembers every track's
// histories between scans.
package mht

import (
	"errors"
	"fmt"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/ptrindex"
	"github.com/younsihamza/tracking_library/logging"
	"github.com/younsihamza/tracking_library/state"
)

// Config assembles an Associator.
type Config struct {
	// Hypothesiser gates detections and supplies each hypothesis's
	// log-likelihood ratio. Its ClutterDensity must be set (not estimated).
	Hypothesiser *association.PDAHypothesiser
	// Updater computes each history's estimate. Use the updater the tracker
	// uses, so the tracker's update of the chosen hypothesis reproduces it.
	Updater filter.Updater
	// Window is N: associations become final N−1 scans after they are made,
	// and up to N scans of differing history are kept per track. Window 1
	// decides immediately (global nearest neighbour with likelihood costs).
	// Stone Soup calls it slide_window.
	Window int
	// MaxLeavesPerTrack caps the histories kept per track after pruning,
	// keeping the highest scores (and always the chosen one). Zero: no cap.
	MaxLeavesPerTrack int
	// ScoreRatio drops histories whose score is more than this many nats below
	// the track's best (never the chosen one). Zero: off.
	ScoreRatio float64
	// MaxSearchNodes bounds the branch-and-bound search per cluster per scan.
	// When it is reached, the best solution found so far is used (it is always
	// feasible) and Stats counts it. Zero means DefaultMaxSearchNodes.
	MaxSearchNodes int
	// OnCommit, if set, is called for each association as it becomes final.
	OnCommit func(Commit)
	// Logger, if set, receives a Warn event when a cluster's search runs out of
	// MaxSearchNodes (the best solution found so far is used) and a Debug event
	// for each history dropped because the filter refused its update. It is
	// called from the goroutine that called Associate. Nil is silent.
	Logger logging.Logger
}

// DefaultMaxSearchNodes is the search budget per cluster when none is given.
const DefaultMaxSearchNodes = 1_000_000

// Commit is an association that has become final.
type Commit struct {
	Track *state.Track
	// Time is the scan the association belongs to.
	Time time.Time
	// Detection is a copy of the detection the track took at that scan, or
	// nil for a missed detection.
	Detection *state.Detection
	// State is the estimate after that scan on the committed history.
	State state.GaussianState
}

// Stats counts what the associator has done; see Associator.Stats.
type Stats struct {
	Scans           int
	Clusters        int // clusters solved, over all scans
	LargestCluster  int // tracks in the largest cluster seen
	MaxLeaves       int // most histories held by one track after pruning
	SearchNodes     int // branch-and-bound nodes, over all scans
	BudgetExhausted int // clusters whose search hit MaxSearchNodes
	RefusedUpdates  int // histories dropped because the filter refused an update
}

// entry is one scan of a history.
type entry struct {
	scan  int              // scan sequence number
	det   int              // index into that scan's detections, −1 for a miss
	copy  *state.Detection // the detection (a copy), nil for a miss
	time  time.Time
	state state.GaussianState // estimate after this scan
}

// leaf is one association history of a track.
type leaf struct {
	est  state.GaussianState
	logW float64
	hist []entry // the scans not yet committed, oldest first

	// From the current scan's expansion: what the tracker needs.
	pred   state.GaussianState
	det    *state.Detection // into the current scan's slice; nil for a miss
	parent int              // index of the parent leaf in the previous generation
}

type tree struct {
	track  *state.Track
	leaves []leaf
	chosen int
}

// Associator is a track-oriented MHT. It is not safe for concurrent use.
type Associator struct {
	cfg   Config
	log   logging.Logger
	trees map[*state.Track]*tree
	order []*state.Track // insertion order, for deterministic iteration
	scan  int
	stats Stats

	// For tests: the histories as chosen, before pruning (see export_test.go).
	recordPrePrune bool
	prePrune       map[*state.Track][]Leaf
}

var _ association.DataAssociator = (*Associator)(nil)

// New validates cfg and returns an associator with no tracks.
func New(cfg Config) (*Associator, error) {
	switch {
	case cfg.Hypothesiser == nil:
		return nil, errors.New("mht: nil hypothesiser")
	case cfg.Hypothesiser.Config().ClutterDensity == 0:
		return nil, errors.New("mht: the hypothesiser needs a fixed ClutterDensity; track scores are log-likelihood ratios against it")
	case cfg.Updater == nil:
		return nil, errors.New("mht: nil updater")
	case cfg.Window < 1:
		return nil, fmt.Errorf("mht: window must be ≥ 1, got %d", cfg.Window)
	case cfg.MaxLeavesPerTrack < 0:
		return nil, fmt.Errorf("mht: negative MaxLeavesPerTrack %d", cfg.MaxLeavesPerTrack)
	case math.IsNaN(cfg.ScoreRatio) || cfg.ScoreRatio < 0:
		return nil, fmt.Errorf("mht: ScoreRatio must be ≥ 0, got %v", cfg.ScoreRatio)
	case cfg.MaxSearchNodes < 0:
		return nil, fmt.Errorf("mht: negative MaxSearchNodes %d", cfg.MaxSearchNodes)
	}
	if cfg.MaxSearchNodes == 0 {
		cfg.MaxSearchNodes = DefaultMaxSearchNodes
	}
	return &Associator{cfg: cfg, log: logging.Or(cfg.Logger), trees: map[*state.Track]*tree{}}, nil
}

// Stats returns the counters accumulated so far.
func (a *Associator) Stats() Stats { return a.stats }

// Associate implements association.DataAssociator. For each track it returns
// the current-scan hypothesis of the history chosen in the best global
// hypothesis; the tracker's update of that hypothesis reproduces the history's
// estimate. The choice may be revised by later scans; the final associations
// arrive through Config.OnCommit, Window−1 scans later.
//
// A track seen for the first time starts from its latest estimate. A track
// that is no longer passed in is taken to be deleted: its pending associations
// are committed and its histories dropped.
func (a *Associator) Associate(tracks []*state.Track, dets []state.Detection, t time.Time) ([]association.Association, error) {
	a.scan++
	a.stats.Scans++
	a.sync(tracks)

	// Expand every history by every hypothesis of the current scan. The scan's
	// detections are prepared once, so that each history finds the detections
	// near it without testing all of them.
	scan := association.NewScan(dets)
	for _, tr := range tracks {
		if err := a.expand(a.trees[tr], scan, t); err != nil {
			return nil, err
		}
	}

	ts := make([]*tree, len(tracks))
	for i, tr := range tracks {
		ts[i] = a.trees[tr]
	}
	if err := a.choose(ts); err != nil {
		return nil, err
	}

	out := make([]association.Association, len(tracks))
	for i, tr := range ts {
		l := tr.leaves[tr.chosen]
		out[i] = association.Association{Track: tr.track, Hypothesis: state.Hypothesis{Prediction: l.pred, Detection: l.det}}
	}
	if a.recordPrePrune {
		a.prePrune = map[*state.Track][]Leaf{}
		for _, tr := range ts {
			a.prePrune[tr.track] = describe(tr)
		}
	}
	for _, tr := range ts {
		a.prune(tr)
	}
	return out, nil
}

// sync starts trees for new tracks and retires the trees of tracks no longer
// present.
func (a *Associator) sync(tracks []*state.Track) {
	present := make(map[*state.Track]bool, len(tracks))
	for _, tr := range tracks {
		present[tr] = true
		if _, ok := a.trees[tr]; !ok {
			a.trees[tr] = &tree{track: tr, leaves: []leaf{{est: tr.Last()}}}
			a.order = append(a.order, tr)
		}
	}
	kept := a.order[:0]
	for _, tr := range a.order {
		if present[tr] {
			kept = append(kept, tr)
			continue
		}
		a.commitAll(a.trees[tr])
		delete(a.trees, tr)
	}
	a.order = kept
}

// expand replaces the tree's leaves by their children for this scan: a miss
// child and one child per gated detection. A child's log weight is its
// parent's plus the hypothesis's log-likelihood ratio, minus the log of the
// sum of the parents' weights (Stone Soup's per-track normalisation, which is
// the same constant for all of a track's histories and so does not change
// which is best).
func (a *Associator) expand(tr *tree, scan *association.Scan, t time.Time) error {
	dets := scan.Detections()
	logZ := math.Inf(-1)
	for _, l := range tr.leaves {
		logZ = logAddExp(logZ, l.logW)
	}
	var children []leaf
	for pi, l := range tr.leaves {
		tmp := state.NewTrack("", l.est, true)
		hs, err := a.cfg.Hypothesiser.HypothesiseLogScan(tmp, scan, t)
		if err != nil {
			return fmt.Errorf("mht: %w", err)
		}
		for _, h := range hs {
			c := leaf{logW: l.logW + h.Weight - logZ, pred: h.Hypothesis.Prediction, parent: pi}
			e := entry{scan: a.scan, det: -1, time: t}
			if h.Hypothesis.Missed() {
				c.est = h.Hypothesis.Prediction
			} else {
				post, err := a.cfg.Updater.Update(h.Hypothesis.Prediction, *h.Hypothesis.Detection)
				if err != nil {
					a.stats.RefusedUpdates++
					a.log.Log(logging.Debug, "history dropped: update refused", "track", tr.track.ID, "scan", a.scan, "error", err)
					continue
				}
				c.est, c.det = post, h.Hypothesis.Detection
				e.det = detIndex(dets, h.Hypothesis.Detection)
				e.copy = copyDetection(h.Hypothesis.Detection)
				e.time = h.Hypothesis.Detection.Time
			}
			e.state = c.est
			c.hist = append(append(make([]entry, 0, len(l.hist)+1), l.hist...), e)
			children = append(children, c)
		}
	}
	tr.leaves = children
	return nil
}

// prune keeps the histories that agree with the chosen one at the oldest scan
// of the window, commits that scan, then applies the caps.
func (a *Associator) prune(tr *tree) {
	start := a.scan - a.cfg.Window + 1
	chosen := tr.leaves[tr.chosen]
	if len(chosen.hist) > 0 && chosen.hist[0].scan == start {
		want := chosen.hist[0].det
		a.commit(tr.track, chosen.hist[0])
		kept := tr.leaves[:0]
		newChosen := -1
		for i, l := range tr.leaves {
			if l.hist[0].det != want {
				continue
			}
			if i == tr.chosen {
				newChosen = len(kept)
			}
			l.hist = l.hist[1:]
			kept = append(kept, l)
		}
		tr.leaves, tr.chosen = kept, newChosen
	}
	a.applyCaps(tr)
	if len(tr.leaves) > a.stats.MaxLeaves {
		a.stats.MaxLeaves = len(tr.leaves)
	}
}

func (a *Associator) applyCaps(tr *tree) {
	if a.cfg.ScoreRatio > 0 {
		best := math.Inf(-1)
		for _, l := range tr.leaves {
			best = math.Max(best, l.logW)
		}
		a.keep(tr, func(i int, l leaf) bool { return l.logW >= best-a.cfg.ScoreRatio })
	}
	if n := a.cfg.MaxLeavesPerTrack; n > 0 && len(tr.leaves) > n {
		// The n−1 best other histories plus the chosen one.
		idx := make([]int, 0, len(tr.leaves))
		for i := range tr.leaves {
			if i != tr.chosen {
				idx = append(idx, i)
			}
		}
		sortByWeight(idx, tr.leaves)
		keep := map[int]bool{tr.chosen: true}
		for _, i := range idx[:n-1] {
			keep[i] = true
		}
		a.keep(tr, func(i int, _ leaf) bool { return keep[i] })
	}
}

// keep retains the chosen leaf and those for which ok is true, in order.
func (a *Associator) keep(tr *tree, ok func(int, leaf) bool) {
	kept := tr.leaves[:0]
	newChosen := -1
	for i, l := range tr.leaves {
		if i != tr.chosen && !ok(i, l) {
			continue
		}
		if i == tr.chosen {
			newChosen = len(kept)
		}
		kept = append(kept, l)
	}
	tr.leaves, tr.chosen = kept, newChosen
}

func (a *Associator) commit(track *state.Track, e entry) {
	if a.cfg.OnCommit != nil {
		a.cfg.OnCommit(Commit{Track: track, Time: e.time, Detection: e.copy, State: e.state})
	}
}

// commitAll commits the chosen history's pending scans.
func (a *Associator) commitAll(tr *tree) {
	if len(tr.leaves) == 0 || tr.chosen < 0 {
		return
	}
	for _, e := range tr.leaves[tr.chosen].hist {
		a.commit(tr.track, e)
	}
}

// Flush commits every pending association of every track, as at the end of a
// stream, and keeps only each track's chosen history.
func (a *Associator) Flush() {
	for _, track := range a.order {
		tr := a.trees[track]
		a.commitAll(tr)
		if len(tr.leaves) > 0 && tr.chosen >= 0 {
			l := tr.leaves[tr.chosen]
			l.hist = nil
			tr.leaves, tr.chosen = []leaf{l}, 0
		}
	}
}

// Leaf describes one history of a track, for diagnostics and tests.
type Leaf struct {
	// Detections holds, for each scan not yet committed (oldest first), the
	// index of the detection the history took in that scan's slice, or −1.
	Detections []int
	LogWeight  float64
	State      state.GaussianState
	Chosen     bool
}

// Leaves returns the histories currently held for track, or nil for a track
// the associator does not know.
func (a *Associator) Leaves(track *state.Track) []Leaf {
	tr, ok := a.trees[track]
	if !ok {
		return nil
	}
	return describe(tr)
}

func describe(tr *tree) []Leaf {
	out := make([]Leaf, len(tr.leaves))
	for i, l := range tr.leaves {
		d := make([]int, len(l.hist))
		for k, e := range l.hist {
			d[k] = e.det
		}
		out[i] = Leaf{Detections: d, LogWeight: l.logW, State: l.est, Chosen: i == tr.chosen}
	}
	return out
}

// detIndex returns the index of the element of dets that p points at.
func detIndex(dets []state.Detection, p *state.Detection) int {
	if i := ptrindex.Detection(dets, p); i >= 0 {
		return i
	}
	panic("mht: hypothesis does not point into the detection slice")
}

func copyDetection(d *state.Detection) *state.Detection {
	c := *d
	c.Z = mat.VecDenseCopyOf(d.Z)
	return &c
}

func logAddExp(a, b float64) float64 {
	if math.IsInf(a, -1) {
		return b
	}
	if math.IsInf(b, -1) {
		return a
	}
	if a < b {
		a, b = b, a
	}
	return a + math.Log1p(math.Exp(b-a))
}
