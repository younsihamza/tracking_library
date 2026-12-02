// Package tracker ties the pieces together into a tracking loop: it predicts
// tracks to the scan time, associates detections to them, updates or coasts
// each track, deletes the ones that have gone stale, and starts new tracks from
// detections nobody claimed.
//
// Unlike Stone Soup's trackers, which pull detections from an iterator, these
// are driven by calling Step once per scan, so the caller (typically a service
// reading from a queue or stream) owns the loop.
package tracker

import (
	"errors"
	"fmt"
	"time"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/par"
	"github.com/younsihamza/tracking_library/internal/ptrindex"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/logging"
	"github.com/younsihamza/tracking_library/state"
)

// ErrOutOfOrder is returned by Step when the scan time is earlier than the
// previous scan's. Filters can only move forward in time; predicting backwards
// would silently produce a covariance with negative variances.
var ErrOutOfOrder = errors.New("tracker: scan time is earlier than the previous scan")

// Config assembles a tracker from its parts. Updater, Initiator and Deleter are
// required, and so is exactly one of Associator and Mixture.
type Config struct {
	// Associator pairs tracks with detections, one detection (or none) per
	// track. Its hypothesiser holds the predictor and the gate.
	Associator association.DataAssociator
	// Mixture is the probabilistic alternative (PDA, JPDA): every track keeps
	// all its candidate detections with probabilities, and its new estimate is
	// the probability-weighted merge of the updates. Set it instead of Associator.
	Mixture association.MixtureAssociator
	// ClaimBestOnly applies to Mixture. By default (Stone Soup's rule) a track
	// claims every detection that is more probable for it than a missed
	// detection, and claimed detections are withheld from the initiator. When
	// two targets are close, the first target's track then claims the second's
	// detections and the second target is slow to be picked up. With
	// ClaimBestOnly a track claims only its single most probable detection (if
	// that beats a miss), leaving the rest for the initiator. The track's own
	// estimate is the same either way.
	//
	// It helps with a few close targets seen by one sensor. It can hurt in a
	// crowd, and with several sensors: the detections no track claims feed the
	// initiator, which then starts duplicates of targets that are already
	// tracked (with 100 targets, 3 sensors and a crowded field it ended with
	// four times as many tracks as targets). Try it on your scene before
	// relying on it.
	ClaimBestOnly bool
	// Updater folds a detection into a track's prediction.
	Updater filter.Updater
	// Initiator starts tracks from detections no track claimed. A
	// lifecycle.MultiMeasurementInitiator confirms tracks before releasing them,
	// which keeps clutter from becoming tracks.
	Initiator lifecycle.Initiator
	// Deleter removes tracks that have gone stale or grown too uncertain.
	Deleter lifecycle.Deleter

	// Workers is the number of goroutines that may fold a scan's detections into
	// the tracks at once; 0 or 1 does it on the calling goroutine. Only the
	// filter updates run side by side. The association, track identifiers and the
	// OnDelete and OnError callbacks still run one after another on the calling
	// goroutine, and the tracks come out the same for every value. With more
	// than one worker the updates of a scan are all computed before any of its
	// OnError calls are made (with one, a call is made as its update fails), and
	// Updater must be safe for concurrent use, which the filters in this library
	// are. To run the association's own per-track work in parallel, build the
	// associator with association.WithWorkers.
	Workers int

	// MaxHistory bounds how many estimates each track keeps (0 = all). Set it in
	// a long-running service, where unbounded history is a memory leak.
	MaxHistory int
	// NewID makes IDs for new tracks. The default numbers them T1, T2, …
	NewID func() string

	// OnDelete, if set, is called with each track as it is deleted.
	OnDelete func(*state.Track)
	// OnError, if set, is called for problems that do not stop the scan: an
	// update the filter refused, in which case the track coasts on its
	// prediction for that scan. Without it, and without a Logger, these are
	// silent, so a service should set one of them, to log and count them.
	OnError func(*state.Track, error)
	// Logger, if set, receives the tracker's events: at Info a track started or
	// deleted, at Warn an update the filter refused (the same event as OnError),
	// and at Debug a summary of each scan. It is called from the goroutine that
	// called Step. Nil is silent; see package logging for adapters.
	Logger logging.Logger
}

func (c *Config) validate() error {
	switch {
	case c.Associator == nil && c.Mixture == nil:
		return errors.New("tracker: no associator: set Associator or Mixture")
	case c.Associator != nil && c.Mixture != nil:
		return errors.New("tracker: set Associator or Mixture, not both")
	case c.Updater == nil:
		return errors.New("tracker: nil updater")
	case c.Initiator == nil:
		return errors.New("tracker: nil initiator")
	case c.Deleter == nil:
		return errors.New("tracker: nil deleter")
	case c.MaxHistory < 0:
		return fmt.Errorf("tracker: negative MaxHistory %d", c.MaxHistory)
	case c.Workers < 0:
		return fmt.Errorf("tracker: negative Workers %d", c.Workers)
	}
	return nil
}

// base holds what both trackers share.
type base struct {
	cfg    Config
	log    logging.Logger
	nextID int
	last   time.Time
	seen   bool
}

func (b *base) newID() string {
	if b.cfg.NewID != nil {
		return b.cfg.NewID()
	}
	b.nextID++
	return fmt.Sprintf("T%d", b.nextID)
}

// check validates a scan: forward in time, and every detection stamped now.
func (b *base) check(now time.Time, dets []state.Detection) error {
	if b.seen && now.Before(b.last) {
		return fmt.Errorf("%w (%s before %s)", ErrOutOfOrder, now.Format(time.RFC3339Nano), b.last.Format(time.RFC3339Nano))
	}
	for i := range dets {
		if !dets[i].Time.Equal(now) {
			return fmt.Errorf("tracker: detection %d is stamped %s but the scan is at %s; every detection of a scan must carry the scan time",
				i, dets[i].Time.Format(time.RFC3339Nano), now.Format(time.RFC3339Nano))
		}
		if dets[i].Z == nil {
			return fmt.Errorf("tracker: detection %d has no measurement", i)
		}
	}
	return nil
}

func (b *base) adopt(tr *state.Track) {
	tr.ID = b.newID()
	tr.MaxHistory = b.cfg.MaxHistory
}

// update is the result of folding a detection into a track's prediction.
type update struct {
	post state.GaussianState
	err  error
	done bool // an update was attempted
}

// compute attempts the update an association calls for. It reads the
// association and calls the updater, and changes nothing else, so several can
// run at once.
func (b *base) compute(a association.Association) update {
	h := a.Hypothesis
	if h.Missed() {
		return update{}
	}
	post, err := b.cfg.Updater.Update(h.Prediction, *h.Detection)
	return update{post: post, err: err, done: true}
}

// apply stores the result for an association: the update, or the prediction if
// the association was a miss or the update was refused. It reports whether a
// detection was used.
func (b *base) apply(a association.Association, u update) (used bool) {
	if u.done {
		if u.err == nil {
			a.Track.Append(u.post, true)
			return true
		}
		err := fmt.Errorf("update refused, coasting on the prediction: %w", u.err)
		b.log.Log(logging.Warn, "update refused", "track", a.Track.ID, "error", err)
		if b.cfg.OnError != nil {
			b.cfg.OnError(a.Track, err)
		}
	}
	a.Track.Append(a.Hypothesis.Prediction, false)
	return false
}

// advance applies one association: update the track, or coast on the
// prediction. It reports whether a detection was used.
func (b *base) advance(a association.Association) (used bool) {
	return b.apply(a, b.compute(a))
}

// associate runs the configured associator over tracks and applies its answer
// to each of them. The result says, for each detection, whether a track used it.
func (b *base) associate(tracks []*state.Track, dets []state.Detection, now time.Time) ([]bool, error) {
	used := make([]bool, len(dets))
	if b.cfg.Mixture != nil {
		assocs, err := b.cfg.Mixture.AssociateMixture(tracks, dets, now)
		if err != nil {
			return nil, fmt.Errorf("tracker: association: %w", err)
		}
		if b.cfg.Workers <= 1 {
			for _, a := range assocs {
				b.applyMixture(a, b.computeMixture(a, dets), used)
			}
			return used, nil
		}
		outcomes := make([]mixtureOutcome, len(assocs))
		par.ForEach(len(assocs), b.cfg.Workers, func(i int) { outcomes[i] = b.computeMixture(assocs[i], dets) })
		for i, a := range assocs {
			b.applyMixture(a, outcomes[i], used)
		}
		return used, nil
	}
	assocs, err := b.cfg.Associator.Associate(tracks, dets, now)
	if err != nil {
		return nil, fmt.Errorf("tracker: association: %w", err)
	}
	if b.cfg.Workers <= 1 {
		for _, a := range assocs {
			if b.advance(a) {
				used[detIndex(dets, a.Hypothesis.Detection)] = true
			}
		}
		return used, nil
	}
	updates := make([]update, len(assocs))
	par.ForEach(len(assocs), b.cfg.Workers, func(i int) { updates[i] = b.compute(assocs[i]) })
	for i, a := range assocs {
		if b.apply(a, updates[i]) {
			used[detIndex(dets, a.Hypothesis.Detection)] = true
		}
	}
	return used, nil
}

// mixtureOutcome is what a probabilistic association does to its track.
type mixtureOutcome struct {
	est     state.GaussianState
	updated bool
	err     error // non-nil: report it and coast on the prediction
	claimed []int // detections that count as used
}

// computeMixture works out a probabilistic association, as Stone Soup's
// mixture trackers do: each detection hypothesis updates the prediction, the
// missed hypothesis keeps it, and the results are merged with the hypotheses'
// probabilities into one Gaussian. The estimate counts as an update, and the
// detections count as used, if some detection is more probable than a missed
// detection (see Config.ClaimBestOnly for which ones count as used); otherwise
// the merged estimate is stored as a prediction.
//
// If any of the updates is refused, the track coasts on its prediction. It
// changes nothing but what it returns, so several can run at once.
func (b *base) computeMixture(a association.MixtureAssociation, dets []state.Detection) mixtureOutcome {
	comps := make([]state.GaussianState, len(a.Hypotheses))
	weights := make([]float64, len(a.Hypotheses))
	missedW := a.Hypotheses[0].Weight
	updated := false
	for i, wh := range a.Hypotheses {
		weights[i] = wh.Weight
		if wh.Hypothesis.Missed() {
			comps[i] = wh.Hypothesis.Prediction
			continue
		}
		post, err := b.cfg.Updater.Update(wh.Hypothesis.Prediction, *wh.Hypothesis.Detection)
		if err != nil {
			return mixtureOutcome{err: fmt.Errorf("update refused, coasting on the prediction: %w", err)}
		}
		comps[i] = post
		if wh.Weight > missedW {
			updated = true
		}
	}
	merged, err := filter.ReduceMixture(comps, weights)
	if err != nil {
		return mixtureOutcome{err: fmt.Errorf("merging the hypotheses failed, coasting on the prediction: %w", err)}
	}
	out := mixtureOutcome{est: merged, updated: updated}
	best := -1
	for i, wh := range a.Hypotheses {
		if i == 0 || wh.Weight <= missedW {
			continue
		}
		if !b.cfg.ClaimBestOnly {
			out.claimed = append(out.claimed, detIndex(dets, wh.Hypothesis.Detection))
		} else if best < 0 || wh.Weight > a.Hypotheses[best].Weight {
			best = i
		}
	}
	if best >= 0 {
		out.claimed = append(out.claimed, detIndex(dets, a.Hypotheses[best].Hypothesis.Detection))
	}
	return out
}

// applyMixture stores the outcome of a probabilistic association in its track
// and marks the detections it used.
func (b *base) applyMixture(a association.MixtureAssociation, o mixtureOutcome, used []bool) {
	if o.err != nil {
		b.log.Log(logging.Warn, "update refused", "track", a.Track.ID, "error", o.err)
		if b.cfg.OnError != nil {
			b.cfg.OnError(a.Track, o.err)
		}
		a.Track.Append(a.Hypotheses[0].Hypothesis.Prediction, false)
		return
	}
	a.Track.Append(o.est, o.updated)
	for _, d := range o.claimed {
		used[d] = true
	}
}

// MultiTarget tracks any number of targets. It is not safe for concurrent use;
// call Step from one goroutine at a time (or guard it with a mutex).
type MultiTarget struct {
	base
	tracks []*state.Track
}

// NewMultiTarget returns a tracker with no tracks.
func NewMultiTarget(cfg Config) (*MultiTarget, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &MultiTarget{base: base{cfg: cfg, log: logging.Or(cfg.Logger)}}, nil
}

// Tracks returns the current tracks. The slice is a copy; the tracks are live.
func (m *MultiTarget) Tracks() []*state.Track { return append([]*state.Track(nil), m.tracks...) }

// Step processes one scan: the detections made at time now. It returns the
// tracks that exist afterwards. Every detection must be stamped now, and now
// must not be earlier than the previous scan's; an empty scan is valid and
// makes every track coast.
//
// The order is Stone Soup's: associate, update or coast, delete, then start new
// tracks from the detections no existing track used. A track therefore gets one
// more chance to be updated on the scan on which it would be deleted.
func (m *MultiTarget) Step(now time.Time, dets []state.Detection) ([]*state.Track, error) {
	if err := m.check(now, dets); err != nil {
		return nil, err
	}

	used := make([]bool, len(dets))
	if len(m.tracks) > 0 {
		var err error
		if used, err = m.associate(m.tracks, dets, now); err != nil {
			return nil, err
		}
	}

	deleted := 0
	kept := m.tracks[:0]
	for _, tr := range m.tracks {
		if m.cfg.Deleter.ShouldDelete(tr, now) {
			deleted++
			m.log.Log(logging.Info, "track deleted", "track", tr.ID, "time", now, "estimates", tr.Len())
			if m.cfg.OnDelete != nil {
				m.cfg.OnDelete(tr)
			}
			continue
		}
		kept = append(kept, tr)
	}
	m.tracks = kept

	var unclaimed []state.Detection
	for i := range dets {
		if !used[i] {
			unclaimed = append(unclaimed, dets[i])
		}
	}
	tracked := len(m.tracks) // after the deletions, before the new tracks
	fresh, err := m.cfg.Initiator.Initiate(unclaimed, now)
	if err != nil {
		return nil, fmt.Errorf("tracker: initiation: %w", err)
	}
	for _, tr := range fresh {
		m.adopt(tr)
		m.tracks = append(m.tracks, tr)
		m.log.Log(logging.Info, "track started", "track", tr.ID, "time", now)
	}
	m.log.Log(logging.Debug, "scan", "time", now, "detections", len(dets), "unclaimed", len(unclaimed),
		"tracks", tracked, "deleted", deleted, "started", len(fresh))

	m.last, m.seen = now, true
	return m.Tracks(), nil
}

// SingleTarget follows at most one target, as Stone Soup's SingleTargetTracker
// does. While it has a track it only updates it; unclaimed detections are
// ignored. When it has no track (at the start, or after the track is deleted) it
// asks the initiator, with all the scan's detections, and adopts the best track
// it returns: the one with the most updates, then the smallest covariance
// trace, then the first. (Stone Soup takes an arbitrary one, from a set.) The
// other candidates are discarded.
type SingleTarget struct {
	base
	track *state.Track
}

// NewSingleTarget returns a tracker with no track.
func NewSingleTarget(cfg Config) (*SingleTarget, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &SingleTarget{base: base{cfg: cfg, log: logging.Or(cfg.Logger)}}, nil
}

// Track returns the current track, or nil.
func (s *SingleTarget) Track() *state.Track { return s.track }

// Step processes one scan; see MultiTarget.Step for the contract. It returns the
// tracked target (a slice of length 0 or 1).
func (s *SingleTarget) Step(now time.Time, dets []state.Detection) ([]*state.Track, error) {
	if err := s.check(now, dets); err != nil {
		return nil, err
	}
	if s.track != nil {
		if _, err := s.associate([]*state.Track{s.track}, dets, now); err != nil {
			return nil, err
		}
	}
	if s.track != nil && s.cfg.Deleter.ShouldDelete(s.track, now) {
		s.log.Log(logging.Info, "track deleted", "track", s.track.ID, "time", now, "estimates", s.track.Len())
		if s.cfg.OnDelete != nil {
			s.cfg.OnDelete(s.track)
		}
		s.track = nil
	}
	if s.track == nil {
		fresh, err := s.cfg.Initiator.Initiate(dets, now)
		if err != nil {
			return nil, fmt.Errorf("tracker: initiation: %w", err)
		}
		if best := bestTrack(fresh); best != nil {
			s.adopt(best)
			s.track = best
			s.log.Log(logging.Info, "track started", "track", best.ID, "time", now)
		}
	}
	s.last, s.seen = now, true
	if s.track == nil {
		return nil, nil
	}
	return []*state.Track{s.track}, nil
}

// detIndex returns the index of the element of dets that p points at.
func detIndex(dets []state.Detection, p *state.Detection) int {
	if i := ptrindex.Detection(dets, p); i >= 0 {
		return i
	}
	panic("tracker: hypothesis does not point into the detection slice")
}

// bestTrack picks the candidate a single-target tracker should adopt: most
// updates, then smallest covariance trace, then earliest. It returns nil for no
// candidates.
func bestTrack(tracks []*state.Track) *state.Track {
	var best *state.Track
	var bestTrace float64
	for _, tr := range tracks {
		cov := tr.Last().Covar
		var trace float64
		for i := 0; i < cov.SymmetricDim(); i++ {
			trace += cov.At(i, i)
		}
		if best == nil || tr.NumUpdates() > best.NumUpdates() ||
			(tr.NumUpdates() == best.NumUpdates() && trace < bestTrace) {
			best, bestTrace = tr, trace
		}
	}
	return best
}
