package association

import (
	"errors"
	"fmt"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// Weighted is a hypothesis with the probability that it is the true
// explanation of the track's next measurement.
type Weighted struct {
	Hypothesis state.Hypothesis
	Weight     float64
}

// MixtureAssociation is the outcome of probabilistic association for one track:
// every candidate with its probability, instead of a single choice. The first
// entry is always the missed-detection hypothesis, and the weights sum to 1. A
// tracker updates the track with each candidate and merges the results in
// proportion to these weights (see filter.ReduceMixture).
type MixtureAssociation struct {
	Track      *state.Track
	Hypotheses []Weighted
}

// MixtureAssociator is the probabilistic counterpart of DataAssociator: PDA and
// JPDA return a weighted set of hypotheses per track rather than one. The
// result has one entry per input track, in the same order.
type MixtureAssociator interface {
	AssociateMixture(tracks []*state.Track, dets []state.Detection, t time.Time) ([]MixtureAssociation, error)
}

// WeightedHypothesiser lists the candidate explanations of one track's next
// measurement with their probabilities. The first entry is the
// missed-detection hypothesis, the weights are positive-or-zero and sum to 1,
// and the detection hypotheses follow in the order of dets.
type WeightedHypothesiser interface {
	HypothesiseWeighted(track *state.Track, dets []state.Detection, t time.Time) ([]Weighted, error)
}

// PDAConfig holds the parameters of the probabilistic data association
// hypothesiser. There are no defaults: they are properties of the sensor and
// the scene and should be chosen, not inherited.
type PDAConfig struct {
	// PDetect is the probability that the sensor detects a target that is
	// present, in (0, 1].
	PDetect float64
	// PGate is the probability that a detection of the target falls inside the
	// gate, in (0, 1). The gate is the chi-square quantile of the measurement
	// dimension at this probability, applied to the squared Mahalanobis
	// distance.
	PGate float64
	// ClutterDensity is the expected number of false detections per unit of
	// measurement space. Zero means "estimate it": every validated detection
	// but one is assumed to be clutter, which gives the parametric PDA of
	// Bar-Shalom (the density is then validated count / gate volume). It must be
	// given when IncludeAll is set.
	ClutterDensity float64
	// IncludeAll also returns detections outside the gate, with their weights.
	// It needs a ClutterDensity.
	IncludeAll bool
}

// PDAHypothesiser gives each of a track's candidate detections the probability
// of being the target's measurement, as in Bar-Shalom's PDA. With likelihood
// ratio ℓᵢ = N(zᵢ; ẑ, S)·P_D / λ, the weights are
//
//	βᵢ ∝ ℓᵢ        β₀ ∝ 1 − P_D·P_G
//
// normalised to sum to 1, where λ is the clutter density.
type PDAHypothesiser struct {
	predictor filter.Predictor
	updater   filter.Updater
	cfg       PDAConfig
}

var (
	_ WeightedHypothesiser     = (*PDAHypothesiser)(nil)
	_ ScanWeightedHypothesiser = (*PDAHypothesiser)(nil)
)

// NewPDAHypothesiser validates cfg and returns a hypothesiser.
func NewPDAHypothesiser(p filter.Predictor, u filter.Updater, cfg PDAConfig) (*PDAHypothesiser, error) {
	switch {
	case p == nil:
		return nil, errors.New("association: nil predictor")
	case u == nil:
		return nil, errors.New("association: nil updater")
	case !(cfg.PDetect > 0 && cfg.PDetect <= 1):
		return nil, fmt.Errorf("association: PDetect must be in (0, 1], got %v", cfg.PDetect)
	case !(cfg.PGate > 0 && cfg.PGate < 1):
		return nil, fmt.Errorf("association: PGate must be in (0, 1), got %v", cfg.PGate)
	case math.IsNaN(cfg.ClutterDensity) || math.IsInf(cfg.ClutterDensity, 0) || cfg.ClutterDensity < 0:
		return nil, fmt.Errorf("association: ClutterDensity must be finite and ≥ 0, got %v", cfg.ClutterDensity)
	case cfg.IncludeAll && cfg.ClutterDensity == 0:
		return nil, errors.New("association: IncludeAll needs a ClutterDensity, which cannot be estimated from detections outside the gate")
	}
	return &PDAHypothesiser{predictor: p, updater: u, cfg: cfg}, nil
}

// Config returns the hypothesiser's parameters.
func (h *PDAHypothesiser) Config() PDAConfig { return h.cfg }

// HypothesiseWeighted implements WeightedHypothesiser. The hypotheses
// reference the elements of dets, which must stay in place while they are in
// use.
//
// A detection is evaluated against the track predicted to the detection's own
// time. Its density is evaluated on the residual wrapped through the
// measurement model, so bearings near ±π are not treated as far apart (Stone
// Soup's density does not wrap).
func (h *PDAHypothesiser) HypothesiseWeighted(track *state.Track, dets []state.Detection, t time.Time) ([]Weighted, error) {
	return h.hypothesiseWeighted(track, dets, t, nil)
}

// HypothesiseWeightedScan implements ScanWeightedHypothesiser: the weights
// HypothesiseWeighted returns for the scan's detections, found without testing
// the detections the scan shows to be out of the gate.
func (h *PDAHypothesiser) HypothesiseWeightedScan(track *state.Track, scan *Scan, t time.Time) ([]Weighted, error) {
	return h.hypothesiseWeighted(track, scan.dets, t, scan)
}

func (h *PDAHypothesiser) hypothesiseWeighted(track *state.Track, dets []state.Detection, t time.Time, scan *Scan) ([]Weighted, error) {
	out, err := h.logWeights(track, dets, t, scan)
	if err != nil {
		return nil, err
	}
	// Normalise in the log domain, so tiny densities (a detection far outside the
	// gate, with IncludeAll) neither underflow nor overflow.
	maxLog := math.Inf(-1)
	for _, w := range out {
		maxLog = math.Max(maxLog, w.Weight)
	}
	var total float64
	for i := range out {
		out[i].Weight = math.Exp(out[i].Weight - maxLog)
		total += out[i].Weight
	}
	if !(total > 0) || math.IsInf(total, 0) || math.IsNaN(total) {
		return nil, errors.New("association: hypothesis weights are not finite")
	}
	for i := range out {
		out[i].Weight /= total
	}
	return out, nil
}

// HypothesiseLog returns the same hypotheses as HypothesiseWeighted, in the
// same order (missed detection first), but with each Weight holding the
// unnormalised natural logarithm of the hypothesis weight:
//
//	ln(1 − P_D·P_G)                      for the missed detection
//	ln(P_D / λ) + ln N(z; ẑ, S)          for a detection
//
// These are Blackman's track-score increments: the log-likelihood ratio of the
// hypothesis against the detection being a false alarm. Multi-hypothesis
// tracking adds them up along an association history. They need a fixed
// clutter density λ, so HypothesiseLog returns an error when ClutterDensity is
// zero (estimated).
func (h *PDAHypothesiser) HypothesiseLog(track *state.Track, dets []state.Detection, t time.Time) ([]Weighted, error) {
	return h.hypothesiseLog(track, dets, t, nil)
}

// HypothesiseLogScan is HypothesiseLog for the detections of a prepared Scan,
// found without testing the detections the scan shows to be out of the gate.
func (h *PDAHypothesiser) HypothesiseLogScan(track *state.Track, scan *Scan, t time.Time) ([]Weighted, error) {
	return h.hypothesiseLog(track, scan.dets, t, scan)
}

func (h *PDAHypothesiser) hypothesiseLog(track *state.Track, dets []state.Detection, t time.Time, scan *Scan) ([]Weighted, error) {
	if h.cfg.ClutterDensity == 0 {
		return nil, errors.New("association: log-likelihood ratios need a fixed ClutterDensity")
	}
	return h.logWeights(track, dets, t, scan)
}

// logWeights computes the hypotheses with unnormalised log weights.
func (h *PDAHypothesiser) logWeights(track *state.Track, dets []state.Detection, t time.Time, scan *Scan) ([]Weighted, error) {
	if track == nil || track.Len() == 0 {
		return nil, errors.New("association: empty track")
	}
	cache := newScanCache(h.predictor, h.updater, track.Last())

	type candidate struct {
		hyp    state.Hypothesis
		logW   float64
		logVol float64 // log of the validation region volume of its prediction
	}
	var cands []candidate
	validated := 0
	logPD := math.Log(h.cfg.PDetect)

	gateOf := func(e *measEntry) float64 {
		if !e.thresholdSet {
			e.threshold = SquaredMahalanobisGate(e.mp.Mean.Len(), h.cfg.PGate)
			e.thresholdSet = true
		}
		return e.threshold
	}
	// With a prepared scan, only the detections the gate may let through are
	// visited, in the order of dets; the others would have been rejected.
	var cand []int
	useScan := scan != nil && !h.cfg.IncludeAll
	n := len(dets)
	if useScan {
		cand = scan.candidates(cache, gateOf)
		n = len(cand)
	}

	for k := 0; k < n; k++ {
		i := k
		if useScan {
			i = cand[k]
		}
		det := &dets[i]
		e := cache.entry(det)
		threshold := gateOf(e)
		// A detection that is already too far along one coordinate cannot pass
		// the gate. Rejecting it here skips the full test, not its outcome.
		if !h.cfg.IncludeAll && e.reject(det.Z, threshold) {
			continue
		}

		d2, err := e.squaredMahalanobis(*det, "")
		if err != nil {
			return nil, fmt.Errorf("association: detection %d: %w", i, err)
		}
		logDet := e.chol.LogDet()
		dim := float64(e.mp.Mean.Len())
		gated := d2 <= threshold
		if gated {
			validated++
		}
		if !h.cfg.IncludeAll && !gated {
			continue
		}
		logPDF := -0.5 * (logDet + d2 + dim*math.Log(2*math.Pi))
		logW := logPDF + logPD
		if h.cfg.ClutterDensity > 0 {
			logW -= math.Log(h.cfg.ClutterDensity)
		}
		// log V, V = c_n · γ^(n/2) · sqrt|S|, c_n the volume of the unit ball.
		logVol := 0.5*dim*math.Log(math.Pi) - lgamma(0.5*dim+1) + 0.5*dim*math.Log(threshold) + 0.5*logDet
		mpCopy := e.mp
		cands = append(cands, candidate{
			hyp:    state.Hypothesis{Prediction: e.pred, Detection: det, MeasPred: &mpCopy},
			logW:   logW,
			logVol: logVol,
		})
	}

	if h.cfg.ClutterDensity == 0 {
		// Parametric PDA: λ = validated / V, so ℓ = pdf·P_D·V / validated.
		for i := range cands {
			cands[i].logW += cands[i].logVol - math.Log(float64(validated))
		}
	}

	out := make([]Weighted, 0, len(cands)+1)
	out = append(out, Weighted{Hypothesis: state.Hypothesis{Prediction: cache.predict(t)}, Weight: math.Log1p(-h.cfg.PDetect * h.cfg.PGate)})
	for _, c := range cands {
		out = append(out, Weighted{Hypothesis: c.hyp, Weight: c.logW})
	}
	return out, nil
}

// gaussianTerms returns the squared Mahalanobis distance of the detection from
// the measurement prediction and log|S|, from one Cholesky factorisation.
func gaussianTerms(mp state.MeasurementPrediction, det state.Detection, m models.MeasurementModel) (d2, logDet float64, err error) {
	nu, err := innovation(mp, det, m)
	if err != nil {
		return 0, 0, err
	}
	var chol mat.Cholesky
	if !chol.Factorize(mp.Covar) {
		return 0, 0, errors.New("innovation covariance is not positive definite")
	}
	var sol mat.VecDense
	if err := chol.SolveVecTo(&sol, nu); err != nil {
		return 0, 0, fmt.Errorf("solving with the innovation covariance: %w", err)
	}
	return mat.Dot(nu, &sol), chol.LogDet(), nil
}

func lgamma(x float64) float64 {
	v, _ := math.Lgamma(x)
	return v
}

// PDA is probabilistic data association: each track is considered on its own,
// and keeps every gated detection as a weighted possibility. It ignores that
// two tracks may be competing for the same detection, which is what JPDA adds;
// PDA is the right choice for a single target in clutter, or for targets far
// enough apart that their gates do not overlap.
type PDA struct {
	hypothesiser WeightedHypothesiser
	workers      int
}

var _ MixtureAssociator = (*PDA)(nil)

// NewPDA returns a PDA associator that gets its weights from h. See
// WithWorkers for running the per-track work in parallel.
func NewPDA(h WeightedHypothesiser, opts ...Option) (*PDA, error) {
	if h == nil {
		return nil, errors.New("association: nil hypothesiser")
	}
	o, err := applyOptions(opts)
	if err != nil {
		return nil, err
	}
	return &PDA{hypothesiser: h, workers: o.workers}, nil
}

// AssociateMixture implements MixtureAssociator.
func (p *PDA) AssociateMixture(tracks []*state.Track, dets []state.Detection, t time.Time) ([]MixtureAssociation, error) {
	hyps, err := hypothesiseAllWeighted(p.hypothesiser, tracks, dets, t, p.workers)
	if err != nil {
		return nil, err
	}
	out := make([]MixtureAssociation, len(tracks))
	for i, hs := range hyps {
		out[i] = MixtureAssociation{Track: tracks[i], Hypotheses: hs}
	}
	return out, nil
}

func checkWeighted(hs []Weighted) error {
	if len(hs) == 0 || !hs[0].Hypothesis.Missed() {
		return errors.New("association: the first weighted hypothesis must be the missed detection")
	}
	return nil
}

// DefaultMaxJointHypotheses bounds the number of joint events JPDA enumerates
// in one cluster of interacting tracks when no limit is given.
const DefaultMaxJointHypotheses = 1 << 20

// ErrTooManyHypotheses is returned by JPDA when a cluster of interacting
// tracks has more joint association events than the configured limit.
var ErrTooManyHypotheses = errors.New("association: too many joint hypotheses")

// JPDA is joint probabilistic data association. Like PDA it keeps every gated
// detection as a weighted possibility for each track, but the weights are the
// marginals of the probability of joint events in which no detection is
// claimed by two tracks. When two tracks' gates overlap, a detection that one
// of them explains well is therefore worth less to the other, which PDA cannot
// express.
//
// The joint events are enumerated exactly, cluster by cluster: tracks that
// share no candidate detection are independent, so only tracks that compete
// are enumerated together. The cost grows exponentially with the size of a
// cluster (a handful of tracks in a few tens of detections is cheap; a dense
// cluster of a dozen is not), which is what MaxJoint guards against.
type JPDA struct {
	hypothesiser WeightedHypothesiser
	maxJoint     int
	workers      int
}

var _ MixtureAssociator = (*JPDA)(nil)

// NewJPDA returns a JPDA associator that gets its single-track weights from h.
// maxJoint bounds the joint events enumerated per cluster; zero means
// DefaultMaxJointHypotheses. AssociateMixture returns ErrTooManyHypotheses when
// a cluster exceeds it, rather than running for an unbounded time. See
// WithWorkers for running the per-track work in parallel; the joint
// probabilities are always computed on the calling goroutine.
func NewJPDA(h WeightedHypothesiser, maxJoint int, opts ...Option) (*JPDA, error) {
	if h == nil {
		return nil, errors.New("association: nil hypothesiser")
	}
	o, err := applyOptions(opts)
	if err != nil {
		return nil, err
	}
	if maxJoint < 0 {
		return nil, fmt.Errorf("association: negative maxJoint %d", maxJoint)
	}
	if maxJoint == 0 {
		maxJoint = DefaultMaxJointHypotheses
	}
	return &JPDA{hypothesiser: h, maxJoint: maxJoint, workers: o.workers}, nil
}

// AssociateMixture implements MixtureAssociator.
func (j *JPDA) AssociateMixture(tracks []*state.Track, dets []state.Detection, t time.Time) ([]MixtureAssociation, error) {
	hyps, err := hypothesiseAllWeighted(j.hypothesiser, tracks, dets, t, j.workers)
	if err != nil {
		return nil, err
	}

	out := make([]MixtureAssociation, len(tracks))
	for _, cluster := range clusters(hyps) {
		marg, err := j.marginals(hyps, cluster)
		if err != nil {
			return nil, err
		}
		for k, ti := range cluster {
			ws := make([]Weighted, len(hyps[ti]))
			for o := range ws {
				ws[o] = Weighted{Hypothesis: hyps[ti][o].Hypothesis, Weight: marg[k][o]}
			}
			out[ti] = MixtureAssociation{Track: tracks[ti], Hypotheses: ws}
		}
	}
	return out, nil
}

// clusters groups track indices that are connected through shared detections,
// each cluster in ascending order of track index.
func clusters(hyps [][]Weighted) [][]int {
	parent := make([]int, len(hyps))
	for i := range parent {
		parent[i] = i
	}
	find := func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	owner := map[*state.Detection]int{}
	for i, hs := range hyps {
		for _, h := range hs[1:] {
			if o, ok := owner[h.Hypothesis.Detection]; ok {
				if a, b := find(o), find(i); a != b {
					if a < b {
						parent[b] = a
					} else {
						parent[a] = b
					}
				}
			} else {
				owner[h.Hypothesis.Detection] = i
			}
		}
	}
	byRoot := map[int][]int{}
	var roots []int
	for i := range hyps {
		r := find(i)
		if _, ok := byRoot[r]; !ok {
			roots = append(roots, r)
		}
		byRoot[r] = append(byRoot[r], i)
	}
	out := make([][]int, len(roots))
	for k, r := range roots {
		out[k] = byRoot[r]
	}
	return out
}

// marginals enumerates the joint events of one cluster (every track picks one
// of its hypotheses, no detection is picked twice) and returns, per track of
// the cluster and per hypothesis of that track, the normalised probability of
// the events in which it is picked.
func (j *JPDA) marginals(hyps [][]Weighted, cluster []int) ([][]float64, error) {
	n := len(cluster)
	marg := make([][]float64, n)
	// Scale each track's weights by its largest, so a product of many small
	// probabilities does not underflow; the scale is the same constant in every
	// joint event, so the normalised marginals are unaffected.
	scaled := make([][]float64, n)
	for k, ti := range cluster {
		marg[k] = make([]float64, len(hyps[ti]))
		mx := 0.0
		for _, h := range hyps[ti] {
			mx = math.Max(mx, h.Weight)
		}
		if !(mx > 0) {
			return nil, errors.New("association: a track has no positive hypothesis weight")
		}
		scaled[k] = make([]float64, len(hyps[ti]))
		for o, h := range hyps[ti] {
			scaled[k][o] = h.Weight / mx
		}
	}

	choice := make([]int, n)
	taken := map[*state.Detection]bool{}
	var total float64
	events := 0
	var walk func(k int, w float64) error
	walk = func(k int, w float64) error {
		if k == n {
			events++
			if events > j.maxJoint {
				return fmt.Errorf("%w: a cluster of %d tracks has more than %d; use a smaller gate, a lower PGate, or raise the limit",
					ErrTooManyHypotheses, n, j.maxJoint)
			}
			total += w
			for kk, o := range choice {
				marg[kk][o] += w
			}
			return nil
		}
		ti := cluster[k]
		for o, h := range hyps[ti] {
			det := h.Hypothesis.Detection
			if det != nil && taken[det] {
				continue
			}
			if det != nil {
				taken[det] = true
			}
			choice[k] = o
			err := walk(k+1, w*scaled[k][o])
			if det != nil {
				delete(taken, det)
			}
			if err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk(0, 1); err != nil {
		return nil, err
	}
	if !(total > 0) || math.IsInf(total, 0) {
		return nil, errors.New("association: joint hypothesis probabilities are not finite")
	}
	for k := range marg {
		for o := range marg[k] {
			marg[k][o] /= total
		}
	}
	return marg, nil
}
