package association

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/state"
)

// DistanceHypothesiser builds hypotheses for a track by predicting it to each
// detection's time, predicting the measurement, and scoring the detection with
// a Measure. A detection is a candidate only if its distance is strictly below
// MissedDistance, which acts as the gate. The missed-detection hypothesis is
// always present and carries distance MissedDistance. Hypotheses are returned
// best (smallest distance) first; ties keep the missed hypothesis first.
type DistanceHypothesiser struct {
	predictor  filter.Predictor
	updater    filter.Updater
	measure    Measure
	missed     float64
	includeAll bool
}

var (
	_ Hypothesiser     = (*DistanceHypothesiser)(nil)
	_ ScanHypothesiser = (*DistanceHypothesiser)(nil)
)

// NewDistanceHypothesiser returns a hypothesiser. missedDistance is the gate
// and the missed-detection distance; use math.Inf(1) for no gate. For the
// Mahalanobis measure a sensible gate is MahalanobisGate(dim, 0.99). With
// includeAll, detections beyond the gate are returned too, after the missed
// hypothesis (Stone Soup's include_all).
func NewDistanceHypothesiser(p filter.Predictor, u filter.Updater, m Measure, missedDistance float64, includeAll bool) (*DistanceHypothesiser, error) {
	switch {
	case p == nil:
		return nil, errors.New("association: nil predictor")
	case u == nil:
		return nil, errors.New("association: nil updater")
	case m == nil:
		return nil, errors.New("association: nil measure")
	case math.IsNaN(missedDistance) || missedDistance < 0:
		return nil, fmt.Errorf("association: missed distance must be ≥ 0, got %v", missedDistance)
	}
	return &DistanceHypothesiser{predictor: p, updater: u, measure: m, missed: missedDistance, includeAll: includeAll}, nil
}

// Hypothesise implements Hypothesiser. The returned hypotheses reference the
// elements of dets, which must stay in place while they are in use.
//
// The prediction, the measurement prediction and the Cholesky factor of its
// innovation covariance are computed once per (time, measurement model), not
// once per detection. With a Mahalanobis measure and a gate, a detection that
// is already too far along a single coordinate is rejected without the full
// test; the full test would have rejected it too.
func (h *DistanceHypothesiser) Hypothesise(track *state.Track, dets []state.Detection, t time.Time) ([]state.Hypothesis, error) {
	return h.hypothesise(track, dets, t, nil)
}

// HypothesiseScan implements ScanHypothesiser: the hypotheses Hypothesise
// returns for the scan's detections, found without testing the detections the
// scan shows to be out of the gate.
func (h *DistanceHypothesiser) HypothesiseScan(track *state.Track, scan *Scan, t time.Time) ([]state.Hypothesis, error) {
	return h.hypothesise(track, scan.dets, t, scan)
}

func (h *DistanceHypothesiser) hypothesise(track *state.Track, dets []state.Detection, t time.Time, scan *Scan) ([]state.Hypothesis, error) {
	if track == nil || track.Len() == 0 {
		return nil, errors.New("association: empty track")
	}
	cache := newScanCache(h.predictor, h.updater, track.Last())

	missedPred := cache.predict(t)
	out := []state.Hypothesis{{Prediction: missedPred, Distance: h.missed}}

	d2m, factored := h.measure.(d2Measure)
	var bound float64
	if factored {
		bound = d2m.gateD2(h.missed)
	}

	// With a prepared scan, only the detections the gate may let through are
	// visited, in the order of dets; the others would have been rejected.
	var cand []int
	useScan := scan != nil && factored && !h.includeAll
	n := len(dets)
	if useScan {
		cand = scan.candidates(cache, func(*measEntry) float64 { return bound })
		n = len(cand)
	}

	for k := 0; k < n; k++ {
		i := k
		if useScan {
			i = cand[k]
		}
		det := &dets[i]
		e := cache.entry(det)

		var d float64
		if factored {
			if !h.includeAll && e.reject(det.Z, bound) {
				continue
			}
			d2, err := e.squaredMahalanobis(*det, "association: ")
			if err != nil {
				return nil, fmt.Errorf("association: detection %d: %w", i, err)
			}
			d = d2m.fromD2(d2)
		} else {
			var err error
			d, err = h.measure.Distance(e.mp, *det, e.model)
			if err != nil {
				return nil, fmt.Errorf("association: detection %d: %w", i, err)
			}
		}
		if h.includeAll || d < h.missed {
			mpCopy := e.mp
			out = append(out, state.Hypothesis{Prediction: e.pred, Detection: det, MeasPred: &mpCopy, Distance: d})
		}
	}
	slices.SortStableFunc(out, func(a, b state.Hypothesis) int {
		switch {
		case a.Distance < b.Distance:
			return -1
		case b.Distance < a.Distance:
			return 1
		}
		return 0
	})
	return out, nil
}
