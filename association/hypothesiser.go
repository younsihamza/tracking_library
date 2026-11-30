package association

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"sort"
	"time"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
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

var _ Hypothesiser = (*DistanceHypothesiser)(nil)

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

// predictionKey identifies a measurement prediction that can be shared between
// detections: same prediction time, same measurement model.
type predictionKey struct {
	t     time.Time
	model models.MeasurementModel
}

// Hypothesise implements Hypothesiser. The returned hypotheses reference the
// elements of dets, which must stay in place while they are in use.
func (h *DistanceHypothesiser) Hypothesise(track *state.Track, dets []state.Detection, t time.Time) ([]state.Hypothesis, error) {
	if track == nil || track.Len() == 0 {
		return nil, errors.New("association: empty track")
	}
	last := track.Last()

	// Predict once per distinct time, and predict the measurement once per
	// (time, model); a scan usually has one time and one or two sensors.
	preds := map[time.Time]state.GaussianState{}
	predict := func(at time.Time) state.GaussianState {
		if p, ok := preds[at]; ok {
			return p
		}
		p := h.predictor.Predict(last, at)
		preds[at] = p
		return p
	}
	measPreds := map[predictionKey]state.MeasurementPrediction{}

	missedPred := predict(t)
	out := []state.Hypothesis{{Prediction: missedPred, Distance: h.missed}}

	for i := range dets {
		det := &dets[i]
		model := det.Model
		if model == nil {
			model = h.updater.DefaultModel()
		}
		pred := predict(det.Time)

		var mp state.MeasurementPrediction
		key := predictionKey{det.Time, model}
		cacheable := reflect.TypeOf(model).Comparable()
		cached := false
		if cacheable {
			mp, cached = measPreds[key]
		}
		if !cached {
			mp = h.updater.PredictMeasurement(pred, model)
			if cacheable {
				measPreds[key] = mp
			}
		}

		d, err := h.measure.Distance(mp, *det, model)
		if err != nil {
			return nil, fmt.Errorf("association: detection %d: %w", i, err)
		}
		if h.includeAll || d < h.missed {
			mpCopy := mp
			out = append(out, state.Hypothesis{Prediction: pred, Detection: det, MeasPred: &mpCopy, Distance: d})
		}
	}
	sort.SliceStable(out, func(a, b int) bool { return out[a].Distance < out[b].Distance })
	return out, nil
}
