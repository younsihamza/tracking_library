package lifecycle

import (
	"errors"
	"fmt"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/internal/ptrindex"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// SinglePointInitiator starts one track per detection by updating a fixed
// prior with that detection (Stone Soup's SinglePointInitiator).
//
// The prior says where targets tend to appear and how unsure that is. The
// update only corrects the components the detection observes, so velocity stays
// at the prior's value, with the prior's uncertainty. With a nonlinear sensor
// the update linearises about the prior mean, so the prior mean must be a
// plausible location (not, say, the sensor itself for a bearing-range sensor);
// if that is awkward, use SimpleMeasurementInitiator, which builds the state
// from the measurement instead.
//
// It starts a track from every detection it is given, clutter included, so it
// needs a deleter or a confirmation stage to remove false tracks.
type SinglePointInitiator struct {
	prior   state.GaussianState
	updater filter.Updater
}

var _ Initiator = (*SinglePointInitiator)(nil)

// NewSinglePointInitiator returns an initiator. The prior's time is ignored:
// each track takes its detection's time.
func NewSinglePointInitiator(prior state.GaussianState, updater filter.Updater) (*SinglePointInitiator, error) {
	if prior.Mean == nil || prior.Covar == nil {
		return nil, errors.New("lifecycle: prior state is empty")
	}
	if updater == nil {
		return nil, errors.New("lifecycle: nil updater")
	}
	return &SinglePointInitiator{prior: prior.Clone(), updater: updater}, nil
}

// Initiate implements Initiator.
func (s *SinglePointInitiator) Initiate(dets []state.Detection, _ time.Time) ([]*state.Track, error) {
	var tracks []*state.Track
	for _, det := range dets {
		p := s.prior
		p.Time = det.Time // no time passes between the prior and its first detection
		post, err := s.updater.Update(p, det)
		if err != nil {
			continue // cannot start a track from this detection
		}
		tracks = append(tracks, state.NewTrack("", post, true))
	}
	return tracks, nil
}

// SimpleMeasurementInitiator starts one track per detection by inverting the
// measurement model (Stone Soup's SimpleMeasurementInitiator): the observed
// state components are set from the measurement, the rest come from the prior,
// and the covariance combines the measurement noise, mapped into state space
// through the pseudo-inverse of the model's Jacobian, with the prior's
// covariance for the components the measurement does not observe.
//
// The model must implement models.Invertible (LinearGaussian and BearingRange
// do). Like SinglePointInitiator it starts a track from every detection.
type SimpleMeasurementInitiator struct {
	prior         state.GaussianState
	defaultModel  models.MeasurementModel
	skipNonInvert bool
	diagLoad      float64
}

var _ Initiator = (*SimpleMeasurementInitiator)(nil)

// NewSimpleMeasurementInitiator returns an initiator. defaultModel is used for
// detections that carry none and may be nil if all do. With skipNonInvertible,
// detections whose model cannot be inverted are skipped instead of causing an
// error. diagLoad (≥ 0) is added to the diagonal of the new covariance.
func NewSimpleMeasurementInitiator(prior state.GaussianState, defaultModel models.MeasurementModel, skipNonInvertible bool, diagLoad float64) (*SimpleMeasurementInitiator, error) {
	if prior.Mean == nil || prior.Covar == nil {
		return nil, errors.New("lifecycle: prior state is empty")
	}
	if math.IsNaN(diagLoad) || math.IsInf(diagLoad, 0) || diagLoad < 0 {
		return nil, fmt.Errorf("lifecycle: diagonal loading must be finite and ≥ 0, got %v", diagLoad)
	}
	return &SimpleMeasurementInitiator{prior: prior.Clone(), defaultModel: defaultModel, skipNonInvert: skipNonInvertible, diagLoad: diagLoad}, nil
}

// Initiate implements Initiator. It fails if a detection has no measurement
// model, or one that cannot be inverted (unless skipping those).
func (s *SimpleMeasurementInitiator) Initiate(dets []state.Detection, _ time.Time) ([]*state.Track, error) {
	var tracks []*state.Track
	n := s.prior.NDim()
	for i, det := range dets {
		model := det.Model
		if model == nil {
			model = s.defaultModel
		}
		if model == nil {
			return nil, fmt.Errorf("lifecycle: detection %d has no measurement model and no default was given", i)
		}
		inv, ok := model.(models.Invertible)
		if !ok {
			if s.skipNonInvert {
				continue
			}
			return nil, fmt.Errorf("lifecycle: detection %d: measurement model %T cannot be inverted (does not implement models.Invertible)", i, model)
		}
		if model.NDimState() != n {
			return nil, fmt.Errorf("lifecycle: detection %d: measurement model expects a state of length %d, prior has %d", i, model.NDimState(), n)
		}

		z := inv.InverseFunction(det.Z) // observed components set, others zero
		pinv, ok := mathutil.Pinv(model.Jacobian(z), 1e-15)
		if !ok {
			continue
		}

		// Mean: prior with the observed components cleared, plus the measurement.
		mean := mat.VecDenseCopyOf(s.prior.Mean)
		cov := mat.NewDense(n, n, nil)
		for r := 0; r < n; r++ {
			for c := 0; c < n; c++ {
				cov.Set(r, c, s.prior.Covar.At(r, c))
			}
		}
		for _, idx := range inv.Mapping() {
			mean.SetVec(idx, 0)
			for k := 0; k < n; k++ {
				cov.Set(idx, k, 0)
				cov.Set(k, idx, 0)
			}
		}
		mean.AddVec(mean, z)

		// C0 = H⁺ R H⁺ᵀ + (prior covariance of the unobserved part) + diag load.
		var hr, c0 mat.Dense
		hr.Mul(pinv, model.Covar())
		c0.Mul(&hr, pinv.T())
		cov.Add(cov, &c0)
		for k := 0; k < n; k++ {
			cov.Set(k, k, cov.At(k, k)+s.diagLoad)
		}

		gs := state.GaussianState{Mean: mean, Covar: mathutil.Symmetrize(cov), Time: det.Time}
		tracks = append(tracks, state.NewTrack("", gs, true))
	}
	return tracks, nil
}

// MultiMeasurementInitiator confirms tracks before releasing them, which is
// how clutter is kept from becoming tracks (Stone Soup's
// MultiMeasurementInitiator). Detections the caller leaves unclaimed start
// tentative tracks through an inner Initiator; on later calls the tentative
// tracks are associated with new detections and updated, and one that has
// gathered MinPoints is confirmed, removed from the tentative set and returned.
// A deleter prunes tentative tracks that stop being updated.
//
// Because it keeps tentative tracks between calls it is stateful and, like the
// tracker, not safe for concurrent use.
type MultiMeasurementInitiator struct {
	inner       Initiator
	associator  association.DataAssociator
	updater     filter.Updater
	deleter     Deleter
	minPoints   int
	updatesOnly bool

	holding []*state.Track
}

var _ Initiator = (*MultiMeasurementInitiator)(nil)

// NewMultiMeasurementInitiator returns an initiator. inner starts the tentative
// tracks (typically a SimpleMeasurementInitiator); associator and updater
// advance them; deleter removes stale ones. A tentative track is confirmed once
// it has minPoints updates (or minPoints states in total if updatesOnly is
// false).
func NewMultiMeasurementInitiator(inner Initiator, associator association.DataAssociator, updater filter.Updater, deleter Deleter, minPoints int, updatesOnly bool) (*MultiMeasurementInitiator, error) {
	switch {
	case inner == nil:
		return nil, errors.New("lifecycle: nil inner initiator")
	case associator == nil:
		return nil, errors.New("lifecycle: nil associator")
	case updater == nil:
		return nil, errors.New("lifecycle: nil updater")
	case deleter == nil:
		return nil, errors.New("lifecycle: nil deleter")
	case minPoints < 1:
		return nil, fmt.Errorf("lifecycle: minimum points must be at least 1, got %d", minPoints)
	}
	return &MultiMeasurementInitiator{inner: inner, associator: associator, updater: updater, deleter: deleter, minPoints: minPoints, updatesOnly: updatesOnly}, nil
}

// Tentative returns the tentative tracks currently being held.
func (m *MultiMeasurementInitiator) Tentative() []*state.Track {
	return append([]*state.Track(nil), m.holding...)
}

// Initiate implements Initiator. It returns the tracks confirmed by this call.
func (m *MultiMeasurementInitiator) Initiate(dets []state.Detection, now time.Time) ([]*state.Track, error) {
	var confirmed []*state.Track
	used := make([]bool, len(dets))

	if len(m.holding) > 0 {
		assocs, err := m.associator.Associate(m.holding, dets, now)
		if err != nil {
			return nil, fmt.Errorf("lifecycle: associating tentative tracks: %w", err)
		}
		var still []*state.Track
		for _, a := range assocs {
			if h := a.Hypothesis; !h.Missed() {
				post, err := m.updater.Update(h.Prediction, *h.Detection)
				if err != nil {
					return nil, fmt.Errorf("lifecycle: updating tentative track: %w", err)
				}
				a.Track.Append(post, true)
				used[indexOf(dets, h.Detection)] = true
			} else {
				a.Track.Append(h.Prediction, false)
			}
			points := a.Track.NumUpdates()
			if !m.updatesOnly {
				points = a.Track.NumStates()
			}
			if points >= m.minPoints {
				confirmed = append(confirmed, a.Track)
			} else {
				still = append(still, a.Track)
			}
		}
		// Prune stale tentative tracks (confirmed ones have already left the set).
		m.holding = m.holding[:0]
		for _, tr := range still {
			if !m.deleter.ShouldDelete(tr, now) {
				m.holding = append(m.holding, tr)
			}
		}
	}

	var fresh []state.Detection
	for i := range dets {
		if !used[i] {
			fresh = append(fresh, dets[i])
		}
	}
	started, err := m.inner.Initiate(fresh, now)
	if err != nil {
		return nil, err
	}
	m.holding = append(m.holding, started...)
	return confirmed, nil
}

// indexOf returns the index of the element of dets that p points at.
func indexOf(dets []state.Detection, p *state.Detection) int {
	if i := ptrindex.Detection(dets, p); i >= 0 {
		return i
	}
	panic("lifecycle: hypothesis does not point into the detection slice")
}
