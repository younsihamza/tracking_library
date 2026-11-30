// Package state defines the tracker's state types.
//
// State values are immutable by convention: filters return new states and
// never modify their inputs. Tracks hold history, so mutating a state in
// place would silently corrupt it.
package state

import (
	"errors"
	"fmt"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/models"
)

// State is a state vector at a time.
type State struct {
	Vec  *mat.VecDense
	Time time.Time
}

// GaussianState is a Gaussian estimate: mean, covariance and time. It is used
// for priors, predictions and posteriors alike.
type GaussianState struct {
	Mean  *mat.VecDense
	Covar *mat.SymDense
	Time  time.Time
}

// NewGaussianState validates the dimensions and finiteness of its inputs and
// returns a state that owns copies of them.
func NewGaussianState(mean mat.Vector, covar mat.Symmetric, t time.Time) (GaussianState, error) {
	if mean == nil || covar == nil {
		return GaussianState{}, errors.New("state: mean and covariance must not be nil")
	}
	n := mean.Len()
	if n == 0 {
		return GaussianState{}, errors.New("state: empty state vector")
	}
	if covar.SymmetricDim() != n {
		return GaussianState{}, fmt.Errorf("state: covariance is %d×%d, mean has length %d",
			covar.SymmetricDim(), covar.SymmetricDim(), n)
	}
	m := mat.VecDenseCopyOf(mean)
	c := mathutil.CopySym(covar)
	for i := 0; i < n; i++ {
		if math.IsNaN(m.AtVec(i)) || math.IsInf(m.AtVec(i), 0) {
			return GaussianState{}, fmt.Errorf("state: mean[%d] is not finite", i)
		}
		for j := i; j < n; j++ {
			if v := c.At(i, j); math.IsNaN(v) || math.IsInf(v, 0) {
				return GaussianState{}, fmt.Errorf("state: covariance[%d][%d] is not finite", i, j)
			}
		}
	}
	return GaussianState{Mean: m, Covar: c, Time: t}, nil
}

// NDim is the state dimension.
func (s GaussianState) NDim() int { return s.Mean.Len() }

// Clone returns a deep copy.
func (s GaussianState) Clone() GaussianState {
	return GaussianState{Mean: mat.VecDenseCopyOf(s.Mean), Covar: mathutil.CopySym(s.Covar), Time: s.Time}
}

// MeasurementPrediction is a predicted measurement with its innovation
// covariance and the state–measurement cross-covariance.
type MeasurementPrediction struct {
	Mean       *mat.VecDense // ẑ
	Covar      *mat.SymDense // S, the innovation covariance
	CrossCovar *mat.Dense    // Pxz, n×m
}

// Detection is a measurement at a time. Model, when non-nil, is the
// measurement model that produced it and takes precedence over an updater's
// configured model.
type Detection struct {
	Z     *mat.VecDense
	Time  time.Time
	Model models.MeasurementModel
}

// NewDetection returns a detection owning a copy of z. model may be nil;
// when given, its measurement dimension must match z.
func NewDetection(z mat.Vector, t time.Time, model models.MeasurementModel) (Detection, error) {
	if z == nil || z.Len() == 0 {
		return Detection{}, errors.New("state: empty measurement vector")
	}
	if model != nil && model.NDimMeas() != z.Len() {
		return Detection{}, fmt.Errorf("state: measurement has length %d, model expects %d",
			z.Len(), model.NDimMeas())
	}
	for i := 0; i < z.Len(); i++ {
		if v := z.AtVec(i); math.IsNaN(v) || math.IsInf(v, 0) {
			return Detection{}, fmt.Errorf("state: measurement[%d] is not finite (%v)", i, v)
		}
	}
	return Detection{Z: mat.VecDenseCopyOf(z), Time: t, Model: model}, nil
}

// Hypothesis pairs a prediction with a candidate detection. Detection is nil
// for the missed-detection hypothesis. When non-nil it points at the detection
// in the slice the hypothesis was generated from, which is how association
// recognises that two hypotheses compete for the same detection.
type Hypothesis struct {
	Prediction GaussianState
	Detection  *Detection
	MeasPred   *MeasurementPrediction
	Distance   float64
}

// Missed reports whether this is the missed-detection hypothesis.
func (h Hypothesis) Missed() bool { return h.Detection == nil }

// Track is an identified history of estimates, oldest first. Each estimate is
// either an update (a detection was folded in) or a prediction only (the
// target went undetected that step).
//
// The counters the deleters need (updates so far, steps since the last
// update, time of the last update) are maintained incrementally by Append, so
// they stay correct when old history is trimmed. Set MaxHistory to bound
// memory in a long-running service; the zero value keeps everything.
type Track struct {
	ID         string
	States     []GaussianState
	MaxHistory int // keep at most this many States; 0 means unlimited

	updated    []bool // updated[i] reports whether States[i] was an update
	numStates  int    // every Append ever, including trimmed history
	numUpdates int
	hasUpdate  bool
	lastUpdate time.Time
	stepsSince int // distinct timestamps since the last update (see StepsSinceUpdate)
}

// NewTrack returns a track whose first estimate is s. updated says whether s
// came from a detection, as it does when a track is initiated from one.
func NewTrack(id string, s GaussianState, updated bool) *Track {
	t := &Track{ID: id}
	t.Append(s, updated)
	return t
}

// Append adds an estimate to the history. Pass updated=true for a posterior
// that incorporated a detection and false for a prediction-only step.
func (t *Track) Append(s GaussianState, updated bool) {
	t.numStates++
	if updated {
		t.numUpdates++
		t.hasUpdate = true
		t.lastUpdate = s.Time
		t.stepsSince = 0
	} else if len(t.States) == 0 || !s.Time.Equal(t.States[len(t.States)-1].Time) {
		// Only a new timestamp counts as a step, as in Stone Soup's deleter.
		t.stepsSince++
	}
	t.States = append(t.States, s)
	t.updated = append(t.updated, updated)
	if t.MaxHistory > 0 && len(t.States) > t.MaxHistory {
		drop := len(t.States) - t.MaxHistory
		t.States = append([]GaussianState(nil), t.States[drop:]...)
		t.updated = append([]bool(nil), t.updated[drop:]...)
	}
}

// Len is the number of estimates currently in the history.
func (t *Track) Len() int { return len(t.States) }

// Last returns the most recent estimate. It panics on an empty track.
func (t *Track) Last() GaussianState { return t.States[len(t.States)-1] }

// WasUpdated reports whether States[i] was an update.
func (t *Track) WasUpdated(i int) bool { return t.updated[i] }

// NumStates is the number of estimates ever appended, including any trimmed
// from the history.
func (t *Track) NumStates() int { return t.numStates }

// NumUpdates is the number of updates the track has ever received, including
// any trimmed from the history.
func (t *Track) NumUpdates() int { return t.numUpdates }

// LastUpdate returns the time of the most recent update; ok is false if the
// track has never been updated.
func (t *Track) LastUpdate() (at time.Time, ok bool) { return t.lastUpdate, t.hasUpdate }

// StepsSinceUpdate counts the distinct timestamps in the track since its last
// update, exclusive of the update itself, so it is 0 right after an update. For
// a track that has never been updated it is the number of distinct timestamps in
// its history.
func (t *Track) StepsSinceUpdate() int { return t.stepsSince }
