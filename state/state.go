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
// for the missed-detection hypothesis.
type Hypothesis struct {
	Prediction GaussianState
	Detection  *Detection
	MeasPred   *MeasurementPrediction
	Distance   float64
}

// Track is an identified history of estimates, oldest first.
type Track struct {
	ID     string
	States []GaussianState
}

// Append adds an estimate to the history.
func (t *Track) Append(s GaussianState) { t.States = append(t.States, s) }

// Last returns the most recent estimate. It panics on an empty track.
func (t *Track) Last() GaussianState { return t.States[len(t.States)-1] }
