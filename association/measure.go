package association

import (
	"errors"
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat/distuv"

	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// Measure scores the match between a track's predicted measurement and a
// detection; smaller is better. m is the measurement model of the detection,
// used to difference the two (so bearings wrap).
type Measure interface {
	Distance(mp state.MeasurementPrediction, det state.Detection, m models.MeasurementModel) (float64, error)
}

// innovation returns the residual detection − prediction through the model.
func innovation(mp state.MeasurementPrediction, det state.Detection, m models.MeasurementModel) (*mat.VecDense, error) {
	if det.Z == nil || det.Z.Len() != mp.Mean.Len() {
		return nil, fmt.Errorf("association: detection has length %d, measurement prediction has %d",
			lenOf(det.Z), mp.Mean.Len())
	}
	nu := m.Residual(det.Z, mp.Mean)
	for i := 0; i < nu.Len(); i++ {
		if v := nu.AtVec(i); math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, errors.New("association: non-finite innovation")
		}
	}
	return nu, nil
}

func lenOf(v *mat.VecDense) int {
	if v == nil {
		return 0
	}
	return v.Len()
}

// squaredMahalanobis returns νᵀ S⁻¹ ν, solving through a Cholesky
// factorisation of S rather than inverting it.
func squaredMahalanobis(mp state.MeasurementPrediction, det state.Detection, m models.MeasurementModel) (float64, error) {
	nu, err := innovation(mp, det, m)
	if err != nil {
		return 0, err
	}
	var chol mat.Cholesky
	if !chol.Factorize(mp.Covar) {
		return 0, errors.New("association: innovation covariance is not positive definite")
	}
	var sol mat.VecDense
	if err := chol.SolveVecTo(&sol, nu); err != nil {
		return 0, fmt.Errorf("association: solving with the innovation covariance: %w", err)
	}
	return mat.Dot(nu, &sol), nil
}

// d2Measure is implemented by the measures that are a function of the squared
// Mahalanobis distance, which lets a hypothesiser share one factorisation of
// the innovation covariance between detections and pre-gate cheaply.
type d2Measure interface {
	// fromD2 is the measure's value for a squared Mahalanobis distance.
	fromD2(d2 float64) float64
	// gateD2 converts a threshold on the measure to one on the squared distance.
	gateD2(gate float64) float64
}

// Mahalanobis is the Mahalanobis distance sqrt(νᵀ S⁻¹ ν), Stone Soup's
// Mahalanobis measure. Gate on it with MahalanobisGate, which returns a
// threshold in the same (unsquared) units.
type Mahalanobis struct{}

// Distance implements Measure.
func (Mahalanobis) Distance(mp state.MeasurementPrediction, det state.Detection, m models.MeasurementModel) (float64, error) {
	d2, err := squaredMahalanobis(mp, det, m)
	if err != nil {
		return 0, err
	}
	return math.Sqrt(math.Max(d2, 0)), nil
}

func (Mahalanobis) fromD2(d2 float64) float64 { return math.Sqrt(math.Max(d2, 0)) }
func (Mahalanobis) gateD2(g float64) float64  { return g * g }

// SquaredMahalanobis is νᵀ S⁻¹ ν, Stone Soup's SquaredMahalanobis measure,
// whose values are compared directly with chi-square quantiles.
type SquaredMahalanobis struct{}

// Distance implements Measure.
func (SquaredMahalanobis) Distance(mp state.MeasurementPrediction, det state.Detection, m models.MeasurementModel) (float64, error) {
	return squaredMahalanobis(mp, det, m)
}

func (SquaredMahalanobis) fromD2(d2 float64) float64 { return d2 }
func (SquaredMahalanobis) gateD2(g float64) float64  { return g }

// Euclidean is the plain norm of the innovation, ‖ν‖. It ignores the
// uncertainty of the prediction and mixes the units of the measurement
// components (radians and metres, for a bearing-range sensor), so it only
// makes sense when every component has the same unit. Unlike Stone Soup's,
// it wraps angular differences.
type Euclidean struct{}

// Distance implements Measure.
func (Euclidean) Distance(mp state.MeasurementPrediction, det state.Detection, m models.MeasurementModel) (float64, error) {
	nu, err := innovation(mp, det, m)
	if err != nil {
		return 0, err
	}
	return mat.Norm(nu, 2), nil
}

// MahalanobisGate returns the largest Mahalanobis distance (not squared) that
// keeps a detection with the given probability, for a measurement with dof
// components: the square root of the chi-square quantile. Use it as the
// MissedDistance of a DistanceHypothesiser with the Mahalanobis measure.
//
// Squared and unsquared distances are easy to confuse. Comparing a squared
// distance with sqrt(quantile), or an unsquared one with the quantile, gates
// at the wrong probability: for 2 dof and 99% the quantile is 9.21 but the
// matching distance threshold is 3.03.
func MahalanobisGate(dof int, probability float64) float64 {
	return math.Sqrt(SquaredMahalanobisGate(dof, probability))
}

// SquaredMahalanobisGate returns the chi-square quantile for dof components,
// the threshold to use with the SquaredMahalanobis measure.
func SquaredMahalanobisGate(dof int, probability float64) float64 {
	return distuv.ChiSquared{K: float64(dof)}.Quantile(probability)
}
