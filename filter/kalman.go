package filter

import (
	"errors"
	"fmt"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// KalmanPredictor is the Kalman filter prediction step:
//
//	x⁻ = F x,  P⁻ = F P Fᵀ + Q
//
// It is exact for linear models; ExtendedKalmanPredictor is the same
// algorithm under the name to use with nonlinear models.
type KalmanPredictor struct {
	transition models.TransitionModel
}

var _ Predictor = (*KalmanPredictor)(nil)

// NewKalmanPredictor returns a predictor using the given transition model.
func NewKalmanPredictor(tm models.TransitionModel) (*KalmanPredictor, error) {
	if tm == nil {
		return nil, errors.New("filter: nil transition model")
	}
	return &KalmanPredictor{transition: tm}, nil
}

// Predict implements Predictor.
func (p *KalmanPredictor) Predict(prior state.GaussianState, t time.Time) state.GaussianState {
	return linearisedPredict(p.transition, prior, t)
}

// linearisedPredict propagates the mean through the model's Function and the
// covariance through its Jacobian at the prior mean. For a linear model that
// is the Kalman predict; for a nonlinear one it is the extended Kalman predict.
func linearisedPredict(tm models.TransitionModel, prior state.GaussianState, t time.Time) state.GaussianState {
	dt := t.Sub(prior.Time)
	x := tm.Function(prior.Mean, dt)
	f := tm.Jacobian(prior.Mean, dt)

	var fp, fpf mat.Dense
	fp.Mul(f, prior.Covar)
	fpf.Mul(&fp, f.T())
	fpf.Add(&fpf, tm.Covar(dt))
	return state.GaussianState{Mean: x, Covar: mathutil.Symmetrize(&fpf), Time: t}
}

// KalmanUpdater is the Kalman filter update step, using the Joseph form for
// the covariance and a Cholesky solve instead of an explicit inverse. It
// linearises the measurement model at the predicted mean, so it is exact for
// linear models; ExtendedKalmanUpdater is the same algorithm under the name to
// use with nonlinear models.
type KalmanUpdater struct {
	model models.MeasurementModel
}

var _ Updater = (*KalmanUpdater)(nil)

// NewKalmanUpdater returns an updater with a default measurement model, used
// for detections that carry none of their own.
func NewKalmanUpdater(m models.MeasurementModel) (*KalmanUpdater, error) {
	if m == nil {
		return nil, errors.New("filter: nil measurement model")
	}
	return &KalmanUpdater{model: m}, nil
}

// DefaultModel implements Updater.
func (u *KalmanUpdater) DefaultModel() models.MeasurementModel { return u.model }

func (u *KalmanUpdater) resolve(m models.MeasurementModel) models.MeasurementModel {
	if m != nil {
		return m
	}
	return u.model
}

// PredictMeasurement implements Updater. A nil m selects the updater's model.
func (u *KalmanUpdater) PredictMeasurement(pred state.GaussianState, m models.MeasurementModel) state.MeasurementPrediction {
	m = u.resolve(m)
	zPred := m.Function(pred.Mean)
	h := m.Jacobian(pred.Mean)

	var pht mat.Dense // Pxz = P Hᵀ
	pht.Mul(pred.Covar, h.T())
	var s mat.Dense // S = H P Hᵀ + R
	s.Mul(h, &pht)
	s.Add(&s, m.Covar())
	return state.MeasurementPrediction{
		Mean:       zPred,
		Covar:      mathutil.Symmetrize(&s),
		CrossCovar: &pht,
	}
}

// Update implements Updater.
func (u *KalmanUpdater) Update(pred state.GaussianState, det state.Detection) (state.GaussianState, error) {
	m := u.resolve(det.Model)
	if det.Z == nil || det.Z.Len() != m.NDimMeas() {
		return state.GaussianState{}, fmt.Errorf("filter: detection does not match measurement model (want length %d)", m.NDimMeas())
	}
	if pred.NDim() != m.NDimState() {
		return state.GaussianState{}, fmt.Errorf("filter: state has length %d, measurement model expects %d", pred.NDim(), m.NDimState())
	}

	mp := u.PredictMeasurement(pred, m)

	k, err := kalmanGain(mp)
	if err != nil {
		return state.GaussianState{}, err
	}

	nu := m.Residual(det.Z, mp.Mean)
	if !finite(nu) {
		return state.GaussianState{}, errors.New("filter: measurement is not finite")
	}
	var dx mat.VecDense
	dx.MulVec(k, nu)
	x := mat.NewVecDense(pred.NDim(), nil)
	x.AddVec(pred.Mean, &dx)

	// Joseph form: P = (I − K H) P⁻ (I − K H)ᵀ + K R Kᵀ
	h := m.Jacobian(pred.Mean)
	var kh mat.Dense
	kh.Mul(k, h)
	a := mathutil.Eye(pred.NDim())
	a.Sub(a, &kh)

	var ap, apat, kr, krkt mat.Dense
	ap.Mul(a, pred.Covar)
	apat.Mul(&ap, a.T())
	kr.Mul(k, m.Covar())
	krkt.Mul(&kr, k.T())
	apat.Add(&apat, &krkt)

	return state.GaussianState{Mean: x, Covar: mathutil.Symmetrize(&apat), Time: pred.Time}, nil
}

// kalmanGain returns K = Pxz S⁻¹ from a measurement prediction, computed as
// Kᵀ = S⁻¹ Pxzᵀ through a Cholesky solve rather than an explicit inverse. It
// fails if the prediction is not finite (for example a bearing-range model
// evaluated on top of the sensor) or S is not positive definite.
func kalmanGain(mp state.MeasurementPrediction) (*mat.Dense, error) {
	if !finite(mp.Mean) || !finite(mp.Covar) || !finite(mp.CrossCovar) {
		return nil, errors.New("filter: measurement prediction is not finite (measurement model singular at this state?)")
	}
	var chol mat.Cholesky
	if !chol.Factorize(mp.Covar) {
		return nil, errors.New("filter: innovation covariance is not positive definite")
	}
	var kt mat.Dense
	if err := chol.SolveTo(&kt, mp.CrossCovar.T()); err != nil {
		return nil, fmt.Errorf("filter: solving for Kalman gain: %w", err)
	}
	var k mat.Dense
	k.CloneFrom(kt.T())
	return &k, nil
}

// finite reports whether every element of a is finite.
func finite(a mat.Matrix) bool {
	r, c := a.Dims()
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			if v := a.At(i, j); math.IsNaN(v) || math.IsInf(v, 0) {
				return false
			}
		}
	}
	return true
}
