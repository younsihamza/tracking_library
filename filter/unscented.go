package filter

import (
	"errors"
	"fmt"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// UnscentedKalmanPredictor is the unscented Kalman filter prediction step.
// Sigma points drawn from the prior are propagated through the transition
// function; the predicted mean and covariance are their weighted statistics
// plus the process noise Q:
//
//	x⁻ = Σ Wmᵢ f(χᵢ),  P⁻ = Σ Wcᵢ (f(χᵢ) − x⁻)(f(χᵢ) − x⁻)ᵀ + Q
//
// State components are treated as plain numbers; angular state components are
// not supported.
type UnscentedKalmanPredictor struct {
	transition models.TransitionModel
	params     UKFParams
}

var _ Predictor = (*UnscentedKalmanPredictor)(nil)

// NewUnscentedKalmanPredictor returns a UKF predictor. params are validated
// against the model's state dimension.
func NewUnscentedKalmanPredictor(tm models.TransitionModel, params UKFParams) (*UnscentedKalmanPredictor, error) {
	if tm == nil {
		return nil, errors.New("filter: nil transition model")
	}
	if err := params.validate(tm.NDim()); err != nil {
		return nil, err
	}
	return &UnscentedKalmanPredictor{transition: tm, params: params}, nil
}

// Predict implements Predictor. A prior covariance that is not numerically
// positive definite is regularised as Stone Soup does rather than rejected.
func (p *UnscentedKalmanPredictor) Predict(prior state.GaussianState, t time.Time) state.GaussianState {
	dt := t.Sub(prior.Time)
	n := prior.NDim()
	sp := sigmaPoints(prior.Mean, prior.Covar, p.params)

	nPts := 2*n + 1
	prop := make([]float64, nPts*n) // propagated points, one after another
	for i := 0; i < nPts; i++ {
		y := p.transition.Function(sp.point(i), dt)
		for r := 0; r < n; r++ {
			prop[i*n+r] = y.AtVec(r)
		}
	}

	mean := mat.NewVecDense(n, nil)
	for r := 0; r < n; r++ {
		var s, ws float64 // Σ wᵢ vᵢ / Σ wᵢ, as numpy.average does
		for i := 0; i < nPts; i++ {
			s += sp.wm[i] * prop[i*n+r]
			ws += sp.wm[i]
		}
		mean.SetVec(r, s/ws)
	}

	// P⁻ = D diag(Wc) Dᵀ + Q, with D the deviations of the propagated points.
	both := make([]float64, 2*n*nPts)
	d := mat.NewDense(n, nPts, both[:n*nPts])
	dw := mat.NewDense(n, nPts, both[n*nPts:])
	for i := 0; i < nPts; i++ {
		for r := 0; r < n; r++ {
			v := prop[i*n+r] - mean.AtVec(r)
			d.Set(r, i, v)
			dw.Set(r, i, v*sp.wc[i])
		}
	}
	var cov mat.Dense
	cov.Mul(dw, d.T())
	cov.Add(&cov, p.transition.Covar(dt))
	return state.GaussianState{Mean: mean, Covar: mathutil.Symmetrize(&cov), Time: t}
}

// UnscentedKalmanUpdater is the unscented Kalman filter update step. Sigma
// points drawn from the prediction go through the measurement function, and
//
//	ẑ   = Σ Wmᵢ h(χᵢ)                      (circular mean on angular components)
//	Pzz = Σ Wcᵢ (Zᵢ − ẑ)(Zᵢ − ẑ)ᵀ + R       (differences through Residual)
//	Pxz = Σ Wcᵢ (χᵢ − x⁻)(Zᵢ − ẑ)ᵀ
//	K   = Pxz Pzz⁻¹,  x = x⁻ + K·Residual(z, ẑ),  P = P⁻ − K Pzz Kᵀ
//
// Angular components are those a model reports through
// models.AngularMeasurement. Skipping the circular mean is the classic
// nonlinear-tracker bug: the filter works until a target crosses ±π and then
// diverges.
//
// Unlike the EKF there is no H, so the Joseph form does not apply and the
// short form is used, followed by symmetrisation. Check long-run covariance
// definiteness in your own scenarios.
type UnscentedKalmanUpdater struct {
	model  models.MeasurementModel
	params UKFParams
}

var _ Updater = (*UnscentedKalmanUpdater)(nil)

// NewUnscentedKalmanUpdater returns a UKF updater with a default measurement
// model, used for detections that carry none of their own. params are
// validated against that model's state dimension.
func NewUnscentedKalmanUpdater(m models.MeasurementModel, params UKFParams) (*UnscentedKalmanUpdater, error) {
	if m == nil {
		return nil, errors.New("filter: nil measurement model")
	}
	if err := params.validate(m.NDimState()); err != nil {
		return nil, err
	}
	return &UnscentedKalmanUpdater{model: m, params: params}, nil
}

// DefaultModel implements Updater.
func (u *UnscentedKalmanUpdater) DefaultModel() models.MeasurementModel { return u.model }

func (u *UnscentedKalmanUpdater) resolve(m models.MeasurementModel) models.MeasurementModel {
	if m != nil {
		return m
	}
	return u.model
}

// PredictMeasurement implements Updater. A nil m selects the updater's model.
// It panics if the UKF parameters are invalid for m's state dimension, which
// Update reports as an error instead.
func (u *UnscentedKalmanUpdater) PredictMeasurement(pred state.GaussianState, m models.MeasurementModel) state.MeasurementPrediction {
	m = u.resolve(m)
	if err := u.params.validate(m.NDimState()); err != nil {
		panic(err)
	}
	n, nm := pred.NDim(), m.NDimMeas()
	sp := sigmaPoints(pred.Mean, pred.Covar, u.params)
	nPts := 2*n + 1

	zs := make([]float64, nPts*nm) // the measured points, one after another
	for i := 0; i < nPts; i++ {
		z := m.Function(sp.point(i))
		for r := 0; r < nm; r++ {
			zs[i*nm+r] = z.AtVec(r)
		}
	}

	angular := make([]bool, nm)
	if am, ok := m.(models.AngularMeasurement); ok {
		for _, idx := range am.AngleIndices() {
			if idx >= 0 && idx < nm {
				angular[idx] = true
			}
		}
	}
	zMean := mat.NewVecDense(nm, nil)
	row := make([]float64, nPts)
	for r := 0; r < nm; r++ {
		for i := 0; i < nPts; i++ {
			row[i] = zs[i*nm+r]
		}
		if angular[r] {
			zMean.SetVec(r, mathutil.CircularMean(row, sp.wm))
		} else {
			zMean.SetVec(r, weightedMean(row, sp.wm))
		}
	}

	all := make([]float64, (2*nm+n)*nPts)
	dz := mat.NewDense(nm, nPts, all[:nm*nPts])           // Zᵢ − ẑ through Residual
	dzw := mat.NewDense(nm, nPts, all[nm*nPts:2*nm*nPts]) // the same, scaled by Wcᵢ
	dx := mat.NewDense(n, nPts, all[2*nm*nPts:])          // χᵢ − x⁻, scaled by Wcᵢ
	for i := 0; i < nPts; i++ {
		res := m.Residual(mat.NewVecDense(nm, zs[i*nm:(i+1)*nm:(i+1)*nm]), zMean)
		for r := 0; r < nm; r++ {
			dz.Set(r, i, res.AtVec(r))
			dzw.Set(r, i, res.AtVec(r)*sp.wc[i])
		}
		for r := 0; r < n; r++ {
			dx.Set(r, i, (sp.at(r, i)-pred.Mean.AtVec(r))*sp.wc[i])
		}
	}
	var pzz, pxz mat.Dense
	pzz.Mul(dzw, dz.T())
	pzz.Add(&pzz, m.Covar())
	pxz.Mul(dx, dz.T())
	return state.MeasurementPrediction{
		Mean:       zMean,
		Covar:      mathutil.Symmetrize(&pzz),
		CrossCovar: &pxz,
	}
}

// Update implements Updater.
func (u *UnscentedKalmanUpdater) Update(pred state.GaussianState, det state.Detection) (state.GaussianState, error) {
	m := u.resolve(det.Model)
	if det.Z == nil || det.Z.Len() != m.NDimMeas() {
		return state.GaussianState{}, fmt.Errorf("filter: detection does not match measurement model (want length %d)", m.NDimMeas())
	}
	if pred.NDim() != m.NDimState() {
		return state.GaussianState{}, fmt.Errorf("filter: state has length %d, measurement model expects %d", pred.NDim(), m.NDimState())
	}
	if err := u.params.validate(pred.NDim()); err != nil {
		return state.GaussianState{}, err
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

	var ks, ksk mat.Dense
	ks.Mul(k, mp.Covar)
	ksk.Mul(&ks, k.T())
	var p mat.Dense
	p.Sub(pred.Covar, &ksk)
	return state.GaussianState{Mean: x, Covar: mathutil.Symmetrize(&p), Time: pred.Time}, nil
}
