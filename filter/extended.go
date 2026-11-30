package filter

import (
	"errors"

	"github.com/younsihamza/tracking_library/models"
)

// ExtendedKalmanPredictor is the extended Kalman filter prediction step: the
// mean goes through the nonlinear transition function and the covariance
// through its Jacobian evaluated at the prior mean,
//
//	x⁻ = f(x, dt),  P⁻ = F P Fᵀ + Q,  F = ∂f/∂x at x.
//
// Linear models work unchanged (their Jacobian is the constant F).
type ExtendedKalmanPredictor struct {
	KalmanPredictor
}

var _ Predictor = (*ExtendedKalmanPredictor)(nil)

// NewExtendedKalmanPredictor returns an EKF predictor for the given model.
func NewExtendedKalmanPredictor(tm models.TransitionModel) (*ExtendedKalmanPredictor, error) {
	if tm == nil {
		return nil, errors.New("filter: nil transition model")
	}
	return &ExtendedKalmanPredictor{KalmanPredictor{transition: tm}}, nil
}

// ExtendedKalmanUpdater is the extended Kalman filter update step. The
// measurement model's Function gives the predicted measurement, its Jacobian
// at the predicted mean gives H, and its Residual (which wraps angles) gives
// the innovation. The covariance uses the Joseph form. Linear models work
// unchanged.
//
// Update returns an error instead of a NaN estimate when the model is
// singular at the predicted state, such as a bearing-range model with the
// target exactly on the sensor.
type ExtendedKalmanUpdater struct {
	KalmanUpdater
}

var _ Updater = (*ExtendedKalmanUpdater)(nil)

// NewExtendedKalmanUpdater returns an EKF updater with a default measurement
// model, used for detections that carry none of their own.
func NewExtendedKalmanUpdater(m models.MeasurementModel) (*ExtendedKalmanUpdater, error) {
	if m == nil {
		return nil, errors.New("filter: nil measurement model")
	}
	return &ExtendedKalmanUpdater{KalmanUpdater{model: m}}, nil
}
