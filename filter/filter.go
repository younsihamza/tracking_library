// Package filter implements Kalman-family predictors and updaters.
package filter

import (
	"time"

	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// Predictor propagates a Gaussian state to time t. It never modifies prior.
// Predicting to prior.Time is valid (dt = 0).
type Predictor interface {
	Predict(prior state.GaussianState, t time.Time) state.GaussianState
}

// Updater incorporates a detection into a prediction. It never modifies its
// inputs. Update fails if the innovation covariance is not positive definite
// or the detection does not match the measurement model.
type Updater interface {
	// DefaultModel is the measurement model used for detections that carry
	// none of their own.
	DefaultModel() models.MeasurementModel
	PredictMeasurement(pred state.GaussianState, m models.MeasurementModel) state.MeasurementPrediction
	Update(pred state.GaussianState, det state.Detection) (state.GaussianState, error)
}
