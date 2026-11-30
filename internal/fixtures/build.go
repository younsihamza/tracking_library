package fixtures

import (
	"fmt"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
)

// BuildTransition builds the combined transition model of a sweep or Phase 3
// scenario from its per-axis description.
func BuildTransition(axes []SweepAxis) (models.TransitionModel, error) {
	var parts []models.TransitionModel
	for _, a := range axes {
		var m models.TransitionModel
		var err error
		switch a.Type {
		case "cv":
			m, err = models.NewConstantVelocity(a.Q)
		case "ca":
			m, err = models.NewConstantAcceleration(a.Q)
		case "rw":
			m, err = models.NewRandomWalk(a.Q)
		default:
			return nil, fmt.Errorf("unknown axis type %q", a.Type)
		}
		if err != nil {
			return nil, err
		}
		parts = append(parts, m)
	}
	return models.NewCombined(parts...)
}

// BuildSensor builds a measurement model from its description.
func BuildSensor(ndimState int, d SweepSensor) (models.MeasurementModel, error) {
	n := len(d.NoiseCovar)
	flat := make([]float64, 0, n*n)
	for _, row := range d.NoiseCovar {
		flat = append(flat, row...)
	}
	noise := mat.NewSymDense(n, flat)
	switch d.Type {
	case "linear_gaussian":
		return models.NewLinearGaussian(ndimState, d.Mapping, noise)
	case "bearing_range":
		return models.NewBearingRange(ndimState, [2]int{d.Mapping[0], d.Mapping[1]},
			[2]float64{d.TranslationOffset[0], d.TranslationOffset[1]}, noise)
	}
	return nil, fmt.Errorf("unknown sensor type %q", d.Type)
}

// BuildFilter builds the predictor and updater a scenario names ("kalman",
// "extended" or "extended_kalman", "unscented" or "unscented_kalman").
func BuildFilter(f SweepFilter, tm models.TransitionModel, defaultSensor models.MeasurementModel) (filter.Predictor, filter.Updater, error) {
	switch f.Type {
	case "kalman":
		p, err := filter.NewKalmanPredictor(tm)
		if err != nil {
			return nil, nil, err
		}
		u, err := filter.NewKalmanUpdater(defaultSensor)
		return p, u, err
	case "extended", "extended_kalman":
		p, err := filter.NewExtendedKalmanPredictor(tm)
		if err != nil {
			return nil, nil, err
		}
		u, err := filter.NewExtendedKalmanUpdater(defaultSensor)
		return p, u, err
	case "unscented", "unscented_kalman":
		params := filter.UKFParams{Alpha: f.Alpha, Beta: f.Beta, Kappa: f.Kappa}
		p, err := filter.NewUnscentedKalmanPredictor(tm, params)
		if err != nil {
			return nil, nil, err
		}
		u, err := filter.NewUnscentedKalmanUpdater(defaultSensor, params)
		return p, u, err
	}
	return nil, nil, fmt.Errorf("unknown filter %q", f.Type)
}
