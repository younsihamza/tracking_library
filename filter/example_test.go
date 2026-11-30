package filter_test

import (
	"fmt"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// Track a target moving at constant velocity in 2D from noisy position
// measurements. The state is ordered [x, vx, y, vy].
func ExampleKalmanUpdater() {
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	transition, _ := models.NewCombined(cvx, cvy)
	measurement, _ := models.NewLinearGaussian(4, []int{0, 2},
		mat.NewSymDense(2, []float64{5, 0, 0, 5}))

	predictor, _ := filter.NewKalmanPredictor(transition)
	updater, _ := filter.NewKalmanUpdater(measurement)

	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	est, _ := state.NewGaussianState(
		mat.NewVecDense(4, []float64{0, 1, 0, 1}),
		mat.NewSymDense(4, []float64{
			1.5, 0, 0, 0,
			0, 0.5, 0, 0,
			0, 0, 1.5, 0,
			0, 0, 0, 0.5}), t0)

	for k, z := range [][]float64{{1.1, 0.9}, {2.0, 2.1}, {2.9, 3.2}} {
		t := t0.Add(time.Duration(k+1) * time.Second)
		pred := predictor.Predict(est, t)
		det, _ := state.NewDetection(mat.NewVecDense(2, z), t, nil)
		var err error
		if est, err = updater.Update(pred, det); err != nil {
			panic(err)
		}
	}
	fmt.Printf("x=%.2f vx=%.2f y=%.2f vy=%.2f\n",
		est.Mean.AtVec(0), est.Mean.AtVec(1), est.Mean.AtVec(2), est.Mean.AtVec(3))
	// Output: x=2.98 vx=0.99 y=3.09 vy=1.03
}

// Track a target with a bearing-range sensor at the origin using the extended
// Kalman filter. The measurement is [bearing, range]; the bearing residual is
// wrapped, so the track survives crossing the ±π cut on the negative x-axis.
func ExampleExtendedKalmanUpdater() {
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	transition, _ := models.NewCombined(cvx, cvy)
	sensor, _ := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{0, 0},
		mat.NewSymDense(2, []float64{1e-4, 0, 0, 1}))

	predictor, _ := filter.NewExtendedKalmanPredictor(transition)
	updater, _ := filter.NewExtendedKalmanUpdater(sensor)

	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	est, _ := state.NewGaussianState(
		mat.NewVecDense(4, []float64{-40, 0, 1, -1}),
		mat.NewSymDense(4, []float64{
			1.5, 0, 0, 0,
			0, 0.5, 0, 0,
			0, 0, 1.5, 0,
			0, 0, 0, 0.5}), t0)

	// A target moving down through the negative x-axis: the bearing goes from
	// just under +π to just over −π.
	for k, z := range [][]float64{{3.1167, 40.01}, {3.1417, 40.02}, {-3.1233, 40.03}} {
		t := t0.Add(time.Duration(k+1) * time.Second)
		pred := predictor.Predict(est, t)
		det, _ := state.NewDetection(mat.NewVecDense(2, z), t, nil)
		var err error
		if est, err = updater.Update(pred, det); err != nil {
			panic(err)
		}
	}
	fmt.Printf("x=%.2f y=%.2f vy=%.2f\n", est.Mean.AtVec(0), est.Mean.AtVec(2), est.Mean.AtVec(3))
	// Output: x=-40.02 y=-0.76 vy=-0.81
}

// The unscented Kalman filter needs no Jacobian. Its sigma-point parameters
// are always set explicitly (Stone Soup's kappa default of 3−n depends on the
// state dimension, so relying on defaults invites silent mismatches).
func ExampleUnscentedKalmanUpdater() {
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	transition, _ := models.NewCombined(cvx, cvy)
	sensor, _ := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{0, 0},
		mat.NewSymDense(2, []float64{1e-4, 0, 0, 1}))

	params := filter.UKFParams{Alpha: 0.5, Beta: 2, Kappa: 0}
	predictor, _ := filter.NewUnscentedKalmanPredictor(transition, params)
	updater, _ := filter.NewUnscentedKalmanUpdater(sensor, params)

	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	est, _ := state.NewGaussianState(
		mat.NewVecDense(4, []float64{-40, 0, 1, -1}),
		mat.NewSymDense(4, []float64{
			1.5, 0, 0, 0,
			0, 0.5, 0, 0,
			0, 0, 1.5, 0,
			0, 0, 0, 0.5}), t0)

	for k, z := range [][]float64{{3.1167, 40.01}, {3.1417, 40.02}, {-3.1233, 40.03}} {
		t := t0.Add(time.Duration(k+1) * time.Second)
		pred := predictor.Predict(est, t)
		det, _ := state.NewDetection(mat.NewVecDense(2, z), t, nil)
		var err error
		if est, err = updater.Update(pred, det); err != nil {
			panic(err)
		}
	}
	fmt.Printf("x=%.2f y=%.2f vy=%.2f\n", est.Mean.AtVec(0), est.Mean.AtVec(2), est.Mean.AtVec(3))
	// Output: x=-40.01 y=-0.75 vy=-0.81
}
