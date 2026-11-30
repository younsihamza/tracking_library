// A radar-style sensor measuring bearing and range, tracked with an extended
// and an unscented Kalman filter side by side. The target passes through the
// negative x-axis, where the bearing wraps from +π to −π; both filters handle
// it because the model wraps angle residuals.
//
//	go run ./examples/bearing_range
package main

import (
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

func main() {
	cvx, err := models.NewConstantVelocity(0.05)
	check(err)
	cvy, err := models.NewConstantVelocity(0.05)
	check(err)
	motion, err := models.NewCombined(cvx, cvy)
	check(err)

	// Sensor at the origin. Noise is the covariance of [bearing (rad²), range (m²)]:
	// 0.5° of bearing noise and 1 m of range noise. Measurements are
	// [bearing, range], in that order.
	bearingSigma := 0.5 * math.Pi / 180
	sensor, err := models.NewBearingRange(4,
		[2]int{0, 2},     // state indices of x and y
		[2]float64{0, 0}, // sensor position
		mat.NewSymDense(2, []float64{bearingSigma * bearingSigma, 0, 0, 1}))
	check(err)

	// The extended filter linearises the model with its Jacobian.
	ekfP, err := filter.NewExtendedKalmanPredictor(motion)
	check(err)
	ekfU, err := filter.NewExtendedKalmanUpdater(sensor)
	check(err)

	// The unscented filter needs no Jacobian. Its sigma-point parameters are
	// always explicit: there is no default.
	params := filter.UKFParams{Alpha: 0.5, Beta: 2, Kappa: 0}
	ukfP, err := filter.NewUnscentedKalmanPredictor(motion, params)
	check(err)
	ukfU, err := filter.NewUnscentedKalmanUpdater(sensor, params)
	check(err)

	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	prior, err := state.NewGaussianState(
		mat.NewVecDense(4, []float64{-60, 0, 20, -2}),
		mat.NewSymDense(4, []float64{
			4, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 4, 0,
			0, 0, 0, 1}),
		t0)
	check(err)
	ekf, ukf := prior, prior

	// Simulated truth: constant velocity from (-60, 20) with vy = -2, so y
	// crosses zero (and the bearing crosses ±π) around t = 10 s.
	rng := rand.New(rand.NewPCG(7, 8))
	for k := 1; k <= 20; k++ {
		now := t0.Add(time.Duration(k) * time.Second)
		x, y := -60.0, 20.0-2.0*float64(k)
		bearing := math.Atan2(y, x) + rng.NormFloat64()*bearingSigma
		rangeM := math.Hypot(x, y) + rng.NormFloat64()
		// A real sensor reports bearings in [−π, π); wrap like one.
		bearing = math.Remainder(bearing, 2*math.Pi)
		det, err := state.NewDetection(mat.NewVecDense(2, []float64{bearing, rangeM}), now, nil)
		check(err)

		ekf, err = ekfU.Update(ekfP.Predict(ekf, now), det)
		check(err)
		ukf, err = ukfU.Update(ukfP.Predict(ukf, now), det)
		check(err)

		if k%2 == 0 {
			fmt.Printf("t=%2ds  bearing %+6.3f rad   truth (%6.1f, %6.1f)   EKF (%6.1f, %6.1f)   UKF (%6.1f, %6.1f)\n",
				k, bearing, x, y,
				ekf.Mean.AtVec(0), ekf.Mean.AtVec(2), ukf.Mean.AtVec(0), ukf.Mean.AtVec(2))
		}
	}
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
