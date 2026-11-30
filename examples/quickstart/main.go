// Quickstart: track one target moving in 2D from noisy position measurements
// with a linear Kalman filter.
//
//	go run ./examples/quickstart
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
	// 1. Motion model. Two one-axis constant-velocity models combined give the
	//    interleaved state [x, vx, y, vy]. q is the process-noise intensity.
	cvx, err := models.NewConstantVelocity(0.05)
	check(err)
	cvy, err := models.NewConstantVelocity(0.05)
	check(err)
	motion, err := models.NewCombined(cvx, cvy)
	check(err)

	// 2. Measurement model: the sensor reports position (state indices 0 and 2)
	//    with 5 m² of noise variance per axis.
	sensor, err := models.NewLinearGaussian(4, []int{0, 2},
		mat.NewSymDense(2, []float64{5, 0, 0, 5}))
	check(err)

	// 3. The filter: a predictor for the motion model, an updater for the sensor.
	predictor, err := filter.NewKalmanPredictor(motion)
	check(err)
	updater, err := filter.NewKalmanUpdater(sensor)
	check(err)

	// 4. Initial belief: where we think the target is and how unsure we are.
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	est, err := state.NewGaussianState(
		mat.NewVecDense(4, []float64{0, 1, 0, 0.5}), // x, vx, y, vy
		mat.NewSymDense(4, []float64{
			10, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 10, 0,
			0, 0, 0, 1}),
		t0)
	check(err)

	// 5. Feed detections one by one: predict to the detection's time, then update.
	rng := rand.New(rand.NewPCG(1, 2))
	for k := 1; k <= 8; k++ {
		now := t0.Add(time.Duration(k) * time.Second)
		truthX, truthY := float64(k)*1.0, float64(k)*0.5
		z := mat.NewVecDense(2, []float64{
			truthX + rng.NormFloat64()*2.2, // ≈ sqrt(5) m of noise
			truthY + rng.NormFloat64()*2.2,
		})

		prediction := predictor.Predict(est, now)
		detection, err := state.NewDetection(z, now, nil) // nil: use the updater's model
		check(err)
		est, err = updater.Update(prediction, detection)
		check(err)

		fmt.Printf("t=%ds  measured (%5.2f, %5.2f)  estimate (%5.2f, %5.2f)  velocity (%5.2f, %5.2f)  ±%.2f m\n",
			k, z.AtVec(0), z.AtVec(1),
			est.Mean.AtVec(0), est.Mean.AtVec(2), est.Mean.AtVec(1), est.Mean.AtVec(3),
			math.Sqrt(est.Covar.At(0, 0)))
	}
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
