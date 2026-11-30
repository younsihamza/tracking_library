// Starting a track from a single radar measurement, then deciding which of
// several candidate detections plausibly belong to it (gating).
//
// Association (nearest neighbour, GNN, JPDA) is not implemented yet; this shows
// the building blocks it will be made of, which you can use today: the
// updater's measurement prediction and a chi-square gate.
//
//	go run ./examples/gating
package main

import (
	"fmt"
	"log"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat/distuv"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

func main() {
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	motion, err := models.NewCombined(cvx, cvy)
	check(err)

	sigmaB, sigmaR := 0.5*math.Pi/180, 2.0 // bearing (rad) and range (m) noise
	sensorPos := [2]float64{0, 0}
	radar, err := models.NewBearingRange(4, [2]int{0, 2}, sensorPos,
		mat.NewSymDense(2, []float64{sigmaB * sigmaB, 0, 0, sigmaR * sigmaR}))
	check(err)
	predictor, err := filter.NewExtendedKalmanPredictor(motion)
	check(err)
	updater, err := filter.NewExtendedKalmanUpdater(radar)
	check(err)

	// --- Initialise from the first measurement -------------------------------
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	first := []float64{math.Atan2(30, 40), 50} // bearing, range: target near (40, 30)
	est := initFromBearingRange(first, sensorPos, sigmaB, sigmaR, 15 /* max speed m/s */, t0)
	fmt.Printf("initial estimate: x=%.1f y=%.1f, position ±(%.1f, %.1f) m, velocity ±%.1f m/s\n",
		est.Mean.AtVec(0), est.Mean.AtVec(2),
		math.Sqrt(est.Covar.At(0, 0)), math.Sqrt(est.Covar.At(2, 2)), math.Sqrt(est.Covar.At(1, 1)))

	// --- A scan arrives one second later with several candidate detections ---
	now := t0.Add(time.Second)
	pred := predictor.Predict(est, now)
	mp := updater.PredictMeasurement(pred, nil) // nil: the updater's own model

	// A detection is inside the gate when its squared Mahalanobis distance is
	// below the chi-square quantile for the measurement dimension (2 here).
	// Compare the SQUARED distance with the threshold, never the distance.
	gate := distuv.ChiSquared{K: 2}.Quantile(0.99) // 9.21: keeps 99% of true detections

	var chol mat.Cholesky
	if !chol.Factorize(mp.Covar) {
		log.Fatal("innovation covariance is not positive definite")
	}
	candidates := []struct {
		name string
		z    []float64
	}{
		{"target (small error)", []float64{math.Atan2(30.4, 41.1), math.Hypot(41.1, 30.4)}},
		{"target (larger error)", []float64{math.Atan2(30.9, 40.2), math.Hypot(40.2, 30.9) + 3}},
		{"clutter 20 m away", []float64{math.Atan2(50, 60), math.Hypot(60, 50)}},
		{"far side of the sensor (bearing -3.1 rad)", []float64{-3.1, 55}},
	}
	for _, c := range candidates {
		nu := radar.Residual(mat.NewVecDense(2, c.z), mp.Mean) // wraps the bearing difference
		var sol mat.VecDense
		check(chol.SolveVecTo(&sol, nu))
		d2 := mat.Dot(nu, &sol) // νᵀ S⁻¹ ν
		verdict := "REJECT"
		if d2 <= gate {
			verdict = "accept"
		}
		fmt.Printf("  %-44s d²=%8.2f  (gate %.2f)  %s\n", c.name, d2, gate, verdict)
	}
}

// initFromBearingRange builds a prior from one [bearing, range] measurement.
// Position is the polar-to-Cartesian conversion with its covariance propagated
// through the conversion's Jacobian; velocity is unknown, so it is centred on
// zero with a standard deviation of maxSpeed/2 (about 95% of targets within
// maxSpeed along each axis).
func initFromBearingRange(z []float64, sensor [2]float64, sigmaB, sigmaR, maxSpeed float64, t time.Time) state.GaussianState {
	theta, r := z[0], z[1]
	x := sensor[0] + r*math.Cos(theta)
	y := sensor[1] + r*math.Sin(theta)

	// J = ∂(x, y)/∂(θ, r);  position covariance = J R Jᵀ.
	j := mat.NewDense(2, 2, []float64{
		-r * math.Sin(theta), math.Cos(theta),
		r * math.Cos(theta), math.Sin(theta),
	})
	var jr, pos mat.Dense
	jr.Mul(j, mat.NewDiagDense(2, []float64{sigmaB * sigmaB, sigmaR * sigmaR}))
	pos.Mul(&jr, j.T())

	vv := (maxSpeed / 2) * (maxSpeed / 2)
	// State order [x, vx, y, vy]: positions at indices 0 and 2, velocities at 1 and 3.
	cov := mat.NewSymDense(4, nil)
	cov.SetSym(0, 0, pos.At(0, 0))
	cov.SetSym(2, 2, pos.At(1, 1))
	cov.SetSym(0, 2, 0.5*(pos.At(0, 1)+pos.At(1, 0))) // x–y correlation
	cov.SetSym(1, 1, vv)
	cov.SetSym(3, 3, vv)
	s, err := state.NewGaussianState(mat.NewVecDense(4, []float64{x, 0, y, 0}), cov, t)
	check(err)
	return s
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
