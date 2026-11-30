// Using the library inside a service: one target fed by a stream of detections
// from two different sensors, with dropouts, simultaneous reports, a stale
// message and a malformed one.
//
// The library gives you predict and update. Everything around them (ordering,
// coasting through gaps, what to do on failure) is your policy, and this small
// wrapper shows one reasonable choice.
//
//	go run ./examples/stream
package main

import (
	"errors"
	"fmt"
	"log"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// ErrStale is returned for a detection older than the current estimate.
var ErrStale = errors.New("detection is older than the current estimate")

// Tracker follows one target. It is not safe for concurrent use: guard it with
// a mutex or give each goroutine its own (the filters inside are stateless and
// may be shared, but the estimate is mutable).
type Tracker struct {
	predictor filter.Predictor
	updater   filter.Updater
	est       state.GaussianState
	lastFix   time.Time // time of the last successful update
}

// Process folds one detection into the estimate.
func (t *Tracker) Process(det state.Detection) error {
	// Filters can only move forward in time. Decide what to do with
	// out-of-order data; here it is dropped.
	if det.Time.Before(t.est.Time) {
		return fmt.Errorf("%w (detection %s, estimate %s)", ErrStale,
			det.Time.Format("15:04:05.000"), t.est.Time.Format("15:04:05.000"))
	}
	// Predict to the detection's time. A zero interval is fine (two sensors
	// reporting at the same instant).
	pred := t.predictor.Predict(t.est, det.Time)

	post, err := t.updater.Update(pred, det)
	if err != nil {
		// The update was refused (for instance an innovation covariance that is
		// not positive definite). Keep the prediction: time has still passed.
		t.est = pred
		return fmt.Errorf("update refused, coasting on prediction: %w", err)
	}
	t.est, t.lastFix = post, det.Time
	return nil
}

// Coast advances the estimate to now without a detection. Uncertainty grows.
func (t *Tracker) Coast(now time.Time) { t.est = t.predictor.Predict(t.est, now) }

func main() {
	// Motion model: constant velocity in x and y, state [x, vx, y, vy].
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	motion, err := models.NewCombined(cvx, cvy)
	check(err)

	// Sensor A: GPS-like, linear position fix with 4 m² noise per axis.
	gps, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{4, 0, 0, 4}))
	check(err)
	// Sensor B: radar at (100, 0) reporting [bearing, range].
	sigma := 0.5 * math.Pi / 180
	radar, err := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{100, 0},
		mat.NewSymDense(2, []float64{sigma * sigma, 0, 0, 9}))
	check(err)

	// One extended filter serves both: it linearises nonlinear models and is
	// exact for linear ones. Each detection says which sensor made it.
	predictor, err := filter.NewExtendedKalmanPredictor(motion)
	check(err)
	updater, err := filter.NewExtendedKalmanUpdater(gps) // default for detections with no model
	check(err)

	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	prior, err := state.NewGaussianState(
		mat.NewVecDense(4, []float64{0, 10, 0, 0}),
		mat.NewSymDense(4, []float64{25, 0, 0, 0, 0, 4, 0, 0, 0, 0, 25, 0, 0, 0, 0, 4}), t0)
	check(err)
	tr := &Tracker{predictor: predictor, updater: updater, est: prior, lastFix: t0}

	// A scripted stream. The target really moves at 10 m/s along +x from the origin.
	at := func(s float64) time.Time { return t0.Add(time.Duration(s * float64(time.Second))) }
	gpsFix := func(s, x, y float64) (state.Detection, error) {
		return state.NewDetection(mat.NewVecDense(2, []float64{x, y}), at(s), gps)
	}
	radarFix := func(s, x, y float64) (state.Detection, error) {
		z := radar.Function(mat.NewVecDense(4, []float64{x, 0, y, 0})) // noiseless, for brevity
		return state.NewDetection(z, at(s), radar)
	}

	type event struct {
		label string
		make  func() (state.Detection, error)
	}
	events := []event{
		{"GPS    t=1.0", func() (state.Detection, error) { return gpsFix(1, 11.2, -0.8) }},
		{"radar  t=2.0", func() (state.Detection, error) { return radarFix(2, 20.0, 0.5) }},
		{"GPS    t=2.0 (same instant as the radar)", func() (state.Detection, error) { return gpsFix(2, 19.1, 0.9) }},
		{"GPS    t=1.5 (arrives late)", func() (state.Detection, error) { return gpsFix(1.5, 15.0, 0.0) }},
		{"GPS    malformed (3 numbers for a 2-D sensor)", func() (state.Detection, error) {
			return state.NewDetection(mat.NewVecDense(3, []float64{1, 2, 3}), at(3), gps)
		}},
		// ... nothing arrives for 5 seconds: the target is still moving.
		{"radar  t=8.0 (after a 5 s gap)", func() (state.Detection, error) { return radarFix(8, 80.0, -0.4) }},
	}

	show := func(label string) {
		fmt.Printf("  %-46s → x=%6.1f y=%5.1f vx=%5.2f   ±%.2f m\n", label,
			tr.est.Mean.AtVec(0), tr.est.Mean.AtVec(2), tr.est.Mean.AtVec(1), math.Sqrt(tr.est.Covar.At(0, 0)))
	}
	show("start")
	for _, ev := range events {
		det, err := ev.make()
		if err != nil {
			fmt.Printf("  %-46s → rejected before filtering: %v\n", ev.label, err)
			continue
		}
		if err := tr.Process(det); err != nil {
			fmt.Printf("  %-46s → %v\n", ev.label, err)
			continue
		}
		show(ev.label)
	}

	// No more data: report where the target probably is now, honestly uncertain.
	tr.Coast(at(10))
	show("coast to t=10.0 (no detection)")
	fmt.Printf("  seconds since last fix: %.0f\n", at(10).Sub(tr.lastFix).Seconds())
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
