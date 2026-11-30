// Smoothing a finished track.
//
// A Kalman filter estimates each moment from the measurements up to that
// moment. Once the whole track is recorded, the measurements that came after a
// moment say something about it too: the RTS smoother runs backwards over the
// track and folds them in. The smoothed estimate is closer to the truth and its
// covariance is smaller. It is for reprocessing recorded data, not live use.
//
// A target moves in 2D, observed with 30% missed detections. The program
// filters one run, then compares the filter and the smoother at a few times, and
// finally compares their error over 200 seeded runs.
//
//	go run ./examples/smoother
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
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
)

var t0 = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

func main() {
	cvx, _ := models.NewConstantVelocity(0.2)
	cvy, _ := models.NewConstantVelocity(0.2)
	motion, err := models.NewCombined(cvx, cvy)
	check(err)
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{9, 0, 0, 9}))
	check(err)
	predictor, err := filter.NewKalmanPredictor(motion)
	check(err)
	updater, err := filter.NewKalmanUpdater(sensor)
	check(err)
	smoother, err := filter.NewRTSSmoother(motion) // the model the track was filtered with
	check(err)

	// One run in detail.
	truth, track := run(1, motion, sensor, predictor, updater)
	smoothed, err := smoother.SmoothTrack(track)
	check(err)

	fmt.Println("One run (position error in metres; ± is the standard deviation of x):")
	fmt.Println("  time   detected   filter error      smoothed error")
	for _, k := range []int{5, 10, 15, 20, 25} {
		fmt.Printf("  %3ds   %-8v   %5.2f ± %4.2f     %5.2f ± %4.2f\n", k, track.WasUpdated(k),
			posErr(track.States[k], truth[k]), math.Sqrt(track.States[k].Covar.At(0, 0)),
			posErr(smoothed[k], truth[k]), math.Sqrt(smoothed[k].Covar.At(0, 0)))
	}

	// Many runs.
	var seF, seS float64
	var n int
	for seed := uint64(1); seed <= 200; seed++ {
		truth, track := run(seed, motion, sensor, predictor, updater)
		smoothed, err := smoother.SmoothTrack(track)
		check(err)
		for k := 3; k < len(truth)-3; k++ { // away from the ends
			ef, es := posErr(track.States[k], truth[k]), posErr(smoothed[k], truth[k])
			seF, seS, n = seF+ef*ef, seS+es*es, n+1
		}
	}
	fmt.Printf("\nOver 200 runs, RMS position error: filter %.2f m, smoother %.2f m\n",
		math.Sqrt(seF/float64(n)), math.Sqrt(seS/float64(n)))
}

// run simulates one 30-second run (a measurement each second, 30% missed) and
// returns the true states and the filtered track. States are one per second, so
// track.States[k] and truth[k] are at the same time.
func run(seed uint64, motion models.TransitionModel, sensor models.MeasurementModel, p filter.Predictor, u filter.Updater) ([]mat.Vector, *state.Track) {
	rng := rand.New(rand.NewPCG(seed, 5))
	const steps = 30
	path, err := simulate.Path("x", motion, mat.NewVecDense(4, []float64{0, 3, 0, 1}), t0, time.Second, steps, rng)
	check(err)
	radar, err := simulate.NewDetector(sensor, 0.7, 0, [][2]float64{{-1, 1}, {-1, 1}}, rng)
	check(err)

	prior, err := state.NewGaussianState(mat.NewVecDense(4, []float64{0, 3, 0, 1}),
		mat.NewSymDense(4, []float64{9, 0, 0, 0, 0, 1, 0, 0, 0, 0, 9, 0, 0, 0, 0, 1}), t0)
	check(err)
	track := state.NewTrack("T1", prior, true)
	truth := []mat.Vector{path[0].State}
	for k := 1; k <= steps; k++ {
		truth = append(truth, path[k].State)
		est := p.Predict(track.Last(), path[k].Time)
		updated := false
		if scan := radar.Detect(path[k].Time, []mat.Vector{path[k].State}); len(scan.Detections) > 0 {
			post, err := u.Update(est, scan.Detections[0])
			check(err)
			est, updated = post, true
		}
		track.Append(est, updated) // a missed detection is a prediction-only estimate
	}
	return truth, track
}

func posErr(s state.GaussianState, truth mat.Vector) float64 {
	return math.Hypot(s.Mean.AtVec(0)-truth.AtVec(0), s.Mean.AtVec(2)-truth.AtVec(2))
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
