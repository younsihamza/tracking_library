// Logging from the tracker: plug a standard-library slog logger into
// tracker.Config and watch tracks start, miss and end. The same one-method
// interface (logging.Logger) takes any other logger with a few lines of adapter.
//
//	go run ./examples/logging
package main

import (
	"fmt"
	"log"
	"log/slog"
	"os"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/logging"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

func main() {
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	motion, err := models.NewCombined(cvx, cvy)
	check(err)
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{4, 0, 0, 4}))
	check(err)
	predictor, err := filter.NewKalmanPredictor(motion)
	check(err)
	updater, err := filter.NewKalmanUpdater(sensor)
	check(err)
	hyp, err := association.NewDistanceHypothesiser(predictor, updater, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	check(err)
	assoc, err := association.NewNearestNeighbour(hyp)
	check(err)

	// A new track starts at the detection, with an unknown velocity: centred on
	// zero with a wide spread.
	prior, err := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9}), t0)
	check(err)
	initiator, err := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
	check(err)
	deleter, err := lifecycle.NewStepsSinceUpdateDeleter(2)
	check(err)

	// The service's own logger: here slog writing text to standard output, with
	// the time left out so the output is the same on every run. Debug level
	// shows the per-scan summary; use slog.LevelInfo to see only the events.
	handler := slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{
		Level: slog.LevelDebug,
		ReplaceAttr: func(groups []string, a slog.Attr) slog.Attr {
			if a.Key == slog.TimeKey && len(groups) == 0 {
				return slog.Attr{}
			}
			return a
		},
	})

	trk, err := tracker.NewMultiTarget(tracker.Config{
		Associator: assoc, Updater: updater, Initiator: initiator, Deleter: deleter,
		Logger: logging.Slog(slog.New(handler)),
	})
	check(err)

	// One vessel is seen on scans 0 to 3 and then not again; a second appears
	// on scan 1 and stays.
	scans := [][][2]float64{
		{{0, 0}},
		{{1, 0.5}, {200, 100}},
		{{2, 1}, {201, 101}},
		{{3, 1.5}, {202, 102}},
		{{203, 103}},
		{{204, 104}},
		{{205, 105}},
	}
	for k, reports := range scans {
		now := t0.Add(time.Duration(k) * time.Second)
		var dets []state.Detection
		for _, r := range reports {
			d, err := state.NewDetection(mat.NewVecDense(2, []float64{r[0], r[1]}), now, nil)
			check(err)
			dets = append(dets, d)
		}
		if _, err := trk.Step(now, dets); err != nil {
			log.Fatal(err)
		}
	}
	fmt.Println("done")
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
