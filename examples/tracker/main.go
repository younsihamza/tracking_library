// The full pipeline: simulate two targets and clutter, then run the tracker
// that associates detections, confirms and follows tracks, and drops stale ones.
//
//	go run ./examples/tracker
package main

import (
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

func main() {
	rng := rand.New(rand.NewPCG(2026, 11))
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

	// --- Models and filter ---------------------------------------------------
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

	// --- Association: nearest neighbour with a 99% chi-square gate -------------
	newAssociator := func() association.DataAssociator {
		h, err := association.NewDistanceHypothesiser(predictor, updater, association.Mahalanobis{},
			association.MahalanobisGate(2, 0.99), false)
		check(err)
		a, err := association.NewNearestNeighbour(h)
		check(err)
		return a
	}

	// --- Track initiation: confirm a track after 3 detections, so one-off
	//     clutter never becomes a track. Velocity is unknown at first: centre it
	//     on zero with a wide spread. ------------------------------------------
	prior, err := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9}), t0)
	check(err)
	start, err := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
	check(err)
	tentative, err := lifecycle.NewStepsSinceUpdateDeleter(3) // drop tentative tracks unseen for 3 steps
	check(err)
	initiator, err := lifecycle.NewMultiMeasurementInitiator(start, newAssociator(), updater, tentative, 3, true)
	check(err)

	// --- Track deletion: forget a confirmed track after 6 steps unseen ---------
	deleter, err := lifecycle.NewStepsSinceUpdateDeleter(6)
	check(err)

	trk, err := tracker.NewMultiTarget(tracker.Config{
		Associator: newAssociator(),
		Updater:    updater,
		Initiator:  initiator,
		Deleter:    deleter,
		MaxHistory: 100, // bound memory per track in a long-running service
		OnDelete:   func(tr *state.Track) { fmt.Printf("    ↳ %s deleted after %d updates\n", tr.ID, tr.NumUpdates()) },
		OnError:    func(tr *state.Track, err error) { fmt.Printf("    ↳ %s: %v\n", tr.ID, err) },
	})
	check(err)

	// --- A simulated world: two targets, 90% detection, 2 clutter points a scan.
	//     The second target leaves coverage at scan 30. ----------------------------
	const scans = 40
	a, err := simulate.Path("A", motion, mat.NewVecDense(4, []float64{-60, 2, -30, 1.2}), t0, time.Second, scans, rng)
	check(err)
	b, err := simulate.Path("B", motion, mat.NewVecDense(4, []float64{40, -1.5, 50, -1.8}), t0, time.Second, scans, rng)
	check(err)
	radar, err := simulate.NewDetector(sensor, 0.9, 2, [][2]float64{{-100, 100}, {-100, 100}}, rng)
	check(err)

	for k := 1; k <= scans; k++ {
		now := t0.Add(time.Duration(k) * time.Second)
		truth := []mat.Vector{a[k].State}
		if k <= 30 {
			truth = append(truth, b[k].State)
		}
		scan := radar.Detect(now, truth)

		tracks, err := trk.Step(now, scan.Detections)
		check(err)

		if k%5 == 0 || k == 31 {
			fmt.Printf("scan %2d: %d detections -> %d tracks\n", k, len(scan.Detections), len(tracks))
			for _, tr := range tracks {
				x, y := tr.Last().Mean.AtVec(0), tr.Last().Mean.AtVec(2)
				who, dist := nearest(x, y, k, a, b)
				fmt.Printf("    %-3s at (%6.1f, %6.1f)  %2d updates  nearest truth %s, %.1f m away\n", tr.ID, x, y, tr.NumUpdates(), who, dist)
			}
		}
	}
}

// nearest names the true target closest to (x, y).
func nearest(x, y float64, k int, a, b []simulate.Truth) (string, float64) {
	da := math.Hypot(x-a[k].State.AtVec(0), y-a[k].State.AtVec(2))
	db := math.Hypot(x-b[k].State.AtVec(0), y-b[k].State.AtVec(2))
	if da <= db {
		return "A", da
	}
	return "B", db
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
