// Compare nearest-neighbour and global-nearest-neighbour association on the same
// simulated scene, and score each tracker with GOSPA against the truth.
//
// Two targets travel side by side, 6 m apart, through a noisy position sensor
// with missed detections and clutter. The identical detections go to two
// trackers that differ only in how they associate detections with tracks.
//
//	go run ./examples/scoring
package main

import (
	"fmt"
	"log"
	"math/rand/v2"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/metrics"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

func main() {
	const runs, scans = 40, 50
	for _, name := range []string{"nearest neighbour", "global nearest neighbour"} {
		var gospa, missed, falseT, switches float64
		for run := 0; run < runs; run++ {
			g, m, f, s := oneRun(name == "global nearest neighbour", uint64(run)+1, scans)
			gospa, missed, falseT, switches = gospa+g, missed+m, falseT+f, switches+s
		}
		n := float64(runs)
		fmt.Printf("%-24s mean GOSPA %.3f   (missed %.2f, false %.2f, in p² units)   identity switches per run %.2f\n",
			name, gospa/n, missed/n, falseT/n, switches/n)
	}
}

// oneRun tracks the scene once and returns the mean GOSPA per scan, its missed and
// false components, and the number of identity switches.
func oneRun(useGNN bool, seed uint64, scans int) (gospa, missed, falseTracks, switches float64) {
	rng := rand.New(rand.NewPCG(seed, 1))
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

	cvx, _ := models.NewConstantVelocity(0.02)
	cvy, _ := models.NewConstantVelocity(0.02)
	motion, err := models.NewCombined(cvx, cvy)
	check(err)
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{2.5, 0, 0, 2.5}))
	check(err)
	predictor, err := filter.NewKalmanPredictor(motion)
	check(err)
	updater, err := filter.NewKalmanUpdater(sensor)
	check(err)

	// The only difference between the two trackers is this choice.
	newAssociator := func() association.DataAssociator {
		h, err := association.NewDistanceHypothesiser(predictor, updater, association.Mahalanobis{},
			association.MahalanobisGate(2, 0.99), false)
		check(err)
		if useGNN {
			a, err := association.NewGNN(h)
			check(err)
			return a
		}
		a, err := association.NewNearestNeighbour(h)
		check(err)
		return a
	}

	prior, err := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9}), t0)
	check(err)
	start, err := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
	check(err)
	tentative, err := lifecycle.NewStepsSinceUpdateDeleter(3)
	check(err)
	initiator, err := lifecycle.NewMultiMeasurementInitiator(start, newAssociator(), updater, tentative, 3, true)
	check(err)
	deleter, err := lifecycle.NewStepsSinceUpdateDeleter(6)
	check(err)
	trk, err := tracker.NewMultiTarget(tracker.Config{Associator: newAssociator(), Updater: updater, Initiator: initiator, Deleter: deleter})
	check(err)

	a, err := simulate.Path("A", motion, mat.NewVecDense(4, []float64{0, 2, 0, 0}), t0, time.Second, scans, rng)
	check(err)
	b, err := simulate.Path("B", motion, mat.NewVecDense(4, []float64{0, 2, 6, 0}), t0, time.Second, scans, rng)
	check(err)
	radar, err := simulate.NewDetector(sensor, 0.9, 0.3, [][2]float64{{-20, 140}, {-30, 30}}, rng)
	check(err)

	position := metrics.Euclidean(nil)
	lastID := map[int]string{}
	for k := 1; k <= scans; k++ {
		scan := radar.Detect(a[k].Time, []mat.Vector{a[k].State, b[k].State})
		tracks, err := trk.Step(a[k].Time, scan.Detections)
		check(err)

		est := make([]mat.Vector, len(tracks))
		for i, tr := range tracks {
			est[i] = mat.NewVecDense(2, []float64{tr.Last().Mean.AtVec(0), tr.Last().Mean.AtVec(2)})
		}
		truth := []mat.Vector{
			mat.NewVecDense(2, []float64{a[k].State.AtVec(0), a[k].State.AtVec(2)}),
			mat.NewVecDense(2, []float64{b[k].State.AtVec(0), b[k].State.AtVec(2)}),
		}
		g, err := metrics.GOSPA(est, truth, 15 /* cutoff, metres */, 2, position)
		check(err)
		gospa += g.Distance / float64(scans)
		missed += g.Missed / float64(scans)
		falseTracks += g.False / float64(scans)

		// GOSPA cannot see identity swaps, so count them: a target's matched
		// track changing from one scan to the next.
		for target, e := range g.Assignment {
			if e < 0 {
				continue
			}
			if prev, ok := lastID[target]; ok && prev != tracks[e].ID {
				switches++
			}
			lastID[target] = tracks[e].ID
		}
	}
	return gospa, missed, falseTracks, switches
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
