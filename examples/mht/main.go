// Multi-hypothesis tracking: deciding associations a few scans late.
//
// Three targets travel in close parallel, 4 m apart, through a noisy position
// sensor (σ ≈ 1.6 m) with missed detections and clutter. The tracks are given
// (no initiation), so the only question is which detection belongs to which
// track. MHT keeps several association histories per track and commits each
// scan's association two scans later (window 3); the program prints the commits
// for the first scans, then compares how often each method's associations jump
// from one target to another, over many seeded runs.
//
//	go run ./examples/mht
package main

import (
	"fmt"
	"log"
	"math/rand/v2"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/association/mht"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
)

var t0 = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

const (
	sep   = 4.0
	scans = 30
)

func main() {
	fmt.Println("First scans of one run, window 3 (each line is an association made final):")
	jumps(3, 1, true)

	fmt.Println()
	fmt.Println("Target jumps per run (a track's committed detection coming from a different")
	fmt.Println("target than its previous one), mean over 100 seeded runs:")
	for _, w := range []int{1, 2, 3, 4} {
		var total int
		for run := 1; run <= 100; run++ {
			total += jumps(w, uint64(run), false)
		}
		label := fmt.Sprintf("window %d", w)
		if w == 1 {
			label += " (decide at once)"
		}
		fmt.Printf("  %-27s %.2f\n", label, float64(total)/100)
	}
}

// jumps runs one seeded scene with the given window and returns the number of
// target jumps among the committed associations.
func jumps(window int, seed uint64, verbose bool) int {
	rng := rand.New(rand.NewPCG(seed, 77))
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

	// MHT scores histories with log-likelihood ratios against clutter, so the
	// clutter density must be given: 0.3 false detections per scan over 160 × 60 m.
	hyp, err := association.NewPDAHypothesiser(predictor, updater, association.PDAConfig{
		PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.3 / (160 * 60),
	})
	check(err)

	var truths [][]simulate.Truth
	var tracks []*state.Track
	target := map[*state.Track]int{}
	for i := 0; i < 3; i++ {
		start := []float64{0, 2, float64(i) * sep, 0}
		path, err := simulate.Path(fmt.Sprint(i), motion, mat.NewVecDense(4, start), t0, time.Second, scans, rng)
		check(err)
		truths = append(truths, path)
		s, err := state.NewGaussianState(mat.NewVecDense(4, start),
			mat.NewSymDense(4, []float64{2, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0.5}), t0)
		check(err)
		tr := state.NewTrack(fmt.Sprintf("T%d", i+1), s, true)
		tracks = append(tracks, tr)
		target[tr] = i
	}
	radar, err := simulate.NewDetector(sensor, 0.9, 0.3, [][2]float64{{-20, 140}, {-30, 30}}, rng)
	check(err)

	source := map[time.Time]map[[2]float64]int{} // which target made each detection (−1: clutter)
	last := map[*state.Track]int{}
	for tr, i := range target {
		last[tr] = i
	}
	n, shown := 0, 0
	assoc, err := mht.New(mht.Config{
		Hypothesiser: hyp, Updater: updater, Window: window,
		OnCommit: func(c mht.Commit) {
			what := "missed"
			if c.Detection != nil {
				src := source[c.Time][[2]float64{c.Detection.Z.AtVec(0), c.Detection.Z.AtVec(1)}]
				what = fmt.Sprintf("detection from target %d", src+1)
				if src < 0 {
					what = "clutter"
				} else if src != last[c.Track] {
					n++
					last[c.Track] = src
					what += "  <- jump"
				}
			}
			if verbose && shown < 12 {
				fmt.Printf("  scan %2d  %s: %s\n", int(c.Time.Sub(t0).Seconds()), c.Track.ID, what)
				shown++
			}
		},
	})
	check(err)

	for k := 1; k <= scans; k++ {
		now := truths[0][k].Time
		var xs []mat.Vector
		for i := range truths {
			xs = append(xs, truths[i][k].State)
		}
		scan := radar.Detect(now, xs)
		source[now] = map[[2]float64]int{}
		for i, d := range scan.Detections {
			source[now][[2]float64{d.Z.AtVec(0), d.Z.AtVec(1)}] = scan.Source[i]
		}
		// In a service, tracker.Config.Associator = assoc does this loop.
		out, err := assoc.Associate(tracks, scan.Detections, now)
		check(err)
		for _, a := range out {
			if a.Hypothesis.Missed() {
				a.Track.Append(a.Hypothesis.Prediction, false)
				continue
			}
			post, err := updater.Update(a.Hypothesis.Prediction, *a.Hypothesis.Detection)
			check(err)
			a.Track.Append(post, true)
		}
	}
	assoc.Flush() // commit the last window-1 scans
	return n
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
