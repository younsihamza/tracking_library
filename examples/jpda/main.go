// Probabilistic data association: PDA and JPDA.
//
// Part 1 looks at a single scan: two tracks 4 m apart and one detection between
// them. Instead of choosing, PDA and JPDA give each track a probability for
// every candidate, and the track's new estimate is the probability-weighted mix
// of the updates. JPDA knows the two tracks cannot both own the detection; PDA
// does not.
//
// Part 2 runs the same two-target scene as examples/scoring through a tracker
// built on JPDA and compares it with global nearest neighbour.
//
//	go run ./examples/jpda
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

var t0 = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

type world struct {
	motion    models.TransitionModel
	sensor    models.MeasurementModel
	predictor filter.Predictor
	updater   filter.Updater
}

func newWorld() world {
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
	return world{motion, sensor, predictor, updater}
}

// pda returns the PDA hypothesiser: 90% detection probability, a gate that holds
// 99% of true detections, and 0.3 clutter detections per scan over a 160 × 60 m
// field.
func (w world) pda() *association.PDAHypothesiser {
	h, err := association.NewPDAHypothesiser(w.predictor, w.updater, association.PDAConfig{
		PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.3 / (160 * 60),
	})
	check(err)
	return h
}

func main() {
	snapshot()
	fmt.Println()
	compare()
}

// snapshot prints what PDA and JPDA make of one ambiguous detection.
func snapshot() {
	w := newWorld()
	at := func(id string, x float64) *state.Track {
		s, err := state.NewGaussianState(mat.NewVecDense(4, []float64{x, 0, 0, 0}),
			mat.NewSymDense(4, []float64{1, 0, 0, 0, 0, 1e-6, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1e-6}), t0)
		check(err)
		return state.NewTrack(id, s, true)
	}
	a, b := at("A", -2), at("B", 2)
	z, err := state.NewDetection(mat.NewVecDense(2, []float64{0, 0}), t0, w.sensor)
	check(err)
	dets := []state.Detection{z}

	pda, err := association.NewPDA(w.pda())
	check(err)
	jpda, err := association.NewJPDA(w.pda(), 0)
	check(err)

	fmt.Println("Part 1: two tracks 4 m apart, one detection halfway between them")
	fmt.Println("                      P(missed)   P(detection is mine)")
	for _, c := range []struct {
		name  string
		assoc association.MixtureAssociator
	}{{"PDA ", pda}, {"JPDA", jpda}} {
		out, err := c.assoc.AssociateMixture([]*state.Track{a, b}, dets, t0)
		check(err)
		for _, m := range out {
			fmt.Printf("  %s track %-2s        %.3f       %.3f\n", c.name, m.Track.ID, m.Hypotheses[0].Weight, m.Hypotheses[1].Weight)
		}
	}
	fmt.Println("  PDA lets both tracks claim the detection; under JPDA they share it.")
}

// compare tracks a close pair with GNN and with two flavours of JPDA.
func compare() {
	const runs, scans = 40, 50
	fmt.Println("Part 2: two targets 5 m apart for 50 scans, 40 seeded runs")
	for _, kind := range []string{"gnn", "jpda", "jpda, best only"} {
		var gospa, missed, falseT float64
		for run := 0; run < runs; run++ {
			g, m, f := oneRun(kind, uint64(run)+1, scans)
			gospa, missed, falseT = gospa+g, missed+m, falseT+f
		}
		n := float64(runs)
		fmt.Printf("  %-16s mean GOSPA %.3f   (missed %.2f, false %.2f, in p² units)\n", kind, gospa/n, missed/n, falseT/n)
	}
	fmt.Println("  JPDA claims every detection it finds likelier than a miss, which keeps the first")
	fmt.Println("  track's neighbour from being picked up promptly; \"best only\" claims just the")
	fmt.Println("  likeliest one (tracker.Config.ClaimBestOnly).")
}

func oneRun(kind string, seed uint64, scans int) (gospa, missed, falseTracks float64) {
	rng := rand.New(rand.NewPCG(seed, 1))
	w := newWorld()

	// The initiator needs single hypotheses, so it always uses nearest neighbour.
	nn := func() association.DataAssociator {
		h, err := association.NewDistanceHypothesiser(w.predictor, w.updater, association.Mahalanobis{},
			association.MahalanobisGate(2, 0.99), false)
		check(err)
		a, err := association.NewNearestNeighbour(h)
		check(err)
		return a
	}
	prior, err := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9}), t0)
	check(err)
	start, err := lifecycle.NewSimpleMeasurementInitiator(prior, w.sensor, false, 0)
	check(err)
	tentative, err := lifecycle.NewStepsSinceUpdateDeleter(3)
	check(err)
	initiator, err := lifecycle.NewMultiMeasurementInitiator(start, nn(), w.updater, tentative, 3, true)
	check(err)
	deleter, err := lifecycle.NewStepsSinceUpdateDeleter(6)
	check(err)

	cfg := tracker.Config{Updater: w.updater, Initiator: initiator, Deleter: deleter}
	switch kind {
	case "gnn":
		h, err := association.NewDistanceHypothesiser(w.predictor, w.updater, association.Mahalanobis{},
			association.MahalanobisGate(2, 0.99), false)
		check(err)
		cfg.Associator, err = association.NewGNN(h)
		check(err)
	default:
		cfg.Mixture, err = association.NewJPDA(w.pda(), 0)
		check(err)
		cfg.ClaimBestOnly = kind == "jpda, best only"
	}
	trk, err := tracker.NewMultiTarget(cfg)
	check(err)

	a, err := simulate.Path("A", w.motion, mat.NewVecDense(4, []float64{0, 2, 0, 0}), t0, time.Second, scans, rng)
	check(err)
	b, err := simulate.Path("B", w.motion, mat.NewVecDense(4, []float64{0, 2, 5, 0}), t0, time.Second, scans, rng)
	check(err)
	radar, err := simulate.NewDetector(w.sensor, 0.9, 0.3, [][2]float64{{-20, 140}, {-30, 30}}, rng)
	check(err)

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
		g, err := metrics.GOSPA(est, truth, 15, 2, metrics.Euclidean(nil))
		check(err)
		gospa += g.Distance / float64(scans)
		missed += g.Missed / float64(scans)
		falseTracks += g.False / float64(scans)
	}
	return gospa, missed, falseTracks
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
