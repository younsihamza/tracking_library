// Starting a track from a single radar measurement, then deciding which of
// several candidate detections plausibly belong to it (gating) and which one a
// nearest-neighbour associator would pick.
//
//	go run ./examples/gating
package main

import (
	"fmt"
	"log"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

func main() {
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	motion, err := models.NewCombined(cvx, cvy)
	check(err)

	sigmaB, sigmaR := 0.5*math.Pi/180, 2.0 // bearing (rad) and range (m) noise
	radar, err := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{0, 0},
		mat.NewSymDense(2, []float64{sigmaB * sigmaB, 0, 0, sigmaR * sigmaR}))
	check(err)
	predictor, err := filter.NewExtendedKalmanPredictor(motion)
	check(err)
	updater, err := filter.NewExtendedKalmanUpdater(radar)
	check(err)

	// --- Start a track from the first measurement ---------------------------
	// The initiator inverts the sensor model: position comes from the
	// measurement, velocity from the prior (unknown, so centred on zero with a
	// wide spread; the prior's position entries are ignored).
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	prior, err := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56}), t0) // ±7.5 m/s
	check(err)
	initiator, err := lifecycle.NewSimpleMeasurementInitiator(prior, radar, false, 0)
	check(err)

	first, err := state.NewDetection(mat.NewVecDense(2, []float64{math.Atan2(30, 40), 50}), t0, nil) // target near (40, 30)
	check(err)
	tracks, err := initiator.Initiate([]state.Detection{first}, t0)
	check(err)
	track := tracks[0]
	est := track.Last()
	fmt.Printf("initial estimate: x=%.1f y=%.1f, position ±(%.1f, %.1f) m, velocity ±%.1f m/s\n",
		est.Mean.AtVec(0), est.Mean.AtVec(2),
		math.Sqrt(est.Covar.At(0, 0)), math.Sqrt(est.Covar.At(2, 2)), math.Sqrt(est.Covar.At(1, 1)))

	// --- A scan arrives one second later with several candidate detections ---
	// A detection is inside the gate when its Mahalanobis distance is below the
	// chi-square threshold for the measurement dimension (2 here). MahalanobisGate
	// returns that threshold in distance units, which is what the hypothesiser
	// compares against; 99% keeps 99% of true detections.
	gate := association.MahalanobisGate(2, 0.99)
	hyp, err := association.NewDistanceHypothesiser(predictor, updater, association.Mahalanobis{}, gate, true /* keep rejected ones too, to show them */)
	check(err)

	now := t0.Add(time.Second)
	candidates := []struct {
		name string
		z    []float64
	}{
		{"target (small error)", []float64{math.Atan2(30.4, 41.1), math.Hypot(41.1, 30.4)}},
		{"target (larger error)", []float64{math.Atan2(30.9, 40.2), math.Hypot(40.2, 30.9) + 3}},
		{"clutter 20 m away", []float64{math.Atan2(50, 60), math.Hypot(60, 50)}},
		{"far side of the sensor", []float64{-3.1, 55}},
	}
	dets := make([]state.Detection, len(candidates))
	for i, c := range candidates {
		dets[i], err = state.NewDetection(mat.NewVecDense(2, c.z), now, nil)
		check(err)
	}

	hyps, err := hyp.Hypothesise(track, dets, now)
	check(err)
	fmt.Printf("gate: Mahalanobis distance below %.2f (99%%)\n", gate)
	for _, h := range hyps { // best first
		if h.Missed() {
			fmt.Printf("  %-26s distance %5.2f  <- the gate; a track with no better candidate coasts\n", "missed detection", h.Distance)
			continue
		}
		name := candidates[indexOf(dets, h.Detection)].name
		verdict := "accept"
		if h.Distance >= gate {
			verdict = "REJECT"
		}
		fmt.Printf("  %-26s distance %5.2f  %s\n", name, h.Distance, verdict)
	}

	// --- Which one would the associator choose? ---------------------------------
	strict, err := association.NewDistanceHypothesiser(predictor, updater, association.Mahalanobis{}, gate, false)
	check(err)
	nn, err := association.NewNearestNeighbour(strict)
	check(err)
	chosen, err := nn.Associate([]*state.Track{track}, dets, now)
	check(err)
	h := chosen[0].Hypothesis
	fmt.Printf("nearest neighbour picks: %s\n", candidates[indexOf(dets, h.Detection)].name)
}

func indexOf(dets []state.Detection, p *state.Detection) int {
	for i := range dets {
		if p == &dets[i] {
			return i
		}
	}
	return -1
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
