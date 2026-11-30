package tracker_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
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

// closePair simulates two targets moving side by side, sep metres apart, seen
// through a noisy position sensor with missed detections and a little clutter,
// and returns the mean GOSPA per scan and the mean number of identity switches
// per run, over many seeded runs.
func closePair(t *testing.T, associator string, sep, pd float64, runs int) (gospa, switches float64) {
	t.Helper()
	for run := 0; run < runs; run++ {
		cvx, _ := models.NewConstantVelocity(0.02)
		cvy, _ := models.NewConstantVelocity(0.02)
		tm, _ := models.NewCombined(cvx, cvy)
		sensor, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{2.5, 0, 0, 2.5}))
		pred, _ := filter.NewKalmanPredictor(tm)
		upd, _ := filter.NewKalmanUpdater(sensor)
		mk := func() association.DataAssociator {
			h, err := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
			if err != nil {
				t.Fatal(err)
			}
			if associator == "gnn" {
				g, _ := association.NewGNN(h)
				return g
			}
			a, _ := association.NewNearestNeighbour(h)
			return a
		}
		prior, _ := state.NewGaussianState(mat.NewVecDense(4, nil),
			mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9}), epoch)
		inner, _ := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
		hold, _ := lifecycle.NewStepsSinceUpdateDeleter(3)
		ini, _ := lifecycle.NewMultiMeasurementInitiator(inner, mk(), upd, hold, 3, true)
		del, _ := lifecycle.NewStepsSinceUpdateDeleter(6)
		cfg := tracker.Config{Associator: mk(), Updater: upd, Initiator: ini, Deleter: del}
		if associator == "pda" || associator == "jpda" || associator == "jpda-best" {
			// 0.3 clutter detections per scan over the 160 × 60 m field.
			ph, err := association.NewPDAHypothesiser(pred, upd, association.PDAConfig{PDetect: pd, PGate: 0.99, ClutterDensity: 0.3 / (160 * 60)})
			if err != nil {
				t.Fatal(err)
			}
			cfg.Associator = nil
			cfg.ClaimBestOnly = associator == "jpda-best"
			if associator == "jpda" || associator == "jpda-best" {
				cfg.Mixture, _ = association.NewJPDA(ph, 0)
			} else {
				cfg.Mixture, _ = association.NewPDA(ph)
			}
		}
		tr, err := tracker.NewMultiTarget(cfg)
		if err != nil {
			t.Fatal(err)
		}

		rng := rand.New(rand.NewPCG(uint64(run)+1, 99))
		const steps = 50
		a, _ := simulate.Path("A", tm, mat.NewVecDense(4, []float64{0, 2, 0, 0}), epoch, time.Second, steps, rng)
		b, _ := simulate.Path("B", tm, mat.NewVecDense(4, []float64{0, 2, sep, 0}), epoch, time.Second, steps, rng)
		det, _ := simulate.NewDetector(sensor, pd, 0.3, [][2]float64{{-20, 140}, {-30, 30}}, rng)

		last := map[int]string{}
		for k := 1; k <= steps; k++ {
			scan := det.Detect(a[k].Time, []mat.Vector{a[k].State, b[k].State})
			tracks, err := tr.Step(a[k].Time, scan.Detections)
			if err != nil {
				t.Fatal(err)
			}
			est := make([]mat.Vector, len(tracks))
			for i, tk := range tracks {
				est[i] = mat.NewVecDense(2, []float64{tk.Last().Mean.AtVec(0), tk.Last().Mean.AtVec(2)})
			}
			truth := []mat.Vector{
				mat.NewVecDense(2, []float64{a[k].State.AtVec(0), a[k].State.AtVec(2)}),
				mat.NewVecDense(2, []float64{b[k].State.AtVec(0), b[k].State.AtVec(2)}),
			}
			g, err := metrics.GOSPA(est, truth, 15, 2, metrics.Euclidean(nil))
			if err != nil {
				t.Fatal(err)
			}
			gospa += g.Distance / steps
			for j, e := range g.Assignment {
				if e < 0 {
					continue
				}
				if prev, ok := last[j]; ok && prev != tracks[e].ID {
					switches++
				}
				last[j] = tracks[e].ID
			}
		}
	}
	return gospa / float64(runs), switches / float64(runs)
}

// TestGNNHelpsCloselySpacedTargets measures what global assignment buys in the
// situation it is meant for: two targets a few noise-widths apart, with missed
// detections forcing a track to compete for its neighbour's detection. Over
// seeded simulations GNN must score a lower GOSPA than greedy nearest neighbour
// at every separation, and at 8 m keep identities markedly better.
//
// The thresholds were set after measuring (60 runs, Pd 0.95: at 8 m GNN switched
// identities 0.72 times per run against 1.38, and GOSPA was 2.81 against 3.01),
// with margin; the advantage is real but modest, and nearly vanishes when the
// targets are closer than the sensor noise can resolve.
func TestGNNHelpsCloselySpacedTargets(t *testing.T) {
	const runs = 60
	for _, sep := range []float64{3, 5, 8} {
		nnG, nnS := closePair(t, "nn", sep, 0.95, runs)
		gnnG, gnnS := closePair(t, "gnn", sep, 0.95, runs)
		t.Logf("separation %.0f m: GOSPA nearest neighbour %.3f, GNN %.3f; identity switches per run %.2f vs %.2f",
			sep, nnG, gnnG, nnS, gnnS)
		if !(gnnG < nnG) {
			t.Errorf("separation %.0f m: GNN GOSPA %.3f should be below nearest neighbour's %.3f", sep, gnnG, nnG)
		}
		if sep == 8 && !(gnnS < 0.8*nnS) {
			t.Errorf("separation 8 m: GNN identity switches %.2f should be well below nearest neighbour's %.2f", gnnS, nnS)
		}
	}
}

// TestProbabilisticTrackersOnCloselySpacedTargets scores PDA and JPDA against
// the deterministic associators on the same simulated scenes as above and logs
// the outcome. The assertions are the findings, with margin, from 60 runs at
// Pd 0.95:
//
//   - PDA, which treats every track on its own, is a single-target method: with
//     two targets it lets both tracks feed on the same detections and scores far
//     worse than anything else at 3–8 m.
//   - JPDA with Stone Soup's claiming rule is slower to pick up the second
//     target, because the first track claims the second target's detections and
//     the initiator never sees them; it scores worse than GNN.
//   - JPDA with ClaimBestOnly removes that delay and scores best at 3 and 5 m.
func TestProbabilisticTrackersOnCloselySpacedTargets(t *testing.T) {
	const runs = 60
	for _, sep := range []float64{3, 5, 8, 15} {
		var line string
		scores := map[string]float64{}
		for _, a := range []string{"nn", "gnn", "pda", "jpda", "jpda-best"} {
			g, sw := closePair(t, a, sep, 0.95, runs)
			scores[a] = g
			line += fmt.Sprintf("  %s %.3f (%.2f sw)", a, g, sw)
		}
		t.Logf("separation %2.0f m, mean GOSPA (identity switches per run):%s", sep, line)
		if sep <= 8 && !(scores["pda"] > 1.5*scores["jpda-best"]) {
			t.Errorf("separation %.0f m: PDA %.3f should be far worse than JPDA %.3f with two targets", sep, scores["pda"], scores["jpda-best"])
		}
		if sep <= 5 && !(scores["jpda-best"] < scores["gnn"]) {
			t.Errorf("separation %.0f m: JPDA (best-only claims) %.3f should beat GNN %.3f", sep, scores["jpda-best"], scores["gnn"])
		}
		if sep <= 5 && !(scores["jpda"] > scores["gnn"]) {
			t.Errorf("separation %.0f m: JPDA (claim all) %.3f is expected to trail GNN %.3f", sep, scores["jpda"], scores["gnn"])
		}
		if scores["jpda-best"] > 1.05*math.Min(scores["nn"], scores["gnn"]) {
			t.Errorf("separation %.0f m: JPDA (best-only) %.3f is more than 5%% worse than the best deterministic associator", sep, scores["jpda-best"])
		}
	}
}
