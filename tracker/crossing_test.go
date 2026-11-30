package tracker_test

import (
	"fmt"
	"math"
	"testing"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/metrics"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

// crossingTracker builds the tracker the crossing scenarios were recorded with:
// confirm after 3 detections, drop tentative tracks unseen for 3 steps and
// confirmed ones unseen for 5, with the chosen association algorithm.
func crossingTracker(t *testing.T, sc fixtures.CrossingScenario, associator string) *tracker.MultiTarget {
	t.Helper()
	sensor, err := fixtures.BuildSensor(4, sc.Sensor)
	if err != nil {
		t.Fatal(err)
	}
	tm, err := fixtures.BuildTransition([]fixtures.SweepAxis{{Type: "cv", Q: sc.Q}, {Type: "cv", Q: sc.Q}})
	if err != nil {
		t.Fatal(err)
	}
	pred, upd, err := fixtures.BuildFilter(fixtures.SweepFilter{Type: "kalman"}, tm, sensor)
	if err != nil {
		t.Fatal(err)
	}
	newAssoc := func() association.DataAssociator {
		h, err := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, sc.Gate, false)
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
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9}), secs(0))
	inner, err := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	hold, _ := lifecycle.NewStepsSinceUpdateDeleter(3)
	ini, err := lifecycle.NewMultiMeasurementInitiator(inner, newAssoc(), upd, hold, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	del, _ := lifecycle.NewStepsSinceUpdateDeleter(5)
	tr, err := tracker.NewMultiTarget(tracker.Config{Associator: newAssoc(), Updater: upd, Initiator: ini, Deleter: del})
	if err != nil {
		t.Fatal(err)
	}
	return tr
}

type scanScore struct {
	nTracks int
	ospa    float64 // p = 1
	gospa   metrics.GOSPAResult
	// matchedID[i] is the ID of the track matched to true target i in this scan,
	// or "" if it was missed. Used to count identity switches.
	matchedID []string
}

// scoreCrossing replays a scenario with one associator and scores every scan with
// OSPA (p = 1) and GOSPA (p = 2) on position, as the Stone Soup run did.
func scoreCrossing(t *testing.T, sc fixtures.CrossingScenario, associator string) []scanScore {
	t.Helper()
	sensor, _ := fixtures.BuildSensor(4, sc.Sensor)
	tr := crossingTracker(t, sc, associator)
	pos := metrics.Euclidean(nil)
	out := make([]scanScore, len(sc.Scans))
	for si, scan := range sc.Scans {
		dets := make([]state.Detection, len(scan.Z))
		for i, z := range scan.Z {
			d, err := state.NewDetection(mat.NewVecDense(len(z), z), secs(scan.T), sensor)
			if err != nil {
				t.Fatalf("%s scan %d: %v", sc.Name, si, err)
			}
			dets[i] = d
		}
		tracks, err := tr.Step(secs(scan.T), dets)
		if err != nil {
			t.Fatalf("%s scan %d: %v", sc.Name, si, err)
		}
		est := make([]mat.Vector, len(tracks))
		for i, tk := range tracks {
			est[i] = mat.NewVecDense(2, []float64{tk.Last().Mean.AtVec(0), tk.Last().Mean.AtVec(2)})
		}
		truth := make([]mat.Vector, len(sc.Truth[si]))
		for i, p := range sc.Truth[si] {
			truth[i] = mat.NewVecDense(2, p)
		}
		ospa, err := metrics.OSPA(est, truth, sc.C, 1, pos)
		if err != nil {
			t.Fatal(err)
		}
		gospa, err := metrics.GOSPA(est, truth, sc.C, 2, pos)
		if err != nil {
			t.Fatal(err)
		}
		ids := make([]string, len(truth))
		for j, e := range gospa.Assignment {
			if e >= 0 {
				ids[j] = tracks[e].ID
			}
		}
		out[si] = scanScore{len(tracks), ospa, gospa, ids}
	}
	return out
}

// TestCrossingTargetsScoreLikeStoneSoup is Phase 4's check. Stone Soup tracked
// crossing targets (paths passing within a couple of metres of each other, with
// clutter and missed detections) with both nearest-neighbour and global
// nearest-neighbour association and scored every scan with its own OSPA and
// GOSPA. Go replays the same detections and must reach the same tracks and the
// same scores, scan by scan.
func TestCrossingTargetsScoreLikeStoneSoup(t *testing.T) {
	var file fixtures.CrossingFile
	if err := fixtures.LoadPhase4("crossing", &file); err != nil {
		t.Fatal(err)
	}
	const tol = 1e-8
	type agg struct{ ospa, gospa, missed, falseT float64 }
	goMean := map[string]*agg{"nn": {}, "gnn": {}}
	ssMean := map[string]*agg{"nn": {}, "gnn": {}}
	var scans int
	switches := map[string]int{}       // identity switches over all scenarios
	scenariosWorse := map[string]int{} // scenarios in which one associator switched more

	for _, sc := range file.Scenarios {
		perScenario := map[string]int{}
		for _, name := range []string{"nn", "gnn"} {
			want := sc.Results[name]
			got := scoreCrossing(t, sc, name)
			if len(got) != len(want) {
				t.Fatalf("%s/%s: %d scans, Stone Soup %d", sc.Name, name, len(got), len(want))
			}
			for si := range want {
				ctx := fmt.Sprintf("%s/%s scan %d", sc.Name, name, si)
				w, g := want[si], got[si]
				if g.nTracks != w.NTracks {
					t.Errorf("%s: %d tracks, Stone Soup %d", ctx, g.nTracks, w.NTracks)
				}
				for what, pair := range map[string][2]float64{
					"OSPA(p=1)":    {g.ospa, w.OSPA},
					"GOSPA(p=2)":   {g.gospa.Distance, w.GOSPA},
					"missed":       {g.gospa.Missed, w.Missed},
					"false":        {g.gospa.False, w.False},
					"localisation": {g.gospa.Localisation, w.Localisation},
				} {
					if math.Abs(pair[0]-pair[1]) > tol*(1+math.Abs(pair[1])) {
						t.Errorf("%s: %s = %.12g, Stone Soup %.12g", ctx, what, pair[0], pair[1])
					}
				}
				goMean[name].ospa += g.ospa
				goMean[name].gospa += g.gospa.Distance
				goMean[name].missed += g.gospa.Missed
				goMean[name].falseT += g.gospa.False
				ssMean[name].ospa += w.OSPA
				ssMean[name].gospa += w.GOSPA
				ssMean[name].missed += w.Missed
				ssMean[name].falseT += w.False
				if name == "nn" {
					scans++
				}
			}
			perScenario[name] = countSwitches(got)
			switches[name] += perScenario[name]
			if t.Failed() {
				return
			}
		}
		if perScenario["nn"] > perScenario["gnn"] {
			scenariosWorse["nn"]++
		} else if perScenario["gnn"] > perScenario["nn"] {
			scenariosWorse["gnn"]++
		}
	}

	n := float64(scans)
	t.Logf("%d crossing scenarios, %d scans each scored for both associators, Stone Soup %s", len(file.Scenarios), scans, file.StoneSoupVer)
	t.Logf("%-4s  %12s  %12s  %12s  %12s", "", "OSPA (p=1)", "GOSPA (p=2)", "missed (p²)", "false (p²)")
	for _, name := range []string{"nn", "gnn"} {
		g, s := goMean[name], ssMean[name]
		t.Logf("%-4s  Go %5.3f / SS %5.3f   Go %5.3f / SS %5.3f   Go %6.2f / SS %6.2f   Go %6.2f / SS %6.2f", name,
			g.ospa/n, s.ospa/n, g.gospa/n, s.gospa/n, g.missed/n, s.missed/n, g.falseT/n, s.falseT/n)
	}
	t.Logf("identity switches (a target's matched track ID changing): nearest neighbour %d, GNN %d over %d scenarios; "+
		"NN switched more in %d scenarios, GNN in %d", switches["nn"], switches["gnn"], len(file.Scenarios),
		scenariosWorse["nn"], scenariosWorse["gnn"])
	if !(goMean["gnn"].gospa < goMean["nn"].gospa) {
		t.Errorf("on this benchmark GNN should score better (lower GOSPA) than nearest neighbour: GNN %.3f, NN %.3f",
			goMean["gnn"].gospa/n, goMean["nn"].gospa/n)
	}
}

// countSwitches counts, over a scenario, how many times a true target's matched
// track ID changed from one matched scan to the next. OSPA and GOSPA cannot see
// these: swapping which track follows which of two nearby targets leaves the
// set of positions unchanged.
func countSwitches(scans []scanScore) int {
	last := map[int]string{}
	n := 0
	for _, sc := range scans {
		for target, id := range sc.matchedID {
			if id == "" {
				continue
			}
			if prev, ok := last[target]; ok && prev != id {
				n++
			}
			last[target] = id
		}
	}
	return n
}
