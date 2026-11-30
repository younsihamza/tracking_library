package tracker_test

import (
	"fmt"
	"math"
	"testing"
)

// crossing returns the start states of two targets moving at 2 m/s that cross
// at the given angle (degrees) at scan 25, halfway through the 50-scan run.
func crossing(angleDeg float64) (a, b []float64) {
	half := angleDeg / 2 * math.Pi / 180
	vx, vy := 2*math.Cos(half), 2*math.Sin(half)
	return []float64{0, vx, -25 * vy, vy}, []float64{0, vx, 25 * vy, -vy}
}

// TestMHTOnCloseAndCrossingTargets runs the full tracker with GNN, JPDA and
// MHT on targets in close parallel and on targets crossing at a shallow angle,
// the situations MHT is meant for: 60 paired runs, mean GOSPA and identity
// switches per run.
//
// MHT is scored twice. "Live" is the estimate the tracker held at each scan,
// which MHT may later revise; "committed" is the history MHT finally settled on
// (Commit.State, Window−1 scans late). GNN and JPDA never revise, so for them
// the two are the same. The distinction matters: as the window grows MHT's
// committed histories switch identities less, but its live estimates switch
// more, because its best guess flips while the evidence is still coming in.
//
// Measured (switches per run, committed MHT against the better of GNN and
// JPDA): window 5 is lower in all six scenes (e.g. 0.90 against 1.60 at 6°,
// 0.43 against 0.55 at 20°); window 3 in five of them (not at 20°, 0.62 against
// 0.55). MHT's GOSPA is the lowest in every scene. Its live switches are higher
// than GNN's in the crossing scenes (at 6°: 1.73 with window 3, 2.13 with
// window 5, against 1.60).
func TestMHTOnCloseAndCrossingTargets(t *testing.T) {
	if testing.Short() {
		t.Skip("benchmark")
	}
	const runs = 60
	type scene struct {
		name string
		a, b []float64
	}
	var scenes []scene
	for _, sep := range []float64{3, 5, 8} {
		scenes = append(scenes, scene{fmt.Sprintf("parallel %.0f m", sep), []float64{0, 2, 0, 0}, []float64{0, 2, sep, 0}})
	}
	for _, ang := range []float64{6, 10, 20} {
		a, b := crossing(ang)
		scenes = append(scenes, scene{fmt.Sprintf("crossing %.0f°", ang), a, b})
	}
	for _, sc := range scenes {
		r := map[string]sceneResult{}
		for _, assoc := range []string{"gnn", "jpda", "mht3", "mht5"} {
			r[assoc] = pairSceneFull(t, assoc, sc.a, sc.b, 0.95, runs)
		}
		t.Logf("%-14s GNN %.3f/%.2f  JPDA %.3f/%.2f  MHT-3 live %.3f/%.2f committed %.3f/%.2f  MHT-5 live %.3f/%.2f committed %.3f/%.2f  (GOSPA/switches)",
			sc.name, r["gnn"].gospa, r["gnn"].switches, r["jpda"].gospa, r["jpda"].switches,
			r["mht3"].gospa, r["mht3"].switches, r["mht3"].committedGOSPA, r["mht3"].committedSwitches,
			r["mht5"].gospa, r["mht5"].switches, r["mht5"].committedGOSPA, r["mht5"].committedSwitches)
		best := math.Min(r["gnn"].switches, r["jpda"].switches)
		if m := r["mht5"].committedSwitches; !(m < 0.95*best) {
			t.Errorf("%s: MHT (window 5) committed %.2f identity switches per run; expected clearly fewer than GNN/JPDA's best %.2f", sc.name, m, best)
		}
		for _, w := range []string{"mht3", "mht5"} {
			if g := r[w].committedGOSPA; g > r["jpda"].gospa || g > r["gnn"].gospa {
				t.Errorf("%s: %s committed GOSPA %.3f is worse than GNN %.3f or JPDA %.3f", sc.name, w, g, r["gnn"].gospa, r["jpda"].gospa)
			}
		}
	}
}
