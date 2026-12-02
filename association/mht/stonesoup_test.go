package mht_test

import (
	"fmt"
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/association/mht"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

var epoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

func secs(s float64) time.Time { return epoch.Add(time.Duration(s * float64(time.Second))) }

func flatRows(m [][]float64) []float64 {
	var out []float64
	for _, r := range m {
		out = append(out, r...)
	}
	return out
}

func tagKey(tag []int) string { return fmt.Sprint(tag) }

// fullTag rebuilds Stone Soup's tag (1-based detection indices, 0 for a miss)
// from the committed prefix and the open part of a history.
func fullTag(committed []int, open []int) []int {
	out := append([]int(nil), committed...)
	for _, d := range open {
		out = append(out, d+1)
	}
	return out
}

// TestMHTMatchesStoneSoupExact replays Stone Soup's multi-frame assignment
// formulation with the global problem solved exactly (by SCIP). Go solves it
// exactly too, so on every scan of every scenario the chosen histories, the
// surviving histories, their weights, the chosen estimates and the committed
// associations must all agree.
func TestMHTMatchesStoneSoupExact(t *testing.T) {
	var file fixtures.MFAFile
	if err := fixtures.LoadPhase5("mfa", &file); err != nil {
		t.Fatal(err)
	}
	var r replayStats
	for _, sc := range file.Scenarios {
		replay(t, sc, sc.ExpectedExact, true, &r)
		if t.Failed() {
			return
		}
	}
	t.Logf("%d scenarios, %d scans, %d histories and %d committed associations agree with Stone Soup %s (exact solve, OR-Tools %s); worst log-weight difference kalman %.2g, extended %.2g",
		len(file.Scenarios), r.scans, r.histories, r.commits, file.StoneSoupVer, file.ORToolsVer, r.worst["kalman"], r.worst["extended"])
}

// TestMHTMatchesStoneSoupMFA replays the same scenarios against Stone Soup's
// MFADataAssociator as shipped, whose Lagrangian relaxation can stop short of
// the optimum. Where the two choose differently, Go's choice must be the
// brute-force optimum, Stone Soup's must be a feasible choice among the same
// histories costing what it reported, and Go's must be cheaper. The scenario
// is not compared after that point, since the histories diverge.
func TestMHTMatchesStoneSoupMFA(t *testing.T) {
	var file fixtures.MFAFile
	if err := fixtures.LoadPhase5("mfa", &file); err != nil {
		t.Fatal(err)
	}
	var r replayStats
	for _, sc := range file.Scenarios {
		replay(t, sc, sc.Expected, false, &r)
		if t.Failed() {
			return
		}
	}
	t.Logf("%d scenarios: %d agree with Stone Soup's MFA on every scan (%d scans, %d histories compared); in %d Go found a cheaper global hypothesis than the relaxation, by %.3g on average (largest %.3g)",
		len(file.Scenarios), len(file.Scenarios)-r.goBetter, r.scans, r.histories, r.goBetter, mean(r.betterBy), maxOf(r.betterBy))
}

type replayStats struct {
	scans, histories, commits, goBetter int
	betterBy                            []float64
	worst                               map[string]float64
}

func replay(t *testing.T, sc fixtures.MFAScenario, expected []fixtures.MFAScan, exact bool, r *replayStats) {
	t.Helper()
	if r.worst == nil {
		r.worst = map[string]float64{}
	}
	tol := map[string]float64{"kalman": 1e-9, "extended": 1e-8}[sc.Filter.Type]
	sensor, pred, upd := buildScenario(t, sc)
	hyp, err := association.NewPDAHypothesiser(pred, upd, association.PDAConfig{
		PDetect: sc.PD, PGate: sc.PG, ClutterDensity: sc.ClutterDensity})
	if err != nil {
		t.Fatal(err)
	}

	var allDets [][]state.Detection
	committed := map[*state.Track][]int{}
	indexOf := func(d *state.Detection) int { // 1-based within its scan, 0 for a miss
		if d == nil {
			return 0
		}
		for _, scan := range allDets {
			for j := range scan {
				if scan[j].Time.Equal(d.Time) && mat.Equal(scan[j].Z, d.Z) {
					return j + 1
				}
			}
		}
		t.Fatalf("%s: committed detection not found", sc.Name)
		return -1
	}
	a, err := mht.New(mht.Config{Hypothesiser: hyp, Updater: upd, Window: sc.Window,
		OnCommit: func(c mht.Commit) { committed[c.Track] = append(committed[c.Track], indexOf(c.Detection)) }})
	if err != nil {
		t.Fatal(err)
	}
	mht.RecordPrePrune(a)

	var tracks []*state.Track
	for i, p := range sc.Priors {
		gs, err := state.NewGaussianState(mat.NewVecDense(4, p.Mean), mat.NewSymDense(4, flatRows(p.Covar)), secs(0))
		if err != nil {
			t.Fatal(err)
		}
		tracks = append(tracks, state.NewTrack(fmt.Sprintf("t%d", i), gs, true))
	}

	for si, scan := range sc.Scans {
		dets := make([]state.Detection, len(scan.Z))
		for i, z := range scan.Z {
			dets[i], _ = state.NewDetection(mat.NewVecDense(len(z), z), secs(scan.T), sensor)
		}
		allDets = append(allDets, dets)
		before := map[*state.Track][]int{}
		for _, tr := range tracks {
			before[tr] = append([]int(nil), committed[tr]...)
		}
		assocs, err := a.Associate(tracks, dets, secs(scan.T))
		if err != nil {
			t.Fatalf("%s scan %d: %v", sc.Name, si, err)
		}
		want := expected[si].Tracks

		// The global hypothesis, compared on the histories as they stood when it
		// was chosen (before pruning, which used it).
		pre := make([][]mht.Leaf, len(tracks))
		goPick := make([]int, len(tracks))
		ssPick := make([]int, len(tracks))
		var goCost, ssCost float64
		same := true
		for ti, tr := range tracks {
			pre[ti] = mht.PrePruneLeaves(a, tr)
			goPick[ti], ssPick[ti] = -1, -1
			for li, l := range pre[ti] {
				k := tagKey(fullTag(before[tr], l.Detections))
				if l.Chosen {
					goPick[ti] = li
					goCost += -l.LogWeight
					if k != tagKey(want[ti].Best.Tag) {
						same = false
					}
				}
				if k == tagKey(want[ti].Best.Tag) {
					ssPick[ti] = li
				}
			}
			ssCost += want[ti].Best.Cost
		}
		if !same {
			ctx := fmt.Sprintf("%s scan %d", sc.Name, si)
			bf, _ := bruteForceGlobal(pre)
			var ssByGo float64
			for ti, li := range ssPick {
				if li < 0 {
					t.Fatalf("%s: Stone Soup's chosen history %v for track %d is not among Go's", ctx, want[ti].Best.Tag, ti)
				}
				ssByGo += -pre[ti][li].LogWeight
			}
			switch {
			case exact:
				t.Errorf("%s: chose a different global hypothesis from the exact solve: cost %.9f, Stone Soup %.9f, brute force %.9f", ctx, goCost, ssCost, bf)
			case math.Abs(bf-goCost) > 1e-9:
				t.Errorf("%s: Go's choice costs %.9f but brute force finds %.9f", ctx, goCost, bf)
			case !feasible(pre, ssPick):
				t.Errorf("%s: Stone Soup's choice uses a detection twice", ctx)
			case math.Abs(ssByGo-ssCost) > 1e-6:
				t.Errorf("%s: Stone Soup's choice costs %.9f by Go's weights, %.9f by its own", ctx, ssByGo, ssCost)
			case !(goCost < ssCost-1e-9):
				t.Errorf("%s: different choice without being cheaper (Go %.9f, Stone Soup %.9f)", ctx, goCost, ssCost)
			default:
				r.goBetter++
				r.betterBy = append(r.betterBy, ssCost-goCost)
			}
			return
		}

		for ti, tr := range tracks {
			ctx := fmt.Sprintf("%s scan %d track %d", sc.Name, si, ti)
			// Surviving histories and their weights.
			exp := map[string]float64{}
			for _, l := range want[ti].Leaves {
				exp[tagKey(l.Tag)] = l.LogWeight
			}
			leaves := a.Leaves(tr)
			if len(leaves) != len(exp) {
				t.Errorf("%s: %d histories, Stone Soup %d", ctx, len(leaves), len(exp))
				continue
			}
			for _, l := range leaves {
				key := tagKey(fullTag(committed[tr], l.Detections))
				w, ok := exp[key]
				if !ok {
					t.Errorf("%s: history %s is not one of Stone Soup's", ctx, key)
					continue
				}
				d := math.Abs(l.LogWeight - w)
				r.worst[sc.Filter.Type] = math.Max(r.worst[sc.Filter.Type], d)
				if d > tol*(1+math.Abs(w)) {
					t.Errorf("%s: history %s log weight %.12g, Stone Soup %.12g", ctx, key, l.LogWeight, w)
				}
				r.histories++
				if l.Chosen {
					for k, v := range want[ti].BestState.Mean {
						if d := math.Abs(l.State.Mean.AtVec(k) - v); d > tol*(1+math.Abs(v)) {
							t.Errorf("%s: chosen mean[%d] = %.12g, Stone Soup %.12g", ctx, k, l.State.Mean.AtVec(k), v)
						}
					}
				}
			}
			// The committed prefix is exactly what Stone Soup has fixed: everything
			// before the open window.
			if n := len(want[ti].Best.Tag) - sc.Window + 1; n > 0 {
				if tagKey(committed[tr]) != tagKey(want[ti].Best.Tag[:n]) {
					t.Errorf("%s: committed %v, Stone Soup's fixed prefix %v", ctx, committed[tr], want[ti].Best.Tag[:n])
				}
				r.commits++
			}
			// What the tracker would do with the returned hypothesis.
			h := assocs[ti].Hypothesis
			if h.Missed() {
				tr.Append(h.Prediction, false)
			} else {
				post, err := upd.Update(h.Prediction, *h.Detection)
				if err != nil {
					t.Fatal(err)
				}
				tr.Append(post, true)
			}
		}
		r.scans++
		if t.Failed() {
			return
		}
	}
}

func buildScenario(t *testing.T, sc fixtures.MFAScenario) (models.MeasurementModel, filter.Predictor, filter.Updater) {
	t.Helper()
	tm, err := fixtures.BuildTransition(sc.Transition)
	if err != nil {
		t.Fatal(err)
	}
	sensor, err := fixtures.BuildSensor(4, sc.Sensor)
	if err != nil {
		t.Fatal(err)
	}
	pred, upd, err := fixtures.BuildFilter(sc.Filter, tm, sensor)
	if err != nil {
		t.Fatal(err)
	}
	return sensor, pred, upd
}

// feasible reports whether picking leafSets[i][pick[i]] for every track uses no
// detection twice in the open window. All tracks' windows cover the same scans.
func feasible(leafSets [][]mht.Leaf, pick []int) bool {
	used := map[[2]int]bool{}
	for ti, li := range pick {
		for k, d := range leafSets[ti][li].Detections {
			if d < 0 {
				continue
			}
			if used[[2]int{k, d}] {
				return false
			}
			used[[2]int{k, d}] = true
		}
	}
	return true
}

// bruteForceGlobal tries every combination of one history per track and
// returns the cheapest feasible total cost (−Σ log weight) and its choice.
func bruteForceGlobal(leafSets [][]mht.Leaf) (float64, []int) {
	best, bestPick := math.Inf(1), []int(nil)
	pick := make([]int, len(leafSets))
	var rec func(i int, cost float64)
	rec = func(i int, cost float64) {
		if i == len(leafSets) {
			if cost < best && feasible(leafSets, pick) {
				best, bestPick = cost, append([]int(nil), pick...)
			}
			return
		}
		for li, l := range leafSets[i] {
			pick[i] = li
			rec(i+1, cost-l.LogWeight)
		}
	}
	rec(0, 0)
	return best, bestPick
}

func mean(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	var s float64
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

func maxOf(v []float64) float64 {
	m := 0.0
	for _, x := range v {
		m = math.Max(m, x)
	}
	return m
}
