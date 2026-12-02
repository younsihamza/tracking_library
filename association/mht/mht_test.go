package mht_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/association/mht"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/logging"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
)

type world struct {
	tm     models.TransitionModel
	sensor models.MeasurementModel
	pred   filter.Predictor
	upd    filter.Updater
	hyp    *association.PDAHypothesiser
}

func newWorld(t testing.TB, clutterDensity float64) world {
	t.Helper()
	cvx, _ := models.NewConstantVelocity(0.02)
	cvy, _ := models.NewConstantVelocity(0.02)
	tm, _ := models.NewCombined(cvx, cvy)
	sensor, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{2.5, 0, 0, 2.5}))
	pred, _ := filter.NewKalmanPredictor(tm)
	upd, _ := filter.NewKalmanUpdater(sensor)
	hyp, err := association.NewPDAHypothesiser(pred, upd, association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: clutterDensity})
	if err != nil {
		t.Fatal(err)
	}
	return world{tm, sensor, pred, upd, hyp}
}

func (w world) track(t testing.TB, x, vx, y, vy float64) *state.Track {
	t.Helper()
	gs, err := state.NewGaussianState(mat.NewVecDense(4, []float64{x, vx, y, vy}),
		mat.NewSymDense(4, []float64{2, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0.5}), epoch)
	if err != nil {
		t.Fatal(err)
	}
	return state.NewTrack("t", gs, true)
}

func (w world) det(t testing.TB, sec, x, y float64) state.Detection {
	t.Helper()
	d, err := state.NewDetection(mat.NewVecDense(2, []float64{x, y}), secs(sec), w.sensor)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// advance appends the returned hypothesis's estimate, as the tracker does.
func (w world) advance(t testing.TB, as []association.Association) {
	t.Helper()
	for _, a := range as {
		if a.Hypothesis.Missed() {
			a.Track.Append(a.Hypothesis.Prediction, false)
			continue
		}
		post, err := w.upd.Update(a.Hypothesis.Prediction, *a.Hypothesis.Detection)
		if err != nil {
			t.Fatal(err)
		}
		a.Track.Append(post, true)
	}
}

func TestNewValidation(t *testing.T) {
	w := newWorld(t, 1e-3)
	est, _ := association.NewPDAHypothesiser(w.pred, w.upd, association.PDAConfig{PDetect: 0.9, PGate: 0.99})
	good := mht.Config{Hypothesiser: w.hyp, Updater: w.upd, Window: 3}
	for name, mut := range map[string]func(c *mht.Config){
		"nil hypothesiser":     func(c *mht.Config) { c.Hypothesiser = nil },
		"estimated clutter":    func(c *mht.Config) { c.Hypothesiser = est },
		"nil updater":          func(c *mht.Config) { c.Updater = nil },
		"window 0":             func(c *mht.Config) { c.Window = 0 },
		"negative leaf cap":    func(c *mht.Config) { c.MaxLeavesPerTrack = -1 },
		"negative score ratio": func(c *mht.Config) { c.ScoreRatio = -1 },
		"NaN score ratio":      func(c *mht.Config) { c.ScoreRatio = math.NaN() },
		"negative budget":      func(c *mht.Config) { c.MaxSearchNodes = -1 },
	} {
		c := good
		mut(&c)
		if _, err := mht.New(c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := mht.New(good); err != nil {
		t.Errorf("valid config rejected: %v", err)
	}
}

// With window N an association is committed N−1 scans after it is made, in
// scan order, and Flush commits the rest.
func TestCommitsArriveWindowMinusOneScansLate(t *testing.T) {
	w := newWorld(t, 1e-3)
	for _, n := range []int{1, 2, 3, 5} {
		var commits []mht.Commit
		var commitScan []int
		scan := 0
		a, _ := mht.New(mht.Config{Hypothesiser: w.hyp, Updater: w.upd, Window: n,
			OnCommit: func(c mht.Commit) { commits = append(commits, c); commitScan = append(commitScan, scan) }})
		tr := w.track(t, 0, 1, 0, 0)
		const scans = 8
		for k := 1; k <= scans; k++ {
			scan = k
			as, err := a.Associate([]*state.Track{tr}, []state.Detection{w.det(t, float64(k), float64(k), 0)}, secs(float64(k)))
			if err != nil {
				t.Fatal(err)
			}
			w.advance(t, as)
			if got := len(a.Leaves(tr)[0].Detections); got > n-1 {
				t.Errorf("window %d scan %d: %d open scans, want at most %d", n, k, got, n-1)
			}
		}
		if len(commits) != scans-n+1 {
			t.Fatalf("window %d: %d commits before Flush, want %d", n, len(commits), scans-n+1)
		}
		for i, c := range commits {
			if want := secs(float64(i + 1)); !c.Time.Equal(want) {
				t.Errorf("window %d: commit %d is for %v, want %v", n, i, c.Time, want)
			}
			if commitScan[i] != i+n {
				t.Errorf("window %d: the association of scan %d was committed at scan %d, want %d", n, i+1, commitScan[i], i+n)
			}
			if c.Detection == nil || c.Detection.Z.AtVec(0) != float64(i+1) || c.Track != tr {
				t.Errorf("window %d: commit %d = %+v", n, i, c)
			}
		}
		a.Flush()
		if len(commits) != scans {
			t.Errorf("window %d: %d commits after Flush, want %d", n, len(commits), scans)
		}
		if len(a.Leaves(tr)) != 1 {
			t.Errorf("window %d: Flush kept %d histories", n, len(a.Leaves(tr)))
		}
	}
}

// A track no longer passed in is taken to be deleted: its pending
// associations are committed and its histories dropped.
func TestRemovedTrackCommitsAndIsForgotten(t *testing.T) {
	w := newWorld(t, 1e-3)
	var commits []mht.Commit
	a, _ := mht.New(mht.Config{Hypothesiser: w.hyp, Updater: w.upd, Window: 4,
		OnCommit: func(c mht.Commit) { commits = append(commits, c) }})
	gone, stays := w.track(t, 0, 1, 0, 0), w.track(t, 0, 1, 50, 0)
	for k := 1; k <= 2; k++ {
		as, _ := a.Associate([]*state.Track{gone, stays}, []state.Detection{w.det(t, float64(k), float64(k), 0), w.det(t, float64(k), float64(k), 50)}, secs(float64(k)))
		w.advance(t, as)
	}
	if len(commits) != 0 {
		t.Fatalf("%d commits before the window filled", len(commits))
	}
	if _, err := a.Associate([]*state.Track{stays}, nil, secs(3)); err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, c := range commits {
		if c.Track == gone {
			n++
		}
	}
	if n != 2 {
		t.Errorf("the removed track committed %d associations, want its 2 pending ones", n)
	}
	if a.Leaves(gone) != nil {
		t.Error("the removed track's histories were kept")
	}
}

// Window 1 decides immediately: one history per track after every scan.
func TestWindowOneKeepsOneHistory(t *testing.T) {
	w := newWorld(t, 1e-3)
	a, _ := mht.New(mht.Config{Hypothesiser: w.hyp, Updater: w.upd, Window: 1})
	tracks := []*state.Track{w.track(t, 0, 1, 0, 0), w.track(t, 0, 1, 3, 0)}
	for k := 1; k <= 6; k++ {
		dets := []state.Detection{w.det(t, float64(k), float64(k), 0.5), w.det(t, float64(k), float64(k), 2.5), w.det(t, float64(k), float64(k)+1, 1.5)}
		as, err := a.Associate(tracks, dets, secs(float64(k)))
		if err != nil {
			t.Fatal(err)
		}
		w.advance(t, as)
		for i, tr := range tracks {
			if l := a.Leaves(tr); len(l) != 1 || !l[0].Chosen {
				t.Fatalf("scan %d track %d: %d histories", k, i, len(l))
			}
		}
		if as[0].Hypothesis.Detection != nil && as[0].Hypothesis.Detection == as[1].Hypothesis.Detection {
			t.Fatalf("scan %d: both tracks took the same detection", k)
		}
	}
}

// The caps bound the histories and never drop the chosen one.
func TestCapsKeepTheChosenHistory(t *testing.T) {
	w := newWorld(t, 1e-3)
	for _, c := range []mht.Config{
		{MaxLeavesPerTrack: 3},
		{ScoreRatio: 2},
		{MaxLeavesPerTrack: 2, ScoreRatio: 5},
	} {
		c.Hypothesiser, c.Updater, c.Window = w.hyp, w.upd, 4
		a, _ := mht.New(c)
		rng := rand.New(rand.NewPCG(4, 4))
		tracks := []*state.Track{w.track(t, 0, 1, 0, 0), w.track(t, 0, 1, 3, 0)}
		for k := 1; k <= 12; k++ {
			var dets []state.Detection
			for i := 0; i < 4; i++ {
				dets = append(dets, w.det(t, float64(k), float64(k)+rng.NormFloat64()*1.5, 1.5+rng.NormFloat64()*2))
			}
			as, err := a.Associate(tracks, dets, secs(float64(k)))
			if err != nil {
				t.Fatal(err)
			}
			w.advance(t, as)
			for _, tr := range tracks {
				ls := a.Leaves(tr)
				chosen, best := 0, math.Inf(-1)
				for _, l := range ls {
					if l.Chosen {
						chosen++
					}
					best = math.Max(best, l.LogWeight)
				}
				if chosen != 1 {
					t.Fatalf("%+v scan %d: %d chosen histories", c, k, chosen)
				}
				if c.MaxLeavesPerTrack > 0 && len(ls) > c.MaxLeavesPerTrack {
					t.Fatalf("%+v scan %d: %d histories over the cap", c, k, len(ls))
				}
				for _, l := range ls {
					if c.ScoreRatio > 0 && !l.Chosen && l.LogWeight < best-c.ScoreRatio-1e-12 {
						t.Fatalf("%+v scan %d: history %.2f nats below the best kept", c, k, best-l.LogWeight)
					}
				}
			}
		}
	}
}

// With a tiny search budget the associator still returns a valid answer (the
// previous choice extended by misses, or better) and counts the shortfall.
func TestSearchBudgetFallsBack(t *testing.T) {
	w := newWorld(t, 1e-3)
	var logged []string
	a, _ := mht.New(mht.Config{Hypothesiser: w.hyp, Updater: w.upd, Window: 3, MaxSearchNodes: 1,
		Logger: logging.Func(func(l logging.Level, msg string, kv ...any) {
			if l == logging.Warn {
				logged = append(logged, msg)
			}
		})})
	tracks := []*state.Track{w.track(t, 0, 1, 0, 0), w.track(t, 0, 1, 2, 0), w.track(t, 0, 1, 4, 0)}
	for k := 1; k <= 6; k++ {
		var dets []state.Detection
		for i := 0; i < 3; i++ {
			dets = append(dets, w.det(t, float64(k), float64(k), float64(2*i)+0.3))
		}
		as, err := a.Associate(tracks, dets, secs(float64(k)))
		if err != nil {
			t.Fatal(err)
		}
		used := map[*state.Detection]bool{}
		for _, x := range as {
			if d := x.Hypothesis.Detection; d != nil {
				if used[d] {
					t.Fatalf("scan %d: a detection was given to two tracks", k)
				}
				used[d] = true
			}
		}
		w.advance(t, as)
	}
	if a.Stats().BudgetExhausted == 0 {
		t.Error("the exhausted budget was not counted")
	}
	if len(logged) != a.Stats().BudgetExhausted {
		t.Errorf("%d warnings logged for %d exhausted searches", len(logged), a.Stats().BudgetExhausted)
	}
}

// TestLateDecisionsJumpLess measures what deciding late buys: three targets
// in close parallel, fixed tracks, and the simulator's record of which target
// produced each detection. A jump is a committed detection from a different
// target than the track's previous one, so it counts each identity error once,
// when it happens. (Counting associations whose target differs from the
// track's initial one is a poor measure: one early swap makes every later
// association "wrong", and the totals then mostly reflect when swaps happened.
// By that measure window 3 scored lower than window 1, 68.9% against 72.0%.)
//
// Measured over 100 runs (jumps per run, window 1 → window 4): 8.81 → 8.06 at
// 3.5 m, 5.62 → 5.17 at 5 m, 2.28 → 1.82 at 8 m. The gain is real but modest:
// the sensor noise (σ ≈ 1.6 m) leaves much of the ambiguity unresolvable by
// any window.
func TestLateDecisionsJumpLess(t *testing.T) {
	if testing.Short() {
		t.Skip("measurement over 600 simulated runs")
	}
	const runs, scans = 100, 30
	w := newWorld(t, 0.3/(160*60))
	for _, sep := range []float64{3.5, 5, 8} {
		jumps := map[int]float64{}
		for _, n := range []int{1, 4} {
			jumps[n] = parallelJumps(t, w, sep, n, runs, scans)
		}
		t.Logf("separation %.1f m: target jumps per run %.2f with window 1, %.2f with window 4", sep, jumps[1], jumps[4])
		if !(jumps[4] < 0.95*jumps[1]) {
			t.Errorf("separation %.1f m: window 4 (%.2f jumps per run) should be clearly below window 1 (%.2f)", sep, jumps[4], jumps[1])
		}
	}
}

// parallelJumps runs three fixed tracks on three parallel targets sep metres
// apart and returns the mean number of committed target jumps per run.
func parallelJumps(t *testing.T, w world, sep float64, window, runs, scans int) float64 {
	t.Helper()
	var jumps int
	for run := 0; run < runs; run++ {
		rng := rand.New(rand.NewPCG(uint64(run)+1, 77))
		var truths [][]simulate.Truth
		var tracks []*state.Track
		for i := 0; i < 3; i++ {
			path, _ := simulate.Path("x", w.tm, mat.NewVecDense(4, []float64{0, 2, float64(i) * sep, 0}), epoch, time.Second, scans, rng)
			truths = append(truths, path)
			tracks = append(tracks, w.track(t, 0, 2, float64(i)*sep, 0))
		}
		detector, _ := simulate.NewDetector(w.sensor, 0.9, 0.3, [][2]float64{{-20, 140}, {-30, 30}}, rng)
		sources := map[time.Time]map[[2]float64]int{} // scan → detection position → target (−1 clutter)
		last := map[*state.Track]int{}
		for i, tr := range tracks {
			last[tr] = i
		}
		a, _ := mht.New(mht.Config{Hypothesiser: w.hyp, Updater: w.upd, Window: window, OnCommit: func(c mht.Commit) {
			if c.Detection == nil {
				return
			}
			src := sources[c.Time][[2]float64{c.Detection.Z.AtVec(0), c.Detection.Z.AtVec(1)}]
			if src >= 0 && src != last[c.Track] {
				jumps++
				last[c.Track] = src
			}
		}})
		for k := 1; k <= scans; k++ {
			now := truths[0][k].Time
			var xs []mat.Vector
			for i := range truths {
				xs = append(xs, truths[i][k].State)
			}
			scan := detector.Detect(now, xs)
			sources[now] = map[[2]float64]int{}
			for i, d := range scan.Detections {
				sources[now][[2]float64{d.Z.AtVec(0), d.Z.AtVec(1)}] = scan.Source[i]
			}
			as, err := a.Associate(tracks, scan.Detections, now)
			if err != nil {
				t.Fatal(err)
			}
			w.advance(t, as)
		}
		a.Flush()
	}
	return float64(jumps) / float64(runs)
}

// BenchmarkMHT measures one 10-scan run (cost per scan = ns/op ÷ 10) for n
// tracks in close parallel, 3 m apart, so that they all compete, with a
// detection from every target each scan.
func BenchmarkMHT(b *testing.B) {
	w := newWorld(b, 1e-4)
	for _, n := range []int{2, 5, 10} {
		for _, window := range []int{2, 3, 4} {
			for _, maxLeaves := range []int{0, 10} {
				if maxLeaves > 0 && window < 4 {
					continue
				}
				rng := rand.New(rand.NewPCG(9, 9))
				const scans = 10
				scanDets := make([][]state.Detection, scans)
				for k := range scanDets {
					for i := 0; i < n; i++ {
						scanDets[k] = append(scanDets[k], w.det(b, float64(k+1), float64(k+1)*2+rng.NormFloat64(), float64(i)*3+rng.NormFloat64()))
					}
				}
				name := fmt.Sprintf("%dtracks_window%d", n, window)
				if maxLeaves > 0 {
					name += fmt.Sprintf("_cap%d", maxLeaves)
				}
				b.Run(name, func(b *testing.B) {
					b.ReportAllocs()
					var leaves int
					for it := 0; it < b.N; it++ {
						a, _ := mht.New(mht.Config{Hypothesiser: w.hyp, Updater: w.upd, Window: window, MaxLeavesPerTrack: maxLeaves})
						tracks := make([]*state.Track, n)
						for i := range tracks {
							tracks[i] = w.track(b, 0, 2, float64(i)*3, 0)
						}
						for k := 0; k < scans; k++ {
							as, err := a.Associate(tracks, scanDets[k], secs(float64(k+1)))
							if err != nil {
								b.Fatal(err)
							}
							w.advance(b, as)
						}
						leaves = a.Stats().MaxLeaves
					}
					b.ReportMetric(float64(leaves), "max-histories/track")
				})
			}
		}
	}
}
