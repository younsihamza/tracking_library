package tracker_test

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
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

// --- a small linear world -------------------------------------------------

type world struct {
	tm     models.TransitionModel
	sensor *models.LinearGaussian
	pred   filter.Predictor
	upd    filter.Updater
}

func newWorld(t testing.TB) world {
	t.Helper()
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	tm, err := models.NewCombined(cvx, cvy)
	if err != nil {
		t.Fatal(err)
	}
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{4, 0, 0, 4}))
	if err != nil {
		t.Fatal(err)
	}
	p, _ := filter.NewKalmanPredictor(tm)
	u, _ := filter.NewKalmanUpdater(sensor)
	return world{tm, sensor, p, u}
}

func (w world) associator(t testing.TB) association.DataAssociator {
	t.Helper()
	h, err := association.NewDistanceHypothesiser(w.pred, w.upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	if err != nil {
		t.Fatal(err)
	}
	a, _ := association.NewNearestNeighbour(h)
	return a
}

func (w world) prior(t testing.TB, velVar float64) state.GaussianState {
	t.Helper()
	s, err := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{25, 0, 0, 0, 0, velVar, 0, 0, 0, 0, 25, 0, 0, 0, 0, velVar}), epoch)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// singlePoint returns a config whose initiator starts a track from every
// unclaimed detection, which makes birth easy to reason about in unit tests.
func (w world) singlePoint(t testing.TB, maxSteps int) tracker.Config {
	t.Helper()
	ini, err := lifecycle.NewSinglePointInitiator(w.prior(t, 4), w.upd)
	if err != nil {
		t.Fatal(err)
	}
	del, _ := lifecycle.NewStepsSinceUpdateDeleter(maxSteps)
	return tracker.Config{Associator: w.associator(t), Updater: w.upd, Initiator: ini, Deleter: del}
}

func (w world) det(t testing.TB, sec, x, y float64) state.Detection {
	t.Helper()
	d, err := state.NewDetection(mat.NewVecDense(2, []float64{x, y}), secs(sec), nil)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// mustStep runs a scan and fails the test on a fatal error.
func mustStep(t testing.TB, tr interface {
	Step(time.Time, []state.Detection) ([]*state.Track, error)
}, now time.Time, dets []state.Detection) {
	t.Helper()
	if _, err := tr.Step(now, dets); err != nil {
		t.Fatalf("Step(%v): %v", now, err)
	}
}

// --- unit tests -------------------------------------------------------------

func TestConfigValidation(t *testing.T) {
	w := newWorld(t)
	good := w.singlePoint(t, 3)
	for name, mutate := range map[string]func(c *tracker.Config){
		"nil associator":   func(c *tracker.Config) { c.Associator = nil },
		"nil updater":      func(c *tracker.Config) { c.Updater = nil },
		"nil initiator":    func(c *tracker.Config) { c.Initiator = nil },
		"nil deleter":      func(c *tracker.Config) { c.Deleter = nil },
		"negative history": func(c *tracker.Config) { c.MaxHistory = -1 },
	} {
		c := good
		mutate(&c)
		if _, err := tracker.NewMultiTarget(c); err == nil {
			t.Errorf("%s (multi): want error", name)
		}
		if _, err := tracker.NewSingleTarget(c); err == nil {
			t.Errorf("%s (single): want error", name)
		}
	}
}

func TestStepRejectsBadScans(t *testing.T) {
	w := newWorld(t)
	tr, _ := tracker.NewMultiTarget(w.singlePoint(t, 3))
	if _, err := tr.Step(secs(10), nil); err != nil {
		t.Fatal(err)
	}
	if _, err := tr.Step(secs(10), nil); err != nil {
		t.Errorf("a second scan at the same time is allowed: %v", err)
	}
	if _, err := tr.Step(secs(9), nil); !errors.Is(err, tracker.ErrOutOfOrder) {
		t.Errorf("scan before the previous one: got %v, want ErrOutOfOrder", err)
	}
	// A rejected scan must not advance the clock: 10 is still the last time.
	if _, err := tr.Step(secs(10.5), nil); err != nil {
		t.Errorf("the tracker should still accept t=10.5 after a rejected scan: %v", err)
	}
	if _, err := tr.Step(secs(11), []state.Detection{w.det(t, 10.9, 0, 0)}); err == nil {
		t.Error("detection stamped differently from the scan: want error")
	}
	if _, err := tr.Step(secs(11), []state.Detection{{Time: secs(11)}}); err == nil {
		t.Error("detection without a measurement: want error")
	}
}

func TestNewTracksFromUnclaimedDetectionsOnly(t *testing.T) {
	w := newWorld(t)
	tr, _ := tracker.NewMultiTarget(w.singlePoint(t, 5))

	tracks, err := tr.Step(secs(0), []state.Detection{w.det(t, 0, 0, 0), w.det(t, 0, 50, 50)})
	if err != nil || len(tracks) != 2 {
		t.Fatalf("%v, %d tracks; want one per detection", err, len(tracks))
	}
	if tracks[0].ID != "T1" || tracks[1].ID != "T2" {
		t.Errorf("IDs %q %q, want T1 T2", tracks[0].ID, tracks[1].ID)
	}

	// One detection near track 1, one far from both: only the far one may start
	// a new track, because the near one was claimed.
	tracks, err = tr.Step(secs(1), []state.Detection{w.det(t, 1, 0.3, 0.2), w.det(t, 1, -80, 80)})
	if err != nil || len(tracks) != 3 {
		t.Fatalf("%v, %d tracks, want 3 (2 existing + 1 new)", err, len(tracks))
	}
	if tracks[0].NumUpdates() != 2 || tracks[1].NumUpdates() != 1 || tracks[2].NumUpdates() != 1 {
		t.Errorf("updates: %d %d %d, want 2 1 1", tracks[0].NumUpdates(), tracks[1].NumUpdates(), tracks[2].NumUpdates())
	}
	if tracks[2].ID != "T3" {
		t.Errorf("new track ID %q, want T3 (IDs are never reused)", tracks[2].ID)
	}
}

func TestEmptyScanMakesTracksCoast(t *testing.T) {
	w := newWorld(t)
	tr, _ := tracker.NewMultiTarget(w.singlePoint(t, 10))
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	before := tr.Tracks()[0].Last().Covar.At(0, 0)
	tracks, err := tr.Step(secs(2), nil)
	if err != nil || len(tracks) != 1 {
		t.Fatalf("%v, %d tracks", err, len(tracks))
	}
	got := tracks[0]
	if got.Last().Covar.At(0, 0) <= before {
		t.Error("uncertainty should grow while coasting")
	}
	if got.WasUpdated(got.Len()-1) || !got.Last().Time.Equal(secs(2)) {
		t.Error("a coasting track gets a prediction-only estimate at the scan time")
	}
}

func TestDeletionAndOnDelete(t *testing.T) {
	w := newWorld(t)
	var deleted []string
	cfg := w.singlePoint(t, 2)
	cfg.OnDelete = func(tr *state.Track) { deleted = append(deleted, tr.ID) }
	tr, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	mustStep(t, tr, secs(1), nil)
	if len(tr.Tracks()) != 1 {
		t.Fatal("one missed scan must not delete the track (limit is 2)")
	}
	tracks, _ := tr.Step(secs(2), nil)
	if len(tracks) != 0 || len(deleted) != 1 || deleted[0] != "T1" {
		t.Errorf("after 2 missed scans: %d tracks, deleted %v", len(tracks), deleted)
	}
}

// A track is updated before the deleter looks at it, so a detection that
// arrives on the scan where the track would otherwise be deleted saves it.
func TestUpdateBeforeDelete(t *testing.T) {
	w := newWorld(t)
	tr, _ := tracker.NewMultiTarget(w.singlePoint(t, 2))
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	mustStep(t, tr, secs(1), nil)
	tracks, _ := tr.Step(secs(2), []state.Detection{w.det(t, 2, 0.2, 0.1)})
	if len(tracks) != 1 || tracks[0].ID != "T1" || tracks[0].NumUpdates() != 2 {
		t.Errorf("the late detection should have rescued T1; got %d tracks", len(tracks))
	}
}

// failingUpdater refuses every update.
type failingUpdater struct{ filter.Updater }

func (failingUpdater) Update(state.GaussianState, state.Detection) (state.GaussianState, error) {
	return state.GaussianState{}, errors.New("refused")
}

func TestRefusedUpdateCoastsAndIsReported(t *testing.T) {
	w := newWorld(t)
	cfg := w.singlePoint(t, 10)
	var reported []error
	cfg.OnError = func(_ *state.Track, err error) { reported = append(reported, err) }
	tr, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	cfg.Updater = failingUpdater{w.upd}
	// The tracker's own updater is the one that fails; the initiator's still works.
	tr2, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr2, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	tracks, err := tr2.Step(secs(1), []state.Detection{w.det(t, 1, 0.1, 0.1)})
	if err != nil {
		t.Fatalf("a refused update is not a fatal error: %v", err)
	}
	if len(reported) != 1 {
		t.Fatalf("OnError called %d times, want 1", len(reported))
	}
	if last := tracks[0]; last.WasUpdated(last.Len()-1) || last.NumUpdates() != 1 {
		t.Error("a track whose update was refused must coast (prediction only)")
	}
}

func TestMaxHistoryBoundsMemory(t *testing.T) {
	w := newWorld(t)
	cfg := w.singlePoint(t, 1000)
	cfg.MaxHistory = 5
	tr, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	for k := 1; k <= 100; k++ {
		mustStep(t, tr, secs(float64(k)), nil)
	}
	got := tr.Tracks()[0]
	if got.Len() != 5 || got.NumStates() != 101 {
		t.Errorf("history %d (want 5), total states %d (want 101)", got.Len(), got.NumStates())
	}
}

func TestCustomIDs(t *testing.T) {
	w := newWorld(t)
	cfg := w.singlePoint(t, 3)
	n := 0
	cfg.NewID = func() string { n++; return fmt.Sprintf("target-%03d", n) }
	tr, _ := tracker.NewMultiTarget(cfg)
	tracks, _ := tr.Step(secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	if tracks[0].ID != "target-001" {
		t.Errorf("ID = %q", tracks[0].ID)
	}
}

func TestTracksReturnsACopy(t *testing.T) {
	w := newWorld(t)
	tr, _ := tracker.NewMultiTarget(w.singlePoint(t, 3))
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	got := tr.Tracks()
	got[0] = nil
	if tr.Tracks()[0] == nil {
		t.Error("Tracks() exposes the tracker's internal slice")
	}
}

func TestSingleTargetFollowsOneTrackAndRecovers(t *testing.T) {
	w := newWorld(t)
	tr, _ := tracker.NewSingleTarget(w.singlePoint(t, 2))
	if got, err := tr.Step(secs(0), nil); err != nil || len(got) != 0 || tr.Track() != nil {
		t.Fatal("no detections: no track")
	}
	got, _ := tr.Step(secs(1), []state.Detection{w.det(t, 1, 0, 0), w.det(t, 1, 40, 40)})
	if len(got) != 1 {
		t.Fatalf("a single-target tracker has at most one track, got %d", len(got))
	}
	first := got[0]
	// While tracking, unclaimed detections are ignored.
	got, _ = tr.Step(secs(2), []state.Detection{w.det(t, 2, 0.2, 0.1), w.det(t, 2, -70, 70)})
	if len(got) != 1 || got[0] != first {
		t.Error("the tracker must stick with its track and ignore unclaimed detections")
	}
	// Lose it, then recover on a fresh detection.
	mustStep(t, tr, secs(3), nil)
	got, _ = tr.Step(secs(4), nil)
	if len(got) != 0 {
		t.Fatal("the track should have been deleted after 2 missed scans")
	}
	got, _ = tr.Step(secs(5), []state.Detection{w.det(t, 5, 10, 10)})
	if len(got) != 1 || got[0] == first || got[0].ID == first.ID {
		t.Error("a new track with a new ID should start after the old one was deleted")
	}
}

// With several simultaneous candidates a single-target tracker adopts the one
// with most updates, not simply the first.
func TestSingleTargetAdoptsTheBestCandidate(t *testing.T) {
	w := newWorld(t)
	// An initiator that offers a weak and a strong candidate, in that order.
	weak := state.NewTrack("", w.prior(t, 4), true)
	strong := state.NewTrack("", w.prior(t, 4), true)
	strong.Append(w.prior(t, 4), true)
	strong.Append(w.prior(t, 4), true)
	cfg := w.singlePoint(t, 3)
	cfg.Initiator = fixedInitiator{weak, strong}
	tr, _ := tracker.NewSingleTarget(cfg)
	got, _ := tr.Step(secs(0), nil)
	if len(got) != 1 || got[0] != strong {
		t.Error("should adopt the candidate with the most updates")
	}
}

type fixedInitiator []*state.Track

func (f fixedInitiator) Initiate([]state.Detection, time.Time) ([]*state.Track, error) {
	return f, nil
}

// --- end to end ---------------------------------------------------------------

type runStats struct {
	followed   float64 // fraction of steps (after warm-up) with a track near the target
	falseRate  float64 // average number of tracks not near the target, per scan
	ids        int     // distinct track IDs that ever followed the target
	everFound  bool
	finalError float64
}

// endToEnd tracks one simulated target through clutter and reports how well.
func endToEnd(t testing.TB, seed uint64, pd, clutter float64, single bool) runStats {
	t.Helper()
	w := newWorld(t)
	rng := rand.New(rand.NewPCG(seed, 0xC0FFEE))

	prior := w.prior(t, 9)
	prior.Covar.SetSym(0, 0, 0)
	prior.Covar.SetSym(2, 2, 0)
	inner, err := lifecycle.NewSimpleMeasurementInitiator(prior, w.sensor, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	hold, _ := lifecycle.NewStepsSinceUpdateDeleter(3)
	ini, err := lifecycle.NewMultiMeasurementInitiator(inner, w.associator(t), w.upd, hold, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	del, _ := lifecycle.NewStepsSinceUpdateDeleter(5)
	cfg := tracker.Config{Associator: w.associator(t), Updater: w.upd, Initiator: ini, Deleter: del}
	var tr interface {
		Step(time.Time, []state.Detection) ([]*state.Track, error)
	}
	if single {
		tr, _ = tracker.NewSingleTarget(cfg)
	} else {
		tr, _ = tracker.NewMultiTarget(cfg)
	}

	const steps, warmup = 60, 10
	path, err := simulate.Path("truth", w.tm, mat.NewVecDense(4, []float64{-60, 2, -30, 1.2}), epoch, time.Second, steps, rng)
	if err != nil {
		t.Fatal(err)
	}
	det, err := simulate.NewDetector(w.sensor, pd, clutter, [][2]float64{{-100, 100}, {-100, 100}}, rng)
	if err != nil {
		t.Fatal(err)
	}

	ids := map[string]bool{}
	var st runStats
	var near, counted, falseTracks int
	for k := 1; k <= steps; k++ {
		truth := path[k]
		scan := det.Detect(truth.Time, []mat.Vector{truth.State})
		tracks, err := tr.Step(truth.Time, scan.Detections)
		if err != nil {
			t.Fatal(err)
		}
		has := false
		for _, tk := range tracks {
			d := math.Hypot(tk.Last().Mean.AtVec(0)-truth.State.AtVec(0), tk.Last().Mean.AtVec(2)-truth.State.AtVec(2))
			if d < 10 {
				has = true
				ids[tk.ID] = true
				st.finalError = d
			} else {
				falseTracks++
			}
		}
		if k > warmup {
			counted++
			if has {
				near++
			}
		}
	}
	st.followed = float64(near) / float64(counted)
	st.falseRate = float64(falseTracks) / steps
	st.ids = len(ids)
	st.everFound = len(ids) > 0
	return st
}

// TestEndToEndThroughClutter is Phase 3's check: a target is tracked from
// start to finish through clutter and missed detections. Over many seeds the
// tracker must find the target every time, follow it nearly all the time, and
// rarely split or lose its track.
//
// The thresholds were set after measuring (40 runs: 100% followed, 0 misses and
// 1.07 IDs at 2 clutter/scan, Pd 0.9) with room for run-to-run variation.
func TestEndToEndThroughClutter(t *testing.T) {
	for _, tc := range []struct {
		name        string
		pd, clutter float64
		single      bool
		minFollowed float64
		maxFalse    float64
		maxMeanIDs  float64
	}{
		{"multi, Pd 0.9, clutter 2", 0.9, 2, false, 0.97, 0.4, 1.5},
		{"multi, Pd 0.7, clutter 2", 0.7, 2, false, 0.93, 0.5, 1.8},
		{"multi, no clutter", 0.9, 0, false, 0.97, 0.01, 1.3},
		{"single, Pd 0.9, clutter 2", 0.9, 2, true, 0.95, 0.01, 1.6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const runs = 30
			var followed, falseRate, ids float64
			for run := 0; run < runs; run++ {
				s := endToEnd(t, uint64(run)+1, tc.pd, tc.clutter, tc.single)
				if !s.everFound {
					t.Errorf("run %d: the target was never tracked", run)
				}
				if s.finalError > 10 {
					t.Errorf("run %d: final position error %.1f m", run, s.finalError)
				}
				followed += s.followed
				falseRate += s.falseRate
				ids += float64(s.ids)
			}
			followed, falseRate, ids = followed/runs, falseRate/runs, ids/runs
			t.Logf("followed %.1f%% of steps; %.2f false tracks/scan; %.2f IDs on the target", 100*followed, falseRate, ids)
			if followed < tc.minFollowed {
				t.Errorf("followed the target on %.1f%% of steps, want ≥ %.0f%%", 100*followed, 100*tc.minFollowed)
			}
			if falseRate > tc.maxFalse {
				t.Errorf("%.2f false tracks per scan, want ≤ %v", falseRate, tc.maxFalse)
			}
			if ids > tc.maxMeanIDs {
				t.Errorf("%.2f track IDs followed the target on average, want ≤ %v (track splitting)", ids, tc.maxMeanIDs)
			}
		})
	}
}

// The same seed must give the same tracks: simulation and tracking are
// deterministic.
func TestEndToEndIsDeterministic(t *testing.T) {
	a := endToEnd(t, 7, 0.8, 2, false)
	b := endToEnd(t, 7, 0.8, 2, false)
	if a != b {
		t.Errorf("same seed gave different outcomes: %+v vs %+v", a, b)
	}
}

// Track across the ±π cut with a bearing-range sensor and the EKF/UKF. Only
// runs in which the target really crosses the cut count (process noise can make
// a path miss it), and most of them must.
func TestEndToEndBearingRangeAcrossPi(t *testing.T) {
	for _, kind := range []string{"extended", "unscented"} {
		t.Run(kind, func(t *testing.T) {
			const runs = 24
			var followed, ids float64
			var crossedRuns int
			for run := 0; run < runs; run++ {
				f, n, crossed := bearingRun(t, kind, uint64(run)+1)
				if !crossed {
					continue
				}
				crossedRuns++
				followed += f
				ids += float64(n)
				if n == 0 {
					t.Errorf("run %d: never tracked", run)
				}
			}
			if crossedRuns < runs*3/4 {
				t.Fatalf("only %d of %d runs crossed the ±π cut; the scenario no longer tests it", crossedRuns, runs)
			}
			followed, ids = followed/float64(crossedRuns), ids/float64(crossedRuns)
			t.Logf("%s: %d runs crossed the cut; followed %.1f%% of steps, %.2f IDs on the target", kind, crossedRuns, 100*followed, ids)
			if followed < 0.9 {
				t.Errorf("followed on %.1f%% of steps, want ≥ 90%%", 100*followed)
			}
			if ids > 1.6 {
				t.Errorf("%.2f IDs on average, want ≤ 1.6", ids)
			}
		})
	}
}

func bearingRun(t testing.TB, kind string, seed uint64) (followed float64, ids int, crossed bool) {
	t.Helper()
	cvx, _ := models.NewConstantVelocity(0.02)
	cvy, _ := models.NewConstantVelocity(0.02)
	tm, _ := models.NewCombined(cvx, cvy)
	sd := 0.5 * math.Pi / 180
	sensor, err := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{}, mat.NewSymDense(2, []float64{sd * sd, 0, 0, 4}))
	if err != nil {
		t.Fatal(err)
	}
	var pred filter.Predictor
	var upd filter.Updater
	if kind == "extended" {
		pred, _ = filter.NewExtendedKalmanPredictor(tm)
		upd, _ = filter.NewExtendedKalmanUpdater(sensor)
	} else {
		params := filter.UKFParams{Alpha: 1, Beta: 2, Kappa: 0}
		pred, _ = filter.NewUnscentedKalmanPredictor(tm, params)
		upd, _ = filter.NewUnscentedKalmanUpdater(sensor, params)
	}
	mk := func() association.DataAssociator {
		h, err := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
		if err != nil {
			t.Fatal(err)
		}
		a, _ := association.NewNearestNeighbour(h)
		return a
	}
	prior, _ := state.NewGaussianState(mat.NewVecDense(4, nil), mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4}), epoch)
	inner, _ := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
	hold, _ := lifecycle.NewStepsSinceUpdateDeleter(3)
	ini, _ := lifecycle.NewMultiMeasurementInitiator(inner, mk(), upd, hold, 3, true)
	del, _ := lifecycle.NewStepsSinceUpdateDeleter(5)
	tr, err := tracker.NewMultiTarget(tracker.Config{Associator: mk(), Updater: upd, Initiator: ini, Deleter: del})
	if err != nil {
		t.Fatal(err)
	}

	rng := rand.New(rand.NewPCG(seed, 4242))
	// Starts 120 m out on the negative x-axis just above it, drifting down through
	// y = 0: the measured bearing crosses ±π early in the run.
	path, _ := simulate.Path("truth", tm, mat.NewVecDense(4, []float64{-120, 0.2, 6, -0.5}), epoch, time.Second, 60, rng)
	det, err := simulate.NewDetector(sensor, 0.9, 1.5, [][2]float64{{-math.Pi, math.Pi}, {20, 300}}, rng)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{}
	var near, counted int
	for k := 1; k < len(path); k++ {
		truth := path[k]
		if truth.State.AtVec(2) < 0 {
			crossed = true
		}
		scan := det.Detect(truth.Time, []mat.Vector{truth.State})
		tracks, err := tr.Step(truth.Time, scan.Detections)
		if err != nil {
			t.Fatalf("seed %d step %d: %v", seed, k, err)
		}
		has := false
		for _, tk := range tracks {
			if math.Hypot(tk.Last().Mean.AtVec(0)-truth.State.AtVec(0), tk.Last().Mean.AtVec(2)-truth.State.AtVec(2)) < 10 {
				has = true
				seen[tk.ID] = true
			}
		}
		if k > 10 {
			counted++
			if has {
				near++
			}
		}
	}
	return float64(near) / float64(counted), len(seen), crossed
}
