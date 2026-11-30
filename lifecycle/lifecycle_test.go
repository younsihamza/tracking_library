package lifecycle_test

import (
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

func at(s float64) time.Time { return secs(s) }

// trackOf builds a track from (time, updated) pairs with unit 2×2 covariance.
func trackOf(points ...[2]float64) *state.Track {
	tr := &state.Track{}
	for _, p := range points {
		tr.Append(diagState(2, []float64{1, 1}, p[0]), p[1] == 1)
	}
	return tr
}

func TestCovarianceDeleterBoundaryAndMapping(t *testing.T) {
	// Covariance diag (1, 2, 3, 4): whole trace 10, positions {0,2} sum 4.
	tr := &state.Track{}
	tr.Append(diagState(4, []float64{1, 2, 3, 4}, 0), true)

	for _, tc := range []struct {
		thr     float64
		mapping []int
		want    bool
	}{
		{10, nil, false},        // trace == threshold: not strictly greater
		{9.999, nil, true},      // just over
		{4, []int{0, 2}, false}, // mapped trace == threshold
		{3.999, []int{0, 2}, true},
		{100, []int{1, 3}, false},
		{5.9, []int{1, 3}, true}, // 2+4 = 6 > 5.9
	} {
		d, err := lifecycle.NewCovarianceDeleter(tc.thr, tc.mapping)
		if err != nil {
			t.Fatal(err)
		}
		if got := d.ShouldDelete(tr, at(0)); got != tc.want {
			t.Errorf("threshold %v mapping %v: got %v, want %v", tc.thr, tc.mapping, got, tc.want)
		}
	}

	// It judges the latest estimate, not older ones.
	tr.Append(diagState(4, []float64{50, 50, 50, 50}, 1), false)
	d, _ := lifecycle.NewCovarianceDeleter(10, nil)
	if !d.ShouldDelete(tr, at(1)) {
		t.Error("the latest covariance should decide")
	}
}

func TestStepsSinceUpdateDeleterSemantics(t *testing.T) {
	// Update at t0, predictions at t1 and t2: two steps without a detection.
	tr := trackOf([2]float64{0, 1}, [2]float64{1, 0}, [2]float64{2, 0})
	for n, want := range map[int]bool{1: true, 2: true, 3: false, 4: false} {
		d, _ := lifecycle.NewStepsSinceUpdateDeleter(n)
		if got := d.ShouldDelete(tr, at(2)); got != want {
			t.Errorf("max %d steps after 2 missed: got %v, want %v", n, got, want)
		}
	}
	// Repeated predictions at one instant are a single step.
	same := trackOf([2]float64{0, 1}, [2]float64{1, 0}, [2]float64{1, 0}, [2]float64{1, 0})
	d2, _ := lifecycle.NewStepsSinceUpdateDeleter(2)
	if d2.ShouldDelete(same, at(1)) {
		t.Error("three predictions at the same time are one step; the track should survive a limit of 2")
	}
	// An update resets the count.
	reset := trackOf([2]float64{0, 1}, [2]float64{1, 0}, [2]float64{2, 0}, [2]float64{3, 1})
	d1, _ := lifecycle.NewStepsSinceUpdateDeleter(1)
	if d1.ShouldDelete(reset, at(3)) {
		t.Error("a track updated this step must not be deleted")
	}
	// A brand-new track (one update) is kept.
	if d1.ShouldDelete(trackOf([2]float64{0, 1}), at(0)) {
		t.Error("a new track must not be deleted")
	}
}

func TestTimeSinceUpdateDeleterBoundary(t *testing.T) {
	tr := trackOf([2]float64{0, 1}, [2]float64{1, 0}, [2]float64{2, 0})
	d, _ := lifecycle.NewTimeSinceUpdateDeleter(3 * time.Second)
	if d.ShouldDelete(tr, at(3)) {
		t.Error("exactly MaxAge since the update: keep (deletion needs strictly longer)")
	}
	if !d.ShouldDelete(tr, at(3.001)) {
		t.Error("just beyond MaxAge: delete")
	}
	if !d.ShouldDelete(trackOf([2]float64{0, 0}), at(0)) {
		t.Error("a track that was never updated should be deleted")
	}
}

func TestDeleterConstructorErrors(t *testing.T) {
	for _, thr := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		if _, err := lifecycle.NewCovarianceDeleter(thr, nil); err == nil {
			t.Errorf("covariance threshold %v: want error", thr)
		}
	}
	if _, err := lifecycle.NewCovarianceDeleter(1, []int{0, -1}); err == nil {
		t.Error("negative mapping index: want error")
	}
	if _, err := lifecycle.NewStepsSinceUpdateDeleter(0); err == nil {
		t.Error("0 steps: want error")
	}
	if _, err := lifecycle.NewTimeSinceUpdateDeleter(0); err == nil {
		t.Error("zero duration: want error")
	}
	// The mapping is copied.
	m := []int{0}
	d, _ := lifecycle.NewCovarianceDeleter(0.5, m)
	m[0] = 1
	tr := &state.Track{}
	tr.Append(diagState(2, []float64{1, 0}, 0), true)
	if !d.ShouldDelete(tr, at(0)) {
		t.Error("deleter aliases the caller's mapping slice")
	}
}

// --- initiators ----------------------------------------------------------

func world(t testing.TB) (filter.Predictor, filter.Updater, *models.LinearGaussian) {
	t.Helper()
	cvx, _ := models.NewConstantVelocity(0.01)
	cvy, _ := models.NewConstantVelocity(0.01)
	tm, _ := models.NewCombined(cvx, cvy)
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{1, 0, 0, 1}))
	if err != nil {
		t.Fatal(err)
	}
	p, _ := filter.NewKalmanPredictor(tm)
	u, _ := filter.NewKalmanUpdater(sensor)
	return p, u, sensor
}

func priorOf(t testing.TB) state.GaussianState {
	t.Helper()
	s, err := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9}), at(0))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestSimpleMeasurementInitiatorBuildsTheStateFromTheMeasurement(t *testing.T) {
	_, _, sensor := world(t)
	init, err := lifecycle.NewSimpleMeasurementInitiator(priorOf(t), sensor, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	det, _ := state.NewDetection(mat.NewVecDense(2, []float64{12, -7}), at(5), nil)
	tracks, err := init.Initiate([]state.Detection{det}, at(5))
	if err != nil || len(tracks) != 1 {
		t.Fatalf("%v, %d tracks", err, len(tracks))
	}
	s := tracks[0].Last()
	if s.Mean.AtVec(0) != 12 || s.Mean.AtVec(2) != -7 || s.Mean.AtVec(1) != 0 || s.Mean.AtVec(3) != 0 {
		t.Errorf("mean = %v, want position from the measurement and zero velocity", mat.Formatted(s.Mean))
	}
	// Position variance = measurement noise (1); velocity variance = prior (9).
	if s.Covar.At(0, 0) != 1 || s.Covar.At(2, 2) != 1 || s.Covar.At(1, 1) != 9 || s.Covar.At(3, 3) != 9 {
		t.Errorf("covariance diagonal = %v, %v, %v, %v", s.Covar.At(0, 0), s.Covar.At(1, 1), s.Covar.At(2, 2), s.Covar.At(3, 3))
	}
	if !s.Time.Equal(at(5)) {
		t.Errorf("time = %v, want the detection's", s.Time)
	}
}

// customModel wraps a measurement model but hides its Invertible methods.
type customModel struct{ models.MeasurementModel }

func TestSimpleMeasurementInitiatorErrorsAndSkips(t *testing.T) {
	_, _, sensor := world(t)
	noModel, _ := lifecycle.NewSimpleMeasurementInitiator(priorOf(t), nil, false, 0)
	det, _ := state.NewDetection(mat.NewVecDense(2, []float64{1, 1}), at(0), nil)
	if _, err := noModel.Initiate([]state.Detection{det}, at(0)); err == nil {
		t.Error("no model anywhere: want error")
	}

	hidden := customModel{sensor}
	detHidden := state.Detection{Z: mat.NewVecDense(2, []float64{1, 1}), Time: at(0), Model: hidden}
	strict, _ := lifecycle.NewSimpleMeasurementInitiator(priorOf(t), sensor, false, 0)
	if _, err := strict.Initiate([]state.Detection{detHidden}, at(0)); err == nil {
		t.Error("non-invertible model: want error")
	}
	lenient, _ := lifecycle.NewSimpleMeasurementInitiator(priorOf(t), sensor, true, 0)
	tracks, err := lenient.Initiate([]state.Detection{detHidden, det}, at(0))
	if err != nil || len(tracks) != 1 {
		t.Errorf("skipNonInvertible: %v, %d tracks (want the invertible one only)", err, len(tracks))
	}

	wrongDim, _ := models.NewLinearGaussian(2, []int{0, 1}, mat.NewSymDense(2, []float64{1, 0, 0, 1}))
	detWrong := state.Detection{Z: mat.NewVecDense(2, []float64{1, 1}), Time: at(0), Model: wrongDim}
	if _, err := strict.Initiate([]state.Detection{detWrong}, at(0)); err == nil {
		t.Error("model/prior dimension mismatch: want error")
	}

	if _, err := lifecycle.NewSimpleMeasurementInitiator(priorOf(t), sensor, false, -1); err == nil {
		t.Error("negative diagonal load: want error")
	}
	if _, err := lifecycle.NewSimpleMeasurementInitiator(state.GaussianState{}, sensor, false, 0); err == nil {
		t.Error("empty prior: want error")
	}
}

func TestSinglePointInitiatorSkipsDetectionsItCannotUse(t *testing.T) {
	_, upd, _ := world(t)
	prior := priorOf(t)
	prior.Covar = mat.NewSymDense(4, []float64{25, 0, 0, 0, 0, 9, 0, 0, 0, 0, 25, 0, 0, 0, 0, 9})
	init, err := lifecycle.NewSinglePointInitiator(prior, upd)
	if err != nil {
		t.Fatal(err)
	}
	good := state.Detection{Z: mat.NewVecDense(2, []float64{4, 4}), Time: at(1)}
	bad := state.Detection{Z: mat.NewVecDense(2, []float64{math.NaN(), 0}), Time: at(1)} // built as a struct, bypassing validation
	tracks, err := init.Initiate([]state.Detection{bad, good}, at(1))
	if err != nil || len(tracks) != 1 {
		t.Fatalf("%v, %d tracks; want the usable detection only", err, len(tracks))
	}
	// The prior must not be altered by use.
	if prior.Mean.AtVec(0) != 0 {
		t.Error("initiator modified the caller's prior")
	}
	if _, err := lifecycle.NewSinglePointInitiator(prior, nil); err == nil {
		t.Error("nil updater: want error")
	}
}

// --- multi-measurement ---------------------------------------------------

func mmInitiator(t testing.TB, minPoints int, updatesOnly bool, maxSteps int) *lifecycle.MultiMeasurementInitiator {
	t.Helper()
	p, u, sensor := world(t)
	h, err := association.NewDistanceHypothesiser(p, u, association.Mahalanobis{}, 4, false)
	if err != nil {
		t.Fatal(err)
	}
	a, _ := association.NewNearestNeighbour(h)
	inner, err := lifecycle.NewSimpleMeasurementInitiator(priorOf(t), sensor, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	del, _ := lifecycle.NewStepsSinceUpdateDeleter(maxSteps)
	m, err := lifecycle.NewMultiMeasurementInitiator(inner, a, u, del, minPoints, updatesOnly)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func detAt(t testing.TB, sec, x, y float64) state.Detection {
	t.Helper()
	d, err := state.NewDetection(mat.NewVecDense(2, []float64{x, y}), at(sec), nil)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// A target seen every scan is confirmed once it has MinPoints updates. The
// first detection only starts a tentative track.
func TestMultiMeasurementConfirmsAfterMinPoints(t *testing.T) {
	m := mmInitiator(t, 3, true, 3)
	for k := 0; k < 4; k++ {
		sec := float64(k)
		got, err := m.Initiate([]state.Detection{detAt(t, sec, sec*1.0, sec*0.5)}, at(sec))
		if err != nil {
			t.Fatal(err)
		}
		switch k {
		case 0, 1:
			if len(got) != 0 {
				t.Fatalf("scan %d: confirmed %d tracks too early", k, len(got))
			}
		case 2:
			if len(got) != 1 {
				t.Fatalf("scan 2 (third point): want the track confirmed, got %d", len(got))
			}
			if got[0].NumUpdates() != 3 || got[0].Len() != 3 {
				t.Errorf("confirmed track has %d updates over %d states", got[0].NumUpdates(), got[0].Len())
			}
			if len(m.Tentative()) != 0 {
				t.Error("a confirmed track must leave the tentative set")
			}
		case 3:
			if len(got) != 0 {
				t.Errorf("scan 3: the same target must not be confirmed twice, got %d", len(got))
			}
			if len(m.Tentative()) != 1 {
				t.Errorf("scan 3: the detection of scan 3 was claimed by nobody (the confirmed track left), so it starts a new tentative track; holding %d", len(m.Tentative()))
			}
		}
	}
}

// One-off clutter starts a tentative track that is never confirmed and is
// deleted once it goes unmatched for long enough.
func TestMultiMeasurementDiscardsClutter(t *testing.T) {
	m := mmInitiator(t, 2, true, 2)
	if got, _ := m.Initiate([]state.Detection{detAt(t, 0, 500, 500)}, at(0)); len(got) != 0 {
		t.Fatal("a single detection cannot confirm anything")
	}
	if len(m.Tentative()) != 1 {
		t.Fatalf("holding %d, want 1", len(m.Tentative()))
	}
	// Two empty scans: the tentative track coasts and then is deleted.
	for k := 1; k <= 2; k++ {
		if got, _ := m.Initiate(nil, at(float64(k))); len(got) != 0 {
			t.Fatal("nothing to confirm")
		}
	}
	if n := len(m.Tentative()); n != 0 {
		t.Errorf("stale clutter track still held (%d), want it deleted after 2 missed steps", n)
	}
}

// updatesOnly=false counts predictions as points too, so a track can be
// confirmed without detections (Stone Soup's behaviour; usually undesirable).
func TestMultiMeasurementUpdatesOnly(t *testing.T) {
	for _, updatesOnly := range []bool{true, false} {
		m := mmInitiator(t, 3, updatesOnly, 10)
		if _, err := m.Initiate([]state.Detection{detAt(t, 0, 0, 0)}, at(0)); err != nil {
			t.Fatal(err)
		}
		var confirmedAt = -1
		for k := 1; k <= 3; k++ {
			if got, _ := m.Initiate(nil, at(float64(k))); len(got) > 0 && confirmedAt < 0 {
				confirmedAt = k
			}
		}
		if updatesOnly && confirmedAt != -1 {
			t.Errorf("updatesOnly: a track with one detection was confirmed at scan %d", confirmedAt)
		}
		if !updatesOnly && confirmedAt != 2 {
			t.Errorf("counting predictions: confirmed at scan %d, want 2 (3 states by then)", confirmedAt)
		}
	}
}

func TestMultiMeasurementConstructorErrors(t *testing.T) {
	p, u, sensor := world(t)
	h, _ := association.NewDistanceHypothesiser(p, u, association.Mahalanobis{}, 4, false)
	a, _ := association.NewNearestNeighbour(h)
	inner, _ := lifecycle.NewSimpleMeasurementInitiator(priorOf(t), sensor, false, 0)
	del, _ := lifecycle.NewStepsSinceUpdateDeleter(2)
	for name, f := range map[string]func() error{
		"nil inner":      func() error { _, e := lifecycle.NewMultiMeasurementInitiator(nil, a, u, del, 2, true); return e },
		"nil associator": func() error { _, e := lifecycle.NewMultiMeasurementInitiator(inner, nil, u, del, 2, true); return e },
		"nil updater":    func() error { _, e := lifecycle.NewMultiMeasurementInitiator(inner, a, nil, del, 2, true); return e },
		"nil deleter":    func() error { _, e := lifecycle.NewMultiMeasurementInitiator(inner, a, u, nil, 2, true); return e },
		"zero points":    func() error { _, e := lifecycle.NewMultiMeasurementInitiator(inner, a, u, del, 0, true); return e },
	} {
		if f() == nil {
			t.Errorf("%s: want error", name)
		}
	}
}
