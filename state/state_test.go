package state

import (
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/models"
)

func TestNewGaussianStateCopies(t *testing.T) {
	mean := mat.NewVecDense(2, []float64{1, 2})
	cov := mat.NewSymDense(2, []float64{1, 0, 0, 1})
	s, err := NewGaussianState(mean, cov, time.Time{})
	if err != nil {
		t.Fatal(err)
	}
	mean.SetVec(0, 99)
	cov.SetSym(0, 0, 99)
	if s.Mean.AtVec(0) != 1 || s.Covar.At(0, 0) != 1 {
		t.Error("NewGaussianState aliases its inputs")
	}
	c := s.Clone()
	c.Mean.SetVec(1, 99)
	if s.Mean.AtVec(1) != 2 {
		t.Error("Clone aliases the original")
	}
	if s.NDim() != 2 {
		t.Errorf("NDim = %d", s.NDim())
	}
}

func TestNewGaussianStateErrors(t *testing.T) {
	ok := mat.NewSymDense(2, []float64{1, 0, 0, 1})
	if _, err := NewGaussianState(mat.NewVecDense(3, nil), ok, time.Time{}); err == nil {
		t.Error("dimension mismatch: want error")
	}
	if _, err := NewGaussianState(nil, ok, time.Time{}); err == nil {
		t.Error("nil mean: want error")
	}
	bad := mat.NewVecDense(2, []float64{1, 0})
	bad.ScaleVec(1e308, bad)
	bad.ScaleVec(1e308, bad)
	if _, err := NewGaussianState(bad, ok, time.Time{}); err == nil {
		t.Error("infinite mean: want error")
	}
}

func TestNewDetection(t *testing.T) {
	m, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{1, 0, 0, 1}))
	if _, err := NewDetection(mat.NewVecDense(3, nil), time.Time{}, m); err == nil {
		t.Error("model/measurement mismatch: want error")
	}
	z := mat.NewVecDense(2, []float64{1, 2})
	d, err := NewDetection(z, time.Time{}, m)
	if err != nil {
		t.Fatal(err)
	}
	z.SetVec(0, 9)
	if d.Z.AtVec(0) != 1 {
		t.Error("NewDetection aliases z")
	}
}

func TestTrackCounters(t *testing.T) {
	at := func(sec int) time.Time { return time.Date(2026, 1, 1, 0, 0, sec, 0, time.UTC) }
	gs := func(sec int) GaussianState {
		return GaussianState{Mean: mat.NewVecDense(1, []float64{float64(sec)}), Time: at(sec)}
	}

	tr := NewTrack("a", gs(0), true)
	if tr.NumUpdates() != 1 || tr.StepsSinceUpdate() != 0 {
		t.Fatalf("after first update: updates=%d steps=%d", tr.NumUpdates(), tr.StepsSinceUpdate())
	}
	tr.Append(gs(1), false)
	tr.Append(gs(1), false) // same timestamp: not a new step
	tr.Append(gs(2), false)
	if got := tr.StepsSinceUpdate(); got != 2 {
		t.Errorf("StepsSinceUpdate = %d, want 2 (distinct timestamps 1 and 2)", got)
	}
	if last, ok := tr.LastUpdate(); !ok || !last.Equal(at(0)) {
		t.Errorf("LastUpdate = %v, %v", last, ok)
	}
	tr.Append(gs(3), true)
	if tr.StepsSinceUpdate() != 0 || tr.NumUpdates() != 2 || tr.Last().Mean.AtVec(0) != 3 {
		t.Errorf("after update: steps=%d updates=%d", tr.StepsSinceUpdate(), tr.NumUpdates())
	}
	if !tr.WasUpdated(0) || tr.WasUpdated(1) || !tr.WasUpdated(tr.Len()-1) {
		t.Error("WasUpdated flags wrong")
	}

	// A track that was never updated has no LastUpdate.
	var never Track
	never.Append(gs(0), false)
	if _, ok := never.LastUpdate(); ok || never.NumUpdates() != 0 {
		t.Error("never-updated track reports an update")
	}
}

// Trimming the history must not disturb the counters the deleters rely on.
func TestTrackMaxHistoryKeepsCounters(t *testing.T) {
	at := func(sec int) time.Time { return time.Date(2026, 1, 1, 0, 0, sec, 0, time.UTC) }
	tr := &Track{ID: "x", MaxHistory: 3}
	for i := 0; i < 10; i++ {
		tr.Append(GaussianState{Mean: mat.NewVecDense(1, []float64{float64(i)}), Time: at(i)}, i == 4)
	}
	if tr.Len() != 3 {
		t.Fatalf("history length %d, want 3", tr.Len())
	}
	if tr.Last().Mean.AtVec(0) != 9 || tr.States[0].Mean.AtVec(0) != 7 {
		t.Errorf("wrong states kept: %v … %v", tr.States[0].Mean, tr.Last().Mean)
	}
	if tr.NumUpdates() != 1 || tr.StepsSinceUpdate() != 5 {
		t.Errorf("updates=%d steps=%d, want 1 and 5 although the update was trimmed", tr.NumUpdates(), tr.StepsSinceUpdate())
	}
	if last, ok := tr.LastUpdate(); !ok || !last.Equal(at(4)) {
		t.Errorf("LastUpdate = %v, %v, want t=4", last, ok)
	}
	if tr.WasUpdated(0) || tr.WasUpdated(2) {
		t.Error("flags not trimmed alongside the states")
	}
}

func TestNewDetectionRejectsNonFiniteMeasurements(t *testing.T) {
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := NewDetection(mat.NewVecDense(2, []float64{1, bad}), time.Time{}, nil); err == nil {
			t.Errorf("measurement containing %v: want error", bad)
		}
	}
}
