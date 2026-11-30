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

func TestTrack(t *testing.T) {
	var tr Track
	a := GaussianState{Mean: mat.NewVecDense(1, []float64{1})}
	b := GaussianState{Mean: mat.NewVecDense(1, []float64{2})}
	tr.Append(a)
	tr.Append(b)
	if len(tr.States) != 2 || tr.Last().Mean.AtVec(0) != 2 {
		t.Errorf("track history wrong: %+v", tr)
	}
}

func TestNewDetectionRejectsNonFiniteMeasurements(t *testing.T) {
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := NewDetection(mat.NewVecDense(2, []float64{1, bad}), time.Time{}, nil); err == nil {
			t.Errorf("measurement containing %v: want error", bad)
		}
	}
}
