package mathutil

import (
	"testing"

	"gonum.org/v1/gonum/mat"
)

func TestSymmetrize(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{1, 2, 4, 3})
	s := Symmetrize(a)
	want := []float64{1, 3, 3, 3}
	for i := 0; i < 2; i++ {
		for j := 0; j < 2; j++ {
			if got := s.At(i, j); got != want[2*i+j] {
				t.Errorf("(%d,%d) = %v, want %v", i, j, got, want[2*i+j])
			}
		}
	}
}

func TestEyeAndCopySym(t *testing.T) {
	e := Eye(3)
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			want := 0.0
			if i == j {
				want = 1
			}
			if e.At(i, j) != want {
				t.Errorf("Eye(%d,%d) = %v", i, j, e.At(i, j))
			}
		}
	}
	src := mat.NewSymDense(2, []float64{1, 2, 2, 5})
	c := CopySym(src)
	src.SetSym(0, 1, 9)
	if c.At(0, 1) != 2 {
		t.Error("CopySym aliases its input")
	}
}
