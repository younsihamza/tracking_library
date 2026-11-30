package mathutil

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/mat"
)

func TestWrapAngle(t *testing.T) {
	cases := []struct{ in, want float64 }{
		{0, 0},
		{1, 1},
		{-math.Pi, -math.Pi}, // lower bound is inclusive
		{math.Pi, -math.Pi},  // upper bound is exclusive
		{3 * math.Pi / 2, -math.Pi / 2},
		{-3 * math.Pi / 2, math.Pi / 2},
		{2*math.Pi + 0.25, 0.25},
		{-2*math.Pi - 0.25, -0.25},
		{10 * math.Pi, 0},
		{math.Pi - 1e-12, math.Pi - 1e-12},
	}
	for _, tc := range cases {
		if got := WrapAngle(tc.in); math.Abs(got-tc.want) > 1e-12 {
			t.Errorf("WrapAngle(%v) = %v, want %v", tc.in, got, tc.want)
		}
	}
	// In-range values must come back bit-identical.
	for _, a := range []float64{0.1234567890123, -2.718281828459045, 3.141592653589793 - 1e-15} {
		if WrapAngle(a) != a {
			t.Errorf("WrapAngle altered in-range %v", a)
		}
	}
}

func TestCircularMean(t *testing.T) {
	// Naive averaging of angles either side of ±π gives ~0; the circular mean is ±π.
	got := CircularMean([]float64{math.Pi - 0.1, -math.Pi + 0.1}, nil)
	if math.Abs(math.Abs(got)-math.Pi) > 1e-12 {
		t.Errorf("mean across ±π = %v, want ±π", got)
	}
	if got := CircularMean([]float64{0.1, 0.3}, []float64{0.5, 0.5}); math.Abs(got-0.2) > 1e-3 {
		t.Errorf("mean of nearby angles = %v, want ≈0.2", got)
	}
	// Negative weights (as in UKF sigma point sets) summing to 1 are fine.
	got = CircularMean([]float64{0.2, 0.2, 0.2}, []float64{-1, 1.5, 0.5})
	if math.Abs(got-0.2) > 1e-12 {
		t.Errorf("mean with negative weight = %v, want 0.2", got)
	}
}

func TestCholeskyEpsMatchesCholeskyOnPD(t *testing.T) {
	a := mat.NewSymDense(3, []float64{4, 2, 0.6, 2, 5, 1, 0.6, 1, 3})
	var chol mat.Cholesky
	if !chol.Factorize(a) {
		t.Fatal("test matrix not PD")
	}
	var want mat.TriDense
	chol.LTo(&want)
	got := CholeskyEps(a)
	if !mat.EqualApprox(got, &want, 1e-13) {
		t.Errorf("CholeskyEps differs from Cholesky on a PD matrix:\n%v\n%v", mat.Formatted(got), mat.Formatted(&want))
	}
}

func TestCholeskyEpsSucceedsOnSingular(t *testing.T) {
	a := mat.NewSymDense(2, []float64{1, 1, 1, 1}) // rank 1
	var chol mat.Cholesky
	if chol.Factorize(a) {
		t.Skip("gonum factorised a singular matrix; nothing to test")
	}
	l := CholeskyEps(a)
	var llt mat.Dense
	llt.Mul(l, l.T())
	if !mat.EqualApprox(&llt, a, 1e-6) {
		t.Errorf("L Lᵀ = %v, want ≈ %v", mat.Formatted(&llt), mat.Formatted(a))
	}
	for i := 0; i < 2; i++ {
		if v := l.At(i, i); !(v > 0) || math.IsNaN(v) {
			t.Errorf("L[%d][%d] = %v, want positive", i, i, v)
		}
	}
}

func TestPinv(t *testing.T) {
	// A full-column-rank tall matrix: pinv(A)·A = I.
	a := mat.NewDense(3, 2, []float64{1, 2, 3, 4, 5, 6})
	p, ok := Pinv(a, 1e-15)
	if !ok {
		t.Fatal("SVD did not converge")
	}
	var pa mat.Dense
	pa.Mul(p, a)
	if !mat.EqualApprox(&pa, Eye(2), 1e-12) {
		t.Errorf("pinv(A)·A = %v, want I", mat.Formatted(&pa))
	}
	// A rank-deficient matrix: the Penrose condition A·pinv(A)·A = A holds.
	b := mat.NewDense(2, 2, []float64{1, 2, 2, 4})
	pb, _ := Pinv(b, 1e-15)
	var bpb, bpbb mat.Dense
	bpb.Mul(b, pb)
	bpbb.Mul(&bpb, b)
	if !mat.EqualApprox(&bpbb, b, 1e-12) {
		t.Errorf("A·pinv(A)·A = %v, want A", mat.Formatted(&bpbb))
	}
	// A selection matrix H (as in LinearGaussian) has pinv(H) = Hᵀ.
	h := mat.NewDense(2, 4, []float64{1, 0, 0, 0, 0, 0, 1, 0})
	ph, _ := Pinv(h, 1e-15)
	if !mat.EqualApprox(ph, h.T(), 1e-14) {
		t.Errorf("pinv(H) = %v, want Hᵀ", mat.Formatted(ph))
	}
}
