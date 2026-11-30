// Package testutil provides comparison helpers for fixture-based tests.
package testutil

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/mat"
)

// Close reports whether |a-b| <= abs + rel*|b|.
func Close(a, b, abs, rel float64) bool {
	return math.Abs(a-b) <= abs+rel*math.Abs(b)
}

// CompareVec fails t for every element of got that differs from want. The
// message names ctx (e.g. "step 3 prediction.mean"), the index and both values.
func CompareVec(t testing.TB, ctx string, got mat.Vector, want []float64, tol float64) {
	t.Helper()
	if got.Len() != len(want) {
		t.Errorf("%s: length %d, want %d", ctx, got.Len(), len(want))
		return
	}
	for i, w := range want {
		g := got.AtVec(i)
		if !Close(g, w, tol, tol) {
			t.Errorf("%s[%d]: got %.15g, want %.15g (|diff|=%.3g)", ctx, i, g, w, math.Abs(g-w))
		}
	}
}

// CompareMat is CompareVec for matrices.
func CompareMat(t testing.TB, ctx string, got mat.Matrix, want [][]float64, tol float64) {
	t.Helper()
	r, c := got.Dims()
	if r != len(want) {
		t.Errorf("%s: %d rows, want %d", ctx, r, len(want))
		return
	}
	for i := range want {
		if len(want[i]) != c {
			t.Errorf("%s: row %d has %d cols, want %d", ctx, i, c, len(want[i]))
			return
		}
		for j, w := range want[i] {
			g := got.At(i, j)
			if !Close(g, w, tol, tol) {
				t.Errorf("%s[%d][%d]: got %.15g, want %.15g (|diff|=%.3g)", ctx, i, j, g, w, math.Abs(g-w))
			}
		}
	}
}
