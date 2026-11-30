package mathutil

import (
	"math"

	"gonum.org/v1/gonum/mat"
)

// CholeskyEps returns a lower-triangular L with L Lᵀ ≈ a for a matrix that is
// positive definite only approximately. It is a port of Stone Soup's
// cholesky_eps: any pivot that would not exceed eps = spacing(max diagonal) is
// replaced by eps, so the factorisation always succeeds. Use it as a fallback
// after mat.Cholesky has failed, never as the first choice.
func CholeskyEps(a mat.Symmetric) *mat.TriDense {
	n := a.SymmetricDim()
	maxDiag := math.Inf(-1)
	for i := 0; i < n; i++ {
		maxDiag = math.Max(maxDiag, a.At(i, i))
	}
	eps := math.Nextafter(maxDiag, math.Inf(1)) - maxDiag // np.spacing

	l := mat.NewTriDense(n, mat.Lower, nil)
	for i := 0; i < n; i++ {
		for j := 0; j < i; j++ {
			var dot float64
			for k := 0; k < j; k++ {
				dot += l.At(i, k) * l.At(j, k)
			}
			l.SetTri(i, j, (a.At(i, j)-dot)/l.At(j, j))
		}
		var dot float64
		for k := 0; k < i; k++ {
			dot += l.At(i, k) * l.At(i, k)
		}
		if val := a.At(i, i) - dot; val > eps {
			l.SetTri(i, i, math.Sqrt(val))
		} else {
			l.SetTri(i, i, math.Sqrt(eps))
		}
	}
	return l
}
