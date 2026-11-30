package mathutil

import (
	"math"

	"gonum.org/v1/gonum/mat"
)

// Pinv returns the Moore–Penrose pseudo-inverse of a, computed through the SVD
// with numpy's default cutoff: singular values at or below rcond·σmax count as
// zero. Stone Soup uses np.linalg.pinv(…, rcond=1e-15) throughout, so this
// matches it. It returns false if the SVD does not converge.
func Pinv(a mat.Matrix, rcond float64) (*mat.Dense, bool) {
	r, c := a.Dims()
	var svd mat.SVD
	if !svd.Factorize(a, mat.SVDThin) {
		return nil, false
	}
	var u, v mat.Dense
	svd.UTo(&u)
	svd.VTo(&v)
	vals := svd.Values(nil)
	cutoff := rcond * vals[0] // singular values are sorted in decreasing order
	k := len(vals)

	// pinv = V · diag(1/σ) · Uᵀ, with small σ dropped.
	vs := mat.NewDense(c, k, nil)
	for j := 0; j < k; j++ {
		if vals[j] > cutoff && !math.IsInf(vals[j], 0) {
			for i := 0; i < c; i++ {
				vs.Set(i, j, v.At(i, j)/vals[j])
			}
		}
	}
	out := mat.NewDense(c, r, nil)
	out.Mul(vs, u.T())
	return out, true
}
