// Package mathutil holds small matrix helpers shared across the library.
package mathutil

import "gonum.org/v1/gonum/mat"

// Symmetrize returns (A + Aᵀ)/2 as a new SymDense. A must be square. Use it to
// turn a general covariance computed with Dense arithmetic back into a
// symmetric type, discarding round-off asymmetry.
func Symmetrize(a mat.Matrix) *mat.SymDense {
	n, c := a.Dims()
	if n != c {
		panic("mathutil: Symmetrize of non-square matrix")
	}
	s := mat.NewSymDense(n, nil)
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			s.SetSym(i, j, 0.5*(a.At(i, j)+a.At(j, i)))
		}
	}
	return s
}

// Eye returns the n×n identity matrix.
func Eye(n int) *mat.Dense {
	d := mat.NewDense(n, n, nil)
	for i := 0; i < n; i++ {
		d.Set(i, i, 1)
	}
	return d
}

// CopySym returns a SymDense copy of any symmetric matrix.
func CopySym(s mat.Symmetric) *mat.SymDense {
	n := s.SymmetricDim()
	out := mat.NewSymDense(n, nil)
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			out.SetSym(i, j, s.At(i, j))
		}
	}
	return out
}
