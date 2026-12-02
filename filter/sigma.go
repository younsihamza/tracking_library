package filter

import (
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
)

// UKFParams are the parameters of the scaled unscented transform (Merwe).
// There are deliberately no defaults: Stone Soup's own defaults are
// alpha=0.5, beta=2 and kappa=3−n, where the last depends on the state
// dimension, so relying on them silently is a source of mismatches. Set all
// three explicitly.
type UKFParams struct {
	Alpha float64 // spread of the sigma points around the mean, in (0, 1]
	Beta  float64 // prior knowledge of the distribution; 2 is optimal for Gaussians
	Kappa float64 // secondary scaling
}

// validate checks the parameters against a state dimension n. The scaling
// c = n + λ = α²(n+κ) must be positive for the sigma point spread to be real.
func (p UKFParams) validate(n int) error {
	for _, v := range [...]struct {
		name string
		val  float64
	}{{"alpha", p.Alpha}, {"beta", p.Beta}, {"kappa", p.Kappa}} {
		if math.IsNaN(v.val) || math.IsInf(v.val, 0) {
			return fmt.Errorf("filter: UKF %s must be finite, got %v", v.name, v.val)
		}
	}
	if p.Alpha <= 0 {
		return fmt.Errorf("filter: UKF alpha must be positive, got %v", p.Alpha)
	}
	if c := p.Alpha * p.Alpha * (float64(n) + p.Kappa); c <= 0 {
		return fmt.Errorf("filter: UKF alpha²(n+kappa) must be positive for n=%d, got %v", n, c)
	}
	return nil
}

// sigmaSet is a set of 2n+1 sigma points with their weights. The points are
// stored one after another: point i occupies pts[i*n : (i+1)*n], and point 0
// is the mean.
type sigmaSet struct {
	n   int
	pts []float64
	wm  []float64 // mean weights
	wc  []float64 // covariance weights
}

// point returns sigma point i as a vector that shares the set's storage. The
// models only read their input, as they must since the predictors hand them the
// prior mean itself.
func (s sigmaSet) point(i int) *mat.VecDense {
	return mat.NewVecDense(s.n, s.pts[i*s.n:(i+1)*s.n:(i+1)*s.n])
}

// at returns component r of sigma point i.
func (s sigmaSet) at(r, i int) float64 { return s.pts[i*s.n+r] }

// sigmaPoints draws Merwe scaled sigma points from N(mean, covar):
//
//	λ = α²(n+κ) − n,  c = n + λ,  L Lᵀ = P
//	χ₀ = x,  χᵢ = x + √c L[:,i],  χᵢ₊ₙ = x − √c L[:,i]
//	Wm₀ = λ/c,  Wc₀ = Wm₀ + (1 − α² + β),  Wmᵢ = Wcᵢ = 1/(2c)
//
// If covar is not numerically positive definite it falls back to Stone Soup's
// eps-clipped Cholesky instead of failing. p must already be validated for
// this dimension.
func sigmaPoints(mean *mat.VecDense, covar *mat.SymDense, p UKFParams) sigmaSet {
	n := mean.Len()
	nf := float64(n)
	a2 := p.Alpha * p.Alpha
	lambda := a2*(nf+p.Kappa) - nf
	c := nf + lambda

	var l mat.Matrix
	var chol mat.Cholesky
	if chol.Factorize(covar) {
		var lt mat.TriDense
		chol.LTo(&lt)
		l = &lt
	} else {
		l = mathutil.CholeskyEps(covar)
	}

	scale := math.Sqrt(c)
	nPts := 2*n + 1
	store := make([]float64, nPts*n+2*nPts) // the points, then Wm, then Wc
	pts := store[:nPts*n]
	for r := 0; r < n; r++ {
		pts[r] = mean.AtVec(r)
	}
	for i := 0; i < n; i++ {
		for r := 0; r < n; r++ {
			d := scale * l.At(r, i)
			pts[(1+i)*n+r] = mean.AtVec(r) + d
			pts[(1+n+i)*n+r] = mean.AtVec(r) - d
		}
	}

	wm := store[nPts*n : nPts*n+nPts]
	wc := store[nPts*n+nPts:]
	for i := range wm {
		wm[i] = 0.5 / c
		wc[i] = 0.5 / c
	}
	wm[0] = lambda / c
	wc[0] = lambda/c + (1 - a2 + p.Beta)
	return sigmaSet{n: n, pts: pts, wm: wm, wc: wc}
}

// weightedMean returns Σ wᵢ vᵢ / Σ wᵢ, as numpy.average does.
func weightedMean(values []float64, w []float64) float64 {
	var s, ws float64
	for i, v := range values {
		s += w[i] * v
		ws += w[i]
	}
	return s / ws
}
