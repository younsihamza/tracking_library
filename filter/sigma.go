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
	for name, v := range map[string]float64{"alpha": p.Alpha, "beta": p.Beta, "kappa": p.Kappa} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("filter: UKF %s must be finite, got %v", name, v)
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

// sigmaSet is a set of 2n+1 sigma points with their weights.
type sigmaSet struct {
	pts *mat.Dense // n × (2n+1); column 0 is the mean
	wm  []float64  // mean weights
	wc  []float64  // covariance weights
}

func (s sigmaSet) point(i int) *mat.VecDense {
	n, _ := s.pts.Dims()
	return mat.NewVecDense(n, mat.Col(nil, i, s.pts))
}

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
	pts := mat.NewDense(n, 2*n+1, nil)
	for r := 0; r < n; r++ {
		pts.Set(r, 0, mean.AtVec(r))
	}
	for i := 0; i < n; i++ {
		for r := 0; r < n; r++ {
			d := scale * l.At(r, i)
			pts.Set(r, 1+i, mean.AtVec(r)+d)
			pts.Set(r, 1+n+i, mean.AtVec(r)-d)
		}
	}

	wm := make([]float64, 2*n+1)
	wc := make([]float64, 2*n+1)
	for i := range wm {
		wm[i] = 0.5 / c
		wc[i] = 0.5 / c
	}
	wm[0] = lambda / c
	wc[0] = lambda/c + (1 - a2 + p.Beta)
	return sigmaSet{pts: pts, wm: wm, wc: wc}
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
