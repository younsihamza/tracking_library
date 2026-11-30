package filter_test

import (
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/state"
)

func gs(t *testing.T, mean []float64, covar []float64) state.GaussianState {
	t.Helper()
	s, err := state.NewGaussianState(mat.NewVecDense(len(mean), mean), mat.NewSymDense(len(mean), covar),
		time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// N(0,1) and N(2,1) with equal weight: mean 1, variance 1 + (±1)² = 2.
func TestReduceMixtureKnownValue(t *testing.T) {
	got, err := filter.ReduceMixture([]state.GaussianState{gs(t, []float64{0}, []float64{1}), gs(t, []float64{2}, []float64{1})}, []float64{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got.Mean.AtVec(0)-1) > 1e-15 || math.Abs(got.Covar.At(0, 0)-2) > 1e-15 {
		t.Errorf("mean %v, variance %v; want 1 and 2", got.Mean.AtVec(0), got.Covar.At(0, 0))
	}
}

func TestReduceMixtureOfOneIsItself(t *testing.T) {
	s := gs(t, []float64{1, -2}, []float64{2, 0.5, 0.5, 1})
	got, err := filter.ReduceMixture([]state.GaussianState{s}, []float64{0.37})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		if got.Mean.AtVec(i) != s.Mean.AtVec(i) {
			t.Errorf("mean[%d] = %v", i, got.Mean.AtVec(i))
		}
		for j := 0; j < 2; j++ {
			if math.Abs(got.Covar.At(i, j)-s.Covar.At(i, j)) > 1e-15 {
				t.Errorf("covar[%d][%d] = %v, want %v", i, j, got.Covar.At(i, j), s.Covar.At(i, j))
			}
		}
	}
	if !got.Time.Equal(s.Time) {
		t.Error("time not carried over")
	}
}

// The reduced Gaussian must have the mixture's own first and second moments:
// compare with moments computed from the definition, E[x] and E[xxᵀ] − μμᵀ,
// and check the weights need not be normalised and that inputs are untouched.
func TestReduceMixtureMatchesMixtureMoments(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for trial := 0; trial < 300; trial++ {
		n, k := 1+rng.IntN(4), 1+rng.IntN(5)
		var comps []state.GaussianState
		var raw []float64
		for c := 0; c < k; c++ {
			mean := make([]float64, n)
			for i := range mean {
				mean[i] = rng.NormFloat64() * 3
			}
			a := mat.NewDense(n, n, nil)
			for i := 0; i < n; i++ {
				for j := 0; j < n; j++ {
					a.Set(i, j, rng.NormFloat64())
				}
			}
			var cov mat.SymDense
			cov.SymOuterK(1, a)
			for i := 0; i < n; i++ {
				cov.SetSym(i, i, cov.At(i, i)+0.1)
			}
			comps = append(comps, gs(t, mean, flattenSym(&cov)))
			raw = append(raw, rng.Float64()*10)
		}
		var sum float64
		for _, w := range raw {
			sum += w
		}
		before := comps[0].Clone()

		got, err := filter.ReduceMixture(comps, raw)
		if err != nil {
			t.Fatal(err)
		}
		mu := make([]float64, n)
		for c, s := range comps {
			for i := 0; i < n; i++ {
				mu[i] += raw[c] / sum * s.Mean.AtVec(i)
			}
		}
		for i := 0; i < n; i++ {
			if math.Abs(got.Mean.AtVec(i)-mu[i]) > 1e-12 {
				t.Fatalf("trial %d: mean[%d] = %v, want %v", trial, i, got.Mean.AtVec(i), mu[i])
			}
			for j := 0; j < n; j++ {
				// E[xxᵀ] − μμᵀ with E[xxᵀ] = Σ w (P + m mᵀ)
				var e float64
				for c, s := range comps {
					e += raw[c] / sum * (s.Covar.At(i, j) + s.Mean.AtVec(i)*s.Mean.AtVec(j))
				}
				if want := e - mu[i]*mu[j]; math.Abs(got.Covar.At(i, j)-want) > 1e-10 {
					t.Fatalf("trial %d: covar[%d][%d] = %v, want %v", trial, i, j, got.Covar.At(i, j), want)
				}
			}
		}
		for i := 0; i < n; i++ {
			if comps[0].Mean.AtVec(i) != before.Mean.AtVec(i) {
				t.Fatal("input mean modified")
			}
		}
		if !positiveDefinite(got.Covar) {
			t.Fatalf("trial %d: reduced covariance is not positive definite", trial)
		}
	}
}

func flattenSym(s *mat.SymDense) []float64 {
	n := s.SymmetricDim()
	out := make([]float64, 0, n*n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			out = append(out, s.At(i, j))
		}
	}
	return out
}

func positiveDefinite(s *mat.SymDense) bool {
	var c mat.Cholesky
	return c.Factorize(s)
}

func TestReduceMixtureValidation(t *testing.T) {
	a, b := gs(t, []float64{0}, []float64{1}), gs(t, []float64{0, 0}, []float64{1, 0, 0, 1})
	for name, c := range map[string]struct {
		s []state.GaussianState
		w []float64
	}{
		"empty":           {nil, nil},
		"length mismatch": {[]state.GaussianState{a}, []float64{1, 1}},
		"negative":        {[]state.GaussianState{a, a}, []float64{1, -1}},
		"NaN":             {[]state.GaussianState{a, a}, []float64{1, math.NaN()}},
		"infinite":        {[]state.GaussianState{a, a}, []float64{1, math.Inf(1)}},
		"all zero":        {[]state.GaussianState{a, a}, []float64{0, 0}},
		"dimension":       {[]state.GaussianState{a, b}, []float64{1, 1}},
	} {
		if _, err := filter.ReduceMixture(c.s, c.w); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	// A zero weight next to a positive one is fine and leaves the other component.
	got, err := filter.ReduceMixture([]state.GaussianState{a, gs(t, []float64{5}, []float64{9})}, []float64{0, 2})
	if err != nil || got.Mean.AtVec(0) != 5 || math.Abs(got.Covar.At(0, 0)-9) > 1e-15 {
		t.Errorf("zero-weight component: %v, %v", got, err)
	}
}
