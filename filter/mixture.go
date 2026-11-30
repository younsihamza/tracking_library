package filter

import (
	"errors"
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/state"
)

// ReduceMixture collapses a weighted mixture of Gaussians into the single
// Gaussian with the same mean and covariance (moment matching):
//
//	μ = Σ wᵢ μᵢ        P = Σ wᵢ (Pᵢ + (μᵢ−μ)(μᵢ−μ)ᵀ)
//
// Weights must be finite and non-negative with a positive sum; they are
// normalised, so they need not add up to 1. The result carries the time of the
// first state. It is how the PDA and JPDA filters turn "the track might have
// been updated with any of these detections" into one estimate.
//
// The components' state vectors are averaged as plain vectors, so this is not
// meant for states with angular components.
func ReduceMixture(states []state.GaussianState, weights []float64) (state.GaussianState, error) {
	if len(states) == 0 {
		return state.GaussianState{}, errors.New("filter: empty mixture")
	}
	if len(weights) != len(states) {
		return state.GaussianState{}, fmt.Errorf("filter: %d states but %d weights", len(states), len(weights))
	}
	n := states[0].NDim()
	var total float64
	for i, w := range weights {
		if math.IsNaN(w) || math.IsInf(w, 0) || w < 0 {
			return state.GaussianState{}, fmt.Errorf("filter: weight %d is %v", i, w)
		}
		if states[i].NDim() != n {
			return state.GaussianState{}, fmt.Errorf("filter: component %d has dimension %d, want %d", i, states[i].NDim(), n)
		}
		total += w
	}
	if !(total > 0) || math.IsInf(total, 0) {
		return state.GaussianState{}, errors.New("filter: weights must have a positive, finite sum")
	}

	mean := mat.NewVecDense(n, nil)
	for i, s := range states {
		mean.AddScaledVec(mean, weights[i]/total, s.Mean)
	}
	covar := mat.NewSymDense(n, nil)
	diff := mat.NewVecDense(n, nil)
	for i, s := range states {
		w := weights[i] / total
		covar.AddSym(covar, scaledSym(s.Covar, w))
		diff.SubVec(s.Mean, mean)
		covar.SymRankOne(covar, w, diff)
	}
	return state.GaussianState{Mean: mean, Covar: covar, Time: states[0].Time}, nil
}

// scaledSym returns w·a as a new matrix.
func scaledSym(a *mat.SymDense, w float64) *mat.SymDense {
	out := mat.NewSymDense(a.SymmetricDim(), nil)
	out.ScaleSym(w, a)
	return out
}
