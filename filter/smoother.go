package filter

import (
	"errors"
	"fmt"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// RTSSmoother is the Rauch–Tung–Striebel fixed-interval smoother: it revisits a
// finished track from the end and improves every estimate with the information
// that arrived after it. A filter's estimate at time k uses measurements up to
// k; the smoothed estimate uses all of them, so it is at least as certain and,
// for a correct model, more accurate. It is for offline use (reprocessing a
// recorded track), not for live tracking, where the future is not available.
//
// Given the filtered estimates (x_k, P_k), the smoother runs backwards from the
// last one:
//
//	x⁻ = f(x_k),  P⁻ = F P_k Fᵀ + Q          (the prediction to time k+1)
//	C  = P_k Fᵀ (P⁻)⁻¹
//	xˢ_k = x_k + C (xˢ_{k+1} − x⁻)
//	Pˢ_k = P_k + C (Pˢ_{k+1} − P⁻) Cᵀ
//
// with xˢ at the last time equal to the filtered estimate. The prediction is
// recomputed from the transition model, so it must be the model the filter
// used; with the Jacobian at x_k as F this is the extended smoother, which is
// what Stone Soup calls ExtendedKalmanSmoother and, for linear models,
// KalmanSmoother.
type RTSSmoother struct {
	transition models.TransitionModel
}

// NewRTSSmoother returns a smoother for tracks filtered with tm.
func NewRTSSmoother(tm models.TransitionModel) (*RTSSmoother, error) {
	if tm == nil {
		return nil, errors.New("filter: nil transition model")
	}
	return &RTSSmoother{transition: tm}, nil
}

// Smooth returns the smoothed estimates for states, which must be the filter's
// estimates for consecutive times, oldest first (an update, or a prediction
// where the target went undetected). Several estimates may share a time, as
// when one time step is processed once per sensor: a zero step is the identity
// prediction and the smoother handles it as such. The input is not modified.
//
// It returns an error for an empty input, mismatched dimensions, times that go
// backwards, or a predicted covariance that is not positive definite (which
// happens if the track was filtered with a different model).
func (s *RTSSmoother) Smooth(states []state.GaussianState) ([]state.GaussianState, error) {
	n := len(states)
	if n == 0 {
		return nil, errors.New("filter: nothing to smooth")
	}
	dim := s.transition.NDim()
	for i, st := range states {
		if st.Mean == nil || st.Covar == nil || st.NDim() != dim {
			return nil, fmt.Errorf("filter: state %d does not have the transition model's dimension %d", i, dim)
		}
		if i > 0 && st.Time.Before(states[i-1].Time) {
			return nil, fmt.Errorf("filter: state %d is earlier than state %d", i, i-1)
		}
	}

	out := make([]state.GaussianState, n)
	out[n-1] = states[n-1].Clone()
	for k := n - 2; k >= 0; k-- {
		cur, next := states[k], out[k+1]
		pred := linearisedPredict(s.transition, cur, states[k+1].Time)
		f := s.transition.Jacobian(cur.Mean, states[k+1].Time.Sub(cur.Time))

		// C = P Fᵀ (P⁻)⁻¹, computed as the transpose of (P⁻)⁻¹ (F P) by a Cholesky
		// solve, never by inverting.
		var chol mat.Cholesky
		if !chol.Factorize(pred.Covar) {
			return nil, fmt.Errorf("filter: predicted covariance at step %d is not positive definite; was the track filtered with this model?", k+1)
		}
		var fp, x mat.Dense
		fp.Mul(f, cur.Covar)
		if err := chol.SolveTo(&x, &fp); err != nil {
			return nil, fmt.Errorf("filter: smoothing gain at step %d: %w", k, err)
		}
		c := x.T()

		var dx mat.VecDense
		dx.SubVec(next.Mean, pred.Mean)
		var corr mat.VecDense
		corr.MulVec(c, &dx)
		mean := mat.NewVecDense(dim, nil)
		mean.AddVec(cur.Mean, &corr)

		var dp, cdp, cdpc mat.Dense
		dp.Sub(next.Covar, pred.Covar)
		cdp.Mul(c, &dp)
		cdpc.Mul(&cdp, c.T())
		cdpc.Add(&cdpc, cur.Covar)
		out[k] = state.GaussianState{Mean: mean, Covar: mathutil.Symmetrize(&cdpc), Time: cur.Time}
	}
	return out, nil
}

// SmoothTrack smooths the estimates a track currently holds. If the track's
// history was trimmed (Track.MaxHistory), only the retained part is smoothed.
func (s *RTSSmoother) SmoothTrack(tr *state.Track) ([]state.GaussianState, error) {
	if tr == nil {
		return nil, errors.New("filter: nil track")
	}
	return s.Smooth(tr.States)
}
