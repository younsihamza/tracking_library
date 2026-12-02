package filter

import (
	"errors"
	"fmt"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// Mode is one hypothesis about how the target moves: a predictor built on one
// motion model and the updater that goes with it. In an IMM, modes typically
// differ in their transition model (constant velocity, a turn to the left, a
// turn to the right, …) and share a sensor.
type Mode struct {
	Predictor Predictor
	Updater   Updater
}

// IMM is the Interacting Multiple Model filter. A target that changes how it
// moves (flies straight, then turns) is badly served by a single motion model:
// one tuned for straight flight lags in the turn, one with enough process noise
// to follow the turn is noisy the rest of the time. An IMM runs one Kalman-type
// filter per mode in parallel and weighs them by how well each explains the
// measurements, with a Markov chain describing how likely the target is to
// switch from one mode to another between steps.
//
// One cycle, for modes j with probabilities μ and switching matrix π
// (π[i][j] is the probability of going from mode i to mode j in one step):
//
//	Predict:  c̄ⱼ = Σᵢ πᵢⱼ μᵢ                       the predicted mode probabilities
//	          ωᵢⱼ = πᵢⱼ μᵢ / c̄ⱼ,  x⁰ⱼ, P⁰ⱼ = the ω-weighted mixture of the
//	          modes' estimates (the "interaction"), then each mode predicts
//	          from its own mixed estimate
//	Update:   each mode updates with the measurement, its likelihood Λⱼ = N(νⱼ; 0, Sⱼ)
//	          μⱼ = c̄ⱼ Λⱼ / Σₖ c̄ₖ Λₖ
//
// and the overall estimate is the μ-weighted mixture of the modes' estimates
// (IMMState.Combined). Likelihoods are computed in log space.
//
// All modes must share one state space, with the same state dimension. To mix
// models of different dimension (constant velocity and constant acceleration,
// say), express them in the larger state, for example by giving the
// constant-velocity mode an acceleration that is kept at zero by a tiny noise.
//
// IMM has no state of its own; every method takes the IMMState and returns a
// new one, so a track's history can be kept and nothing is modified in place.
type IMM struct {
	modes      []Mode
	transition [][]float64
}

// NewIMM validates and returns an IMM. switching must be M×M for M modes, with
// entries in [0, 1] and every row summing to 1 (π[i][j] is the probability of
// moving from mode i to mode j in one step).
func NewIMM(modes []Mode, switching [][]float64) (*IMM, error) {
	m := len(modes)
	if m == 0 {
		return nil, errors.New("filter: an IMM needs at least one mode")
	}
	for i, md := range modes {
		if md.Predictor == nil || md.Updater == nil {
			return nil, fmt.Errorf("filter: mode %d has a nil predictor or updater", i)
		}
	}
	if len(switching) != m {
		return nil, fmt.Errorf("filter: switching matrix has %d rows for %d modes", len(switching), m)
	}
	sw := make([][]float64, m)
	for i, row := range switching {
		if len(row) != m {
			return nil, fmt.Errorf("filter: switching matrix row %d has %d entries for %d modes", i, len(row), m)
		}
		var sum float64
		for j, p := range row {
			if math.IsNaN(p) || p < 0 || p > 1 {
				return nil, fmt.Errorf("filter: switching probability [%d][%d] = %v is not in [0, 1]", i, j, p)
			}
			sum += p
		}
		if math.Abs(sum-1) > 1e-9 {
			return nil, fmt.Errorf("filter: switching matrix row %d sums to %v, want 1", i, sum)
		}
		sw[i] = append([]float64(nil), row...)
	}
	return &IMM{modes: append([]Mode(nil), modes...), transition: sw}, nil
}

// NModes is the number of modes.
func (m *IMM) NModes() int { return len(m.modes) }

// IMMState is an IMM's estimate: one Gaussian per mode and the probability of
// each mode. After Predict the probabilities are the predicted ones (the
// probabilities a coasting target has, if no measurement arrives); after
// Update they are the posterior ones.
type IMMState struct {
	Modes []state.GaussianState
	Probs []float64
}

// NewIMMState validates the per-mode estimates (one per mode, same dimension,
// same time) and the probabilities (finite, non-negative, positive sum), and
// returns an IMMState owning copies, with the probabilities normalised to sum
// to 1. The usual start is the same prior for every mode and equal or
// prior-informed probabilities.
func NewIMMState(modes []state.GaussianState, probs []float64) (IMMState, error) {
	if len(modes) == 0 {
		return IMMState{}, errors.New("filter: an IMM state needs at least one mode")
	}
	if len(probs) != len(modes) {
		return IMMState{}, fmt.Errorf("filter: %d mode estimates but %d probabilities", len(modes), len(probs))
	}
	var sum float64
	for i, p := range probs {
		if math.IsNaN(p) || math.IsInf(p, 0) || p < 0 {
			return IMMState{}, fmt.Errorf("filter: mode probability %d is %v", i, p)
		}
		sum += p
	}
	if !(sum > 0) {
		return IMMState{}, errors.New("filter: mode probabilities must have a positive sum")
	}
	out := IMMState{Modes: make([]state.GaussianState, len(modes)), Probs: make([]float64, len(modes))}
	for i, s := range modes {
		if s.Mean == nil || s.Covar == nil {
			return IMMState{}, fmt.Errorf("filter: mode %d has no estimate", i)
		}
		if s.NDim() != modes[0].NDim() {
			return IMMState{}, fmt.Errorf("filter: mode %d has dimension %d, mode 0 has %d", i, s.NDim(), modes[0].NDim())
		}
		if !s.Time.Equal(modes[0].Time) {
			return IMMState{}, fmt.Errorf("filter: mode %d is at %v, mode 0 at %v", i, s.Time, modes[0].Time)
		}
		out.Modes[i] = s.Clone()
		out.Probs[i] = probs[i] / sum
	}
	return out, nil
}

// Time is the time of the estimate.
func (s IMMState) Time() time.Time { return s.Modes[0].Time }

// Combined is the overall estimate: the probability-weighted mixture of the
// modes' estimates, moment-matched to one Gaussian.
func (s IMMState) Combined() state.GaussianState {
	g, err := ReduceMixture(s.Modes, s.Probs)
	if err != nil {
		panic("filter: invalid IMMState: " + err.Error())
	}
	return g
}

// Predict runs the interaction step and then each mode's prediction to time t,
// from the mode estimates and probabilities of prior (the posterior of the last
// update, or the prediction of the last coast). The returned probabilities are
// the predicted ones, c̄ = μπ. It panics if prior does not have one estimate and
// one probability per mode; build it with NewIMMState.
func (m *IMM) Predict(prior IMMState, t time.Time) IMMState {
	n := len(m.modes)
	if len(prior.Modes) != n || len(prior.Probs) != n {
		panic(fmt.Sprintf("filter: IMM has %d modes but the state has %d estimates and %d probabilities", n, len(prior.Modes), len(prior.Probs)))
	}
	cbar := m.predictedProbs(prior.Probs)
	out := IMMState{Modes: make([]state.GaussianState, n), Probs: cbar}
	w := make([]float64, n)
	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			if cbar[j] > 0 {
				w[i] = m.transition[i][j] * prior.Probs[i] / cbar[j]
			} else {
				w[i] = prior.Probs[i] // an unreachable mode: any mixing will do
			}
		}
		mixed, err := ReduceMixture(prior.Modes, w)
		if err != nil {
			panic("filter: invalid IMMState: " + err.Error())
		}
		out.Modes[j] = m.modes[j].Predictor.Predict(mixed, t)
	}
	return out
}

// predictedProbs returns c̄ⱼ = Σᵢ πᵢⱼ μᵢ.
func (m *IMM) predictedProbs(mu []float64) []float64 {
	n := len(m.modes)
	c := make([]float64, n)
	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			c[j] += m.transition[i][j] * mu[i]
		}
	}
	return c
}

// Update updates every mode with the detection and re-weighs the modes by their
// likelihoods. pred is the result of Predict. It returns an error, changing
// nothing, if any mode's update is refused (innovation covariance not positive
// definite, a detection that does not match the model) or if the detection is
// impossible under every mode.
func (m *IMM) Update(pred IMMState, det state.Detection) (IMMState, error) {
	n := len(m.modes)
	if len(pred.Modes) != n || len(pred.Probs) != n {
		panic(fmt.Sprintf("filter: IMM has %d modes but the state has %d estimates and %d probabilities", n, len(pred.Modes), len(pred.Probs)))
	}
	out := IMMState{Modes: make([]state.GaussianState, n), Probs: make([]float64, n)}
	logW := make([]float64, n)
	maxLog := math.Inf(-1)
	for j, md := range m.modes {
		model := det.Model
		if model == nil {
			model = md.Updater.DefaultModel()
		}
		mp := md.Updater.PredictMeasurement(pred.Modes[j], model)
		ll, err := gaussianLogLikelihood(mp, det, model)
		if err != nil {
			return IMMState{}, fmt.Errorf("filter: mode %d: %w", j, err)
		}
		post, err := md.Updater.Update(pred.Modes[j], det)
		if err != nil {
			return IMMState{}, fmt.Errorf("filter: mode %d: %w", j, err)
		}
		out.Modes[j] = post
		if pred.Probs[j] > 0 {
			logW[j] = math.Log(pred.Probs[j]) + ll
		} else {
			logW[j] = math.Inf(-1)
		}
		maxLog = math.Max(maxLog, logW[j])
	}
	if math.IsInf(maxLog, -1) || math.IsNaN(maxLog) {
		return IMMState{}, errors.New("filter: the measurement has zero likelihood under every mode")
	}
	var total float64
	for j := range logW {
		out.Probs[j] = math.Exp(logW[j] - maxLog)
		total += out.Probs[j]
	}
	for j := range out.Probs {
		out.Probs[j] /= total
	}
	return out, nil
}

// gaussianLogLikelihood is ln N(ν; 0, S) for the innovation ν of det against the
// measurement prediction mp, with angular components wrapped by the model.
func gaussianLogLikelihood(mp state.MeasurementPrediction, det state.Detection, model models.MeasurementModel) (float64, error) {
	if det.Z == nil || det.Z.Len() != mp.Mean.Len() {
		return 0, errors.New("detection does not match the measurement prediction")
	}
	nu := model.Residual(det.Z, mp.Mean)
	for i := 0; i < nu.Len(); i++ {
		if v := nu.AtVec(i); math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, errors.New("non-finite innovation")
		}
	}
	var chol mat.Cholesky
	if !chol.Factorize(mp.Covar) {
		return 0, errors.New("innovation covariance is not positive definite")
	}
	var sol mat.VecDense
	if err := chol.SolveVecTo(&sol, nu); err != nil {
		return 0, err
	}
	return -0.5 * (float64(nu.Len())*math.Log(2*math.Pi) + chol.LogDet() + mat.Dot(nu, &sol)), nil
}
