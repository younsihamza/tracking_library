package filter

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// ParticleState is a particle filter's estimate: a cloud of N possible states
// with a weight for each, together standing for any distribution, however
// non-Gaussian: a ring, two separate lumps, a long banana. Weights are kept as
// natural logarithms, normalised so that they sum to 1 after exponentiation.
type ParticleState struct {
	Particles  []*mat.VecDense
	LogWeights []float64
	Time       time.Time
}

// NewParticleState validates particles (at least one, all the same dimension,
// finite) and log weights (one per particle, no NaN; nil means equal weights)
// and returns a state owning copies, with the weights normalised.
func NewParticleState(particles []*mat.VecDense, logWeights []float64, t time.Time) (ParticleState, error) {
	n := len(particles)
	if n == 0 {
		return ParticleState{}, errors.New("filter: a particle state needs at least one particle")
	}
	if logWeights != nil && len(logWeights) != n {
		return ParticleState{}, fmt.Errorf("filter: %d particles but %d weights", n, len(logWeights))
	}
	dim := particles[0].Len()
	out := ParticleState{Particles: make([]*mat.VecDense, n), LogWeights: make([]float64, n), Time: t}
	for i, p := range particles {
		if p == nil || p.Len() != dim || dim == 0 {
			return ParticleState{}, fmt.Errorf("filter: particle %d does not have dimension %d", i, dim)
		}
		for k := 0; k < dim; k++ {
			if v := p.AtVec(k); math.IsNaN(v) || math.IsInf(v, 0) {
				return ParticleState{}, fmt.Errorf("filter: particle %d component %d is not finite", i, k)
			}
		}
		out.Particles[i] = mat.VecDenseCopyOf(p)
		if logWeights != nil {
			if math.IsNaN(logWeights[i]) || math.IsInf(logWeights[i], 1) {
				return ParticleState{}, fmt.Errorf("filter: log weight %d is %v", i, logWeights[i])
			}
			out.LogWeights[i] = logWeights[i]
		}
	}
	if err := normaliseLog(out.LogWeights); err != nil {
		return ParticleState{}, err
	}
	return out, nil
}

// normaliseLog subtracts log Σ exp from the weights in place.
func normaliseLog(lw []float64) error {
	mx := math.Inf(-1)
	for _, w := range lw {
		mx = math.Max(mx, w)
	}
	if math.IsInf(mx, -1) {
		return errors.New("filter: every particle has zero weight")
	}
	var sum float64
	for _, w := range lw {
		sum += math.Exp(w - mx)
	}
	norm := mx + math.Log(sum)
	for i := range lw {
		lw[i] -= norm
	}
	return nil
}

// SampleGaussian returns n particles drawn from the Gaussian g, with equal
// weights, the usual way to start a particle filter from a prior. A covariance
// that is only approximately positive definite is handled as in Stone Soup's
// cholesky_eps.
func SampleGaussian(g state.GaussianState, n int, rng *rand.Rand) (ParticleState, error) {
	if n < 1 {
		return ParticleState{}, fmt.Errorf("filter: need at least one particle, got %d", n)
	}
	if rng == nil {
		return ParticleState{}, errors.New("filter: nil random generator")
	}
	dim := g.NDim()
	l := choleskyLower(g.Covar)
	particles := make([]*mat.VecDense, n)
	for i := range particles {
		particles[i] = gaussianDraw(g.Mean, l, rng, dim)
	}
	return NewParticleState(particles, nil, g.Time)
}

// choleskyLower returns L with L Lᵀ = a, falling back to the eps-regularised
// factorisation for a covariance that is only positive semi-definite.
func choleskyLower(a mat.Symmetric) *mat.TriDense {
	var chol mat.Cholesky
	if chol.Factorize(a) {
		var l mat.TriDense
		chol.LTo(&l)
		return &l
	}
	return mathutil.CholeskyEps(a)
}

// gaussianDraw returns mean + L·g for g a vector of standard normals.
func gaussianDraw(mean mat.Vector, l *mat.TriDense, rng *rand.Rand, dim int) *mat.VecDense {
	g := mat.NewVecDense(dim, nil)
	for k := 0; k < dim; k++ {
		g.SetVec(k, rng.NormFloat64())
	}
	out := mat.NewVecDense(dim, nil)
	out.MulVec(l, g)
	out.AddVec(out, mean)
	return out
}

// N is the number of particles.
func (s ParticleState) N() int { return len(s.Particles) }

// ESS is Kish's effective sample size, 1 / Σ wᵢ²: N when the weights are equal,
// 1 when one particle carries everything. It measures how many equally
// weighted particles the cloud is worth, and falls as the weights degenerate.
func (s ParticleState) ESS() float64 {
	var sumSq float64
	for _, lw := range s.LogWeights {
		sumSq += math.Exp(2 * lw)
	}
	return 1 / sumSq
}

// Estimate is the weighted mean and covariance of the cloud, the Gaussian with
// the same first two moments. For a distribution that is not Gaussian this
// discards the shape; use the particles themselves for that.
func (s ParticleState) Estimate() state.GaussianState {
	dim := s.Particles[0].Len()
	mean := mat.NewVecDense(dim, nil)
	for i, p := range s.Particles {
		mean.AddScaledVec(mean, math.Exp(s.LogWeights[i]), p)
	}
	cov := mat.NewSymDense(dim, nil)
	d := mat.NewVecDense(dim, nil)
	for i, p := range s.Particles {
		d.SubVec(p, mean)
		cov.SymRankOne(cov, math.Exp(s.LogWeights[i]), d)
	}
	return state.GaussianState{Mean: mean, Covar: cov, Time: s.Time}
}

// ParticlePredictor moves every particle through the transition model with a
// draw of its process noise: x' = f(x) + w, w ~ N(0, Q(dt)). It samples, so it
// needs a random generator; give each filter its own and seed it to make runs
// reproducible. It is not safe for concurrent use.
type ParticlePredictor struct {
	transition models.TransitionModel
	rng        *rand.Rand
}

// NewParticlePredictor returns a predictor for tm that draws from rng.
func NewParticlePredictor(tm models.TransitionModel, rng *rand.Rand) (*ParticlePredictor, error) {
	if tm == nil {
		return nil, errors.New("filter: nil transition model")
	}
	if rng == nil {
		return nil, errors.New("filter: nil random generator")
	}
	return &ParticlePredictor{transition: tm, rng: rng}, nil
}

// Predict propagates the cloud to time t. The weights are unchanged. It never
// modifies prior.
func (p *ParticlePredictor) Predict(prior ParticleState, t time.Time) ParticleState {
	dt := t.Sub(prior.Time)
	q := p.transition.Covar(dt)
	l := choleskyLower(q)
	dim := p.transition.NDim()
	out := ParticleState{
		Particles:  make([]*mat.VecDense, len(prior.Particles)),
		LogWeights: append([]float64(nil), prior.LogWeights...),
		Time:       t,
	}
	for i, x := range prior.Particles {
		out.Particles[i] = gaussianDraw(p.transition.Function(x, dt), l, p.rng, dim)
	}
	return out
}

// Resampler chooses which particles survive when the weights have degenerated.
type Resampler interface {
	// Resample draws len(weights) indices into the particles, so that particle i
	// is picked about len(weights)·weights[i] times. weights are normalised and
	// non-negative.
	Resample(weights []float64, rng *rand.Rand) []int
}

// SystematicResampler draws one random offset and then takes N equally spaced
// points through the cumulative weights. It is cheap, has less variance than
// drawing each particle independently (particle i is picked ⌊Nwᵢ⌋ or ⌈Nwᵢ⌉
// times), and is the usual choice. As in Stone Soup, the particles are put in
// order of increasing weight first.
type SystematicResampler struct{}

// Resample implements Resampler.
func (SystematicResampler) Resample(weights []float64, rng *rand.Rand) []int {
	return systematicIndices(weights, rng.Float64()/float64(len(weights)))
}

// systematicIndices is systematic resampling with the offset u in [0, 1/N).
func systematicIndices(weights []float64, u float64) []int {
	n := len(weights)
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return weights[order[a]] < weights[order[b]] })
	cdf := make([]float64, n)
	var run float64
	for k, i := range order {
		run += weights[i]
		cdf[k] = run
	}
	out := make([]int, n)
	for j := 0; j < n; j++ {
		v := u + float64(j)/float64(n)
		k := sort.SearchFloat64s(cdf, v) // first k with cdf[k] ≥ v
		if k >= n {
			k = n - 1 // rounding at the very end of the cumulative sum
		}
		out[j] = order[k]
	}
	return out
}

// MultinomialResampler draws each survivor independently with probability equal
// to its weight. Simple, but noisier than SystematicResampler.
type MultinomialResampler struct{}

// Resample implements Resampler.
func (MultinomialResampler) Resample(weights []float64, rng *rand.Rand) []int {
	n := len(weights)
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return weights[order[a]] < weights[order[b]] })
	cdf := make([]float64, n)
	var run float64
	for k, i := range order {
		run += weights[i]
		cdf[k] = run
	}
	out := make([]int, n)
	for j := range out {
		k := sort.SearchFloat64s(cdf, rng.Float64())
		if k >= n {
			k = n - 1
		}
		out[j] = order[k]
	}
	return out
}

// ParticleUpdaterConfig assembles a ParticleUpdater.
type ParticleUpdaterConfig struct {
	// Model is the measurement model for detections that carry none of their own.
	// Its covariance gives the Gaussian measurement noise unless LogLikelihood is
	// set.
	Model models.MeasurementModel
	// Resampler is used when the effective sample size falls too low.
	Resampler Resampler
	// ESSFraction is the threshold, as a fraction of N, below which the particles
	// are resampled: 0.5 is the usual choice, 1 resamples every update. In (0, 1].
	ESSFraction float64
	// Rng drives the resampler.
	Rng *rand.Rand
	// LogLikelihood, if set, replaces the Gaussian measurement noise: it returns
	// ln p(z | x) for a particle x, up to a constant that is the same for every
	// particle. Use it for noise that is not Gaussian (heavy tails, outliers, a
	// bounded error). The detection's own measurement model is still available
	// through det.Model.
	LogLikelihood func(det state.Detection, x mat.Vector) float64
}

// ParticleUpdater weighs each particle by the likelihood of the detection and
// resamples when too few particles carry the weight.
type ParticleUpdater struct {
	cfg ParticleUpdaterConfig
}

// NewParticleUpdater validates cfg. There are no defaults for the resampling
// policy: choose it.
func NewParticleUpdater(cfg ParticleUpdaterConfig) (*ParticleUpdater, error) {
	switch {
	case cfg.Model == nil && cfg.LogLikelihood == nil:
		return nil, errors.New("filter: a particle updater needs a measurement model or a LogLikelihood")
	case cfg.Resampler == nil:
		return nil, errors.New("filter: nil resampler")
	case !(cfg.ESSFraction > 0 && cfg.ESSFraction <= 1):
		return nil, fmt.Errorf("filter: ESSFraction must be in (0, 1], got %v", cfg.ESSFraction)
	case cfg.Rng == nil:
		return nil, errors.New("filter: nil random generator")
	}
	return &ParticleUpdater{cfg: cfg}, nil
}

// Update multiplies every particle's weight by the likelihood of det,
// normalises, and, if the effective sample size has fallen below the threshold,
// resamples (the survivors then have equal weights). It returns an error,
// leaving pred untouched, if the detection is impossible for every particle or
// does not match the model.
func (u *ParticleUpdater) Update(pred ParticleState, det state.Detection) (ParticleState, error) {
	logL, err := u.logLikelihoods(pred, det)
	if err != nil {
		return ParticleState{}, err
	}
	out := ParticleState{Particles: pred.Particles, LogWeights: make([]float64, len(pred.LogWeights)), Time: pred.Time}
	for i := range logL {
		out.LogWeights[i] = pred.LogWeights[i] + logL[i]
	}
	if err := normaliseLog(out.LogWeights); err != nil {
		return ParticleState{}, errors.New("filter: the detection is impossible for every particle (particle degeneracy)")
	}
	if out.ESS() < u.cfg.ESSFraction*float64(out.N()) {
		w := make([]float64, out.N())
		for i, lw := range out.LogWeights {
			w[i] = math.Exp(lw)
		}
		idx := u.cfg.Resampler.Resample(w, u.cfg.Rng)
		resampled := ParticleState{Particles: make([]*mat.VecDense, len(idx)), LogWeights: make([]float64, len(idx)), Time: out.Time}
		for k, i := range idx {
			resampled.Particles[k] = out.Particles[i]
			resampled.LogWeights[k] = -math.Log(float64(len(idx)))
		}
		return resampled, nil
	}
	return out, nil
}

// logLikelihoods returns ln p(z | xᵢ) for every particle.
func (u *ParticleUpdater) logLikelihoods(pred ParticleState, det state.Detection) ([]float64, error) {
	out := make([]float64, pred.N())
	if u.cfg.LogLikelihood != nil {
		for i, x := range pred.Particles {
			out[i] = u.cfg.LogLikelihood(det, x)
			if math.IsNaN(out[i]) {
				return nil, fmt.Errorf("filter: LogLikelihood returned NaN for particle %d", i)
			}
		}
		return out, nil
	}
	model := det.Model
	if model == nil {
		model = u.cfg.Model
	}
	if det.Z == nil || det.Z.Len() != model.NDimMeas() {
		return nil, errors.New("filter: detection does not match the measurement model")
	}
	var chol mat.Cholesky
	if !chol.Factorize(model.Covar()) {
		return nil, errors.New("filter: measurement covariance is not positive definite")
	}
	norm := -0.5 * (float64(det.Z.Len())*math.Log(2*math.Pi) + chol.LogDet())
	var sol mat.VecDense
	for i, x := range pred.Particles {
		nu := model.Residual(det.Z, model.Function(x))
		if err := chol.SolveVecTo(&sol, nu); err != nil {
			return nil, err
		}
		out[i] = norm - 0.5*mat.Dot(nu, &sol)
		if math.IsNaN(out[i]) {
			return nil, fmt.Errorf("filter: the likelihood of particle %d is not a number", i)
		}
	}
	return out, nil
}
