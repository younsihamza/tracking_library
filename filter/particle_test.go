package filter_test

import (
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

func newRng(a, b uint64) *rand.Rand { return rand.New(rand.NewPCG(a, b)) }

func gaussianPrior(t testing.TB, mean []float64, diag []float64) state.GaussianState {
	t.Helper()
	cov := mat.NewSymDense(len(mean), nil)
	for i, v := range diag {
		cov.SetSym(i, i, v)
	}
	g, err := state.NewGaussianState(mat.NewVecDense(len(mean), mean), cov, smootherEpoch)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func mustUpdater(t testing.TB, cfg filter.ParticleUpdaterConfig) *filter.ParticleUpdater {
	t.Helper()
	u, err := filter.NewParticleUpdater(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return u
}

// The sampled cloud and its prediction have the right moments: the prediction
// of a Gaussian by a linear model is Gaussian with mean F μ and covariance
// F P Fᵀ + Q, which the Kalman predictor computes exactly.
func TestParticlePredictionHasTheKalmanMoments(t *testing.T) {
	const n = 200000
	r := newIMMRig(t)
	for name, tm := range map[string]models.TransitionModel{"constant velocity": r.cv, "turn": r.turn(0.2)} {
		prior := gaussianPrior(t, []float64{10, 3, -5, 1}, []float64{4, 1, 9, 0.5})
		cloud, err := filter.SampleGaussian(prior, n, newRng(1, 2))
		if err != nil {
			t.Fatal(err)
		}
		pp, _ := filter.NewParticlePredictor(tm, newRng(3, 4))
		kp, _ := filter.NewKalmanPredictor(tm)
		to := smootherEpoch.Add(1500 * time.Millisecond)
		got := pp.Predict(cloud, to).Estimate()
		want := kp.Predict(prior, to)

		for i := 0; i < 4; i++ {
			se := math.Sqrt(want.Covar.At(i, i) / n)
			if d := math.Abs(got.Mean.AtVec(i) - want.Mean.AtVec(i)); d > 5*se {
				t.Errorf("%s: mean[%d] = %.4f, want %.4f (5 standard errors = %.4f)", name, i, got.Mean.AtVec(i), want.Mean.AtVec(i), 5*se)
			}
			for j := i; j < 4; j++ {
				// The sampling error of a covariance entry is about sqrt((Pii·Pjj + Pij²)/N).
				se := math.Sqrt((want.Covar.At(i, i)*want.Covar.At(j, j) + want.Covar.At(i, j)*want.Covar.At(i, j)) / n)
				if d := math.Abs(got.Covar.At(i, j) - want.Covar.At(i, j)); d > 5*se {
					t.Errorf("%s: covar[%d][%d] = %.4f, want %.4f (5 standard errors = %.4f)", name, i, j, got.Covar.At(i, j), want.Covar.At(i, j), 5*se)
				}
			}
		}
		if !pp.Predict(cloud, to).Time.Equal(to) {
			t.Error("time not set")
		}
	}
}

// A zero-length step adds no noise: the cloud does not move under constant
// velocity.
func TestParticlePredictionOverZeroTimeIsIdentity(t *testing.T) {
	r := newIMMRig(t)
	cloud, _ := filter.SampleGaussian(gaussianPrior(t, []float64{1, 2, 3, 4}, []float64{1, 1, 1, 1}), 100, newRng(5, 6))
	pp, _ := filter.NewParticlePredictor(r.cv, newRng(7, 8))
	out := pp.Predict(cloud, cloud.Time)
	for i := range cloud.Particles {
		for k := 0; k < 4; k++ {
			if math.Abs(out.Particles[i].AtVec(k)-cloud.Particles[i].AtVec(k)) > 1e-100 {
				t.Fatalf("particle %d moved by a zero-length step", i)
			}
		}
	}
}

func TestParticleWeightsAndESS(t *testing.T) {
	mk := func(logw []float64) filter.ParticleState {
		ps := make([]*mat.VecDense, len(logw))
		for i := range ps {
			ps[i] = mat.NewVecDense(1, []float64{float64(i)})
		}
		s, err := filter.NewParticleState(ps, logw, smootherEpoch)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	if e := mk(make([]float64, 10)).ESS(); math.Abs(e-10) > 1e-12 {
		t.Errorf("ESS of equal weights = %v, want 10", e)
	}
	oneHot := mk([]float64{0, math.Inf(-1), math.Inf(-1), math.Inf(-1)})
	if e := oneHot.ESS(); math.Abs(e-1) > 1e-12 {
		t.Errorf("ESS of one particle carrying everything = %v, want 1", e)
	}
	// Weights 1/2, 1/4, 1/4: 1/(1/4 + 1/16 + 1/16) = 8/3.
	if e := mk([]float64{math.Log(0.5), math.Log(0.25), math.Log(0.25)}).ESS(); math.Abs(e-8.0/3) > 1e-12 {
		t.Errorf("ESS = %v, want 8/3", e)
	}
	// Unnormalised input is normalised.
	s := mk([]float64{10, 10, 10, 10})
	for _, lw := range s.LogWeights {
		if math.Abs(lw-math.Log(0.25)) > 1e-12 {
			t.Errorf("normalised log weight %v, want %v", lw, math.Log(0.25))
		}
	}
	// Estimate: weights (0.75, 0.25) on 0 and 4 give mean 1, variance 0.75·1 + 0.25·9 = 3.
	e := mk([]float64{math.Log(0.75), math.Log(0.25)})
	e.Particles[1] = mat.NewVecDense(1, []float64{4})
	est := e.Estimate()
	if math.Abs(est.Mean.AtVec(0)-1) > 1e-12 || math.Abs(est.Covar.At(0, 0)-3) > 1e-12 {
		t.Errorf("estimate = %v, %v; want 1 and 3", est.Mean.AtVec(0), est.Covar.At(0, 0))
	}
}

// Both resamplers pick particle i about N·wᵢ times. Systematic resampling picks
// it ⌊Nwᵢ⌋ or ⌈Nwᵢ⌉ times, every time; multinomial only on average. Particles of
// zero weight are never picked.
func TestResamplersHonourTheWeights(t *testing.T) {
	rng := newRng(81, 82)
	for trial := 0; trial < 300; trial++ {
		n := 5 + rng.IntN(60)
		w := make([]float64, n)
		var sum float64
		for i := range w {
			if rng.Float64() < 0.25 {
				continue // zero weight
			}
			w[i] = rng.ExpFloat64()
			sum += w[i]
		}
		if sum == 0 {
			w[0], sum = 1, 1
		}
		for i := range w {
			w[i] /= sum
		}
		idx := filter.SystematicResampler{}.Resample(w, rng)
		if len(idx) != n {
			t.Fatalf("%d indices for %d particles", len(idx), n)
		}
		count := make([]int, n)
		for _, i := range idx {
			count[i]++
		}
		for i := range w {
			lo, hi := int(math.Floor(float64(n)*w[i]+1e-9)), int(math.Ceil(float64(n)*w[i]-1e-9))
			if count[i] < lo || count[i] > hi {
				t.Fatalf("trial %d: systematic resampling picked particle %d %d times, N·w = %.3f", trial, i, count[i], float64(n)*w[i])
			}
		}
	}

	// Multinomial: the expected count is N·w, checked over many draws against a
	// binomial standard error.
	w := []float64{0.5, 0.3, 0.2, 0, 0}
	const draws = 4000
	total := make([]float64, len(w))
	for d := 0; d < draws; d++ {
		for _, i := range (filter.MultinomialResampler{}).Resample(w, rng) {
			total[i]++
		}
	}
	for i := range w {
		got := total[i] / draws
		want := float64(len(w)) * w[i]
		se := math.Sqrt(float64(len(w))*w[i]*(1-w[i])/draws) + 1e-12
		if math.Abs(got-want) > 5*se {
			t.Errorf("multinomial: particle %d picked %.3f times on average, want %.3f", i, got, want)
		}
	}
	if total[3] != 0 || total[4] != 0 {
		t.Error("multinomial resampling picked a particle of zero weight")
	}
}

// The update resamples when the effective sample size falls below the threshold
// and not otherwise; after resampling the weights are equal and every survivor is
// one of the old particles.
func TestParticleUpdaterResamplesOnlyWhenDegenerate(t *testing.T) {
	r := newIMMRig(t)
	prior := gaussianPrior(t, []float64{0, 0, 0, 0}, []float64{25, 1, 25, 1})
	cloud, _ := filter.SampleGaussian(prior, 2000, newRng(9, 10))

	// A measurement near the middle of a wide cloud with noise as large as its
	// spread keeps the weights even; a very accurate one concentrates them.
	loose, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{400, 0, 0, 400}))
	tight, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{0.01, 0, 0, 0.01}))
	_ = r
	run := func(model models.MeasurementModel, frac float64) (filter.ParticleState, float64) {
		u := mustUpdater(t, filter.ParticleUpdaterConfig{Model: model, Resampler: filter.SystematicResampler{}, ESSFraction: frac, Rng: newRng(11, 12)})
		d, _ := state.NewDetection(mat.NewVecDense(2, []float64{1, -2}), smootherEpoch, model)
		// ESS the weights would have without resampling:
		noResample := mustUpdater(t, filter.ParticleUpdaterConfig{Model: model, Resampler: filter.SystematicResampler{}, ESSFraction: 1e-12, Rng: newRng(1, 1)})
		plain, err := noResample.Update(cloud, d)
		if err != nil {
			t.Fatal(err)
		}
		out, err := u.Update(cloud, d)
		if err != nil {
			t.Fatal(err)
		}
		return out, plain.ESS()
	}

	out, ess := run(loose, 0.5)
	if ess < 1000 {
		t.Fatalf("test setup: the loose measurement should leave ESS above half the particles, got %.0f", ess)
	}
	if math.Abs(out.ESS()-ess) > 1e-6 {
		t.Errorf("no resampling expected (ESS %.0f ≥ 1000) but the weights changed", ess)
	}

	out, ess = run(tight, 0.5)
	if ess > 1000 {
		t.Fatalf("test setup: the tight measurement should push ESS below half the particles, got %.0f", ess)
	}
	if math.Abs(out.ESS()-2000) > 1e-6 {
		t.Errorf("after resampling the weights should be equal (ESS 2000), got %.1f", out.ESS())
	}
	old := map[*mat.VecDense]bool{}
	for _, p := range cloud.Particles {
		old[p] = true
	}
	distinct := map[*mat.VecDense]bool{}
	for _, p := range out.Particles {
		if !old[p] {
			t.Fatal("a resampled particle is not one of the old ones")
		}
		distinct[p] = true
	}
	if len(distinct) > 1000 {
		t.Errorf("%d distinct survivors; a tight measurement should leave far fewer", len(distinct))
	}

	// ESSFraction 1 resamples every update.
	out, _ = run(loose, 1)
	if math.Abs(out.ESS()-2000) > 1e-6 {
		t.Errorf("with ESSFraction 1 every update resamples, ESS = %.1f", out.ESS())
	}
}

func TestParticleFilterIsReproducibleAndDoesNotModifyItsInput(t *testing.T) {
	r := newIMMRig(t)
	run := func() filter.ParticleState {
		cloud, _ := filter.SampleGaussian(gaussianPrior(t, []float64{0, 3, 0, 1}, []float64{4, 1, 4, 1}), 500, newRng(21, 22))
		pp, _ := filter.NewParticlePredictor(r.cv, newRng(23, 24))
		u := mustUpdater(t, filter.ParticleUpdaterConfig{Model: r.sensor, Resampler: filter.SystematicResampler{}, ESSFraction: 0.5, Rng: newRng(25, 26)})
		for k := 1; k <= 10; k++ {
			var err error
			cloud, err = u.Update(pp.Predict(cloud, stepTime(k)), r.det(t, stepTime(k), float64(3*k), float64(k)))
			if err != nil {
				t.Fatal(err)
			}
		}
		return cloud
	}
	a, b := run(), run()
	for i := range a.Particles {
		for k := 0; k < 4; k++ {
			if a.Particles[i].AtVec(k) != b.Particles[i].AtVec(k) {
				t.Fatal("the same seeds gave different clouds")
			}
		}
	}

	cloud, _ := filter.SampleGaussian(gaussianPrior(t, []float64{0, 3, 0, 1}, []float64{4, 1, 4, 1}), 200, newRng(31, 32))
	snap := func(s filter.ParticleState) []float64 {
		out := append([]float64(nil), s.LogWeights...)
		for _, p := range s.Particles {
			out = append(out, p.RawVector().Data...)
		}
		return out
	}
	before := snap(cloud)
	pp, _ := filter.NewParticlePredictor(r.cv, newRng(33, 34))
	u := mustUpdater(t, filter.ParticleUpdaterConfig{Model: r.sensor, Resampler: filter.SystematicResampler{}, ESSFraction: 1, Rng: newRng(35, 36)})
	pred := pp.Predict(cloud, stepTime(1))
	predBefore := snap(pred)
	if _, err := u.Update(pred, r.det(t, stepTime(1), 3, 1)); err != nil {
		t.Fatal(err)
	}
	for i, v := range snap(cloud) {
		if v != before[i] {
			t.Fatal("Predict modified its input")
		}
	}
	for i, v := range snap(pred) {
		if v != predBefore[i] {
			t.Fatal("Update modified its input")
		}
	}
}

// On a linear-Gaussian problem the Kalman filter is the exact posterior, so a
// particle filter with enough particles must reproduce it. The measure is the
// squared Mahalanobis distance between the two estimates under the Kalman
// covariance, which would be about 1 per dimension if the particle filter were
// a random draw from the posterior and is near 0 for an accurate one.
func TestParticleFilterApproachesTheKalmanFilter(t *testing.T) {
	if testing.Short() {
		t.Skip("measurement over many simulated runs")
	}
	r := newIMMRig(t)
	const runs, steps, n = 30, 25, 5000
	var sum float64
	var count int
	for run := 0; run < runs; run++ {
		rng := newRng(uint64(run)+101, 7)
		prior := gaussianPrior(t, []float64{0, 3, 0, 1}, []float64{9, 1, 9, 1})
		kf := prior
		kp, _ := filter.NewKalmanPredictor(r.cv)
		cloud, _ := filter.SampleGaussian(prior, n, rng)
		pp, _ := filter.NewParticlePredictor(r.cv, rng)
		u := mustUpdater(t, filter.ParticleUpdaterConfig{Model: r.sensor, Resampler: filter.SystematicResampler{}, ESSFraction: 0.5, Rng: rng})
		x, y := 0.0, 0.0
		for k := 1; k <= steps; k++ {
			x, y = x+3+rng.NormFloat64()*0.3, y+1+rng.NormFloat64()*0.3
			d := r.det(t, stepTime(k), x+rng.NormFloat64()*3, y+rng.NormFloat64()*3)
			var err error
			if kf, err = r.upd.Update(kp.Predict(kf, stepTime(k)), d); err != nil {
				t.Fatal(err)
			}
			if cloud, err = u.Update(pp.Predict(cloud, stepTime(k)), d); err != nil {
				t.Fatal(err)
			}
			if k < 5 {
				continue
			}
			est := cloud.Estimate()
			var diff, sol mat.VecDense
			diff.SubVec(est.Mean, kf.Mean)
			var chol mat.Cholesky
			if !chol.Factorize(kf.Covar) {
				t.Fatal("covariance not positive definite")
			}
			if err := chol.SolveVecTo(&sol, &diff); err != nil {
				t.Fatal(err)
			}
			sum += mat.Dot(&diff, &sol)
			count++
		}
	}
	mean := sum / float64(count)
	t.Logf("%d particles: mean squared Mahalanobis distance between the particle and Kalman means %.4f (a random draw from the posterior would give 4)", n, mean)
	if mean > 0.1 {
		t.Errorf("the particle filter differs from the exact posterior by %.3f on average; want below 0.1", mean)
	}
}

func TestParticleConfigAndInputValidation(t *testing.T) {
	r := newIMMRig(t)
	good := filter.ParticleUpdaterConfig{Model: r.sensor, Resampler: filter.SystematicResampler{}, ESSFraction: 0.5, Rng: newRng(1, 1)}
	for name, mut := range map[string]func(c *filter.ParticleUpdaterConfig){
		"no model or likelihood": func(c *filter.ParticleUpdaterConfig) { c.Model = nil },
		"nil resampler":          func(c *filter.ParticleUpdaterConfig) { c.Resampler = nil },
		"ESS fraction 0":         func(c *filter.ParticleUpdaterConfig) { c.ESSFraction = 0 },
		"ESS fraction 1.5":       func(c *filter.ParticleUpdaterConfig) { c.ESSFraction = 1.5 },
		"ESS fraction NaN":       func(c *filter.ParticleUpdaterConfig) { c.ESSFraction = math.NaN() },
		"nil rng":                func(c *filter.ParticleUpdaterConfig) { c.Rng = nil },
	} {
		c := good
		mut(&c)
		if _, err := filter.NewParticleUpdater(c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	c := good
	c.Model = nil
	c.LogLikelihood = func(state.Detection, mat.Vector) float64 { return 0 }
	if _, err := filter.NewParticleUpdater(c); err != nil {
		t.Errorf("a LogLikelihood without a model should be accepted: %v", err)
	}

	if _, err := filter.NewParticlePredictor(nil, newRng(1, 1)); err == nil {
		t.Error("nil transition model accepted")
	}
	if _, err := filter.NewParticlePredictor(r.cv, nil); err == nil {
		t.Error("nil rng accepted")
	}
	g := gaussianPrior(t, []float64{0, 0, 0, 0}, []float64{1, 1, 1, 1})
	if _, err := filter.SampleGaussian(g, 0, newRng(1, 1)); err == nil {
		t.Error("zero particles accepted")
	}
	if _, err := filter.SampleGaussian(g, 10, nil); err == nil {
		t.Error("nil rng accepted")
	}

	p := mat.NewVecDense(2, []float64{1, 2})
	for name, c := range map[string]struct {
		ps []*mat.VecDense
		lw []float64
	}{
		"empty":           {nil, nil},
		"weight count":    {[]*mat.VecDense{p}, []float64{0, 0}},
		"different dims":  {[]*mat.VecDense{p, mat.NewVecDense(3, nil)}, nil},
		"NaN particle":    {[]*mat.VecDense{mat.NewVecDense(2, []float64{math.NaN(), 0})}, nil},
		"NaN weight":      {[]*mat.VecDense{p}, []float64{math.NaN()}},
		"all zero weight": {[]*mat.VecDense{p, p}, []float64{math.Inf(-1), math.Inf(-1)}},
	} {
		if _, err := filter.NewParticleState(c.ps, c.lw, smootherEpoch); err == nil {
			t.Errorf("particle state %q accepted", name)
		}
	}

	// A detection of the wrong length, and one impossible for every particle.
	cloud, _ := filter.SampleGaussian(g, 50, newRng(2, 2))
	u := mustUpdater(t, good)
	if _, err := u.Update(cloud, state.Detection{Z: mat.NewVecDense(3, []float64{1, 2, 3}), Time: smootherEpoch}); err == nil {
		t.Error("a detection of the wrong length was accepted")
	}
	impossible := good
	impossible.LogLikelihood = func(state.Detection, mat.Vector) float64 { return math.Inf(-1) }
	ui := mustUpdater(t, impossible)
	if _, err := ui.Update(cloud, r.det(t, smootherEpoch, 0, 0)); err == nil {
		t.Error("a detection impossible for every particle was accepted")
	}
}
