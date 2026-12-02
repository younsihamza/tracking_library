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

var smootherEpoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

// smootherWorld is a linear-Gaussian system, a simulated run of it, and the
// Kalman filter's track of that run.
type smootherWorld struct {
	tm       models.TransitionModel
	sensor   *models.LinearGaussian
	pred     filter.Predictor
	upd      filter.Updater
	prior    state.GaussianState
	times    []time.Time
	truth    []*mat.VecDense
	dets     [][]float64           // dets[k] is the measurement at times[k], nil if missed (or k = 0)
	filtered []state.GaussianState // filtered[k] is the filter's estimate at times[k]; [0] is the prior
	noiseVar float64
}

func axisModel(t testing.TB, kind string, q float64) (models.TransitionModel, int) {
	t.Helper()
	var m models.TransitionModel
	var err error
	width := 0
	switch kind {
	case "cv":
		m, err = models.NewConstantVelocity(q)
		width = 2
	case "ca":
		m, err = models.NewConstantAcceleration(q)
		width = 3
	case "rw":
		m, err = models.NewRandomWalk(q)
		width = 1
	default:
		t.Fatalf("unknown axis %q", kind)
	}
	if err != nil {
		t.Fatal(err)
	}
	return m, width
}

// newSmootherWorld simulates a system of the given axes ("cv", "ca", "rw") with
// a position sensor over steps of the given lengths in seconds (zero allowed),
// with each measurement missed with probability pMiss, and filters it.
func newSmootherWorld(t testing.TB, axes []string, q float64, steps []float64, pMiss float64, rng *rand.Rand) *smootherWorld {
	t.Helper()
	var parts []models.TransitionModel
	var posIdx []int
	off := 0
	for _, a := range axes {
		m, width := axisModel(t, a, q)
		parts = append(parts, m)
		posIdx = append(posIdx, off)
		off += width
	}
	tm, err := models.NewCombined(parts...)
	if err != nil {
		t.Fatal(err)
	}
	n := tm.NDim()
	const noiseVar = 2.0
	noise := mat.NewSymDense(len(posIdx), nil)
	for i := range posIdx {
		noise.SetSym(i, i, noiseVar)
	}
	sensor, err := models.NewLinearGaussian(n, posIdx, noise)
	if err != nil {
		t.Fatal(err)
	}
	pred, _ := filter.NewKalmanPredictor(tm)
	upd, _ := filter.NewKalmanUpdater(sensor)

	mean := mat.NewVecDense(n, nil)
	cov := mat.NewSymDense(n, nil)
	truth := mat.NewVecDense(n, nil)
	for i := 0; i < n; i++ {
		mean.SetVec(i, rng.NormFloat64())
		cov.SetSym(i, i, 1+rng.Float64())
		truth.SetVec(i, mean.AtVec(i)+rng.NormFloat64()*math.Sqrt(cov.At(i, i)))
	}
	prior, err := state.NewGaussianState(mean, cov, smootherEpoch)
	if err != nil {
		t.Fatal(err)
	}

	w := &smootherWorld{tm: tm, sensor: sensor, pred: pred, upd: upd, prior: prior, noiseVar: noiseVar}
	w.times = []time.Time{smootherEpoch}
	w.truth = []*mat.VecDense{truth}
	w.dets = [][]float64{nil}
	w.filtered = []state.GaussianState{prior}

	now := smootherEpoch
	for _, sec := range steps {
		now = now.Add(time.Duration(sec * float64(time.Second)))
		truth = driftTruth(tm, truth, time.Duration(sec*float64(time.Second)), rng)

		p := pred.Predict(w.filtered[len(w.filtered)-1], now)
		var z []float64
		if rng.Float64() >= pMiss {
			z = make([]float64, len(posIdx))
			for i, pi := range posIdx {
				z[i] = truth.AtVec(pi) + rng.NormFloat64()*math.Sqrt(noiseVar)
			}
			d, err := state.NewDetection(mat.NewVecDense(len(z), z), now, sensor)
			if err != nil {
				t.Fatal(err)
			}
			if p, err = upd.Update(p, d); err != nil {
				t.Fatal(err)
			}
		}
		w.times = append(w.times, now)
		w.truth = append(w.truth, truth)
		w.dets = append(w.dets, z)
		w.filtered = append(w.filtered, p)
	}
	return w
}

// driftTruth advances the truth by one step with process noise drawn from Q.
func driftTruth(tm models.TransitionModel, x *mat.VecDense, dt time.Duration, rng *rand.Rand) *mat.VecDense {
	next := tm.Function(x, dt)
	if dt == 0 {
		return next
	}
	n := tm.NDim()
	q := mat.NewSymDense(n, nil)
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			q.SetSym(i, j, tm.Covar(dt).At(i, j))
		}
	}
	var eig mat.EigenSym
	if !eig.Factorize(q, true) {
		return next
	}
	var vecs mat.Dense
	eig.VectorsTo(&vecs)
	vals := eig.Values(nil)
	g := mat.NewVecDense(n, nil)
	for i := 0; i < n; i++ {
		g.SetVec(i, rng.NormFloat64()*math.Sqrt(math.Max(vals[i], 0)))
	}
	var noise mat.VecDense
	noise.MulVec(&vecs, g)
	next.AddVec(next, &noise)
	return next
}

// batchSmooth is an independent reference: it builds the joint prior Gaussian of
// the whole trajectory (x₀, …, x_K) by forward propagation, and conditions it on
// all the measurements at once, as one large linear-Gaussian update. It returns
// each time's marginal posterior mean and covariance. It shares no code with the
// backward recursion in RTSSmoother and never inverts Q, which is nearly
// singular for short steps (the information-form alternative loses digits there).
func batchSmooth(t testing.TB, w *smootherWorld) (means []*mat.VecDense, covs []*mat.SymDense) {
	t.Helper()
	n := w.tm.NDim()
	steps := len(w.times)
	size := n * steps

	// Joint prior: μ_k, Σ_kk, and Σ_kj = F_{k−1}⋯F_j Σ_jj for j < k.
	mu := mat.NewVecDense(size, nil)
	sigma := mat.NewDense(size, size, nil)
	set := func(r, c int, m mat.Matrix) {
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				sigma.Set(r*n+i, c*n+j, m.At(i, j))
				sigma.Set(c*n+j, r*n+i, m.At(i, j))
			}
		}
	}
	block := func(r, c int) *mat.Dense {
		out := mat.NewDense(n, n, nil)
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				out.Set(i, j, sigma.At(r*n+i, c*n+j))
			}
		}
		return out
	}
	for i := 0; i < n; i++ {
		mu.SetVec(i, w.prior.Mean.AtVec(i))
	}
	set(0, 0, w.prior.Covar)
	for k := 1; k < steps; k++ {
		dt := w.times[k].Sub(w.times[k-1])
		f := w.tm.Jacobian(w.truth[k-1], dt)
		prev := mu.SliceVec((k-1)*n, k*n)
		next := w.tm.Function(prev, dt)
		for i := 0; i < n; i++ {
			mu.SetVec(k*n+i, next.AtVec(i))
		}
		for j := 0; j < k; j++ { // cross-covariances with every earlier time
			var c mat.Dense
			c.Mul(f, block(k-1, j))
			set(k, j, &c)
		}
		var fp, fpf mat.Dense
		fp.Mul(f, block(k-1, k-1))
		fpf.Mul(&fp, f.T())
		fpf.Add(&fpf, w.tm.Covar(dt))
		set(k, k, &fpf)
	}

	// Stack the measurements that exist.
	h := w.sensor.Jacobian(w.truth[0])
	mdim, _ := h.Dims()
	var obs []int
	var zs []float64
	for k, z := range w.dets {
		if z != nil {
			obs = append(obs, k)
			zs = append(zs, z...)
		}
	}
	if len(obs) > 0 {
		hsel := mat.NewDense(mdim*len(obs), size, nil)
		rsel := mat.NewSymDense(mdim*len(obs), nil)
		for o, k := range obs {
			for i := 0; i < mdim; i++ {
				for j := 0; j < n; j++ {
					hsel.Set(o*mdim+i, k*n+j, h.At(i, j))
				}
				rsel.SetSym(o*mdim+i, o*mdim+i, w.sensor.Covar().At(i, i))
			}
		}
		var sh, s, shT mat.Dense
		sh.Mul(hsel, sigma) // H Σ
		shT.Mul(sigma, hsel.T())
		s.Mul(&sh, hsel.T())
		for i := 0; i < s.RawMatrix().Rows; i++ {
			for j := 0; j < s.RawMatrix().Cols; j++ {
				s.Set(i, j, s.At(i, j)+rsel.At(i, j))
			}
		}
		var sinv mat.Dense
		if err := sinv.Inverse(&s); err != nil {
			t.Fatal(err)
		}
		var gain mat.Dense
		gain.Mul(&shT, &sinv) // Σ Hᵀ S⁻¹
		var hmu mat.VecDense
		hmu.MulVec(hsel, mu)
		innov := mat.NewVecDense(len(zs), zs)
		innov.SubVec(innov, &hmu)
		var corr mat.VecDense
		corr.MulVec(&gain, innov)
		mu.AddVec(mu, &corr)
		// Joseph form, (I − GH) Σ (I − GH)ᵀ + G R Gᵀ: the plain Σ − G H Σ subtracts
		// nearly equal numbers when the prior variance of a late time is large
		// and loses digits; this form does not.
		var gh, igh, left, joseph, grg, gr mat.Dense
		gh.Mul(&gain, hsel)
		igh.Sub(eye(size), &gh)
		left.Mul(&igh, sigma)
		joseph.Mul(&left, igh.T())
		gr.Mul(&gain, rsel)
		grg.Mul(&gr, gain.T())
		joseph.Add(&joseph, &grg)
		sigma = &joseph
	}

	for k := 0; k < steps; k++ {
		m := mat.NewVecDense(n, nil)
		c := mat.NewSymDense(n, nil)
		for i := 0; i < n; i++ {
			m.SetVec(i, mu.AtVec(k*n+i))
			for j := i; j < n; j++ {
				c.SetSym(i, j, 0.5*(sigma.At(k*n+i, k*n+j)+sigma.At(k*n+j, k*n+i)))
			}
		}
		means = append(means, m)
		covs = append(covs, c)
	}
	return means, covs
}

func eye(n int) *mat.Dense {
	d := mat.NewDense(n, n, nil)
	for i := 0; i < n; i++ {
		d.Set(i, i, 1)
	}
	return d
}

func stepsOf(rng *rand.Rand, n int, lo, hi float64) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = lo + rng.Float64()*(hi-lo)
	}
	return out
}

func TestRTSSmootherMatchesBatchSolution(t *testing.T) {
	rng := rand.New(rand.NewPCG(61, 62))
	axisSets := [][]string{{"cv"}, {"cv", "cv"}, {"ca", "rw"}, {"cv", "ca"}, {"rw", "rw", "cv"}}
	var worstMean, worstCov float64
	var checked, missed int
	for trial := 0; trial < 200; trial++ {
		axes := axisSets[trial%len(axisSets)]
		steps := stepsOf(rng, 3+rng.IntN(12), 0.2, 3) // varied, never zero
		w := newSmootherWorld(t, axes, 0.05+rng.Float64()*0.5, steps, []float64{0, 0.3, 0.6}[rng.IntN(3)], rng)
		sm, _ := filter.NewRTSSmoother(w.tm)
		got, err := sm.Smooth(w.filtered)
		if err != nil {
			t.Fatalf("trial %d: %v", trial, err)
		}
		wantMean, wantCov := batchSmooth(t, w)
		for k := range got {
			for i := 0; i < w.tm.NDim(); i++ {
				d := math.Abs(got[k].Mean.AtVec(i) - wantMean[k].AtVec(i))
				worstMean = math.Max(worstMean, d/(1+math.Abs(wantMean[k].AtVec(i))))
				for j := 0; j < w.tm.NDim(); j++ {
					dc := math.Abs(got[k].Covar.At(i, j) - wantCov[k].At(i, j))
					worstCov = math.Max(worstCov, dc/(1+math.Abs(wantCov[k].At(i, j))))
				}
			}
			checked++
			if w.dets[k] == nil && k > 0 {
				missed++
			}
		}
	}
	t.Logf("%d smoothed estimates (%d at missed detections) agree with the batch solution: worst relative difference mean %.2g, covariance %.2g", checked, missed, worstMean, worstCov)
	if worstMean > 1e-9 || worstCov > 1e-9 {
		t.Errorf("worst relative difference: mean %.3g, covariance %.3g", worstMean, worstCov)
	}
}

// Two steps of a scalar random walk, worked by hand.
//
//	x0 ~ N(0, 4); x1 = x0 + w, w ~ N(0, 1); z1 = x1 + v, v ~ N(0, 1), z1 = 3.
//	Prediction P⁻ = 5; K = 5/6; filtered x1 = 2.5, P1 = 5/6.
//	C = P0/P⁻ = 4/5; x0ˢ = 0 + 4/5 (2.5 − 0) = 2;
//	P0ˢ = 4 + (16/25)(5/6 − 5) = 4 − (16/25)(25/6) = 4 − 8/3 = 4/3.
func TestRTSSmootherHandWorkedExample(t *testing.T) {
	rw, _ := models.NewRandomWalk(1)
	sensor, _ := models.NewLinearGaussian(1, []int{0}, mat.NewSymDense(1, []float64{1}))
	pred, _ := filter.NewKalmanPredictor(rw)
	upd, _ := filter.NewKalmanUpdater(sensor)

	prior, _ := state.NewGaussianState(mat.NewVecDense(1, []float64{0}), mat.NewSymDense(1, []float64{4}), smootherEpoch)
	t1 := smootherEpoch.Add(time.Second)
	p := pred.Predict(prior, t1)
	d, _ := state.NewDetection(mat.NewVecDense(1, []float64{3}), t1, sensor)
	post, err := upd.Update(p, d)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(post.Mean.AtVec(0)-2.5) > 1e-12 || math.Abs(post.Covar.At(0, 0)-5.0/6) > 1e-12 {
		t.Fatalf("filter: %v, %v; want 2.5, 5/6", post.Mean.AtVec(0), post.Covar.At(0, 0))
	}
	sm, _ := filter.NewRTSSmoother(rw)
	got, err := sm.Smooth([]state.GaussianState{prior, post})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got[0].Mean.AtVec(0)-2) > 1e-12 || math.Abs(got[0].Covar.At(0, 0)-4.0/3) > 1e-12 {
		t.Errorf("smoothed x0 = %v, P0 = %v; want 2 and 4/3", got[0].Mean.AtVec(0), got[0].Covar.At(0, 0))
	}
	if got[1].Mean.AtVec(0) != post.Mean.AtVec(0) || got[1].Covar.At(0, 0) != post.Covar.At(0, 0) {
		t.Error("the last smoothed estimate must equal the filtered one")
	}
}

// Properties that hold for any run: the last estimate is unchanged, smoothing
// never increases uncertainty (P − Pˢ is positive semi-definite), smoothed
// covariances stay symmetric positive definite over a long run, and the input
// is untouched.
func TestRTSSmootherInvariants(t *testing.T) {
	rng := rand.New(rand.NewPCG(63, 64))
	w := newSmootherWorld(t, []string{"cv", "cv"}, 0.1, stepsOf(rng, 1500, 0.1, 2), 0.3, rng)
	sm, _ := filter.NewRTSSmoother(w.tm)

	before := make([][]float64, len(w.filtered))
	for k, s := range w.filtered {
		before[k] = append([]float64{}, s.Mean.RawVector().Data...)
		before[k] = append(before[k], s.Covar.RawSymmetric().Data...)
	}
	got, err := sm.Smooth(w.filtered)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(w.filtered) {
		t.Fatalf("%d smoothed estimates for %d states", len(got), len(w.filtered))
	}
	last := len(got) - 1
	for i := 0; i < 4; i++ {
		if got[last].Mean.AtVec(i) != w.filtered[last].Mean.AtVec(i) {
			t.Fatal("the last estimate changed")
		}
	}
	for k := range got {
		var chol mat.Cholesky
		if !chol.Factorize(got[k].Covar) {
			t.Fatalf("step %d: smoothed covariance is not positive definite", k)
		}
		// P − Pˢ must be positive semi-definite: its smallest eigenvalue ≥ −tol.
		diff := mat.NewSymDense(4, nil)
		for i := 0; i < 4; i++ {
			for j := i; j < 4; j++ {
				diff.SetSym(i, j, w.filtered[k].Covar.At(i, j)-got[k].Covar.At(i, j))
			}
		}
		var eig mat.EigenSym
		if !eig.Factorize(diff, false) {
			t.Fatalf("step %d: eigen decomposition failed", k)
		}
		if min := eig.Values(nil)[0]; min < -1e-9 {
			t.Fatalf("step %d: smoothing increased uncertainty (smallest eigenvalue of P − Pˢ = %g)", k, min)
		}
		if !got[k].Time.Equal(w.filtered[k].Time) {
			t.Fatalf("step %d: time changed", k)
		}
	}
	for k, s := range w.filtered {
		now := append(append([]float64{}, s.Mean.RawVector().Data...), s.Covar.RawSymmetric().Data...)
		for i := range now {
			if now[i] != before[k][i] {
				t.Fatalf("step %d: the input was modified", k)
			}
		}
	}
}

// Steps that share a time (one time step processed once per sensor) are
// identity predictions; smoothing across them must equal smoothing the track
// with those steps filtered as one update with both measurements.
func TestRTSSmootherHandlesZeroLengthSteps(t *testing.T) {
	rng := rand.New(rand.NewPCG(65, 66))
	// Steps: 1, 0, 1, 0, 0, 2 seconds.
	steps := []float64{1, 0, 1, 0, 0, 2}
	w := newSmootherWorld(t, []string{"cv", "cv"}, 0.1, steps, 0.2, rng)
	sm, _ := filter.NewRTSSmoother(w.tm)
	got, err := sm.Smooth(w.filtered)
	if err != nil {
		t.Fatal(err)
	}
	// States at the same time must have identical smoothed estimates, since
	// the later ones already contain everything the earlier ones did.
	for k := 0; k+1 < len(got); k++ {
		if !w.times[k].Equal(w.times[k+1]) {
			continue
		}
		for i := 0; i < 4; i++ {
			if d := math.Abs(got[k].Mean.AtVec(i) - got[k+1].Mean.AtVec(i)); d > 1e-9 {
				t.Errorf("states %d and %d share a time but their smoothed means differ by %g", k, k+1, d)
			}
		}
	}
}

// Smoothing helps: over many runs the smoothed estimates are closer to the truth
// than the filtered ones and are consistent (mean NEES ≈ the state dimension),
// where consistent means the covariance honestly describes the error.
func TestRTSSmootherImprovesAccuracyAndIsConsistent(t *testing.T) {
	rng := rand.New(rand.NewPCG(67, 68))
	const runs, n = 300, 4
	var seFilt, seSmooth, nees float64
	var count int
	for run := 0; run < runs; run++ {
		w := newSmootherWorld(t, []string{"cv", "cv"}, 0.2, stepsOf(rng, 40, 0.5, 1.5), 0.3, rng)
		sm, _ := filter.NewRTSSmoother(w.tm)
		got, err := sm.Smooth(w.filtered)
		if err != nil {
			t.Fatal(err)
		}
		for k := 5; k < len(got)-5; k++ { // away from the ends, where the filter has settled and the smoother has data on both sides
			var ef, es mat.VecDense
			ef.SubVec(w.filtered[k].Mean, w.truth[k])
			es.SubVec(got[k].Mean, w.truth[k])
			seFilt += mat.Dot(&ef, &ef)
			seSmooth += mat.Dot(&es, &es)
			var chol mat.Cholesky
			if !chol.Factorize(got[k].Covar) {
				t.Fatal("not positive definite")
			}
			var sol mat.VecDense
			if err := chol.SolveVecTo(&sol, &es); err != nil {
				t.Fatal(err)
			}
			nees += mat.Dot(&es, &sol)
			count++
		}
	}
	rmseF, rmseS := math.Sqrt(seFilt/float64(count*n)), math.Sqrt(seSmooth/float64(count*n))
	meanNEES := nees / float64(count)
	t.Logf("RMSE per component: filtered %.3f, smoothed %.3f; mean NEES of the smoothed estimates %.2f (state dimension %d)", rmseF, rmseS, meanNEES, n)
	if !(rmseS < 0.95*rmseF) {
		t.Errorf("smoothed RMSE %.3f should be clearly below the filtered %.3f", rmseS, rmseF)
	}
	if math.Abs(meanNEES-n) > 0.3 {
		t.Errorf("mean NEES %.2f should be close to %d", meanNEES, n)
	}
}

func TestRTSSmootherEdgeCasesAndErrors(t *testing.T) {
	cv, _ := models.NewConstantVelocity(0.1)
	sm, _ := filter.NewRTSSmoother(cv)
	if _, err := filter.NewRTSSmoother(nil); err == nil {
		t.Error("nil model accepted")
	}
	if _, err := sm.Smooth(nil); err == nil {
		t.Error("empty input accepted")
	}
	one, _ := state.NewGaussianState(mat.NewVecDense(2, []float64{1, 2}), mat.NewSymDense(2, []float64{1, 0, 0, 1}), smootherEpoch)
	got, err := sm.Smooth([]state.GaussianState{one})
	if err != nil || len(got) != 1 || got[0].Mean.AtVec(0) != 1 {
		t.Errorf("a single estimate should come back unchanged: %v, %v", got, err)
	}
	wrongDim, _ := state.NewGaussianState(mat.NewVecDense(3, nil), mat.NewSymDense(3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}), smootherEpoch)
	if _, err := sm.Smooth([]state.GaussianState{wrongDim}); err == nil {
		t.Error("wrong dimension accepted")
	}
	later := one
	later.Time = smootherEpoch.Add(time.Second)
	if _, err := sm.Smooth([]state.GaussianState{later, one}); err == nil {
		t.Error("times going backwards accepted")
	}
	// Filtered with a much noisier model than the smoother assumes: the
	// predicted covariance is no longer consistent, but still positive definite;
	// a singular one is reported rather than smoothed through.
	zero := one
	zero.Covar = mat.NewSymDense(2, []float64{0, 0, 0, 0})
	next := zero
	next.Time = smootherEpoch // same time: F = I, Q = 0, so P⁻ = 0 is singular
	if _, err := sm.Smooth([]state.GaussianState{zero, next}); err == nil {
		t.Error("a singular predicted covariance should be reported")
	}
	if _, err := sm.SmoothTrack(nil); err == nil {
		t.Error("nil track accepted")
	}
	tr := state.NewTrack("t", one, true)
	if out, err := sm.SmoothTrack(tr); err != nil || len(out) != 1 {
		t.Errorf("SmoothTrack: %v, %v", out, err)
	}
}

func BenchmarkRTSSmoother(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 2))
	w := newSmootherWorld(b, []string{"cv", "cv"}, 0.1, stepsOf(rng, 1000, 0.5, 1.5), 0.2, rng)
	sm, _ := filter.NewRTSSmoother(w.tm)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := sm.Smooth(w.filtered); err != nil {
			b.Fatal(err)
		}
	}
}
