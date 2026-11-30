package filter_test

import (
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat/distmv"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// cvScenario builds the 2D constant-velocity / position-measurement setup used
// by the invariant and consistency tests.
func cvScenario(tb testing.TB, q, r float64) (*filter.KalmanPredictor, *filter.KalmanUpdater, models.TransitionModel, models.MeasurementModel) {
	tb.Helper()
	cvx, err := models.NewConstantVelocity(q)
	if err != nil {
		tb.Fatal(err)
	}
	cvy, _ := models.NewConstantVelocity(q)
	tm, err := models.NewCombined(cvx, cvy)
	if err != nil {
		tb.Fatal(err)
	}
	mm, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{r, 0, 0, r}))
	if err != nil {
		tb.Fatal(err)
	}
	p, err := filter.NewKalmanPredictor(tm)
	if err != nil {
		tb.Fatal(err)
	}
	u, err := filter.NewKalmanUpdater(mm)
	if err != nil {
		tb.Fatal(err)
	}
	return p, u, tm, mm
}

func testPrior(tb testing.TB) state.GaussianState {
	tb.Helper()
	s, err := state.NewGaussianState(mat.NewVecDense(4, []float64{0, 1, 0, 1}),
		mat.NewSymDense(4, []float64{
			1.5, 0, 0, 0,
			0, 0.5, 0, 0,
			0, 0, 1.5, 0,
			0, 0, 0, 0.5}), epoch)
	if err != nil {
		tb.Fatal(err)
	}
	return s
}

func requirePD(t *testing.T, step int, s *mat.SymDense) {
	t.Helper()
	var chol mat.Cholesky
	if !chol.Factorize(s) {
		t.Fatalf("step %d: covariance is not positive definite: %v", step, mat.Formatted(s))
	}
}

// Over a long run the posterior covariance must stay symmetric positive
// definite, and updating must not increase uncertainty along measured dims.
func TestKalmanLongRunInvariants(t *testing.T) {
	pred, upd, _, mm := cvScenario(t, 0.05, 5)
	rng := rand.New(rand.NewPCG(1, 2))
	cur := testPrior(t)
	h := mm.Jacobian(cur.Mean)

	for k := 1; k <= 2000; k++ {
		ts := epoch.Add(time.Duration(k) * time.Second)
		p := pred.Predict(cur, ts)
		requirePD(t, k, p.Covar)

		z := mat.NewVecDense(2, []float64{rng.NormFloat64() * 3, rng.NormFloat64() * 3})
		det, _ := state.NewDetection(z, ts, nil)
		post, err := upd.Update(p, det)
		if err != nil {
			t.Fatalf("step %d: %v", k, err)
		}
		requirePD(t, k, post.Covar)

		// Posterior covariance of the measured components must not grow.
		hpPrior := hPht(h, p.Covar)
		hpPost := hPht(h, post.Covar)
		for i := 0; i < 2; i++ {
			if hpPost.At(i, i) > hpPrior.At(i, i)+1e-12 {
				t.Fatalf("step %d: measured variance grew %v -> %v", k, hpPrior.At(i, i), hpPost.At(i, i))
			}
		}
		cur = post
	}
}

func TestPredictZeroIntervalReturnsPrior(t *testing.T) {
	pred, _, _, _ := cvScenario(t, 0.05, 5)
	prior := testPrior(t)
	got := pred.Predict(prior, prior.Time)
	if !mat.Equal(got.Mean, prior.Mean) || !mat.Equal(got.Covar, prior.Covar) {
		t.Errorf("dt=0 changed the state:\n got %v / %v\nwant %v / %v",
			mat.Formatted(got.Mean), mat.Formatted(got.Covar),
			mat.Formatted(prior.Mean), mat.Formatted(prior.Covar))
	}
	if !got.Time.Equal(prior.Time) {
		t.Error("time changed")
	}
}

// Predict and Update must not modify their inputs.
func TestStatesAreImmutable(t *testing.T) {
	pred, upd, _, _ := cvScenario(t, 0.05, 5)
	prior := testPrior(t)
	priorCopy := prior.Clone()

	p := pred.Predict(prior, epoch.Add(time.Second))
	if !mat.Equal(prior.Mean, priorCopy.Mean) || !mat.Equal(prior.Covar, priorCopy.Covar) {
		t.Fatal("Predict modified its prior")
	}
	pCopy := p.Clone()
	det, _ := state.NewDetection(mat.NewVecDense(2, []float64{3, -1}), p.Time, nil)
	zCopy := mat.VecDenseCopyOf(det.Z)
	post, err := upd.Update(p, det)
	if err != nil {
		t.Fatal(err)
	}
	if !mat.Equal(p.Mean, pCopy.Mean) || !mat.Equal(p.Covar, pCopy.Covar) {
		t.Fatal("Update modified its prediction")
	}
	if !mat.Equal(det.Z, zCopy) {
		t.Fatal("Update modified the detection")
	}
	post.Mean.SetVec(0, 1e9)
	post.Covar.SetSym(0, 0, 1e9)
	if p.Mean.AtVec(0) == 1e9 || p.Covar.At(0, 0) == 1e9 {
		t.Fatal("posterior aliases the prediction")
	}
}

// badNoise is a measurement model whose R makes the innovation covariance
// indefinite, to exercise Update's error path.
type badNoise struct{ models.MeasurementModel }

func (b badNoise) Covar() mat.Symmetric { return mat.NewSymDense(2, []float64{-1, 0, 0, -1}) }

func TestUpdateErrors(t *testing.T) {
	_, upd, _, mm := cvScenario(t, 0.05, 5)
	small := state.GaussianState{
		Mean:  mat.NewVecDense(4, nil),
		Covar: mat.NewSymDense(4, []float64{.1, 0, 0, 0, 0, .1, 0, 0, 0, 0, .1, 0, 0, 0, 0, .1}),
		Time:  epoch,
	}

	t.Run("innovation covariance not PD", func(t *testing.T) {
		det := state.Detection{Z: mat.NewVecDense(2, []float64{1, 1}), Time: epoch, Model: badNoise{mm}}
		if _, err := upd.Update(small, det); err == nil {
			t.Error("want error")
		}
	})
	t.Run("detection length mismatch", func(t *testing.T) {
		det := state.Detection{Z: mat.NewVecDense(3, nil), Time: epoch}
		if _, err := upd.Update(small, det); err == nil {
			t.Error("want error")
		}
	})
	t.Run("state length mismatch", func(t *testing.T) {
		s := state.GaussianState{Mean: mat.NewVecDense(2, nil), Covar: mat.NewSymDense(2, []float64{1, 0, 0, 1})}
		det := state.Detection{Z: mat.NewVecDense(2, nil)}
		if _, err := upd.Update(s, det); err == nil {
			t.Error("want error")
		}
	})
}

// A detection's own model must take precedence over the updater's default.
func TestDetectionModelOverridesDefault(t *testing.T) {
	_, upd, _, _ := cvScenario(t, 0.05, 5)
	tight, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{0.01, 0, 0, 0.01}))
	if err != nil {
		t.Fatal(err)
	}
	prior := testPrior(t)
	z := mat.NewVecDense(2, []float64{10, 10})
	loose := state.Detection{Z: z, Time: epoch}
	withModel := state.Detection{Z: z, Time: epoch, Model: tight}
	a, _ := upd.Update(prior, loose)
	b, _ := upd.Update(prior, withModel)
	// With much smaller R the posterior is pulled closer to z.
	if !(b.Mean.AtVec(0) > a.Mean.AtVec(0)) {
		t.Errorf("detection model ignored: default %v, override %v", a.Mean.AtVec(0), b.Mean.AtVec(0))
	}
}

// NEES averaged over many simulated runs should be close to the state
// dimension for a correctly tuned, correctly implemented filter.
func TestKalmanNEESConsistency(t *testing.T) {
	const (
		q, r  = 0.05, 5.0
		runs  = 300
		steps = 100
		burn  = 10
	)
	pred, upd, tm, mm := cvScenario(t, q, r)
	prior := testPrior(t)
	src := rand.NewPCG(42, 43)
	priorN, ok := distmv.NewNormal(prior.Mean.RawVector().Data, prior.Covar, src)
	if !ok {
		t.Fatal("prior covariance not PD")
	}
	dt := time.Second
	procN, ok := distmv.NewNormal(make([]float64, 4), tm.Covar(dt), src)
	if !ok {
		t.Fatal("Q not PD")
	}
	measN, ok := distmv.NewNormal(make([]float64, 2), mm.Covar(), src)
	if !ok {
		t.Fatal("R not PD")
	}

	var sum float64
	var count int
	for run := 0; run < runs; run++ {
		truth := mat.NewVecDense(4, priorN.Rand(nil))
		est := prior
		for k := 1; k <= steps; k++ {
			ts := epoch.Add(time.Duration(k) * dt)
			truth = addVec(tm.Function(truth, dt), procN.Rand(nil))
			z := addVec(mm.Function(truth), measN.Rand(nil))
			det, _ := state.NewDetection(z, ts, nil)
			var err error
			est, err = upd.Update(pred.Predict(est, ts), det)
			if err != nil {
				t.Fatal(err)
			}
			if k > burn {
				var e mat.VecDense
				e.SubVec(est.Mean, truth)
				var chol mat.Cholesky
				chol.Factorize(est.Covar)
				var sol mat.VecDense
				if err := chol.SolveVecTo(&sol, &e); err != nil {
					t.Fatal(err)
				}
				sum += mat.Dot(&e, &sol)
				count++
			}
		}
	}
	nees := sum / float64(count)
	if nees < 3.7 || nees > 4.3 {
		t.Errorf("average NEES = %.3f, want ≈ 4 (state dimension)", nees)
	}
	t.Logf("average NEES = %.3f over %d samples", nees, count)
}

func addVec(a *mat.VecDense, b []float64) *mat.VecDense {
	out := mat.NewVecDense(a.Len(), b)
	out.AddVec(a, out)
	return out
}

// hPht returns H P Hᵀ.
func hPht(h mat.Matrix, p mat.Matrix) *mat.Dense {
	var hp, out mat.Dense
	hp.Mul(h, p)
	out.Mul(&hp, h.T())
	return &out
}

// newKF builds a predictor/updater pair for arbitrary models.
func newKF(tb testing.TB, tm models.TransitionModel, mm models.MeasurementModel) (*filter.KalmanPredictor, *filter.KalmanUpdater, models.TransitionModel, models.MeasurementModel) {
	tb.Helper()
	p, err := filter.NewKalmanPredictor(tm)
	if err != nil {
		tb.Fatal(err)
	}
	u, err := filter.NewKalmanUpdater(mm)
	if err != nil {
		tb.Fatal(err)
	}
	return p, u, tm, mm
}
