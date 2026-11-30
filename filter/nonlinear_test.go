package filter_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat/distmv"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/testutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

var testUKF = filter.UKFParams{Alpha: 0.5, Beta: 2, Kappa: 0}

// brScenario returns the CV transition and a sensor-at-origin bearing-range
// model used by the nonlinear invariant and consistency tests.
// bearingVar is the variance of a 0.5° bearing measurement.
const bearingVar = (0.5 * math.Pi / 180) * (0.5 * math.Pi / 180)

func brScenario(t testing.TB, q float64) (models.TransitionModel, *models.BearingRange) {
	t.Helper()
	cvx, err := models.NewConstantVelocity(q)
	if err != nil {
		t.Fatal(err)
	}
	cvy, _ := models.NewConstantVelocity(q)
	tm, err := models.NewCombined(cvx, cvy)
	if err != nil {
		t.Fatal(err)
	}
	mm, err := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{},
		mat.NewSymDense(2, []float64{bearingVar, 0, 0, 1}))
	if err != nil {
		t.Fatal(err)
	}
	return tm, mm
}

func gaussianFrom(t testing.TB, mean []float64, diag ...float64) state.GaussianState {
	t.Helper()
	cov := mat.NewSymDense(len(mean), nil)
	for i, d := range diag {
		cov.SetSym(i, i, d)
	}
	return gaussian(t, mat.NewVecDense(len(mean), mean), cov)
}

type brStep struct {
	ts    time.Time
	truth *mat.VecDense
	z     *mat.VecDense
}

// simulateBearingRange simulates a target that starts near (-40, 12) moving at
// ~(0.5, −1.2), so it crosses the negative x-axis (bearing ±π) about ten steps
// in, then keeps going. Process and measurement noise are sampled from tm and
// mm. The measured bearing is wrapped like a real sensor's.
func simulateBearingRange(t testing.TB, tm models.TransitionModel, mm *models.BearingRange,
	start state.GaussianState, steps int, src rand.Source) []brStep {
	t.Helper()
	startN, ok := distmv.NewNormal(start.Mean.RawVector().Data, start.Covar, src)
	if !ok {
		t.Fatal("start covariance not PD")
	}
	procN, ok := distmv.NewNormal(make([]float64, 4), tm.Covar(time.Second), src)
	if !ok {
		t.Fatal("Q not PD")
	}
	measN, ok := distmv.NewNormal(make([]float64, 2), mm.Covar(), src)
	if !ok {
		t.Fatal("R not PD")
	}
	truth := mat.NewVecDense(4, startN.Rand(nil))
	out := make([]brStep, steps)
	for k := range out {
		truth = tm.Function(truth, time.Second)
		truth.AddVec(truth, mat.NewVecDense(4, procN.Rand(nil)))
		z := mm.Function(truth)
		z.AddVec(z, mat.NewVecDense(2, measN.Rand(nil)))
		z.SetVec(0, mm.Residual(z, mat.NewVecDense(2, nil)).AtVec(0)) // wrap bearing
		out[k] = brStep{ts: epoch.Add(time.Duration(k+1) * time.Second), truth: mat.VecDenseCopyOf(truth), z: z}
	}
	return out
}

func crossingPrior(t testing.TB) state.GaussianState {
	return gaussianFrom(t, []float64{-40, 0.5, 12, -1.2}, 1.5, 0.5, 1.5, 0.5)
}

// cutPrior starts the target 100 m out on the negative x-axis with little
// cross velocity, so for the first stretch its bearing stays within noise of ±π
// and measured and predicted bearings keep landing on opposite sides of the
// cut. It is deliberately far from the sensor: bearing-range linearisation
// breaks down within about a range-noise of the sensor (see
// TestNonlinearConsistencyAcrossPi), which is a different problem.
func cutPrior(t testing.TB) state.GaussianState {
	return gaussianFrom(t, []float64{-100, 0.3, 0, 0}, 1.5, 0.05, 0.5, 0.02)
}

type namedFilter struct {
	name string
	p    filter.Predictor
	u    filter.Updater
}

func nonlinearFilters(t testing.TB, tm models.TransitionModel, mm models.MeasurementModel) []namedFilter {
	t.Helper()
	ep, err := filter.NewExtendedKalmanPredictor(tm)
	if err != nil {
		t.Fatal(err)
	}
	eu, err := filter.NewExtendedKalmanUpdater(mm)
	if err != nil {
		t.Fatal(err)
	}
	up, uu := ukfFor(t, tm, mm, testUKF)
	return []namedFilter{{"EKF", ep, eu}, {"UKF", up, uu}}
}

// --- UKF building blocks -------------------------------------------------

// A UKF on a linear model is exact: the unscented transform reproduces the
// mean and covariance of a linear map for any valid parameters. It must
// therefore agree with the Kalman filter (a different algorithm and a different
// covariance form) to rounding error, including after dropouts and for several
// parameter sets with negative weights.
func TestUKFEqualsKalmanFilterOnLinearModels(t *testing.T) {
	cvx, _ := models.NewConstantAcceleration(0.1)
	cvy, _ := models.NewConstantAcceleration(0.02)
	tm, err := models.NewCombined(cvx, cvy)
	if err != nil {
		t.Fatal(err)
	}
	mm, err := models.NewLinearGaussian(6, []int{0, 3, 1, 4}, mat.NewSymDense(4, []float64{
		2.0, 0.5, 0.2, 0.0,
		0.5, 2.0, 0.0, 0.2,
		0.2, 0.0, 0.5, 0.1,
		0.0, 0.2, 0.1, 0.5}))
	if err != nil {
		t.Fatal(err)
	}
	kp, ku, _, _ := newKF(t, tm, mm)

	paramSets := []filter.UKFParams{
		{Alpha: 0.5, Beta: 2, Kappa: 0},
		{Alpha: 1, Beta: 2, Kappa: 0},
		{Alpha: 0.5, Beta: 2, Kappa: 3 - 6}, // Stone Soup's default kappa = 3 − n
		{Alpha: 1e-3, Beta: 2, Kappa: 0},    // tiny α: very negative Wm₀
	}
	rng := rand.New(rand.NewPCG(3, 4))
	for _, params := range paramSets {
		t.Run(fmt.Sprintf("alpha=%g kappa=%g", params.Alpha, params.Kappa), func(t *testing.T) {
			up, uu := ukfFor(t, tm, mm, params)
			start := gaussian(t, mat.NewVecDense(6, []float64{0, 1, 0.1, 0, -1, 0.2}), randPD(rng, 6))
			kf, uk := start, start
			for k := 1; k <= 25; k++ {
				ts := epoch.Add(time.Duration(k) * 700 * time.Millisecond)
				kf, uk = kp.Predict(kf, ts), up.Predict(uk, ts)
				if k%4 != 0 { // every 4th step is a missed detection
					z := mat.NewVecDense(4, []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()})
					det, _ := state.NewDetection(z, ts, nil)
					var err error
					if kf, err = ku.Update(kf, det); err != nil {
						t.Fatal(err)
					}
					if uk, err = uu.Update(uk, det); err != nil {
						t.Fatal(err)
					}
				}
				ctx := fmt.Sprintf("step %d", k)
				testutil.CompareVec(t, ctx+" mean", uk.Mean, kf.Mean.RawVector().Data, 1e-8)
				testutil.CompareMat(t, ctx+" covar", uk.Covar, denseRows(mat.DenseCopyOf(kf.Covar)), 1e-8)
				if t.Failed() {
					return
				}
			}
		})
	}
}

// The sigma points must reproduce the distribution they were drawn from: the
// weighted mean is the mean and the weighted covariance is P, whatever the
// parameters (including ones giving negative mean weights), and the mean
// weights sum to one.
func TestSigmaPointsReproduceTheDistribution(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 9))
	for _, params := range []filter.UKFParams{
		{Alpha: 0.5, Beta: 2, Kappa: 0},
		{Alpha: 1, Beta: 2, Kappa: 0},
		{Alpha: 1e-3, Beta: 2, Kappa: 0},
		{Alpha: 0.5, Beta: 2, Kappa: -1},
	} {
		for _, n := range []int{2, 4, 6} {
			sp := filter.SigmaPointsForTest(randVec(rng, n), randPD(rng, n), params)
			ctx := fmt.Sprintf("alpha=%g kappa=%g n=%d", params.Alpha, params.Kappa, n)

			if got := len(sp.Wm); got != 2*n+1 {
				t.Fatalf("%s: %d points, want %d", ctx, got, 2*n+1)
			}
			// With tiny α the weights are ~±1/(2α²n) and cancel, so the sum is
			// only good to a few ulp of the largest weight.
			var wsum, wmax float64
			for _, w := range sp.Wm {
				wsum += w
				wmax = math.Max(wmax, math.Abs(w))
			}
			if math.Abs(wsum-1) > 1e-15*(1+wmax)*float64(2*n+1) {
				t.Errorf("%s: Σ Wm = %.15g, want 1 (largest weight %g)", ctx, wsum, wmax)
			}
			if params.Alpha < 0.01 && sp.Wm[0] >= 0 {
				t.Errorf("%s: expected a negative centre weight, got %v", ctx, sp.Wm[0])
			}
			testutil.CompareVec(t, ctx+" weighted mean", sp.Mean, sp.WeightedMean(), 1e-9)
			testutil.CompareMat(t, ctx+" weighted covar", sp.Covar, sp.WeightedCovar(), 1e-8)
		}
	}
}

func TestUKFParamsValidation(t *testing.T) {
	tm, mm := brScenario(t, 0.05) // n = 4
	bad := []struct {
		name string
		p    filter.UKFParams
	}{
		{"alpha zero", filter.UKFParams{Alpha: 0, Beta: 2, Kappa: 0}},
		{"alpha negative", filter.UKFParams{Alpha: -0.5, Beta: 2, Kappa: 0}},
		{"alpha NaN", filter.UKFParams{Alpha: math.NaN(), Beta: 2, Kappa: 0}},
		{"beta Inf", filter.UKFParams{Alpha: 0.5, Beta: math.Inf(1), Kappa: 0}},
		{"n+kappa = 0", filter.UKFParams{Alpha: 0.5, Beta: 2, Kappa: -4}},
		{"n+kappa < 0", filter.UKFParams{Alpha: 0.5, Beta: 2, Kappa: -10}},
	}
	for _, tc := range bad {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := filter.NewUnscentedKalmanPredictor(tm, tc.p); err == nil {
				t.Error("predictor: want error")
			}
			if _, err := filter.NewUnscentedKalmanUpdater(mm, tc.p); err == nil {
				t.Error("updater: want error")
			}
		})
	}
	if _, err := filter.NewUnscentedKalmanPredictor(nil, testUKF); err == nil {
		t.Error("nil transition: want error")
	}
	if _, err := filter.NewUnscentedKalmanUpdater(nil, testUKF); err == nil {
		t.Error("nil measurement: want error")
	}
	if _, err := filter.NewExtendedKalmanPredictor(nil); err == nil {
		t.Error("EKF nil transition: want error")
	}
	if _, err := filter.NewExtendedKalmanUpdater(nil); err == nil {
		t.Error("EKF nil measurement: want error")
	}
}

// Parameters valid for the default model's dimension can be invalid for a
// detection carrying a lower-dimensional model; Update must report that as an
// error, not panic.
func TestUKFUpdateRejectsParamsInvalidForDetectionModel(t *testing.T) {
	_, mm4 := brScenario(t, 0.05)
	// n + kappa = 4 − 3 = 1 > 0 for the 4D model but 2 − 3 < 0 for a 2D one.
	params := filter.UKFParams{Alpha: 0.5, Beta: 2, Kappa: -3}
	u, err := filter.NewUnscentedKalmanUpdater(mm4, params)
	if err != nil {
		t.Fatal(err)
	}
	m2, err := models.NewBearingRange(2, [2]int{0, 1}, [2]float64{}, mat.NewSymDense(2, []float64{1e-4, 0, 0, 1}))
	if err != nil {
		t.Fatal(err)
	}
	pred := gaussianFrom(t, []float64{10, 10}, 1, 1)
	det := state.Detection{Z: mat.NewVecDense(2, []float64{0.7, 14}), Time: epoch, Model: m2}
	if _, err := u.Update(pred, det); err == nil {
		t.Error("want error for parameters invalid on a 2D state")
	}
}

// A prior covariance that is only semi-definite (zero velocity uncertainty) is
// not positive definite for Cholesky. Stone Soup regularises it instead of
// failing and so must we: no panic, finite output.
func TestUKFToleratesSemiDefinitePrior(t *testing.T) {
	tm, mm := brScenario(t, 0.05)
	p, u := ukfFor(t, tm, mm, testUKF)
	prior := gaussianFrom(t, []float64{30, 1, 20, -1}, 1, 0, 1, 0) // singular
	pred := p.Predict(prior, epoch.Add(time.Second))
	for i := 0; i < 4; i++ {
		if v := pred.Covar.At(i, i); math.IsNaN(v) || v < 0 {
			t.Fatalf("predicted variance[%d] = %v", i, v)
		}
	}
	det, _ := state.NewDetection(mat.NewVecDense(2, []float64{math.Atan2(19, 31), math.Hypot(31, 19)}), pred.Time, nil)
	post, err := u.Update(pred, det)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 4; i++ {
		if math.IsNaN(post.Mean.AtVec(i)) {
			t.Fatalf("posterior mean[%d] is NaN", i)
		}
	}
}

// --- EKF / UKF behaviour --------------------------------------------------

// A target exactly on the sensor has no defined bearing. The EKF's Jacobian is
// singular there and must report an error, never a NaN estimate. The UKF has
// no Jacobian and must produce a finite answer.
func TestZeroRangeIsAnErrorForEKFAndFiniteForUKF(t *testing.T) {
	tm, mm := brScenario(t, 0.05)
	fs := nonlinearFilters(t, tm, mm)
	pred := gaussianFrom(t, []float64{0, 1, 0, 1}, 1, 0.5, 1, 0.5) // mean on the sensor
	det := state.Detection{Z: mat.NewVecDense(2, []float64{0.3, 1.2}), Time: epoch}

	if _, err := fs[0].u.Update(pred, det); err == nil {
		t.Error("EKF: want an error at zero range, got none")
	}
	post, err := fs[1].u.Update(pred, det)
	if err != nil {
		t.Fatalf("UKF: %v", err)
	}
	for i := 0; i < 4; i++ {
		if v := post.Mean.AtVec(i); math.IsNaN(v) || math.IsInf(v, 0) {
			t.Errorf("UKF posterior mean[%d] = %v", i, v)
		}
	}
}

func TestNonlinearPredictZeroIntervalReturnsPrior(t *testing.T) {
	tm, mm := brScenario(t, 0.05)
	prior := crossingPrior(t)
	for _, f := range nonlinearFilters(t, tm, mm) {
		t.Run(f.name, func(t *testing.T) {
			got := f.p.Predict(prior, prior.Time)
			// The EKF is exact; the UKF re-derives the state from sigma points,
			// so allow rounding error.
			testutil.CompareVec(t, "mean", got.Mean, prior.Mean.RawVector().Data, 1e-12)
			testutil.CompareMat(t, "covar", got.Covar, denseRows(mat.DenseCopyOf(prior.Covar)), 1e-12)
		})
	}
}

func TestNonlinearStatesAreImmutable(t *testing.T) {
	tm, mm := brScenario(t, 0.05)
	for _, f := range nonlinearFilters(t, tm, mm) {
		t.Run(f.name, func(t *testing.T) {
			prior := crossingPrior(t)
			priorCopy := prior.Clone()
			p := f.p.Predict(prior, epoch.Add(time.Second))
			if !mat.Equal(prior.Mean, priorCopy.Mean) || !mat.Equal(prior.Covar, priorCopy.Covar) {
				t.Fatal("Predict modified its prior")
			}
			pCopy := p.Clone()
			det := state.Detection{Z: mat.NewVecDense(2, []float64{2.9, 42}), Time: p.Time}
			zCopy := mat.VecDenseCopyOf(det.Z)
			post, err := f.u.Update(p, det)
			if err != nil {
				t.Fatal(err)
			}
			if !mat.Equal(p.Mean, pCopy.Mean) || !mat.Equal(p.Covar, pCopy.Covar) || !mat.Equal(det.Z, zCopy) {
				t.Fatal("Update modified its inputs")
			}
			post.Mean.SetVec(0, 1e9)
			if p.Mean.AtVec(0) == 1e9 {
				t.Fatal("posterior aliases the prediction")
			}
		})
	}
}

// Over a long run on a track that crosses ±π, every posterior must stay
// symmetric positive definite and finite. Neither filter may lose track.
func TestNonlinearLongRunStaysValid(t *testing.T) {
	tm, mm := brScenario(t, 0.05)
	sim := simulateBearingRange(t, tm, mm, crossingPrior(t), 1500, rand.NewPCG(5, 6))
	for _, f := range nonlinearFilters(t, tm, mm) {
		t.Run(f.name, func(t *testing.T) {
			cur := crossingPrior(t)
			var neesSum float64
			for k, s := range sim {
				det, _ := state.NewDetection(s.z, s.ts, nil)
				var err error
				if cur, err = f.u.Update(f.p.Predict(cur, s.ts), det); err != nil {
					t.Fatalf("step %d: %v", k, err)
				}
				requirePD(t, k, cur.Covar)
				for i := 0; i < 4; i++ {
					if v := cur.Mean.AtVec(i); math.IsNaN(v) || math.IsInf(v, 0) {
						t.Fatalf("step %d: mean[%d] = %v", k, i, v)
					}
				}
				neesSum += nees(t, cur, s.truth)
			}
			// Not lost: the error stays small relative to the filter's own
			// covariance. (An absolute limit would be wrong: at ~2 km range a
			// 0.5° bearing is ~17 m of cross-range uncertainty.) A diverged
			// filter has NEES in the hundreds or thousands.
			if avg := neesSum / float64(len(sim)); avg > 10 {
				t.Errorf("average NEES over %d steps = %.1f, want ≲ 4 (state dimension)", len(sim), avg)
			} else {
				t.Logf("average NEES over %d steps = %.2f", len(sim), avg)
			}
		})
	}
}

// Monte Carlo consistency on a track that repeatedly straddles the ±π cut.
// Averaged over many runs, NEES approaches the state dimension (4). A filter
// that mishandles the cut diverges here (NEES in the hundreds), which is what
// this test exists to catch.
//
// The track stays far from the sensor on purpose. An earlier version let the
// target random-walk to within ~1 m of it in 3 of 200 runs; there the EKF's
// linearisation fails (single-step NEES of 10³–10⁴, dragging the average to
// ~14) while the UKF stays consistent. That is a genuine EKF limitation near
// the measurement singularity, not a wrapping problem, and is guarded against
// below so it cannot silently contaminate this test again.
func TestNonlinearConsistencyAcrossPi(t *testing.T) {
	const runs, steps, burn = 200, 40, 5
	tm, mm := brScenario(t, 0.005)
	prior := cutPrior(t)
	src := rand.NewPCG(2026, 1)

	sums := map[string]float64{}
	var n, straddles, total int
	for run := 0; run < runs; run++ {
		sim := simulateBearingRange(t, tm, mm, prior, steps, src)
		for _, s := range sim {
			if r := math.Hypot(s.truth.AtVec(0), s.truth.AtVec(2)); r < 30 {
				t.Fatalf("run %d: target came within %.1f m of the sensor; the scenario is meant to stay far from it", run, r)
			}
		}
		for _, f := range nonlinearFilters(t, tm, mm) {
			cur := prior
			for k, s := range sim {
				p := f.p.Predict(cur, s.ts)
				det, _ := state.NewDetection(s.z, s.ts, nil)
				if f.name == "EKF" {
					total++
					if math.Abs(s.z.AtVec(0)-math.Atan2(p.Mean.AtVec(2), p.Mean.AtVec(0))) > math.Pi {
						straddles++
					}
				}
				var err error
				if cur, err = f.u.Update(p, det); err != nil {
					t.Fatalf("%s run %d step %d: %v", f.name, run, k, err)
				}
				if k >= burn {
					sums[f.name] += nees(t, cur, s.truth)
					if f.name == "EKF" {
						n++
					}
				}
			}
		}
	}
	if straddles < total/50 {
		t.Fatalf("only %d of %d steps straddle ±π; the scenario no longer exercises the cut", straddles, total)
	}
	t.Logf("%d of %d steps straddle ±π", straddles, total)
	for name, sum := range sums {
		got := sum / float64(n)
		t.Logf("%s average NEES = %.3f (expect ≈ 4)", name, got)
		if got < 3.4 || got > 4.8 {
			t.Errorf("%s average NEES = %.3f, want within [3.4, 4.8] of the state dimension 4", name, got)
		}
	}
}

// A non-finite measurement must be refused, never folded into the estimate:
// one NaN would otherwise poison the track permanently. Detections built as
// plain structs bypass state.NewDetection, so the filters check as well.
func TestNonFiniteMeasurementIsRefused(t *testing.T) {
	tm, mm := brScenario(t, 0.05)
	lin, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{5, 0, 0, 5}))
	if err != nil {
		t.Fatal(err)
	}
	kp, ku, _, _ := newKF(t, tm, lin)
	cases := append(nonlinearFilters(t, tm, mm), namedFilter{"KF", kp, ku})
	for _, f := range cases {
		for _, bad := range []float64{math.NaN(), math.Inf(1)} {
			t.Run(fmt.Sprintf("%s/%v", f.name, bad), func(t *testing.T) {
				prior := crossingPrior(t)
				pred := f.p.Predict(prior, epoch.Add(time.Second))
				det := state.Detection{Z: mat.NewVecDense(2, []float64{bad, 50}), Time: pred.Time}
				if _, err := f.u.Update(pred, det); err == nil {
					t.Error("want an error for a non-finite measurement")
				}
			})
		}
	}
}
