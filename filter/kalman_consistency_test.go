package filter_test

import (
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat/distmv"

	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// TestKalmanConsistencyIrregularMultiSensor is a Monte Carlo consistency check
// on the hard scenario: 6D constant acceleration with different noise per
// axis, random time steps (including zero-length ones), two sensors with
// different measurement dimensions and a correlated R, and 30% missed
// detections. For a correct filter the average NEES approaches the state
// dimension (6) and the average NIS for each sensor approaches its measurement
// dimension (2 and 4); both are only possible if the whole chain (F, Q, H, R,
// per-detection models, dropouts) agrees with the simulated truth.
func TestKalmanConsistencyIrregularMultiSensor(t *testing.T) {
	const (
		runs     = 300
		steps    = 80
		burn     = 10
		pMissed  = 0.3
		relTol   = 0.08
		stateDim = 6
	)
	tm := combine2D(t, models.NewConstantAcceleration, 0.1, 0.02)
	sensorA, err := models.NewLinearGaussian(6, []int{0, 3}, mat.NewSymDense(2, []float64{4, 0, 0, 4}))
	if err != nil {
		t.Fatal(err)
	}
	sensorB, err := models.NewLinearGaussian(6, []int{0, 3, 1, 4}, mat.NewSymDense(4, []float64{
		2.0, 0.5, 0.2, 0.0,
		0.5, 2.0, 0.0, 0.2,
		0.2, 0.0, 0.5, 0.1,
		0.0, 0.2, 0.1, 0.5}))
	if err != nil {
		t.Fatal(err)
	}
	sensors := []models.MeasurementModel{sensorA, sensorB}

	pred, upd, _, _ := newKF(t, tm, sensorA)

	priorCov := mat.NewSymDense(6, []float64{
		2.0, 0.3, 0, 0, 0, 0,
		0.3, 1.0, 0, 0, 0, 0,
		0, 0, 0.5, 0, 0, 0,
		0, 0, 0, 2.0, 0.3, 0,
		0, 0, 0, 0.3, 1.0, 0,
		0, 0, 0, 0, 0, 0.5})
	prior := gaussian(t, mat.NewVecDense(6, []float64{0, 1, 0.1, 0, -1, 0.2}), priorCov)

	src := rand.NewPCG(2024, 7)
	rng := rand.New(rand.NewPCG(99, 100))
	priorN, ok := distmv.NewNormal(prior.Mean.RawVector().Data, prior.Covar, src)
	if !ok {
		t.Fatal("prior not PD")
	}
	measN := make([]*distmv.Normal, len(sensors))
	for i, s := range sensors {
		if measN[i], ok = distmv.NewNormal(make([]float64, s.NDimMeas()), s.Covar(), src); !ok {
			t.Fatalf("sensor %d R not PD", i)
		}
	}
	// Process-noise samplers per interval; dt = 0 has Q = 0 and needs none.
	dts := []time.Duration{0, 250 * time.Millisecond, 500 * time.Millisecond, time.Second, 2500 * time.Millisecond, 10 * time.Second}
	procN := map[time.Duration]*distmv.Normal{}
	for _, dt := range dts {
		if dt == 0 {
			continue
		}
		if procN[dt], ok = distmv.NewNormal(make([]float64, 6), tm.Covar(dt), src); !ok {
			t.Fatalf("Q(%v) not PD", dt)
		}
	}

	var neesSum float64
	var neesN int
	nisSum := make([]float64, len(sensors))
	nisN := make([]int, len(sensors))

	for run := 0; run < runs; run++ {
		truth := mat.NewVecDense(6, priorN.Rand(nil))
		est, now := prior, time.Duration(0)
		for k := 1; k <= steps; k++ {
			dt := dts[rng.IntN(len(dts))]
			now += dt
			ts := epoch.Add(now)
			truth = tm.Function(truth, dt)
			if dt > 0 {
				truth.AddVec(truth, mat.NewVecDense(6, procN[dt].Rand(nil)))
			}

			p := pred.Predict(est, ts)
			est = p
			if rng.Float64() >= pMissed {
				si := rng.IntN(len(sensors))
				z := mat.NewVecDense(sensors[si].NDimMeas(), measN[si].Rand(nil))
				z.AddVec(z, sensors[si].Function(truth))
				det, err := state.NewDetection(z, ts, sensors[si])
				if err != nil {
					t.Fatal(err)
				}
				if k > burn {
					nisSum[si] += nis(t, upd.PredictMeasurement(p, sensors[si]), sensors[si], det)
					nisN[si]++
				}
				if est, err = upd.Update(p, det); err != nil {
					t.Fatalf("run %d step %d: %v", run, k, err)
				}
			}
			if k > burn {
				neesSum += nees(t, est, truth)
				neesN++
			}
		}
	}

	check := func(name string, got, want float64) {
		t.Logf("%s = %.3f (expect ≈ %g)", name, got, want)
		if got < want*(1-relTol) || got > want*(1+relTol) {
			t.Errorf("%s = %.3f, want within %.0f%% of %g", name, got, relTol*100, want)
		}
	}
	check("average NEES", neesSum/float64(neesN), stateDim)
	for i, s := range sensors {
		if nisN[i] == 0 {
			t.Fatalf("sensor %d never produced an update", i)
		}
		check("average NIS sensor "+string(rune('A'+i)), nisSum[i]/float64(nisN[i]), float64(s.NDimMeas()))
	}
}

// nis returns the normalized innovation squared νᵀ S⁻¹ ν of a detection.
func nis(t testing.TB, mp state.MeasurementPrediction, m models.MeasurementModel, det state.Detection) float64 {
	t.Helper()
	nu := m.Residual(det.Z, mp.Mean)
	var chol mat.Cholesky
	if !chol.Factorize(mp.Covar) {
		t.Fatal("innovation covariance not PD")
	}
	var sol mat.VecDense
	if err := chol.SolveVecTo(&sol, nu); err != nil {
		t.Fatal(err)
	}
	return mat.Dot(nu, &sol)
}

// nees returns the normalized estimation error squared eᵀ P⁻¹ e.
func nees(t testing.TB, est state.GaussianState, truth mat.Vector) float64 {
	t.Helper()
	var e mat.VecDense
	e.SubVec(est.Mean, truth)
	var chol mat.Cholesky
	if !chol.Factorize(est.Covar) {
		t.Fatal("estimate covariance not PD")
	}
	var sol mat.VecDense
	if err := chol.SolveVecTo(&sol, &e); err != nil {
		t.Fatal(err)
	}
	return mat.Dot(&e, &sol)
}
