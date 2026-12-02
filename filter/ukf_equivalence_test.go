package filter

import (
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// The unscented filter keeps its sigma points in one flat slice and reuses
// scratch space. These tests hold it to the plain construction it replaced (a
// matrix of points, a copy per point, a fresh matrix for every intermediate),
// to the last bit.

func oldSigmaPoints(mean *mat.VecDense, covar *mat.SymDense, p UKFParams) (pts *mat.Dense, wm, wc []float64) {
	n := mean.Len()
	nf := float64(n)
	a2 := p.Alpha * p.Alpha
	lambda := a2*(nf+p.Kappa) - nf
	c := nf + lambda
	var l mat.Matrix
	var chol mat.Cholesky
	if chol.Factorize(covar) {
		var lt mat.TriDense
		chol.LTo(&lt)
		l = &lt
	} else {
		l = mathutil.CholeskyEps(covar)
	}
	scale := math.Sqrt(c)
	pts = mat.NewDense(n, 2*n+1, nil)
	for r := 0; r < n; r++ {
		pts.Set(r, 0, mean.AtVec(r))
	}
	for i := 0; i < n; i++ {
		for r := 0; r < n; r++ {
			d := scale * l.At(r, i)
			pts.Set(r, 1+i, mean.AtVec(r)+d)
			pts.Set(r, 1+n+i, mean.AtVec(r)-d)
		}
	}
	wm = make([]float64, 2*n+1)
	wc = make([]float64, 2*n+1)
	for i := range wm {
		wm[i] = 0.5 / c
		wc[i] = 0.5 / c
	}
	wm[0] = lambda / c
	wc[0] = lambda/c + (1 - a2 + p.Beta)
	return pts, wm, wc
}

func oldPredict(tm models.TransitionModel, params UKFParams, prior state.GaussianState, t time.Time) state.GaussianState {
	dt := t.Sub(prior.Time)
	n := prior.NDim()
	pts, wm, wc := oldSigmaPoints(prior.Mean, prior.Covar, params)
	nPts := 2*n + 1
	prop := mat.NewDense(n, nPts, nil)
	for i := 0; i < nPts; i++ {
		prop.SetCol(i, tm.Function(mat.NewVecDense(n, mat.Col(nil, i, pts)), dt).RawVector().Data)
	}
	mean := mat.NewVecDense(n, nil)
	for r := 0; r < n; r++ {
		mean.SetVec(r, weightedMean(mat.Row(nil, r, prop), wm))
	}
	d := mat.NewDense(n, nPts, nil)
	dw := mat.NewDense(n, nPts, nil)
	for i := 0; i < nPts; i++ {
		for r := 0; r < n; r++ {
			v := prop.At(r, i) - mean.AtVec(r)
			d.Set(r, i, v)
			dw.Set(r, i, v*wc[i])
		}
	}
	var cov mat.Dense
	cov.Mul(dw, d.T())
	cov.Add(&cov, tm.Covar(dt))
	return state.GaussianState{Mean: mean, Covar: mathutil.Symmetrize(&cov), Time: t}
}

func oldPredictMeasurement(m models.MeasurementModel, params UKFParams, pred state.GaussianState) state.MeasurementPrediction {
	n, nm := pred.NDim(), m.NDimMeas()
	pts, wm, wc := oldSigmaPoints(pred.Mean, pred.Covar, params)
	nPts := 2*n + 1
	zs := mat.NewDense(nm, nPts, nil)
	for i := 0; i < nPts; i++ {
		zs.SetCol(i, m.Function(mat.NewVecDense(n, mat.Col(nil, i, pts))).RawVector().Data)
	}
	angular := make(map[int]bool)
	if am, ok := m.(models.AngularMeasurement); ok {
		for _, idx := range am.AngleIndices() {
			angular[idx] = true
		}
	}
	zMean := mat.NewVecDense(nm, nil)
	for r := 0; r < nm; r++ {
		row := mat.Row(nil, r, zs)
		if angular[r] {
			zMean.SetVec(r, mathutil.CircularMean(row, wm))
		} else {
			zMean.SetVec(r, weightedMean(row, wm))
		}
	}
	dz := mat.NewDense(nm, nPts, nil)
	dzw := mat.NewDense(nm, nPts, nil)
	dx := mat.NewDense(n, nPts, nil)
	for i := 0; i < nPts; i++ {
		res := m.Residual(mat.NewVecDense(nm, mat.Col(nil, i, zs)), zMean)
		for r := 0; r < nm; r++ {
			dz.Set(r, i, res.AtVec(r))
			dzw.Set(r, i, res.AtVec(r)*wc[i])
		}
		for r := 0; r < n; r++ {
			dx.Set(r, i, (pts.At(r, i)-pred.Mean.AtVec(r))*wc[i])
		}
	}
	var pzz, pxz mat.Dense
	pzz.Mul(dzw, dz.T())
	pzz.Add(&pzz, m.Covar())
	pxz.Mul(dx, dz.T())
	return state.MeasurementPrediction{Mean: zMean, Covar: mathutil.Symmetrize(&pzz), CrossCovar: &pxz}
}

func bitEqual(a, b mat.Matrix) bool {
	ar, ac := a.Dims()
	br, bc := b.Dims()
	if ar != br || ac != bc {
		return false
	}
	for i := 0; i < ar; i++ {
		for j := 0; j < ac; j++ {
			if math.Float64bits(a.At(i, j)) != math.Float64bits(b.At(i, j)) {
				return false
			}
		}
	}
	return true
}

func TestUKFEqualsThePlainConstruction(t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 4))
	cvx, _ := models.NewConstantVelocity(0.3)
	cvy, _ := models.NewConstantVelocity(0.3)
	motion, _ := models.NewCombined(cvx, cvy)
	linear, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{4, 0.5, 0.5, 9}))
	radar, _ := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{3, -2}, mat.NewSymDense(2, []float64{1e-4, 0, 0, 2}))
	params := []UKFParams{{Alpha: 0.5, Beta: 2, Kappa: 0}, {Alpha: 1, Beta: 2, Kappa: -1}, {Alpha: 0.1, Beta: 0, Kappa: 3}}

	checked := 0
	for trial := 0; trial < 400; trial++ {
		// Includes a nearly singular covariance, which takes the eps-clipped path.
		var diag [4]float64
		for i := range diag {
			diag[i] = math.Pow(10, rng.Float64()*6-3)
		}
		if trial%10 == 0 {
			diag[1] = 0
		}
		cov := mat.NewSymDense(4, []float64{
			diag[0], 0.1 * rng.Float64(), 0, 0,
			0, diag[1], 0, 0,
			0, 0, diag[2], 0.1 * rng.Float64(),
			0, 0, 0, diag[3]})
		// Near the ±π cut of the radar, and away from it.
		x := []float64{-50 + 20*rng.NormFloat64(), rng.NormFloat64(), 2 * rng.NormFloat64(), rng.NormFloat64()}
		if trial%2 == 0 {
			x[0], x[2] = 100*rng.NormFloat64(), 100*rng.NormFloat64()
		}
		prior, err := state.NewGaussianState(mat.NewVecDense(4, x), cov, time.Unix(0, 0))
		if err != nil {
			t.Fatal(err)
		}
		p := params[trial%len(params)]
		dt := time.Duration(rng.IntN(5000)) * time.Millisecond
		at := prior.Time.Add(dt)

		up, err := NewUnscentedKalmanPredictor(motion, p)
		if err != nil {
			t.Fatal(err)
		}
		got := up.Predict(prior, at)
		want := oldPredict(motion, p, prior, at)
		if !bitEqual(got.Mean, want.Mean) || !bitEqual(got.Covar, want.Covar) {
			t.Fatalf("trial %d: Predict differs from the plain construction", trial)
		}
		for _, m := range []models.MeasurementModel{linear, radar} {
			uu, _ := NewUnscentedKalmanUpdater(m, p)
			g := uu.PredictMeasurement(got, m)
			w := oldPredictMeasurement(m, p, got)
			if !bitEqual(g.Mean, w.Mean) || !bitEqual(g.Covar, w.Covar) || !bitEqual(g.CrossCovar, w.CrossCovar) {
				t.Fatalf("trial %d: PredictMeasurement differs from the plain construction", trial)
			}
			checked++
		}
	}
	t.Logf("%d predictions and %d measurement predictions identical to the last bit", 400, checked)
}
