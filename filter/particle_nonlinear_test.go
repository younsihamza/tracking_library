package filter_test

import (
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// rangeOnly is a sensor at the origin that measures only the distance to the
// target in the (x, y) plane of the state [x, vx, y, vy]. One such measurement
// says "on a circle", so the posterior is an arc: the standard example where a
// Gaussian approximation goes wrong.
type rangeOnly struct{ sigma float64 }

func (rangeOnly) NDimState() int { return 4 }
func (rangeOnly) NDimMeas() int  { return 1 }
func (rangeOnly) Function(x mat.Vector) *mat.VecDense {
	return mat.NewVecDense(1, []float64{math.Hypot(x.AtVec(0), x.AtVec(2))})
}
func (rangeOnly) Jacobian(x mat.Vector) mat.Matrix {
	r := math.Hypot(x.AtVec(0), x.AtVec(2))
	return mat.NewDense(1, 4, []float64{x.AtVec(0) / r, 0, x.AtVec(2) / r, 0})
}
func (m rangeOnly) Covar() mat.Symmetric { return mat.NewSymDense(1, []float64{m.sigma * m.sigma}) }
func (rangeOnly) Residual(z, zp mat.Vector) *mat.VecDense {
	return mat.NewVecDense(1, []float64{z.AtVec(0) - zp.AtVec(0)})
}

// gridPosterior integrates the exact posterior of the position (x, y) over a
// fine grid: a Gaussian prior times the range likelihood. It returns the mean
// and the covariance. It shares nothing with any filter.
func gridPosterior(priorMean, priorSD [2]float64, z, sigma float64) (mean [2]float64, cov [2][2]float64) {
	const h = 0.25
	lo := [2]float64{priorMean[0] - 7*priorSD[0], priorMean[1] - 7*priorSD[1]}
	hi := [2]float64{priorMean[0] + 7*priorSD[0], priorMean[1] + 7*priorSD[1]}
	var wSum, mx, my, mxx, mxy, myy float64
	for x := lo[0]; x <= hi[0]; x += h {
		for y := lo[1]; y <= hi[1]; y += h {
			dx, dy := (x-priorMean[0])/priorSD[0], (y-priorMean[1])/priorSD[1]
			r := math.Hypot(x, y)
			w := math.Exp(-0.5*(dx*dx+dy*dy)) * math.Exp(-0.5*(z-r)*(z-r)/(sigma*sigma))
			wSum += w
			mx += w * x
			my += w * y
			mxx += w * x * x
			mxy += w * x * y
			myy += w * y * y
		}
	}
	mean = [2]float64{mx / wSum, my / wSum}
	cov = [2][2]float64{{mxx/wSum - mean[0]*mean[0], mxy/wSum - mean[0]*mean[1]}, {mxy/wSum - mean[0]*mean[1], myy/wSum - mean[1]*mean[1]}}
	return mean, cov
}

// TestParticleFilterCapturesANonGaussianPosterior is the case the particle filter
// exists for. One range measurement of a target the filter has only a vague idea
// about leaves a curved, arc-shaped posterior. The reference is the posterior
// integrated numerically on a grid; the particle filter, the extended Kalman
// filter and the unscented Kalman filter are each scored on how far their mean
// and covariance are from it.
//
// Measured (prior N((50, 0), 25² I), z = 60, σ = 2; mean error in metres,
// covariance error as a fraction of the exact covariance's norm):
//
//	grid (exact)               mean (53.28, 0.00)  Pxx 95.6  Pyy 666.0
//	particle filter, 200,000   0.29 m   1.6%
//	unscented Kalman filter    0.67 m   6.6%
//	extended Kalman filter     6.66 m  14.9%   (Pxx 4.0: it believes it knows x to ±2 m)
//
// The extended filter linearises at the prior mean, where the range depends
// on x alone, so it learns nothing about y and is far too sure about x. The
// unscented filter is much better but still a Gaussian; the particle filter is
// limited only by its sample (the 0.29 m is Monte-Carlo noise).
func TestParticleFilterCapturesANonGaussianPosterior(t *testing.T) {
	const (
		sd    = 25.0
		z     = 60.0
		sigma = 2.0
	)
	prior := gaussianPrior(t, []float64{50, 0, 0, 0}, []float64{sd * sd, 1, sd * sd, 1})
	model := rangeOnly{sigma}
	det, err := state.NewDetection(mat.NewVecDense(1, []float64{z}), smootherEpoch, model)
	if err != nil {
		t.Fatal(err)
	}
	gridMean, gridCov := gridPosterior([2]float64{50, 0}, [2]float64{sd, sd}, z, sigma)

	score := func(name string, mx, my, cxx, cxy, cyy float64) (meanErr, covErr float64) {
		meanErr = math.Hypot(mx-gridMean[0], my-gridMean[1])
		d := [3]float64{cxx - gridCov[0][0], cxy - gridCov[0][1], cyy - gridCov[1][1]}
		ref := math.Sqrt(gridCov[0][0]*gridCov[0][0] + 2*gridCov[0][1]*gridCov[0][1] + gridCov[1][1]*gridCov[1][1])
		covErr = math.Sqrt(d[0]*d[0]+2*d[1]*d[1]+d[2]*d[2]) / ref
		t.Logf("%-22s mean (%.2f, %.2f)  covariance xx %.1f xy %.1f yy %.1f   mean error %.2f m, covariance error %.1f%%",
			name, mx, my, cxx, cxy, cyy, meanErr, 100*covErr)
		return meanErr, covErr
	}
	t.Logf("%-22s mean (%.2f, %.2f)  covariance xx %.1f xy %.1f yy %.1f", "grid (exact)", gridMean[0], gridMean[1], gridCov[0][0], gridCov[0][1], gridCov[1][1])

	// Particle filter.
	cloud, _ := filter.SampleGaussian(prior, 200000, newRng(41, 42))
	u := mustUpdater(t, filter.ParticleUpdaterConfig{Model: model, Resampler: filter.SystematicResampler{}, ESSFraction: 0.5, Rng: newRng(43, 44)})
	post, err := u.Update(cloud, det)
	if err != nil {
		t.Fatal(err)
	}
	e := post.Estimate()
	pfMean, pfCov := score("particle filter (200k)", e.Mean.AtVec(0), e.Mean.AtVec(2), e.Covar.At(0, 0), e.Covar.At(0, 2), e.Covar.At(2, 2))

	// Extended and unscented Kalman filters.
	ekf, _ := filter.NewExtendedKalmanUpdater(model)
	pe, err := ekf.Update(prior, det)
	if err != nil {
		t.Fatal(err)
	}
	ekfMean, ekfCov := score("extended Kalman filter", pe.Mean.AtVec(0), pe.Mean.AtVec(2), pe.Covar.At(0, 0), pe.Covar.At(0, 2), pe.Covar.At(2, 2))
	ukf, err := filter.NewUnscentedKalmanUpdater(model, filter.UKFParams{Alpha: 1.0, Beta: 2.0, Kappa: 0.0})
	if err != nil {
		t.Fatal(err)
	}
	pu, err := ukf.Update(prior, det)
	if err != nil {
		t.Fatal(err)
	}
	ukfMean, ukfCov := score("unscented Kalman filter", pu.Mean.AtVec(0), pu.Mean.AtVec(2), pu.Covar.At(0, 0), pu.Covar.At(0, 2), pu.Covar.At(2, 2))

	if pfMean > 0.5 || pfCov > 0.03 {
		t.Errorf("the particle filter should reproduce the grid posterior: mean error %.2f m, covariance error %.1f%%", pfMean, 100*pfCov)
	}
	if !(ekfMean > 10*pfMean) || !(ekfCov > 4*pfCov) {
		t.Errorf("the extended Kalman filter (mean error %.2f m, covariance error %.1f%%) should be far worse than the particle filter (%.2f m, %.1f%%)",
			ekfMean, 100*ekfCov, pfMean, 100*pfCov)
	}
	if !(pfMean < 0.7*ukfMean) || !(pfCov < 0.7*ukfCov) {
		t.Errorf("the particle filter (%.2f m, %.1f%%) should beat the unscented Kalman filter (%.2f m, %.1f%%) on both",
			pfMean, 100*pfCov, ukfMean, 100*ukfCov)
	}
}

// TestParticleFilterWithHeavyTailedNoise uses what only a particle filter can
// take: a measurement likelihood that is not Gaussian. Every tenth position
// measurement is an outlier (off by tens of metres). A Kalman filter treats it
// as a true reading and is thrown; a particle filter with a Student-t likelihood
// (heavy tails, so an outlier is merely unlikely, not impossible-and-decisive)
// shrugs it off.
//
// Measured over 40 runs of 60 scans with 10% outliers: RMS position error
// 10.66 m for the Kalman filter, 2.33 m for the particle filter.
func TestParticleFilterWithHeavyTailedNoise(t *testing.T) {
	if testing.Short() {
		t.Skip("measurement over many simulated runs")
	}
	r := newIMMRig(t)
	const runs, steps, n = 40, 60, 2000
	const nu, scale = 3.0, 3.0 // Student-t degrees of freedom and scale of each coordinate

	studentLogPDF := func(resid float64) float64 { // up to a constant
		return -0.5 * (nu + 1) * math.Log(1+resid*resid/(nu*scale*scale))
	}
	var seKF, sePF float64
	var count int
	for run := 0; run < runs; run++ {
		rng := newRng(uint64(run)+201, 9)
		prior := gaussianPrior(t, []float64{0, 3, 0, 1}, []float64{9, 1, 9, 1})
		kf, kp := prior, mustKP(t, r.cv)
		cloud, _ := filter.SampleGaussian(prior, n, rng)
		pp, _ := filter.NewParticlePredictor(r.cv, rng)
		u := mustUpdater(t, filter.ParticleUpdaterConfig{Resampler: filter.SystematicResampler{}, ESSFraction: 0.5, Rng: rng,
			LogLikelihood: func(det state.Detection, x mat.Vector) float64 {
				return studentLogPDF(det.Z.AtVec(0)-x.AtVec(0)) + studentLogPDF(det.Z.AtVec(1)-x.AtVec(2))
			}})
		x, y := 0.0, 0.0
		for k := 1; k <= steps; k++ {
			x, y = x+3, y+1
			zx, zy := x+rng.NormFloat64()*3, y+rng.NormFloat64()*3
			if k%10 == 0 { // an outlier
				zx, zy = zx+(rng.Float64()*2-1)*80, zy+(rng.Float64()*2-1)*80
			}
			d := r.det(t, stepTime(k), zx, zy)
			var err error
			if kf, err = r.upd.Update(kp.Predict(kf, stepTime(k)), d); err != nil {
				t.Fatal(err)
			}
			if cloud, err = u.Update(pp.Predict(cloud, stepTime(k)), d); err != nil {
				t.Fatal(err)
			}
			if k > 5 {
				est := cloud.Estimate()
				ef := math.Hypot(kf.Mean.AtVec(0)-x, kf.Mean.AtVec(2)-y)
				ep := math.Hypot(est.Mean.AtVec(0)-x, est.Mean.AtVec(2)-y)
				seKF, sePF = seKF+ef*ef, sePF+ep*ep
				count++
			}
		}
	}
	rmsKF, rmsPF := math.Sqrt(seKF/float64(count)), math.Sqrt(sePF/float64(count))
	t.Logf("RMS position error with 10%% outliers: Kalman filter %.2f m, particle filter with a Student-t likelihood %.2f m", rmsKF, rmsPF)
	if !(rmsPF < 0.6*rmsKF) {
		t.Errorf("the robust particle filter (%.2f m) should be far better than the Kalman filter (%.2f m)", rmsPF, rmsKF)
	}
	_ = time.Second
}

func mustKP(t testing.TB, tm models.TransitionModel) *filter.KalmanPredictor {
	t.Helper()
	p, err := filter.NewKalmanPredictor(tm)
	if err != nil {
		t.Fatal(err)
	}
	return p
}
