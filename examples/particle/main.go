// A particle filter on a posterior no Gaussian can describe.
//
// A sensor at the origin measures only the distance to a target. The filter
// starts with a vague idea of where the target is (somewhere around (50, 0),
// give or take 25 m on each axis) and receives one reading: 60 m. That says "on a
// circle of radius 60", so the posterior is an arc, curved and far from
// Gaussian. The program computes the exact posterior numerically on a grid and
// compares the particle filter, the unscented Kalman filter and the extended
// Kalman filter with it.
//
//	go run ./examples/particle
package main

import (
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// rangeOnly measures the distance from the origin to the position part of the
// state [x, vx, y, vy].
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

var _ models.MeasurementModel = rangeOnly{}

func main() {
	const (
		priorSD = 25.0 // metres, each axis
		reading = 60.0 // metres
		sigma   = 2.0  // sensor noise, metres
	)
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)
	cov := mat.NewSymDense(4, []float64{priorSD * priorSD, 0, 0, 0, 0, 1, 0, 0, 0, 0, priorSD * priorSD, 0, 0, 0, 0, 1})
	prior, err := state.NewGaussianState(mat.NewVecDense(4, []float64{50, 0, 0, 0}), cov, t0)
	check(err)
	sensor := rangeOnly{sigma}
	det, err := state.NewDetection(mat.NewVecDense(1, []float64{reading}), t0, sensor)
	check(err)

	// The exact posterior, by brute force over a fine grid.
	gm, gc := grid(priorSD, reading, sigma)

	// Particle filter: 200,000 particles drawn from the prior, weighted by the reading.
	rng := rand.New(rand.NewPCG(1, 2))
	cloud, err := filter.SampleGaussian(prior, 200000, rng)
	check(err)
	updater, err := filter.NewParticleUpdater(filter.ParticleUpdaterConfig{
		Model: sensor, Resampler: filter.SystematicResampler{}, ESSFraction: 0.5, Rng: rng})
	check(err)
	posterior, err := updater.Update(cloud, det)
	check(err)
	pf := posterior.Estimate()

	ukfU, err := filter.NewUnscentedKalmanUpdater(sensor, filter.UKFParams{Alpha: 1, Beta: 2, Kappa: 0})
	check(err)
	ukf, err := ukfU.Update(prior, det)
	check(err)
	ekfU, err := filter.NewExtendedKalmanUpdater(sensor)
	check(err)
	ekf, err := ekfU.Update(prior, det)
	check(err)

	fmt.Println("Posterior of the position after one range reading (mean, then variances of x and y):")
	fmt.Printf("  %-26s mean (%5.2f, %5.2f)   var x %6.1f   var y %6.1f\n", "exact (grid)", gm[0], gm[1], gc[0][0], gc[1][1])
	show := func(name string, g state.GaussianState) {
		err := math.Hypot(g.Mean.AtVec(0)-gm[0], g.Mean.AtVec(2)-gm[1])
		fmt.Printf("  %-26s mean (%5.2f, %5.2f)   var x %6.1f   var y %6.1f   (mean off by %.2f m)\n",
			name, g.Mean.AtVec(0), g.Mean.AtVec(2), g.Covar.At(0, 0), g.Covar.At(2, 2), err)
	}
	show("particle filter (200,000)", pf)
	show("unscented Kalman filter", ukf)
	show("extended Kalman filter", ekf)
	fmt.Println("\nThe extended filter linearises where the range depends on x alone, so it learns")
	fmt.Println("nothing about y and is far too sure about x. The particle filter reproduces the arc.")
}

// grid integrates the exact posterior of the position over a fine grid.
func grid(sd, z, sigma float64) (mean [2]float64, cov [2][2]float64) {
	const h = 0.25
	var w, mx, my, mxx, mxy, myy float64
	for x := 50 - 7*sd; x <= 50+7*sd; x += h {
		for y := -7 * sd; y <= 7*sd; y += h {
			dx, dy := (x-50)/sd, y/sd
			r := math.Hypot(x, y)
			p := math.Exp(-0.5*(dx*dx+dy*dy)) * math.Exp(-0.5*(z-r)*(z-r)/(sigma*sigma))
			w += p
			mx, my, mxx, mxy, myy = mx+p*x, my+p*y, mxx+p*x*x, mxy+p*x*y, myy+p*y*y
		}
	}
	mean = [2]float64{mx / w, my / w}
	cov = [2][2]float64{{mxx/w - mean[0]*mean[0], mxy/w - mean[0]*mean[1]}, {mxy/w - mean[0]*mean[1], myy/w - mean[1]*mean[1]}}
	return mean, cov
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
