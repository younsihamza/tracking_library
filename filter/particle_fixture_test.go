package filter_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/state"
)

// TestParticleUpdateMatchesStoneSoup compares the particle weight update with
// Stone Soup's ParticleUpdater (without resampling) on recorded clouds, linear
// and bearing-range sensors, weights spanning many orders of magnitude: the
// normalised weights, the effective sample size, and the weighted mean and
// covariance. These are deterministic given the particles, so they must match to
// rounding.
func TestParticleUpdateMatchesStoneSoup(t *testing.T) {
	var file fixtures.ParticleFile
	if err := fixtures.LoadPhase6("particle", &file); err != nil {
		t.Fatal(err)
	}
	var worstW, worstMean, worstCov, worstESS float64
	var particles, nonlinear int
	for _, sc := range file.Updates {
		sensor, err := fixtures.BuildSensor(sc.NDim, sc.Sensor)
		if err != nil {
			t.Fatal(err)
		}
		ps := make([]*mat.VecDense, len(sc.Particles))
		for i, p := range sc.Particles {
			ps[i] = mat.NewVecDense(len(p), p)
		}
		pred, err := filter.NewParticleState(ps, sc.LogWeights, smootherEpoch)
		if err != nil {
			t.Fatal(err)
		}
		// ESSFraction 0 is invalid, and 1 would resample; a tiny positive value never resamples.
		upd, err := filter.NewParticleUpdater(filter.ParticleUpdaterConfig{Model: sensor, Resampler: filter.SystematicResampler{},
			ESSFraction: 1e-12, Rng: rand.New(rand.NewPCG(1, 1))})
		if err != nil {
			t.Fatal(err)
		}
		det, err := state.NewDetection(mat.NewVecDense(len(sc.Z), sc.Z), smootherEpoch, sensor)
		if err != nil {
			t.Fatal(err)
		}
		post, err := upd.Update(pred, det)
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}
		particles += post.N()
		if sc.Nonlinear {
			nonlinear++
		}
		for i, w := range sc.PosteriorLogWeights {
			// Compare the weights themselves, not their logs: a log of -40 is a
			// weight of 4e-18, and the two libraries need only agree on that
			// to the precision of the weights that matter.
			d := math.Abs(math.Exp(post.LogWeights[i])-math.Exp(w)) / (math.Exp(w) + 1e-300)
			dl := math.Abs(post.LogWeights[i]-w) / (1 + math.Abs(w))
			worstW = math.Max(worstW, dl)
			if dl > 1e-9 {
				t.Errorf("%s particle %d: log weight %.12g, Stone Soup %.12g (weights %.6g vs %.6g, relative %.2g)",
					sc.Name, i, post.LogWeights[i], w, math.Exp(post.LogWeights[i]), math.Exp(w), d)
			}
		}
		est := post.Estimate()
		for i, v := range sc.Mean {
			d := math.Abs(est.Mean.AtVec(i)-v) / (1 + math.Abs(v))
			worstMean = math.Max(worstMean, d)
			if d > 1e-9 {
				t.Errorf("%s: mean[%d] = %.12g, Stone Soup %.12g", sc.Name, i, est.Mean.AtVec(i), v)
			}
		}
		for i := range sc.Covar {
			for j, v := range sc.Covar[i] {
				d := math.Abs(est.Covar.At(i, j)-v) / (1 + math.Abs(v))
				worstCov = math.Max(worstCov, d)
				if d > 1e-9 {
					t.Errorf("%s: covar[%d][%d] = %.12g, Stone Soup %.12g", sc.Name, i, j, est.Covar.At(i, j), v)
				}
			}
		}
		d := math.Abs(post.ESS()-sc.ESS) / sc.ESS
		worstESS = math.Max(worstESS, d)
		if d > 1e-9 {
			t.Errorf("%s: ESS %.12g, Stone Soup %.12g", sc.Name, post.ESS(), sc.ESS)
		}
		if t.Failed() {
			return
		}
	}
	t.Logf("%d updates (%d particles, %d with a bearing-range sensor) agree with Stone Soup %s: worst relative difference log weight %.2g, mean %.2g, covariance %.2g, ESS %.2g",
		len(file.Updates), particles, nonlinear, file.StoneSoupVer, worstW, worstMean, worstCov, worstESS)
}

// TestSystematicResamplingMatchesStoneSoup compares the indices chosen with
// Stone Soup's SystematicResampler when its single random offset is fixed, over
// random weights, many exact ties, equal weights and impossible particles.
func TestSystematicResamplingMatchesStoneSoup(t *testing.T) {
	var file fixtures.ParticleFile
	if err := fixtures.LoadPhase6("particle", &file); err != nil {
		t.Fatal(err)
	}
	var total int
	for _, sc := range file.Resamples {
		got := filter.SystematicIndices(sc.Weights, sc.U)
		if len(got) != len(sc.Indices) {
			t.Fatalf("%s: %d indices, Stone Soup %d", sc.Name, len(got), len(sc.Indices))
		}
		for i := range got {
			if got[i] != sc.Indices[i] {
				t.Fatalf("%s: index %d is %d, Stone Soup %d", sc.Name, i, got[i], sc.Indices[i])
			}
		}
		total += len(got)
	}
	t.Logf("%d resamplings, %d indices identical to Stone Soup %s", len(file.Resamples), total, file.StoneSoupVer)
	_ = fmt.Sprint
}
