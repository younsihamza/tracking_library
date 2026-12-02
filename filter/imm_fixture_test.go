package filter_test

import (
	"fmt"
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// immModes builds the modes of a scenario for a position sensor with the given
// noise standard deviation per axis.
func immModes(t testing.TB, specs []fixtures.IMMMode, noiseSD float64) ([]filter.Mode, *models.LinearGaussian) {
	t.Helper()
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{noiseSD * noiseSD, 0, 0, noiseSD * noiseSD}))
	if err != nil {
		t.Fatal(err)
	}
	upd, err := filter.NewKalmanUpdater(sensor)
	if err != nil {
		t.Fatal(err)
	}
	var modes []filter.Mode
	for _, sp := range specs {
		var tm models.TransitionModel
		switch sp.Type {
		case "cv":
			cvx, _ := models.NewConstantVelocity(sp.Qx)
			cvy, _ := models.NewConstantVelocity(sp.Qy)
			tm, err = models.NewCombined(cvx, cvy)
		case "turn":
			tm, err = models.NewKnownTurnRate(sp.Qx, sp.Qy, sp.Omega)
		default:
			t.Fatalf("unknown mode type %q", sp.Type)
		}
		if err != nil {
			t.Fatal(err)
		}
		pred, _ := filter.NewKalmanPredictor(tm)
		modes = append(modes, filter.Mode{Predictor: pred, Updater: upd})
	}
	return modes, sensor
}

func closeTo(got, want, tol float64) (float64, bool) {
	d := math.Abs(got-want) / (1 + math.Abs(want))
	return d, d <= tol
}

// TestIMMMatchesFilterPy replays manoeuvring-target runs (two to four modes:
// constant velocity, left and right turns, a noisier constant velocity; steps of
// 0.5, 1 and 2 s; random sticky Markov chains) through FilterPy's
// IMMEstimator and compares, at every step, each mode's predicted and posterior
// estimate, the predicted and posterior mode probabilities and the combined
// estimate (the likelihoods enter through the posterior probabilities; Go does
// not expose them separately). Stone Soup 1.9.1 has no IMM, so FilterPy is the
// reference; its F and Q come from Stone Soup's models.
//
// Every step has a detection: FilterPy does not propagate the mode
// probabilities through the Markov chain on a coast, so missed detections have
// no reference there (they are tested against the definition instead).
func TestIMMMatchesFilterPy(t *testing.T) {
	var file fixtures.IMMFile
	if err := fixtures.LoadPhase6("imm", &file); err != nil {
		t.Fatal(err)
	}
	const tol = 1e-9
	var steps, quantities int
	var worst float64
	check := func(ctx string, got, want float64) {
		quantities++
		d, ok := closeTo(got, want, tol)
		worst = math.Max(worst, d)
		if !ok {
			t.Errorf("%s: %.15g, FilterPy %.15g (relative difference %.2g)", ctx, got, want, d)
		}
	}

	for _, sc := range file.Scenarios {
		modes, sensor := immModes(t, sc.Modes, sc.NoiseSD)
		imm, err := filter.NewIMM(modes, sc.Switching)
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}
		gs, err := state.NewGaussianState(mat.NewVecDense(4, sc.Prior.Mean), mat.NewSymDense(4, flat(sc.Prior.Covar)), smootherEpoch)
		if err != nil {
			t.Fatal(err)
		}
		priors := make([]state.GaussianState, len(modes))
		for i := range priors {
			priors[i] = gs
		}
		cur, err := filter.NewIMMState(priors, sc.Mu0)
		if err != nil {
			t.Fatal(err)
		}

		now := smootherEpoch
		for k, st := range sc.Steps {
			want := sc.Expected[k]
			now = now.Add(time.Duration(st.Dt * float64(time.Second)))
			pred := imm.Predict(cur, now)
			for j := range modes {
				for i, v := range want.Predicted[j].Mean {
					check(fmt.Sprintf("%s step %d mode %d predicted mean[%d]", sc.Name, k, j, i), pred.Modes[j].Mean.AtVec(i), v)
				}
				for i := range want.Predicted[j].Covar {
					for c, v := range want.Predicted[j].Covar[i] {
						check(fmt.Sprintf("%s step %d mode %d predicted covar[%d][%d]", sc.Name, k, j, i, c), pred.Modes[j].Covar.At(i, c), v)
					}
				}
				check(fmt.Sprintf("%s step %d predicted probability %d", sc.Name, k, j), pred.Probs[j], want.PredictedProbs[j])
			}

			det, _ := state.NewDetection(mat.NewVecDense(2, st.Z), now, sensor)
			post, err := imm.Update(pred, det)
			if err != nil {
				t.Fatalf("%s step %d: %v", sc.Name, k, err)
			}
			for j := range modes {
				for i, v := range want.Posterior[j].Mean {
					check(fmt.Sprintf("%s step %d mode %d posterior mean[%d]", sc.Name, k, j, i), post.Modes[j].Mean.AtVec(i), v)
				}
				for i := range want.Posterior[j].Covar {
					for c, v := range want.Posterior[j].Covar[i] {
						check(fmt.Sprintf("%s step %d mode %d posterior covar[%d][%d]", sc.Name, k, j, i, c), post.Modes[j].Covar.At(i, c), v)
					}
				}
				check(fmt.Sprintf("%s step %d probability %d", sc.Name, k, j), post.Probs[j], want.Probs[j])
			}
			comb := post.Combined()
			for i, v := range want.Combined.Mean {
				check(fmt.Sprintf("%s step %d combined mean[%d]", sc.Name, k, i), comb.Mean.AtVec(i), v)
			}
			for i := range want.Combined.Covar {
				for c, v := range want.Combined.Covar[i] {
					check(fmt.Sprintf("%s step %d combined covar[%d][%d]", sc.Name, k, i, c), comb.Covar.At(i, c), v)
				}
			}
			cur = post
			steps++
			if t.Failed() {
				return
			}
		}
	}
	t.Logf("%d scenarios, %d steps, %d quantities agree with FilterPy %s (Stone Soup %s models); worst relative difference %.2g",
		len(file.Scenarios), steps, quantities, file.FilterPyVer, file.StoneSoupVer, worst)
}
