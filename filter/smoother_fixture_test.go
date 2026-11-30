package filter_test

import (
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/state"
)

func flat(m [][]float64) []float64 {
	var out []float64
	for _, r := range m {
		out = append(out, r...)
	}
	return out
}

// loadSmoother builds, for each scenario, the filtered states Stone Soup produced.
func loadSmoother(t *testing.T) (fixtures.SmootherFile, func(sc fixtures.SmootherScenario) []state.GaussianState) {
	t.Helper()
	var file fixtures.SmootherFile
	if err := fixtures.LoadPhase6("smoother", &file); err != nil {
		t.Fatal(err)
	}
	return file, func(sc fixtures.SmootherScenario) []state.GaussianState {
		var states []state.GaussianState
		for i, f := range sc.Filtered {
			gs, err := state.NewGaussianState(mat.NewVecDense(sc.NDim, f.Mean), mat.NewSymDense(sc.NDim, flat(f.Covar)),
				smootherEpoch.Add(time.Duration(f.T*float64(time.Second))))
			if err != nil {
				t.Fatalf("%s state %d: %v", sc.Name, i, err)
			}
			states = append(states, gs)
		}
		return states
	}
}

// compareSmoothed checks got against want state by state, skipping the first
// state when skipFirst. It returns the number compared and the worst relative
// differences of mean and covariance.
func compareSmoothed(t *testing.T, name string, got []state.GaussianState, want []fixtures.SmootherState, skipFirst bool) (n int, worstMean, worstCov float64) {
	t.Helper()
	const tol = 1e-9
	for k, w := range want {
		if k == 0 && skipFirst {
			continue
		}
		for i, v := range w.Mean {
			d := math.Abs(got[k].Mean.AtVec(i)-v) / (1 + math.Abs(v))
			worstMean = math.Max(worstMean, d)
			if d > tol {
				t.Errorf("%s state %d mean[%d] = %.12g, Stone Soup %.12g (relative difference %.2g)", name, k, i, got[k].Mean.AtVec(i), v, d)
			}
		}
		for i := range w.Covar {
			for j, v := range w.Covar[i] {
				d := math.Abs(got[k].Covar.At(i, j)-v) / (1 + math.Abs(v))
				worstCov = math.Max(worstCov, d)
				if d > tol {
					t.Errorf("%s state %d covar[%d][%d] = %.12g, Stone Soup %.12g (relative difference %.2g)", name, k, i, j, got[k].Covar.At(i, j), v, d)
				}
			}
		}
		n++
	}
	return n, worstMean, worstCov
}

// TestRTSSmootherMatchesStoneSoup smooths tracks that Stone Soup filtered (random
// linear models, steps of different lengths including zero, 30% missed
// detections) and compares every smoothed estimate with Stone Soup's
// KalmanSmoother and ExtendedKalmanSmoother.
//
// Two things about Stone Soup shape the comparison. It leaves a track's first
// state unsmoothed when that is a bare prior and not an update (Go smooths it,
// so that state is skipped). And its smoother does not work across missed
// detections when they are stored as prediction-only states, as filters store
// them (see TestStoneSoupSmootherQuirkAcrossMissedDetections), so for full
// agreement the reference is the same numbers with each missed detection stored
// as an update that carries a MissedDetection hypothesis, which it handles.
func TestRTSSmootherMatchesStoneSoup(t *testing.T) {
	file, build := loadSmoother(t)
	var compared, skipped, withCoast int
	var worstMean, worstCov float64
	for _, sc := range file.Scenarios {
		tm, err := fixtures.BuildTransition(sc.Transition)
		if err != nil {
			t.Fatal(err)
		}
		sm, _ := filter.NewRTSSmoother(tm)
		got, err := sm.Smooth(build(sc))
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}
		if sc.HasCoast {
			withCoast++
		}
		if sc.FirstIsPrior {
			skipped += 2
		}
		for _, want := range [][]fixtures.SmootherState{sc.SmoothedMissedAsUpdate, sc.SmoothedExtendedMissedAsUpdate} {
			n, m, c := compareSmoothed(t, sc.Name, got, want, sc.FirstIsPrior)
			compared += n
			worstMean, worstCov = math.Max(worstMean, m), math.Max(worstCov, c)
		}
		if t.Failed() {
			return
		}
	}
	t.Logf("%d scenarios (%d with missed detections), %d smoothed estimates agree with Stone Soup %s (%d unsmoothed first states skipped); worst relative difference: mean %.2g, covariance %.2g",
		len(file.Scenarios), withCoast, compared, file.StoneSoupVer, skipped, worstMean, worstCov)
}

// On tracks without missed detections Stone Soup's smoother, as shipped, agrees
// with Go with no special handling.
func TestRTSSmootherMatchesStoneSoupAsShippedWithoutMisses(t *testing.T) {
	file, build := loadSmoother(t)
	var tracks, compared int
	for _, sc := range file.Scenarios {
		if sc.HasCoast {
			continue
		}
		tm, _ := fixtures.BuildTransition(sc.Transition)
		sm, _ := filter.NewRTSSmoother(tm)
		got, err := sm.Smooth(build(sc))
		if err != nil {
			t.Fatal(err)
		}
		n, _, _ := compareSmoothed(t, sc.Name, got, sc.Smoothed, sc.FirstIsPrior)
		compared += n
		tracks++
	}
	if tracks < 5 {
		t.Fatalf("only %d tracks without missed detections", tracks)
	}
	t.Logf("%d tracks without missed detections, %d estimates agree with Stone Soup's smoother as shipped", tracks, compared)
}

// TestStoneSoupSmootherQuirkAcrossMissedDetections records the way Stone Soup's
// KalmanSmoother (1.9.1) fails on a normal filter track with missed detections:
// every state followed by a prediction-only state comes back exactly as it went
// in, so information from after a missed detection never reaches the states
// before it. Go smooths them, as the exact joint-Gaussian solution does
// (TestRTSSmootherMatchesBatchSolution). If Stone Soup fixes this the fixture
// will change and this test says so.
func TestStoneSoupSmootherQuirkAcrossMissedDetections(t *testing.T) {
	file, build := loadSmoother(t)
	var beforeCoast, ssUnchanged, goChanged, withLaterUpdate int
	for _, sc := range file.Scenarios {
		tm, _ := fixtures.BuildTransition(sc.Transition)
		sm, _ := filter.NewRTSSmoother(tm)
		states := build(sc)
		got, err := sm.Smooth(states)
		if err != nil {
			t.Fatal(err)
		}
		for k := 0; k+1 < len(sc.Filtered); k++ {
			if sc.Filtered[k+1].Update || (k == 0 && sc.FirstIsPrior) {
				continue
			}
			beforeCoast++
			same := true
			for i := range sc.Filtered[k].Mean {
				if sc.Smoothed[k].Mean[i] != sc.Filtered[k].Mean[i] {
					same = false
				}
			}
			if same {
				ssUnchanged++
			}
			moved := false
			for i := range sc.Filtered[k].Mean {
				if math.Abs(got[k].Mean.AtVec(i)-states[k].Mean.AtVec(i)) > 1e-9 {
					moved = true
				}
			}
			// Smoothing can only change a state if some measurement comes after it.
			later := false
			for j := k + 1; j < len(sc.Filtered); j++ {
				if sc.Filtered[j].Update {
					later = true
				}
			}
			if later {
				withLaterUpdate++
				if moved {
					goChanged++
				}
			} else if moved {
				t.Errorf("%s state %d: smoothed although no measurement comes after it", sc.Name, k)
			}
		}
	}
	t.Logf("of %d states followed by a missed detection, Stone Soup left %d unsmoothed; of the %d that have a measurement after them, Go smoothed %d", beforeCoast, ssUnchanged, withLaterUpdate, goChanged)
	if ssUnchanged != beforeCoast {
		t.Errorf("Stone Soup smoothed %d of %d states before a missed detection; the quirk this repository documents (section 13 of the guide) no longer holds", beforeCoast-ssUnchanged, beforeCoast)
	}
	if goChanged != withLaterUpdate {
		t.Errorf("Go smoothed %d of the %d states that have a measurement after them", goChanged, withLaterUpdate)
	}
}
