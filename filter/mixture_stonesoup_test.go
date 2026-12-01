package filter_test

import (
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/internal/testutil"
	"github.com/younsihamza/tracking_library/state"
)

// Stone Soup's gm_reduce_single is the reduction its PDA and JPDA updaters use
// to turn a mixture of updated estimates into one. ReduceMixture must give the
// same mean and covariance for the same mixture and weights, whatever the
// weights' scale: Stone Soup normalises them, and so does ReduceMixture.
func TestReduceMixtureMatchesStoneSoup(t *testing.T) {
	var file fixtures.ReduceMixtureFile
	if err := fixtures.LoadParity("reduce_mixture", &file); err != nil {
		t.Fatal(err)
	}
	if len(file.Scenarios) < 100 {
		t.Fatalf("only %d scenarios", len(file.Scenarios))
	}
	epoch := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

	kinds := map[string]int{}
	single, many, dims := 0, 0, map[int]bool{}
	worst := 0.0 // the largest |got − want| / (1 + |want|) over every mean and covariance entry
	for _, sc := range file.Scenarios {
		states := make([]state.GaussianState, len(sc.Means))
		for i := range sc.Means {
			gs, err := state.NewGaussianState(mat.NewVecDense(sc.Dim, sc.Means[i]), mat.NewSymDense(sc.Dim, flat(sc.Covars[i])),
				epoch.Add(time.Duration(i)*time.Second))
			if err != nil {
				t.Fatalf("%s component %d: %v", sc.Name, i, err)
			}
			states[i] = gs
		}
		got, err := filter.ReduceMixture(states, sc.Weights)
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}
		testutil.CompareVec(t, sc.Name+" mean", got.Mean, sc.Mean, 1e-9)
		testutil.CompareMat(t, sc.Name+" covar", got.Covar, sc.Covar, 1e-9)
		for i, w := range sc.Mean {
			worst = math.Max(worst, math.Abs(got.Mean.AtVec(i)-w)/(1+math.Abs(w)))
		}
		for i, row := range sc.Covar {
			for j, w := range row {
				worst = math.Max(worst, math.Abs(got.Covar.At(i, j)-w)/(1+math.Abs(w)))
			}
		}
		if !got.Time.Equal(epoch) {
			t.Errorf("%s: time %v, want the first component's %v", sc.Name, got.Time, epoch)
		}

		kinds[sc.Kind]++
		dims[sc.Dim] = true
		if len(sc.Means) == 1 {
			single++
		} else {
			many++
		}
	}

	// The mixtures must cover the cases the test claims to check.
	for _, kind := range []string{"generic", "single", "identical", "dominant", "tiny_weights", "separated", "scales"} {
		if kinds[kind] < 20 {
			t.Errorf("only %d %q mixtures", kinds[kind], kind)
		}
	}
	if single == 0 || many == 0 || len(dims) < 4 {
		t.Errorf("mixtures are lopsided: %d single, %d with several components, %d state dimensions", single, many, len(dims))
	}
	t.Logf("%d mixtures: %v, dimensions %d, %d single-component; worst relative difference %.2g", len(file.Scenarios), kinds, len(dims), single, worst)
}
