package filter_test

import (
	"encoding/json"
	"math"
	"testing"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/models"
)

// bearingRangeScenario decodes the models of the bearing-range fixtures.
func bearingRangeScenario(t *testing.T, f *fixtures.Fixture) (models.TransitionModel, models.MeasurementModel) {
	t.Helper()
	var d struct {
		Transition struct {
			Type string  `json:"type"`
			Q    float64 `json:"q"`
		} `json:"transition"`
		Measurement struct {
			Type              string      `json:"type"`
			Mapping           [2]int      `json:"mapping"`
			NoiseCovar        [][]float64 `json:"noise_covar"`
			TranslationOffset [2]float64  `json:"translation_offset"`
			OutputOrder       []string    `json:"output_order"`
		} `json:"measurement"`
	}
	if err := json.Unmarshal(f.Models, &d); err != nil {
		t.Fatal(err)
	}
	if d.Transition.Type != "constant_velocity_2d" || d.Measurement.Type != "cartesian_to_bearing_range" {
		t.Fatalf("unsupported fixture models: %+v", d)
	}
	if len(d.Measurement.OutputOrder) != 2 || d.Measurement.OutputOrder[0] != "bearing" {
		t.Fatalf("fixture output order %v, expected [bearing range]", d.Measurement.OutputOrder)
	}
	tm := combine2D(t, models.NewConstantVelocity, d.Transition.Q, d.Transition.Q)
	mm, err := models.NewBearingRange(tm.NDim(), d.Measurement.Mapping, d.Measurement.TranslationOffset,
		mat.NewSymDense(2, flatten(d.Measurement.NoiseCovar)))
	if err != nil {
		t.Fatal(err)
	}
	return tm, mm
}

func ekfFor(t *testing.T, tm models.TransitionModel, mm models.MeasurementModel) (filter.Predictor, filter.Updater) {
	t.Helper()
	p, err := filter.NewExtendedKalmanPredictor(tm)
	if err != nil {
		t.Fatal(err)
	}
	u, err := filter.NewExtendedKalmanUpdater(mm)
	if err != nil {
		t.Fatal(err)
	}
	return p, u
}

// TestEKFBearingRangeMatchesStoneSoup replays the EKF fixtures.
//
// The *_exact fixtures run Stone Soup with an exact analytic Jacobian, so they
// test the filter algorithm itself and must agree to rounding error.
//
// The stock fixtures run Stone Soup unmodified. It differentiates the
// bearing-range model numerically with forward differences whose step is
// 1e8*np.spacing(x): negative for negative state components and then clamped
// up to 1e-8, so round-off dominates and its Jacobian carries errors of up to
// ~5e-7 (measured against a 50-digit reference), more for negative
// coordinates. No exact implementation can match that to 1e-9; the loose
// tolerance only checks that the Go filter lands where Stone Soup's does,
// about three orders of magnitude above the observed deviation.
func TestEKFBearingRangeMatchesStoneSoup(t *testing.T) {
	cases := []struct {
		fixture string
		tol     float64
	}{
		{"ekf_bearing_range_exact", 1e-9},
		{"ekf_bearing_wrap_exact", 1e-9},
		{"ekf_bearing_cut_exact", 1e-9},
		{"ekf_bearing_range", 1e-4},
		{"ekf_bearing_wrap", 1e-4},
	}
	for _, tc := range cases {
		t.Run(tc.fixture, func(t *testing.T) {
			f, err := fixtures.Load(tc.fixture)
			if err != nil {
				t.Fatal(err)
			}
			tm, mm := bearingRangeScenario(t, f)
			p, u := ekfFor(t, tm, mm)
			replay(t, f, p, u, nil, tc.tol)
		})
	}
}

// ukfParamsOf reads the explicit UKF parameters recorded in a fixture.
func ukfParamsOf(t *testing.T, f *fixtures.Fixture) filter.UKFParams {
	t.Helper()
	var d struct {
		Type  string   `json:"type"`
		Alpha *float64 `json:"alpha"`
		Beta  *float64 `json:"beta"`
		Kappa *float64 `json:"kappa"`
	}
	if err := json.Unmarshal(f.Filter, &d); err != nil {
		t.Fatal(err)
	}
	if d.Type != "unscented_kalman" || d.Alpha == nil || d.Beta == nil || d.Kappa == nil {
		t.Fatalf("fixture must record explicit UKF alpha/beta/kappa, got %s", f.Filter)
	}
	return filter.UKFParams{Alpha: *d.Alpha, Beta: *d.Beta, Kappa: *d.Kappa}
}

func ukfFor(t testing.TB, tm models.TransitionModel, mm models.MeasurementModel, params filter.UKFParams) (filter.Predictor, filter.Updater) {
	t.Helper()
	p, err := filter.NewUnscentedKalmanPredictor(tm, params)
	if err != nil {
		t.Fatal(err)
	}
	u, err := filter.NewUnscentedKalmanUpdater(mm, params)
	if err != nil {
		t.Fatal(err)
	}
	return p, u
}

// TestUKFBearingRangeMatchesStoneSoup replays the UKF fixtures. The UKF needs
// no Jacobian, so there is no numerical-differentiation noise: the Go filter
// agrees with Stone Soup to ~1e-13, and 1e-9 leaves margin without hiding real
// differences (the skill's suggested 1e-7 is looser than needed).
//
// ukf_bearing_cut is the one that matters for angles: its track hugs the
// negative x-axis so measured and predicted bearings repeatedly fall on
// opposite sides of ±π and the sigma points straddle the cut. ukf_bearing_range
// never gets near it.
func TestUKFBearingRangeMatchesStoneSoup(t *testing.T) {
	for _, name := range []string{"ukf_bearing_range", "ukf_bearing_cut"} {
		t.Run(name, func(t *testing.T) {
			f, err := fixtures.Load(name)
			if err != nil {
				t.Fatal(err)
			}
			tm, mm := bearingRangeScenario(t, f)
			p, u := ukfFor(t, tm, mm, ukfParamsOf(t, f))
			replay(t, f, p, u, nil, 1e-9)
		})
	}
}

// The cut fixtures must keep forcing the residual and circular mean to wrap;
// otherwise they silently stop testing what they exist for.
func TestCutFixturesStraddleThePi(t *testing.T) {
	for _, name := range []string{"ekf_bearing_cut_exact", "ukf_bearing_cut"} {
		t.Run(name, func(t *testing.T) {
			f, err := fixtures.Load(name)
			if err != nil {
				t.Fatal(err)
			}
			n := 0
			for _, s := range f.Steps {
				pb := math.Atan2(s.Prediction.Mean[2], s.Prediction.Mean[0])
				if math.Abs(s.Detection[0]-pb) > math.Pi {
					n++
				}
			}
			if n < 6 {
				t.Errorf("only %d steps straddle the ±π cut, want ≥ 6", n)
			}
		})
	}
}
