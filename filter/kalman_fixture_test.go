package filter_test

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/internal/testutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

var epoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

func at(seconds float64) time.Time {
	return epoch.Add(time.Duration(seconds * float64(time.Second)))
}

func flatten(m [][]float64) []float64 {
	var out []float64
	for _, r := range m {
		out = append(out, r...)
	}
	return out
}

type linearSensorDesc struct {
	Type       string      `json:"type"`
	Mapping    []int       `json:"mapping"`
	NoiseCovar [][]float64 `json:"noise_covar"`
}

func (d linearSensorDesc) build(t *testing.T, ndimState int) models.MeasurementModel {
	t.Helper()
	if d.Type != "linear_gaussian" {
		t.Fatalf("unsupported measurement model %q", d.Type)
	}
	n := len(d.Mapping)
	m, err := models.NewLinearGaussian(ndimState, d.Mapping, mat.NewSymDense(n, flatten(d.NoiseCovar)))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func combine2D(t *testing.T, single func(float64) (models.TransitionModel, error), qx, qy float64) models.TransitionModel {
	t.Helper()
	x, err := single(qx)
	if err != nil {
		t.Fatal(err)
	}
	y, err := single(qy)
	if err != nil {
		t.Fatal(err)
	}
	tm, err := models.NewCombined(x, y)
	if err != nil {
		t.Fatal(err)
	}
	return tm
}

// replayKalman replays a linear fixture through the Kalman filter.
// prediction and posterior with Stone Soup's. A step with no detection is a
// missed detection: the posterior is the prediction. sensors maps a step's
// Sensor name to its measurement model; nil means use the updater's default.
func replayKalman(t *testing.T, f *fixtures.Fixture, tm models.TransitionModel,
	defaultModel models.MeasurementModel, sensors map[string]models.MeasurementModel, tol float64) {
	t.Helper()
	pred, err := filter.NewKalmanPredictor(tm)
	if err != nil {
		t.Fatal(err)
	}
	upd, err := filter.NewKalmanUpdater(defaultModel)
	if err != nil {
		t.Fatal(err)
	}
	replay(t, f, pred, upd, sensors, tol)
}

// replay runs any predictor/updater pair over a fixture and compares every
// step with Stone Soup's. A step with no detection is a missed detection: the
// posterior is the prediction. sensors maps a step's Sensor name to its
// measurement model; nil means use the updater's default.
func replay(t *testing.T, f *fixtures.Fixture, pred filter.Predictor, upd filter.Updater,
	sensors map[string]models.MeasurementModel, tol float64) {
	t.Helper()
	n := len(f.Prior.Mean)
	cur, err := state.NewGaussianState(mat.NewVecDense(n, f.Prior.Mean),
		mat.NewSymDense(n, flatten(f.Prior.Covar)), at(f.Prior.T))
	if err != nil {
		t.Fatal(err)
	}

	for k, s := range f.Steps {
		ts := at(s.T)
		p := pred.Predict(cur, ts)
		testutil.CompareVec(t, fmt.Sprintf("step %d prediction.mean", k), p.Mean, s.Prediction.Mean, tol)
		testutil.CompareMat(t, fmt.Sprintf("step %d prediction.covar", k), p.Covar, s.Prediction.Covar, tol)

		post := p
		if s.Detection != nil {
			var model models.MeasurementModel
			if s.Sensor != "" {
				if model = sensors[s.Sensor]; model == nil {
					t.Fatalf("step %d: unknown sensor %q", k, s.Sensor)
				}
			}
			det, err := state.NewDetection(mat.NewVecDense(len(s.Detection), s.Detection), ts, model)
			if err != nil {
				t.Fatal(err)
			}
			if post, err = upd.Update(p, det); err != nil {
				t.Fatalf("step %d: %v", k, err)
			}
		}
		testutil.CompareVec(t, fmt.Sprintf("step %d posterior.mean", k), post.Mean, s.Posterior.Mean, tol)
		testutil.CompareMat(t, fmt.Sprintf("step %d posterior.covar", k), post.Covar, s.Posterior.Covar, tol)
		cur = post
	}
}

// TestKalmanMatchesStoneSoup replays kf_cv_2d: 2D constant velocity, one
// sensor, fixed 1 s steps.
func TestKalmanMatchesStoneSoup(t *testing.T) {
	f, err := fixtures.Load("kf_cv_2d")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Transition struct {
			Type string  `json:"type"`
			Q    float64 `json:"q"`
		} `json:"transition"`
		Measurement linearSensorDesc `json:"measurement"`
	}
	if err := json.Unmarshal(f.Models, &d); err != nil {
		t.Fatal(err)
	}
	if d.Transition.Type != "constant_velocity_2d" {
		t.Fatalf("unsupported transition %q", d.Transition.Type)
	}
	tm := combine2D(t, models.NewConstantVelocity, d.Transition.Q, d.Transition.Q)
	replayKalman(t, f, tm, d.Measurement.build(t, tm.NDim()), nil, 1e-9)
}

// TestKalmanMultiSensorMatchesStoneSoup replays kf_ca_multisensor: 6D constant
// acceleration with per-axis noise, a correlated prior, irregular and zero
// intervals, a 30 s gap, missed detections, and two sensors with different
// measurement models (one 4-dimensional with a non-diagonal R) carried on the
// detections themselves.
func TestKalmanMultiSensorMatchesStoneSoup(t *testing.T) {
	f, err := fixtures.Load("kf_ca_multisensor")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Transition struct {
			Type string     `json:"type"`
			Q    [2]float64 `json:"q"`
		} `json:"transition"`
		Measurements map[string]linearSensorDesc `json:"measurements"`
	}
	if err := json.Unmarshal(f.Models, &d); err != nil {
		t.Fatal(err)
	}
	if d.Transition.Type != "constant_acceleration_2d" {
		t.Fatalf("unsupported transition %q", d.Transition.Type)
	}
	tm := combine2D(t, models.NewConstantAcceleration, d.Transition.Q[0], d.Transition.Q[1])
	sensors := map[string]models.MeasurementModel{}
	for name, desc := range d.Measurements {
		sensors[name] = desc.build(t, tm.NDim())
	}

	// Sanity-check the scenario still exercises what it claims to.
	var missed, zero, gap, sensorB int
	prev := f.Prior.T
	for _, s := range f.Steps {
		missed += btoi(s.Detection == nil)
		zero += btoi(s.T == prev)
		gap += btoi(s.T-prev >= 30)
		sensorB += btoi(s.Sensor == "B")
		prev = s.T
	}
	if missed == 0 || zero == 0 || gap == 0 || sensorB == 0 {
		t.Fatalf("fixture lost coverage: missed=%d zero-dt=%d gap=%d sensorB=%d", missed, zero, gap, sensorB)
	}

	// The default model is never used: every detection carries its own.
	replayKalman(t, f, tm, sensors["A"], sensors, 1e-9)
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}
