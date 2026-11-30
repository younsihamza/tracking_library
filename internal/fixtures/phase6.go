package fixtures

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
)

// Phase6Dir returns the absolute path of testdata/phase6.
func Phase6Dir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", "phase6")
}

// LoadPhase6 decodes testdata/phase6/<name>.json into v.
func LoadPhase6(name string, v any) error {
	b, err := os.ReadFile(filepath.Join(Phase6Dir(), name+".json"))
	if err != nil {
		return fmt.Errorf("load phase6 %q: %w", name, err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("decode phase6 %q: %w", name, err)
	}
	return nil
}

// SmootherFile is testdata/phase6/smoother.json.
type SmootherFile struct {
	StoneSoupVer string             `json:"stonesoup_version"`
	Scenarios    []SmootherScenario `json:"scenarios"`
}

// SmootherScenario is a filtered track and Stone Soup's smoothed version of it.
type SmootherScenario struct {
	Name       string      `json:"name"`
	NDim       int         `json:"ndim"`
	Transition []SweepAxis `json:"transition"`
	// FirstIsPrior is true when the track's first state is the bare prior,
	// which Stone Soup's smoother leaves unsmoothed.
	FirstIsPrior bool `json:"first_is_prior"`
	// HasCoast is true when the track has prediction-only states (missed
	// detections). Stone Soup's smoother mishandles those (see Smoothed).
	HasCoast bool `json:"has_coast"`
	Filtered []struct {
		T      float64     `json:"t"`
		Mean   []float64   `json:"mean"`
		Covar  [][]float64 `json:"covar"`
		Update bool        `json:"update"`
	} `json:"filtered"`
	// Smoothed is Stone Soup's KalmanSmoother on the track as it comes out of the
	// filter, with a missed detection stored as a prediction-only state. For a
	// track with coasts it leaves every state before a coast unsmoothed.
	Smoothed []SmootherState `json:"smoothed"`
	// SmoothedMissedAsUpdate is the same smoother on the same numbers with each
	// missed detection stored as an update carrying a MissedDetection
	// hypothesis, which it handles correctly; the extended smoother likewise.
	SmoothedMissedAsUpdate         []SmootherState `json:"smoothed_missed_as_update"`
	SmoothedExtendedMissedAsUpdate []SmootherState `json:"smoothed_extended_missed_as_update"`
}

// SmootherState is a mean and covariance.
type SmootherState struct {
	Mean  []float64   `json:"mean"`
	Covar [][]float64 `json:"covar"`
}

// TurnFile is testdata/phase6/turn.json.
type TurnFile struct {
	StoneSoupVer string `json:"stonesoup_version"`
	Cases        []struct {
		Omega float64     `json:"omega"`
		Qx    float64     `json:"qx"`
		Qy    float64     `json:"qy"`
		Dt    float64     `json:"dt"`
		F     [][]float64 `json:"f"`
		Q     [][]float64 `json:"q"`
	} `json:"cases"`
}

// IMMFile is testdata/phase6/imm.json: FilterPy's IMMEstimator on manoeuvring
// targets, with the per-mode F and Q taken from Stone Soup's models.
type IMMFile struct {
	StoneSoupVer string        `json:"stonesoup_version"`
	FilterPyVer  string        `json:"filterpy_version"`
	Scenarios    []IMMScenario `json:"scenarios"`
}

// IMMMode describes one mode's motion model: "cv" (two constant-velocity axes)
// or "turn" (known turn rate Omega).
type IMMMode struct {
	Type  string  `json:"type"`
	Qx    float64 `json:"qx"`
	Qy    float64 `json:"qy"`
	Omega float64 `json:"omega"`
}

// IMMScenario is one run: the modes, the Markov chain, the measurements (a
// position sensor with standard deviation NoiseSD per axis, every step
// detected) and what FilterPy produced at each step.
type IMMScenario struct {
	Name      string      `json:"name"`
	Modes     []IMMMode   `json:"modes"`
	Switching [][]float64 `json:"switching"`
	Mu0       []float64   `json:"mu0"`
	NoiseSD   float64     `json:"noise_sd"`
	Prior     AssocTrack  `json:"prior"`
	Steps     []struct {
		Dt float64   `json:"dt"`
		Z  []float64 `json:"z"`
	} `json:"steps"`
	Expected []struct {
		Predicted      []SmootherState `json:"predicted"`
		PredictedProbs []float64       `json:"predicted_probs"`
		Posterior      []SmootherState `json:"posterior"`
		Likelihood     []float64       `json:"likelihood"`
		Probs          []float64       `json:"probs"`
		Combined       SmootherState   `json:"combined"`
	} `json:"expected"`
}

// ParticleFile is testdata/phase6/particle.json: Stone Soup's particle updater
// on recorded clouds, and its systematic resampler with the random offset fixed.
type ParticleFile struct {
	StoneSoupVer string `json:"stonesoup_version"`
	Updates      []struct {
		Name      string      `json:"name"`
		NDim      int         `json:"ndim"`
		Sensor    SweepSensor `json:"sensor"`
		Nonlinear bool        `json:"nonlinear"`
		// Particles[i] is particle i; LogWeights are normalised.
		Particles           [][]float64 `json:"particles"`
		LogWeights          []float64   `json:"log_weights"`
		Z                   []float64   `json:"z"`
		PosteriorLogWeights []float64   `json:"posterior_log_weights"`
		Mean                []float64   `json:"mean"`
		Covar               [][]float64 `json:"covar"`
		ESS                 float64     `json:"ess"`
	} `json:"updates"`
	Resamples []struct {
		Name    string    `json:"name"`
		Weights []float64 `json:"weights"`
		U       float64   `json:"u"`
		Indices []int     `json:"indices"`
	} `json:"resamples"`
}
