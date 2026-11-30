package fixtures

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
)

// Sweep is a file of randomised scenarios produced by scripts/gen_sweep.py.
type Sweep struct {
	StoneSoupVer string          `json:"stonesoup_version"`
	Kind         string          `json:"kind"`
	Scenarios    []SweepScenario `json:"scenarios"`
}

// SweepScenario is one randomised Stone Soup run.
type SweepScenario struct {
	Name       string                 `json:"name"`
	Kind       string                 `json:"kind"`
	NDim       int                    `json:"ndim"`
	Filter     SweepFilter            `json:"filter"`
	Transition []SweepAxis            `json:"transition"`
	Sensors    map[string]SweepSensor `json:"sensors"`
	Prior      Prior                  `json:"prior"`
	Steps      []SweepStep            `json:"steps"`
}

// SweepFilter names the filter and, for the UKF, its explicit parameters.
type SweepFilter struct {
	Type string `json:"type"`
	// Joseph records that Stone Soup ran with use_joseph_cov=True. Go always
	// uses the Joseph form; Stone Soup's default is the short form.
	Joseph bool    `json:"joseph"`
	Alpha  float64 `json:"alpha"`
	Beta   float64 `json:"beta"`
	Kappa  float64 `json:"kappa"`
	// StoneSoupKappaDefault means Stone Soup ran with kappa=None (its default
	// of 3−n); Kappa then holds that value, which is what Go must be given.
	StoneSoupKappaDefault bool `json:"stonesoup_kappa_default"`
}

// SweepAxis is one block of the combined transition model: "cv", "ca" or "rw".
type SweepAxis struct {
	Type string  `json:"type"`
	Q    float64 `json:"q"`
}

// SweepSensor is a measurement model: "linear_gaussian" or "bearing_range".
type SweepSensor struct {
	Type              string      `json:"type"`
	Mapping           []int       `json:"mapping"`
	NoiseCovar        [][]float64 `json:"noise_covar"`
	TranslationOffset []float64   `json:"translation_offset"`
}

// SweepStep is one predict(+update) cycle. Covariances are stored as the upper
// triangle in row-major order. Detection, ZPred, S and Pxz are absent for a
// missed detection, in which case the posterior is the prediction.
type SweepStep struct {
	T         float64     `json:"t"`
	Sensor    string      `json:"sensor"`
	Detection []float64   `json:"detection"`
	ZPred     []float64   `json:"zpred"`
	S         []float64   `json:"S"`
	Pxz       [][]float64 `json:"Pxz"`
	Mean      []float64   `json:"mean"`
	Covar     []float64   `json:"covar"`
	// RefMean and RefCovar (upper triangle) are the exact 60-digit posterior,
	// present only for linear scenarios.
	RefMean  []float64 `json:"ref_mean"`
	RefCovar []float64 `json:"ref_covar"`
}

// SweepDir returns the absolute path of testdata/sweep.
func SweepDir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", "sweep")
}

// LoadSweep reads testdata/sweep/<kind>.json.
func LoadSweep(kind string) (*Sweep, error) {
	b, err := os.ReadFile(filepath.Join(SweepDir(), kind+".json"))
	if err != nil {
		return nil, fmt.Errorf("load sweep %q: %w", kind, err)
	}
	var s Sweep
	if err := json.Unmarshal(b, &s); err != nil {
		return nil, fmt.Errorf("decode sweep %q: %w", kind, err)
	}
	return &s, nil
}

// SymFromUpper expands a row-major upper triangle of an n×n symmetric matrix.
func SymFromUpper(n int, ut []float64) ([][]float64, error) {
	if len(ut) != n*(n+1)/2 {
		return nil, fmt.Errorf("upper triangle has %d entries, want %d for n=%d", len(ut), n*(n+1)/2, n)
	}
	out := make([][]float64, n)
	for i := range out {
		out[i] = make([]float64, n)
	}
	k := 0
	for i := 0; i < n; i++ {
		for j := i; j < n; j++ {
			out[i][j], out[j][i] = ut[k], ut[k]
			k++
		}
	}
	return out, nil
}
