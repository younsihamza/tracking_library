// Package fixtures loads the Stone Soup reference fixtures in testdata/fixtures.
//
// The JSON files are produced by scripts/gen_fixtures.py and committed, so Go
// tests need no Python. State ordering is Stone Soup's interleaved
// [x, vx, y, vy].
package fixtures

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
)

// Fixture is one recorded Stone Soup scenario.
type Fixture struct {
	Name         string          `json:"name"`
	StoneSoupVer string          `json:"stonesoup_version"`
	StateOrder   []string        `json:"state_order"`
	Models       json.RawMessage `json:"models"`
	Filter       json.RawMessage `json:"filter"`
	Prior        Prior           `json:"prior"`
	Steps        []Step          `json:"steps"`
}

// Prior is the initial Gaussian state.
type Prior struct {
	T     float64     `json:"t"`
	Mean  []float64   `json:"mean"`
	Covar [][]float64 `json:"covar"`
}

// Gaussian is a mean and covariance.
type Gaussian struct {
	Mean  []float64   `json:"mean"`
	Covar [][]float64 `json:"covar"`
}

// Step is one predict+update cycle. T is seconds since the prior's time.
type Step struct {
	T     float64   `json:"t"`
	Truth []float64 `json:"truth"`
	// Sensor names the measurement model of this step's detection, for
	// fixtures with several. It is empty for single-sensor fixtures and for
	// missed detections.
	Sensor string `json:"sensor"`
	// Detection is nil for a missed detection: the posterior is then the
	// prediction.
	Detection  []float64 `json:"detection"`
	Prediction Gaussian  `json:"prediction"`
	Posterior  Gaussian  `json:"posterior"`
}

// Dir returns the absolute path of testdata/fixtures, independent of the
// calling test's working directory.
func Dir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", "fixtures")
}

// Load reads the named fixture (without the .json extension).
func Load(name string) (*Fixture, error) {
	b, err := os.ReadFile(filepath.Join(Dir(), name+".json"))
	if err != nil {
		return nil, fmt.Errorf("load fixture %q: %w", name, err)
	}
	var f Fixture
	if err := json.Unmarshal(b, &f); err != nil {
		return nil, fmt.Errorf("decode fixture %q: %w", name, err)
	}
	return &f, nil
}
