package fixtures

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
)

// ParityDir returns the absolute path of testdata/parity.
func ParityDir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", "parity")
}

// LoadParity decodes testdata/parity/<name>.json into v.
func LoadParity(name string, v any) error {
	b, err := os.ReadFile(filepath.Join(ParityDir(), name+".json"))
	if err != nil {
		return fmt.Errorf("load parity %q: %w", name, err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("decode parity %q: %w", name, err)
	}
	return nil
}

// ReduceMixtureFile is testdata/parity/reduce_mixture.json.
type ReduceMixtureFile struct {
	StoneSoupVer string                  `json:"stonesoup_version"`
	Scenarios    []ReduceMixtureScenario `json:"scenarios"`
}

// ReduceMixtureScenario is a Gaussian mixture and Stone Soup's gm_reduce_single
// of it. Weights are not normalised.
type ReduceMixtureScenario struct {
	Name    string        `json:"name"`
	Kind    string        `json:"kind"`
	Dim     int           `json:"dim"`
	Means   [][]float64   `json:"means"`  // one row per component
	Covars  [][][]float64 `json:"covars"` // one matrix per component
	Weights []float64     `json:"weights"`
	Mean    []float64     `json:"mean"`
	Covar   [][]float64   `json:"covar"`
}
