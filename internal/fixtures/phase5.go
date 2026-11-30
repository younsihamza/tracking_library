package fixtures

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
)

// Phase5Dir returns the absolute path of testdata/phase5.
func Phase5Dir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", "phase5")
}

// LoadPhase5 decodes testdata/phase5/<name>.json into v.
func LoadPhase5(name string, v any) error {
	b, err := os.ReadFile(filepath.Join(Phase5Dir(), name+".json"))
	if err != nil {
		return fmt.Errorf("load phase5 %q: %w", name, err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("decode phase5 %q: %w", name, err)
	}
	return nil
}

// MFAFile is testdata/phase5/mfa.json.
type MFAFile struct {
	StoneSoupVer string        `json:"stonesoup_version"`
	ORToolsVer   string        `json:"ortools_version"`
	Scenarios    []MFAScenario `json:"scenarios"`
}

// MFAScenario is a fixed set of tracks run through Stone Soup's multi-frame
// assignment, scan by scan.
type MFAScenario struct {
	Name           string       `json:"name"`
	Kind           string       `json:"kind"` // "parallel", "shallow_cross" or "random"
	Filter         SweepFilter  `json:"filter"`
	Transition     []SweepAxis  `json:"transition"`
	Sensor         SweepSensor  `json:"sensor"`
	PD             float64      `json:"pd"`
	PG             float64      `json:"pg"`
	ClutterDensity float64      `json:"clutter_density"`
	Window         int          `json:"window"`
	Priors         []AssocTrack `json:"priors"`
	Scans          []struct {
		T     float64     `json:"t"`
		Z     [][]float64 `json:"z"`
		Truth [][]float64 `json:"truth"`
	} `json:"scans"`
	// Expected is what Stone Soup's MFADataAssociator did; ExpectedExact is the
	// same formulation with the global problem solved exactly by SCIP instead
	// of by MFA's (approximate) Lagrangian relaxation.
	Expected      []MFAScan `json:"expected"`
	ExpectedExact []MFAScan `json:"expected_exact"`
}

// MFAScan is every track after one scan.
type MFAScan struct {
	Tracks []MFATrack `json:"tracks"`
}

// MFATrack is one track after a scan: its surviving histories and the one MFA
// chose. A history (tag) lists, per scan since the start, the 1-based index of
// the detection taken in that scan's list, or 0 for a missed detection.
type MFATrack struct {
	Leaves []struct {
		Tag       []int   `json:"tag"`
		LogWeight float64 `json:"log_weight"`
	} `json:"leaves"`
	Best struct {
		Tag  []int   `json:"tag"`
		Cost float64 `json:"cost"`
	} `json:"best"`
	BestState AssocTrack `json:"best_state"`
}
