package fixtures

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
)

// Phase3Dir returns the absolute path of testdata/phase3.
func Phase3Dir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", "phase3")
}

// LoadPhase3 decodes testdata/phase3/<name>.json into v.
func LoadPhase3(name string, v any) error {
	b, err := os.ReadFile(filepath.Join(Phase3Dir(), name+".json"))
	if err != nil {
		return fmt.Errorf("load phase3 %q: %w", name, err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("decode phase3 %q: %w", name, err)
	}
	return nil
}

// AssocFile is testdata/phase3/association.json.
type AssocFile struct {
	StoneSoupVer string          `json:"stonesoup_version"`
	Scenarios    []AssocScenario `json:"scenarios"`
}

// AssocScenario is one randomised association problem and Stone Soup's answer.
type AssocScenario struct {
	Name           string                 `json:"name"`
	Filter         SweepFilter            `json:"filter"`
	NDim           int                    `json:"ndim"`
	Transition     []SweepAxis            `json:"transition"`
	Sensors        map[string]SweepSensor `json:"sensors"`
	Measure        string                 `json:"measure"`
	MissedDistance *float64               `json:"missed_distance"` // null means +Inf
	IncludeAll     bool                   `json:"include_all"`
	ScanTime       float64                `json:"scan_time"`
	Tracks         []AssocTrack           `json:"tracks"`
	Detections     []AssocDetection       `json:"detections"`
	Hypotheses     [][]AssocHypothesis    `json:"hypotheses"`
	Association    []AssocHypothesis      `json:"association"`
}

// AssocTrack is a track's single state at t=0.
type AssocTrack struct {
	Mean  []float64   `json:"mean"`
	Covar [][]float64 `json:"covar"`
}

// AssocDetection is a detection with the sensor (measurement model) it came from.
type AssocDetection struct {
	Z      []float64 `json:"z"`
	T      float64   `json:"t"`
	Sensor string    `json:"sensor"`
}

// AssocHypothesis is a hypothesis: the index of its detection (−1 for a missed
// detection) and its distance, where null stands for +Inf (JSON has no
// infinity).
type AssocHypothesis struct {
	Det      int      `json:"det"`
	Distance *float64 `json:"distance"`
}

// Dist returns the distance, +Inf for null.
func (h AssocHypothesis) Dist() float64 {
	if h.Distance == nil {
		return math.Inf(1)
	}
	return *h.Distance
}

// DeleterFile is testdata/phase3/deleters.json.
type DeleterFile struct {
	StoneSoupVer string        `json:"stonesoup_version"`
	Cases        []DeleterCase `json:"cases"`
}

// DeleterCase is a scripted track and Stone Soup's verdict from each deleter.
type DeleterCase struct {
	Name   string         `json:"name"`
	NDim   int            `json:"ndim"`
	States []DeleterState `json:"states"`
	Checks []DeleterCheck `json:"checks"`
}

// DeleterState is one state of a scripted track.
type DeleterState struct {
	T         float64   `json:"t"`
	Update    bool      `json:"update"`
	CovarDiag []float64 `json:"covar_diag"`
}

// DeleterCheck is one deleter configuration and Stone Soup's verdict.
type DeleterCheck struct {
	Type      string  `json:"type"` // "covariance", "steps" or "time"
	Threshold float64 `json:"threshold"`
	Mapping   []int   `json:"mapping"`
	N         int     `json:"n"`
	MaxAge    float64 `json:"max_age"` // seconds
	Now       float64 `json:"now"`
	Delete    bool    `json:"delete"`
}

// InitiatorFile is testdata/phase3/initiators.json.
type InitiatorFile struct {
	StoneSoupVer string              `json:"stonesoup_version"`
	Scenarios    []InitiatorScenario `json:"scenarios"`
}

// InitiatorScenario is a prior, sensors and detections, with the track Stone
// Soup's initiator makes from each detection.
type InitiatorScenario struct {
	Name       string                 `json:"name"`
	Kind       string                 `json:"kind"` // "single_point" or "simple_measurement"
	Filter     SweepFilter            `json:"filter"`
	NDim       int                    `json:"ndim"`
	Sensors    map[string]SweepSensor `json:"sensors"`
	DiagLoad   float64                `json:"diag_load"`
	Prior      AssocTrack             `json:"prior"`
	Detections []AssocDetection       `json:"detections"`
	Tracks     []InitiatedTrack       `json:"tracks"`
}

// InitiatedTrack is the single state of a newly initiated track.
type InitiatedTrack struct {
	Mean  []float64   `json:"mean"`
	Covar [][]float64 `json:"covar"`
	T     float64     `json:"t"`
}

// MultiMeasurementFile is testdata/phase3/multi_measurement.json.
type MultiMeasurementFile struct {
	StoneSoupVer string                     `json:"stonesoup_version"`
	Scenarios    []MultiMeasurementScenario `json:"scenarios"`
}

// MultiMeasurementScenario is a recorded stream and what Stone Soup's
// MultiMeasurementInitiator confirmed at each scan.
type MultiMeasurementScenario struct {
	Name             string      `json:"name"`
	Filter           SweepFilter `json:"filter"`
	Q                float64     `json:"q"`
	Sensor           SweepSensor `json:"sensor"`
	Gate             float64     `json:"gate"`
	Deleter          MMDeleter   `json:"deleter"`
	MinPoints        int         `json:"min_points"`
	UpdatesOnly      bool        `json:"updates_only"`
	PriorVelocityVar float64     `json:"prior_velocity_var"`
	Scans            []MMScan    `json:"scans"`
	Expected         []MMExpect  `json:"expected"`
}

// MMDeleter configures the deleter for tentative tracks: "steps" (N) or "time" (MaxAge seconds).
type MMDeleter struct {
	Type   string  `json:"type"`
	N      int     `json:"n"`
	MaxAge float64 `json:"max_age"`
}

// MMScan is the detections of one scan.
type MMScan struct {
	T float64     `json:"t"`
	Z [][]float64 `json:"z"`
}

// MMExpect is what Stone Soup produced at one scan.
type MMExpect struct {
	Confirmed [][]MMState `json:"confirmed"`
	Holding   int         `json:"holding"`
}

// MMState is one state of a confirmed track.
type MMState struct {
	T      float64     `json:"t"`
	Mean   []float64   `json:"mean"`
	Covar  [][]float64 `json:"covar"`
	Update bool        `json:"update"`
}

// TrackerFile is testdata/phase3/trackers.json.
type TrackerFile struct {
	StoneSoupVer string            `json:"stonesoup_version"`
	Scenarios    []TrackerScenario `json:"scenarios"`
}

// TrackerScenario is a recorded stream and the tracks Stone Soup's tracker held
// after each scan.
type TrackerScenario struct {
	Name    string      `json:"name"`
	Kind    string      `json:"kind"` // "multi" or "single"
	Filter  SweepFilter `json:"filter"`
	Q       float64     `json:"q"`
	Sensor  SweepSensor `json:"sensor"`
	Gate    float64     `json:"gate"`
	Deleter struct {
		Type      string  `json:"type"` // "steps" or "covariance"
		N         int     `json:"n"`
		Threshold float64 `json:"threshold"`
		Mapping   []int   `json:"mapping"`
	} `json:"deleter"`
	Init struct {
		MinPoints        int     `json:"min_points"`
		HoldSteps        int     `json:"hold_steps"`
		PriorVelocityVar float64 `json:"prior_velocity_var"`
	} `json:"init"`
	Scans    []MMScan `json:"scans"`
	Expected []struct {
		Tracks []TrackSummary `json:"tracks"`
	} `json:"expected"`
}

// TrackSummary is one track after a scan.
type TrackSummary struct {
	FirstMean []float64 `json:"first_mean"`
	NStates   int       `json:"n_states"`
	NUpdates  int       `json:"n_updates"`
	Last      struct {
		T      float64     `json:"t"`
		Mean   []float64   `json:"mean"`
		Covar  [][]float64 `json:"covar"`
		Update bool        `json:"update"`
	} `json:"last"`
}
