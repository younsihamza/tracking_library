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
	// GNN is Stone Soup's global-nearest-neighbour choice for each track, or
	// nil if Stone Soup found the problem infeasible.
	GNN []AssocHypothesis `json:"gnn"`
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
	Name string `json:"name"`
	Kind string `json:"kind"` // "multi" or "single"
	// Associator is "nn" (nearest neighbour; also when absent) or "gnn".
	Associator string      `json:"associator"`
	Filter     SweepFilter `json:"filter"`
	Q          float64     `json:"q"`
	Sensor     SweepSensor `json:"sensor"`
	Gate       float64     `json:"gate"`
	Deleter    struct {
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
	// Mixture, when present, says the tracker used probabilistic association:
	// Stone Soup's mixture trackers over PDA or JPDA.
	Mixture *struct {
		Kind    string   `json:"kind"` // "pda" or "jpda"
		PD      float64  `json:"pd"`
		PG      float64  `json:"pg"`
		Clutter *float64 `json:"clutter"` // null: estimated
	} `json:"mixture"`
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

// Phase4Dir returns the absolute path of testdata/phase4.
func Phase4Dir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", "phase4")
}

// LoadPhase4 decodes testdata/phase4/<name>.json into v.
func LoadPhase4(name string, v any) error {
	b, err := os.ReadFile(filepath.Join(Phase4Dir(), name+".json"))
	if err != nil {
		return fmt.Errorf("load phase4 %q: %w", name, err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("decode phase4 %q: %w", name, err)
	}
	return nil
}

// AssignFile is testdata/phase4/assign.json: SciPy's answers on random cost
// matrices.
type AssignFile struct {
	SciPyVer string       `json:"scipy_version"`
	Cases    []AssignCase `json:"cases"`
}

// AssignCase is one cost matrix (null entries are +Inf) and SciPy's solution.
type AssignCase struct {
	Cost       [][]*float64 `json:"cost"`
	Feasible   bool         `json:"feasible"`
	Ties       bool         `json:"ties"` // integer costs: only the total is comparable
	Assignment []int        `json:"assignment"`
	Total      float64      `json:"total"`
}

// MetricsFile is testdata/phase4/metrics.json.
type MetricsFile struct {
	StoneSoupVer string        `json:"stonesoup_version"`
	Cases        []MetricsCase `json:"cases"`
}

// MetricsCase is a pair of point sets and Stone Soup's OSPA and GOSPA.
type MetricsCase struct {
	Est     [][]float64 `json:"est"`
	Truth   [][]float64 `json:"truth"`
	Mapping []int       `json:"mapping"` // nil: all components
	C       float64     `json:"c"`
	P       float64     `json:"p"`
	OSPA    float64     `json:"ospa"`
	GOSPA   struct {
		Distance     float64 `json:"distance"`
		Localisation float64 `json:"localisation"`
		Missed       float64 `json:"missed"`
		False        float64 `json:"false"`
	} `json:"gospa"`
	Assignment []int `json:"assignment"`
}

// CrossingFile is testdata/phase4/crossing.json.
type CrossingFile struct {
	StoneSoupVer string             `json:"stonesoup_version"`
	Scenarios    []CrossingScenario `json:"scenarios"`
}

// CrossingScenario is a recorded crossing-target stream with the OSPA and GOSPA
// series Stone Soup's trackers scored, for nearest neighbour ("nn") and global
// nearest neighbour ("gnn").
type CrossingScenario struct {
	Name     string                     `json:"name"`
	Q        float64                    `json:"q"`
	Sensor   SweepSensor                `json:"sensor"`
	Gate     float64                    `json:"gate"`
	C        float64                    `json:"c"`
	NTargets int                        `json:"n_targets"`
	Scans    []MMScan                   `json:"scans"`
	Truth    [][][]float64              `json:"truth"` // [scan][target] → [x, y]
	Results  map[string][]CrossingScore `json:"results"`
}

// CrossingScore is Stone Soup's score of one scan.
type CrossingScore struct {
	NTracks      int     `json:"n_tracks"`
	OSPA         float64 `json:"ospa"`  // p = 1
	GOSPA        float64 `json:"gospa"` // p = 2
	Missed       float64 `json:"missed"`
	False        float64 `json:"false"`
	Localisation float64 `json:"localisation"`
}

// ProbFile is testdata/phase4/prob.json.
type ProbFile struct {
	StoneSoupVer string         `json:"stonesoup_version"`
	Scenarios    []ProbScenario `json:"scenarios"`
}

// ProbScenario is one probabilistic association problem: Stone Soup's PDA
// hypothesiser weights for every track, and the weights PDA and JPDA assign.
type ProbScenario struct {
	Name       string                 `json:"name"`
	Filter     SweepFilter            `json:"filter"`
	NDim       int                    `json:"ndim"`
	Transition []SweepAxis            `json:"transition"`
	Sensors    map[string]SweepSensor `json:"sensors"`
	PD         float64                `json:"pd"`
	PG         float64                `json:"pg"`
	Clutter    *float64               `json:"clutter"` // null: estimated from the validation region
	IncludeAll bool                   `json:"include_all"`
	ScanTime   float64                `json:"scan_time"`
	Tracks     []AssocTrack           `json:"tracks"`
	Detections []AssocDetection       `json:"detections"`
	Hypotheses [][]ProbHypothesis     `json:"hypotheses"`
	PDA        [][]ProbHypothesis     `json:"pda"`
	JPDA       [][]ProbHypothesis     `json:"jpda"`
}

// ProbHypothesis is a hypothesis with its probability: the index of its
// detection (−1 for a missed detection) and its weight.
type ProbHypothesis struct {
	Det    int     `json:"det"`
	Weight float64 `json:"weight"`
}
