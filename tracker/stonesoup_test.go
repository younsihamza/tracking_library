package tracker_test

import (
	"fmt"
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/internal/testutil"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

var epoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

func secs(s float64) time.Time { return epoch.Add(time.Duration(s * float64(time.Second))) }

// stepper is what both trackers offer.
type stepper interface {
	Step(now time.Time, dets []state.Detection) ([]*state.Track, error)
}

// TestTrackersMatchStoneSoup replays recorded streams (several targets born at
// different times, clutter, missed detections) through Stone Soup's
// MultiTargetTracker and SingleTargetTracker's Go counterparts. After every scan
// the set of tracks must be the same and each track's history, latest estimate
// and update flag must agree.
func TestTrackersMatchStoneSoup(t *testing.T) {
	var file fixtures.TrackerFile
	if err := fixtures.LoadPhase3("trackers", &file); err != nil {
		t.Fatal(err)
	}
	checkTrackerFile(t, file)
}

// TestGNNTrackersMatchStoneSoup is the same replay with global nearest
// neighbour as the association algorithm of both the tracker and the
// confirm-before-release initiator.
func TestGNNTrackersMatchStoneSoup(t *testing.T) {
	var file fixtures.TrackerFile
	if err := fixtures.LoadPhase4("trackers_gnn", &file); err != nil {
		t.Fatal(err)
	}
	checkTrackerFile(t, file)
}

// TestPDATrackersMatchStoneSoup and TestJPDATrackersMatchStoneSoup replay the
// recorded streams through Stone Soup's mixture trackers: every track's new
// estimate is the probability-weighted merge of its updates with each gated
// detection, and the multi-target tracker's JPDA couples the tracks.
func TestPDATrackersMatchStoneSoup(t *testing.T) {
	var file fixtures.TrackerFile
	if err := fixtures.LoadPhase4("trackers_pda", &file); err != nil {
		t.Fatal(err)
	}
	checkTrackerFile(t, file)
}

func TestJPDATrackersMatchStoneSoup(t *testing.T) {
	var file fixtures.TrackerFile
	if err := fixtures.LoadPhase4("trackers_jpda", &file); err != nil {
		t.Fatal(err)
	}
	checkTrackerFile(t, file)
}

func checkTrackerFile(t *testing.T, file fixtures.TrackerFile) {
	t.Helper()
	const tol = 1e-8
	var scans, trackScans, maxTracks int
	kinds := map[string]int{}

	for _, sc := range file.Scenarios {
		sensor, err := fixtures.BuildSensor(4, sc.Sensor)
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}
		tm, err := fixtures.BuildTransition([]fixtures.SweepAxis{{Type: "cv", Q: sc.Q}, {Type: "cv", Q: sc.Q}})
		if err != nil {
			t.Fatal(err)
		}
		pred, upd, err := fixtures.BuildFilter(sc.Filter, tm, sensor)
		if err != nil {
			t.Fatal(err)
		}
		newAssoc := func() association.DataAssociator {
			h, err := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, sc.Gate, false)
			if err != nil {
				t.Fatal(err)
			}
			if sc.Associator == "gnn" {
				g, err := association.NewGNN(h)
				if err != nil {
					t.Fatal(err)
				}
				return g
			}
			a, _ := association.NewNearestNeighbour(h)
			return a
		}

		vv := sc.Init.PriorVelocityVar
		prior, _ := state.NewGaussianState(mat.NewVecDense(4, nil),
			mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, vv, 0, 0, 0, 0, 0, 0, 0, 0, 0, vv}), secs(0))
		inner, err := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
		if err != nil {
			t.Fatal(err)
		}
		holdDel, _ := lifecycle.NewStepsSinceUpdateDeleter(sc.Init.HoldSteps)
		initiator, err := lifecycle.NewMultiMeasurementInitiator(inner, newAssoc(), upd, holdDel, sc.Init.MinPoints, true)
		if err != nil {
			t.Fatal(err)
		}

		var del lifecycle.Deleter
		switch sc.Deleter.Type {
		case "steps":
			del, err = lifecycle.NewStepsSinceUpdateDeleter(sc.Deleter.N)
		case "covariance":
			del, err = lifecycle.NewCovarianceDeleter(sc.Deleter.Threshold, sc.Deleter.Mapping)
		default:
			t.Fatalf("unknown deleter %q", sc.Deleter.Type)
		}
		if err != nil {
			t.Fatal(err)
		}

		cfg := tracker.Config{Associator: newAssoc(), Updater: upd, Initiator: initiator, Deleter: del}
		if mx := sc.Mixture; mx != nil {
			pc := association.PDAConfig{PDetect: mx.PD, PGate: mx.PG}
			if mx.Clutter != nil {
				pc.ClutterDensity = *mx.Clutter
			}
			ph, err := association.NewPDAHypothesiser(pred, upd, pc)
			if err != nil {
				t.Fatal(err)
			}
			cfg.Associator = nil
			if mx.Kind == "jpda" {
				cfg.Mixture, err = association.NewJPDA(ph, 0)
			} else {
				cfg.Mixture, err = association.NewPDA(ph)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		var tr stepper
		if sc.Kind == "single" {
			tr, err = tracker.NewSingleTarget(cfg)
		} else {
			tr, err = tracker.NewMultiTarget(cfg)
		}
		if err != nil {
			t.Fatal(err)
		}
		kinds[sc.Kind]++

		for si, scan := range sc.Scans {
			dets := make([]state.Detection, len(scan.Z))
			for i, z := range scan.Z {
				if dets[i], err = state.NewDetection(mat.NewVecDense(len(z), z), secs(scan.T), sensor); err != nil {
					t.Fatalf("%s scan %d: %v", sc.Name, si, err)
				}
			}
			got, err := tr.Step(secs(scan.T), dets)
			if err != nil {
				t.Fatalf("%s scan %d: %v", sc.Name, si, err)
			}
			want := sc.Expected[si].Tracks
			scans++
			trackScans += len(want)
			if len(want) > maxTracks {
				maxTracks = len(want)
			}

			if len(got) != len(want) {
				t.Errorf("%s scan %d: %d tracks, Stone Soup has %d", sc.Name, si, len(got), len(want))
				continue
			}
			used := make([]bool, len(got))
			for wi, w := range want {
				match := -1
				for gi, g := range got {
					if used[gi] {
						continue
					}
					ok := true
					for k, v := range w.FirstMean {
						if math.Abs(g.States[0].Mean.AtVec(k)-v) > 1e-6*(1+math.Abs(v)) {
							ok = false
						}
					}
					if ok {
						match = gi
						break
					}
				}
				if match < 0 {
					t.Errorf("%s scan %d: no Go track began at Stone Soup's track %d (first state %v)", sc.Name, si, wi, w.FirstMean)
					continue
				}
				used[match] = true
				g := got[match]
				ctx := fmt.Sprintf("%s scan %d track %d", sc.Name, si, wi)
				if g.NumStates() != w.NStates || g.NumUpdates() != w.NUpdates {
					t.Errorf("%s: %d states / %d updates, Stone Soup %d / %d", ctx, g.NumStates(), g.NumUpdates(), w.NStates, w.NUpdates)
				}
				if g.WasUpdated(g.Len()-1) != w.Last.Update {
					t.Errorf("%s: latest estimate updated=%v, Stone Soup %v", ctx, g.WasUpdated(g.Len()-1), w.Last.Update)
				}
				if !g.Last().Time.Equal(secs(w.Last.T)) {
					t.Errorf("%s: latest time %v, want %v", ctx, g.Last().Time, secs(w.Last.T))
				}
				testutil.CompareVec(t, ctx+" mean", g.Last().Mean, w.Last.Mean, tol)
				testutil.CompareMat(t, ctx+" covar", g.Last().Covar, w.Last.Covar, tol)
				if g.ID == "" {
					t.Errorf("%s: confirmed track has no ID", ctx)
				}
			}
			if t.Failed() {
				return // one divergence derails every later scan; report the first
			}
		}
	}
	t.Logf("%d scenarios (%d multi-target, %d single-target), %d scans, %d track-scans (up to %d tracks at once) agree with Stone Soup %s",
		len(file.Scenarios), kinds["multi"], kinds["single"], scans, trackScans, maxTracks, file.StoneSoupVer)
}
