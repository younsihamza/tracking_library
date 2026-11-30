package lifecycle_test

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
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

var epoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

func secs(s float64) time.Time { return epoch.Add(time.Duration(s * float64(time.Second))) }

func flatRows(m [][]float64) []float64 {
	var out []float64
	for _, r := range m {
		out = append(out, r...)
	}
	return out
}

func diagState(ndim int, diag []float64, t float64) state.GaussianState {
	cov := mat.NewSymDense(ndim, nil)
	for i, v := range diag {
		cov.SetSym(i, i, v)
	}
	return state.GaussianState{Mean: mat.NewVecDense(ndim, nil), Covar: cov, Time: secs(t)}
}

// TestDeletersMatchStoneSoup applies each deleter to randomised scripted
// tracks and requires the same verdict as Stone Soup's deleters. The cases mix
// updates and predictions, repeat timestamps, and straddle every threshold.
func TestDeletersMatchStoneSoup(t *testing.T) {
	var file fixtures.DeleterFile
	if err := fixtures.LoadPhase3("deleters", &file); err != nil {
		t.Fatal(err)
	}
	counts := map[string][2]int{} // type → [delete, keep]
	for _, c := range file.Cases {
		track := &state.Track{}
		for _, s := range c.States {
			track.Append(diagState(c.NDim, s.CovarDiag, s.T), s.Update)
		}
		for ci, chk := range c.Checks {
			var got bool
			switch chk.Type {
			case "covariance":
				d, err := lifecycle.NewCovarianceDeleter(chk.Threshold, chk.Mapping)
				if err != nil {
					t.Fatalf("%s check %d: %v", c.Name, ci, err)
				}
				got = d.ShouldDelete(track, secs(chk.Now))
			case "steps":
				d, err := lifecycle.NewStepsSinceUpdateDeleter(chk.N)
				if err != nil {
					t.Fatalf("%s check %d: %v", c.Name, ci, err)
				}
				got = d.ShouldDelete(track, secs(chk.Now))
			case "time":
				d, err := lifecycle.NewTimeSinceUpdateDeleter(time.Duration(chk.MaxAge * float64(time.Second)))
				if err != nil {
					t.Fatalf("%s check %d: %v", c.Name, ci, err)
				}
				got = d.ShouldDelete(track, secs(chk.Now))
			default:
				t.Fatalf("unknown deleter type %q", chk.Type)
			}
			if got != chk.Delete {
				t.Errorf("%s check %d (%+v): ShouldDelete = %v, Stone Soup says %v\n  track: %+v",
					c.Name, ci, chk, got, chk.Delete, c.States)
			}
			n := counts[chk.Type]
			if chk.Delete {
				n[0]++
			} else {
				n[1]++
			}
			counts[chk.Type] = n
		}
	}
	for _, typ := range []string{"covariance", "steps", "time"} {
		n := counts[typ]
		t.Logf("%-10s %5d verdicts agree (%d delete, %d keep)", typ, n[0]+n[1], n[0], n[1])
		if n[0] == 0 || n[1] == 0 {
			t.Errorf("%s: the fixture exercises only one outcome", typ)
		}
	}
}

// TestInitiatorsMatchStoneSoup compares the track each initiator builds from a
// detection with Stone Soup's.
func TestInitiatorsMatchStoneSoup(t *testing.T) {
	var file fixtures.InitiatorFile
	if err := fixtures.LoadPhase3("initiators", &file); err != nil {
		t.Fatal(err)
	}
	const tol = 1e-9
	var n int
	for _, sc := range file.Scenarios {
		sensors := map[string]models.MeasurementModel{}
		for name, d := range sc.Sensors {
			m, err := fixtures.BuildSensor(sc.NDim, d)
			if err != nil {
				t.Fatalf("%s: %v", sc.Name, err)
			}
			sensors[name] = m
		}
		prior, err := state.NewGaussianState(mat.NewVecDense(sc.NDim, sc.Prior.Mean),
			mat.NewSymDense(sc.NDim, flatRows(sc.Prior.Covar)), secs(0))
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}

		var init lifecycle.Initiator
		switch sc.Kind {
		case "single_point":
			_, upd, err := fixtures.BuildFilter(fixtures.SweepFilter{Type: "extended"}, mustTransition(t, sc.NDim), sensors["A"])
			if err != nil {
				t.Fatal(err)
			}
			init, err = lifecycle.NewSinglePointInitiator(prior, upd)
			if err != nil {
				t.Fatal(err)
			}
		case "simple_measurement":
			init, err = lifecycle.NewSimpleMeasurementInitiator(prior, sensors["A"], false, sc.DiagLoad)
			if err != nil {
				t.Fatal(err)
			}
		default:
			t.Fatalf("unknown initiator kind %q", sc.Kind)
		}

		for di, d := range sc.Detections {
			det, err := state.NewDetection(mat.NewVecDense(len(d.Z), d.Z), secs(d.T), sensors[d.Sensor])
			if err != nil {
				t.Fatalf("%s detection %d: %v", sc.Name, di, err)
			}
			tracks, err := init.Initiate([]state.Detection{det}, secs(d.T))
			if err != nil {
				t.Fatalf("%s detection %d: %v", sc.Name, di, err)
			}
			if len(tracks) != 1 {
				t.Errorf("%s detection %d: %d tracks, want 1", sc.Name, di, len(tracks))
				continue
			}
			want, got := sc.Tracks[di], tracks[0]
			n++
			if got.Len() != 1 || got.NumUpdates() != 1 || got.ID != "" {
				t.Errorf("%s detection %d: a new track should hold one update and no ID yet (len %d, updates %d, id %q)",
					sc.Name, di, got.Len(), got.NumUpdates(), got.ID)
			}
			ctx := fmt.Sprintf("%s (%s) detection %d", sc.Name, sc.Kind, di)
			testutil.CompareVec(t, ctx+" mean", got.Last().Mean, want.Mean, tol)
			testutil.CompareMat(t, ctx+" covar", got.Last().Covar, want.Covar, tol)
			if !got.Last().Time.Equal(secs(want.T)) {
				t.Errorf("%s: time %v, want %v", ctx, got.Last().Time, secs(want.T))
			}
		}
	}
	t.Logf("%d scenarios, %d detections agree with Stone Soup %s to %g", len(file.Scenarios), n, file.StoneSoupVer, tol)
}

// mustTransition returns a throwaway transition model of the given dimension
// (the single-point initiator never predicts, but the builder wants one).
func mustTransition(t *testing.T, ndim int) models.TransitionModel {
	t.Helper()
	var axes []fixtures.SweepAxis
	for left := ndim; left > 0; {
		switch {
		case left >= 2:
			axes = append(axes, fixtures.SweepAxis{Type: "cv", Q: 0.1})
			left -= 2
		default:
			axes = append(axes, fixtures.SweepAxis{Type: "rw", Q: 0.1})
			left--
		}
	}
	tm, err := fixtures.BuildTransition(axes)
	if err != nil {
		t.Fatal(err)
	}
	if tm.NDim() != ndim {
		t.Fatalf("throwaway model has dimension %d, want %d", tm.NDim(), ndim)
	}
	return tm
}

// TestMultiMeasurementInitiatorMatchesStoneSoup replays recorded streams with
// clutter through the confirm-before-release initiator. At every scan it must
// confirm the same tracks as Stone Soup, with the same history of updates and
// predictions, and hold the same number of tentative tracks.
func TestMultiMeasurementInitiatorMatchesStoneSoup(t *testing.T) {
	var file fixtures.MultiMeasurementFile
	if err := fixtures.LoadPhase3("multi_measurement", &file); err != nil {
		t.Fatal(err)
	}
	const tol = 1e-8
	var scans, confirmed, held int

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
		hyp, err := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, sc.Gate, false)
		if err != nil {
			t.Fatal(err)
		}
		assoc, _ := association.NewNearestNeighbour(hyp)

		var del lifecycle.Deleter
		switch sc.Deleter.Type {
		case "steps":
			del, err = lifecycle.NewStepsSinceUpdateDeleter(sc.Deleter.N)
		case "time":
			del, err = lifecycle.NewTimeSinceUpdateDeleter(time.Duration(sc.Deleter.MaxAge * float64(time.Second)))
		default:
			t.Fatalf("unknown deleter %q", sc.Deleter.Type)
		}
		if err != nil {
			t.Fatal(err)
		}

		vv := sc.PriorVelocityVar
		prior, _ := state.NewGaussianState(mat.NewVecDense(4, nil),
			mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, vv, 0, 0, 0, 0, 0, 0, 0, 0, 0, vv}), secs(0))
		inner, err := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
		if err != nil {
			t.Fatal(err)
		}
		init, err := lifecycle.NewMultiMeasurementInitiator(inner, assoc, upd, del, sc.MinPoints, sc.UpdatesOnly)
		if err != nil {
			t.Fatal(err)
		}

		for si, scan := range sc.Scans {
			dets := make([]state.Detection, len(scan.Z))
			for i, z := range scan.Z {
				if dets[i], err = state.NewDetection(mat.NewVecDense(len(z), z), secs(scan.T), sensor); err != nil {
					t.Fatalf("%s scan %d: %v", sc.Name, si, err)
				}
			}
			got, err := init.Initiate(dets, secs(scan.T))
			if err != nil {
				t.Fatalf("%s scan %d: %v", sc.Name, si, err)
			}
			want := sc.Expected[si]
			scans++
			confirmed += len(want.Confirmed)
			held += want.Holding

			if len(got) != len(want.Confirmed) {
				t.Errorf("%s scan %d: confirmed %d tracks, Stone Soup confirmed %d", sc.Name, si, len(got), len(want.Confirmed))
			} else {
				// Match by first state: Stone Soup's tracks come back in a set.
				used := make([]bool, len(got))
				for wi, w := range want.Confirmed {
					match := -1
					for gi, g := range got {
						if used[gi] {
							continue
						}
						ok := true
						for k, v := range w[0].Mean {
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
						t.Errorf("%s scan %d: no Go track starts at Stone Soup's confirmed track %d (first state %v)", sc.Name, si, wi, w[0].Mean)
						continue
					}
					used[match] = true
					g := got[match]
					if g.Len() != len(w) {
						t.Errorf("%s scan %d track %d: %d states, Stone Soup has %d", sc.Name, si, wi, g.Len(), len(w))
						continue
					}
					for k, ws := range w {
						ctx := fmt.Sprintf("%s scan %d track %d state %d", sc.Name, si, wi, k)
						if g.WasUpdated(k) != ws.Update {
							t.Errorf("%s: updated=%v, Stone Soup %v", ctx, g.WasUpdated(k), ws.Update)
						}
						if !g.States[k].Time.Equal(secs(ws.T)) {
							t.Errorf("%s: time %v, want %v", ctx, g.States[k].Time, secs(ws.T))
						}
						testutil.CompareVec(t, ctx+" mean", g.States[k].Mean, ws.Mean, tol)
						testutil.CompareMat(t, ctx+" covar", g.States[k].Covar, ws.Covar, tol)
					}
				}
			}
			if n := len(init.Tentative()); n != want.Holding {
				t.Errorf("%s scan %d: holding %d tentative tracks, Stone Soup holds %d", sc.Name, si, n, want.Holding)
			}
		}
	}
	t.Logf("%d scenarios, %d scans: %d confirmed tracks and %d tentative-track-scans agree with Stone Soup %s",
		len(file.Scenarios), scans, confirmed, held, file.StoneSoupVer)
}
