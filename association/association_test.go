package association_test

import (
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

var epoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

// rig is a 2D constant-velocity world with a position sensor of noise r per axis.
type rig struct {
	pred   filter.Predictor
	upd    filter.Updater
	sensor models.MeasurementModel
}

func newRig(t testing.TB, q, r float64) rig {
	t.Helper()
	cvx, _ := models.NewConstantVelocity(q)
	cvy, _ := models.NewConstantVelocity(q)
	tm, err := models.NewCombined(cvx, cvy)
	if err != nil {
		t.Fatal(err)
	}
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{r, 0, 0, r}))
	if err != nil {
		t.Fatal(err)
	}
	p, _ := filter.NewKalmanPredictor(tm)
	u, _ := filter.NewKalmanUpdater(sensor)
	return rig{p, u, sensor}
}

// trackAt returns a track whose last estimate sits at (x, y), stationary, with
// unit position variance and tiny velocity variance, stamped at epoch.
func trackAt(t testing.TB, id string, x, y float64) *state.Track {
	t.Helper()
	s, err := state.NewGaussianState(mat.NewVecDense(4, []float64{x, 0, y, 0}),
		mat.NewSymDense(4, []float64{1, 0, 0, 0, 0, 1e-9, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1e-9}), epoch)
	if err != nil {
		t.Fatal(err)
	}
	return state.NewTrack(id, s, true)
}

func det(t testing.TB, x, y float64) state.Detection {
	t.Helper()
	d, err := state.NewDetection(mat.NewVecDense(2, []float64{x, y}), epoch, nil)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestMahalanobisKnownValues(t *testing.T) {
	m, _ := models.NewLinearGaussian(2, []int{0, 1}, mat.NewSymDense(2, []float64{1, 0, 0, 1}))
	mp := state.MeasurementPrediction{
		Mean:  mat.NewVecDense(2, []float64{10, 20}),
		Covar: mat.NewSymDense(2, []float64{4, 0, 0, 9}),
	}
	d := state.Detection{Z: mat.NewVecDense(2, []float64{12, 23})} // ν = (2, 3): ν'S⁻¹ν = 4/4 + 9/9 = 2

	if got, err := (association.SquaredMahalanobis{}).Distance(mp, d, m); err != nil || math.Abs(got-2) > 1e-12 {
		t.Errorf("squared Mahalanobis = %v, %v; want 2", got, err)
	}
	if got, err := (association.Mahalanobis{}).Distance(mp, d, m); err != nil || math.Abs(got-math.Sqrt2) > 1e-12 {
		t.Errorf("Mahalanobis = %v, %v; want √2", got, err)
	}
	if got, err := (association.Euclidean{}).Distance(mp, d, m); err != nil || math.Abs(got-math.Sqrt(13)) > 1e-12 {
		t.Errorf("Euclidean = %v, %v; want √13", got, err)
	}
}

// Off-diagonal covariance must matter: the same offset is nearer along the
// direction the prediction is uncertain in.
func TestMahalanobisUsesCorrelation(t *testing.T) {
	m, _ := models.NewLinearGaussian(2, []int{0, 1}, mat.NewSymDense(2, []float64{1, 0, 0, 1}))
	mp := state.MeasurementPrediction{
		Mean:  mat.NewVecDense(2, []float64{0, 0}),
		Covar: mat.NewSymDense(2, []float64{1, 0.9, 0.9, 1}),
	}
	along := state.Detection{Z: mat.NewVecDense(2, []float64{1, 1})}
	across := state.Detection{Z: mat.NewVecDense(2, []float64{1, -1})}
	da, _ := (association.SquaredMahalanobis{}).Distance(mp, along, m)
	dc, _ := (association.SquaredMahalanobis{}).Distance(mp, across, m)
	if !(da < dc) {
		t.Errorf("along the correlated direction d²=%v should be below across d²=%v", da, dc)
	}
	// ν'S⁻¹ν for ν=(1,1): 2/(1+0.9); for (1,-1): 2/(1-0.9).
	if math.Abs(da-2/1.9) > 1e-12 || math.Abs(dc-2/0.1) > 1e-9 {
		t.Errorf("got %v and %v, want %v and %v", da, dc, 2/1.9, 2/0.1)
	}
}

// Bearing differences must wrap: a detection just across the ±π cut is close
// to a prediction just before it.
func TestMeasuresWrapBearings(t *testing.T) {
	br, _ := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{}, mat.NewSymDense(2, []float64{1e-4, 0, 0, 1}))
	mp := state.MeasurementPrediction{
		Mean:  mat.NewVecDense(2, []float64{math.Pi - 0.01, 50}),
		Covar: mat.NewSymDense(2, []float64{1e-4, 0, 0, 1}),
	}
	d := state.Detection{Z: mat.NewVecDense(2, []float64{-math.Pi + 0.01, 50})} // 0.02 rad away across the cut
	got, err := (association.Mahalanobis{}).Distance(mp, d, br)
	if err != nil {
		t.Fatal(err)
	}
	if want := 0.02 / 0.01; math.Abs(got-want) > 1e-9 { // σ_bearing = 0.01
		t.Errorf("Mahalanobis across the cut = %v, want %v (an unwrapped difference would give ≈ %v)", got, want, (2*math.Pi-0.02)/0.01)
	}
	if e, _ := (association.Euclidean{}).Distance(mp, d, br); math.Abs(e-0.02) > 1e-9 {
		t.Errorf("Euclidean across the cut = %v, want 0.02", e)
	}
}

func TestMeasureErrors(t *testing.T) {
	m, _ := models.NewLinearGaussian(2, []int{0, 1}, mat.NewSymDense(2, []float64{1, 0, 0, 1}))
	good := state.MeasurementPrediction{Mean: mat.NewVecDense(2, []float64{0, 0}), Covar: mat.NewSymDense(2, []float64{1, 0, 0, 1})}
	notPD := state.MeasurementPrediction{Mean: good.Mean, Covar: mat.NewSymDense(2, []float64{1, 2, 2, 1})}
	for name, tc := range map[string]struct {
		mp  state.MeasurementPrediction
		det state.Detection
	}{
		"S not positive definite": {notPD, state.Detection{Z: mat.NewVecDense(2, []float64{1, 1})}},
		"wrong length":            {good, state.Detection{Z: mat.NewVecDense(3, nil)}},
		"nil measurement":         {good, state.Detection{}},
		"non-finite":              {good, state.Detection{Z: mat.NewVecDense(2, []float64{math.NaN(), 0})}},
	} {
		for mname, meas := range map[string]association.Measure{"Mahalanobis": association.Mahalanobis{}, "Euclidean": association.Euclidean{}} {
			if mname == "Euclidean" && name == "S not positive definite" {
				continue // Euclidean never looks at S
			}
			if _, err := meas.Distance(tc.mp, tc.det, m); err == nil {
				t.Errorf("%s/%s: want error", mname, name)
			}
		}
	}
}

func TestGateHelpersUseTheRightUnits(t *testing.T) {
	// 2 dof, 99%: chi-square quantile 9.21, matching Mahalanobis distance 3.035.
	if got := association.SquaredMahalanobisGate(2, 0.99); math.Abs(got-9.21034) > 1e-4 {
		t.Errorf("squared gate = %v, want 9.2103", got)
	}
	if got := association.MahalanobisGate(2, 0.99); math.Abs(got-3.03485) > 1e-4 {
		t.Errorf("gate = %v, want 3.0348", got)
	}
	// The two must be consistent: gate² == squared gate.
	for _, dof := range []int{1, 2, 3, 4, 6} {
		g := association.MahalanobisGate(dof, 0.95)
		if math.Abs(g*g-association.SquaredMahalanobisGate(dof, 0.95)) > 1e-12 {
			t.Errorf("dof %d: gate² ≠ squared gate", dof)
		}
	}
}

func TestHypothesiserGatesAndOrders(t *testing.T) {
	r := newRig(t, 0.01, 1)
	// Prediction to epoch (dt=0): measurement mean (0,0), S = diag(1+1, 1+1) = 2I.
	tr := trackAt(t, "a", 0, 0)
	dets := []state.Detection{
		det(t, 3, 0),   // d = 3/√2  ≈ 2.12
		det(t, 0.5, 0), // d ≈ 0.354
		det(t, 9, 9),   // far
		det(t, 0, 1),   // d ≈ 0.707
	}
	h, err := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	if err != nil {
		t.Fatal(err)
	}
	got, err := h.Hypothesise(tr, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	// Gate 3.035: the far detection is out; three detections + missed remain.
	if len(got) != 4 {
		t.Fatalf("%d hypotheses, want 4 (3 gated detections + missed)", len(got))
	}
	for i := 1; i < len(got); i++ {
		if got[i].Distance < got[i-1].Distance {
			t.Errorf("hypotheses not sorted best first at %d: %v then %v", i, got[i-1].Distance, got[i].Distance)
		}
	}
	if got[0].Detection != &dets[1] || got[1].Detection != &dets[3] || got[2].Detection != &dets[0] {
		t.Error("detections not ordered 0.5,0.0 / 0,1 / 3,0")
	}
	if !got[3].Missed() || math.Abs(got[3].Distance-association.MahalanobisGate(2, 0.99)) > 1e-12 {
		t.Errorf("missed hypothesis should be last at the gate distance; got %+v", got[3])
	}
	if got[0].MeasPred == nil {
		t.Error("detection hypotheses should carry their measurement prediction")
	}
	if math.Abs(got[0].Distance-0.5/math.Sqrt2) > 1e-9 {
		t.Errorf("best distance = %v, want %v", got[0].Distance, 0.5/math.Sqrt2)
	}

	// IncludeAll keeps the far detection, after the missed hypothesis.
	hAll, _ := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), true)
	all, _ := hAll.Hypothesise(tr, dets, epoch)
	if len(all) != 5 || all[3].Detection != nil || all[4].Detection != &dets[2] {
		t.Errorf("includeAll: want [3 gated, missed, far]; got %d hypotheses", len(all))
	}
}

// With no gate every detection is a candidate and the missed hypothesis (at
// infinite distance) comes last.
func TestHypothesiserNoGate(t *testing.T) {
	r := newRig(t, 0.01, 1)
	h, _ := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, math.Inf(1), false)
	got, err := h.Hypothesise(trackAt(t, "a", 0, 0), []state.Detection{det(t, 100, 100), det(t, 1, 1)}, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || !got[2].Missed() || !math.IsInf(got[2].Distance, 1) {
		t.Errorf("want 2 detections then the missed hypothesis at +Inf; got %d hypotheses", len(got))
	}
}

func TestHypothesiserPredictsToTheDetectionTime(t *testing.T) {
	r := newRig(t, 0.01, 1)
	s, _ := state.NewGaussianState(mat.NewVecDense(4, []float64{0, 2, 0, 0}),
		mat.NewSymDense(4, []float64{1e-6, 0, 0, 0, 0, 1e-6, 0, 0, 0, 0, 1e-6, 0, 0, 0, 0, 1e-6}), epoch)
	tr := state.NewTrack("v", s, true)
	later := epoch.Add(5 * time.Second)
	d, _ := state.NewDetection(mat.NewVecDense(2, []float64{10, 0}), later, nil) // where it should be at t=5
	h, _ := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	got, err := h.Hypothesise(tr, []state.Detection{d}, later)
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Missed() || got[0].Distance > 0.5 {
		t.Errorf("detection at the extrapolated position should be an excellent match; got %+v", got[0].Distance)
	}
	if !got[0].Prediction.Time.Equal(later) {
		t.Errorf("prediction time %v, want %v", got[0].Prediction.Time, later)
	}
}

func TestHypothesiserErrors(t *testing.T) {
	r := newRig(t, 0.01, 1)
	if _, err := association.NewDistanceHypothesiser(nil, r.upd, association.Mahalanobis{}, 1, false); err == nil {
		t.Error("nil predictor: want error")
	}
	if _, err := association.NewDistanceHypothesiser(r.pred, nil, association.Mahalanobis{}, 1, false); err == nil {
		t.Error("nil updater: want error")
	}
	if _, err := association.NewDistanceHypothesiser(r.pred, r.upd, nil, 1, false); err == nil {
		t.Error("nil measure: want error")
	}
	if _, err := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, -1, false); err == nil {
		t.Error("negative gate: want error")
	}
	if _, err := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, math.NaN(), false); err == nil {
		t.Error("NaN gate: want error")
	}
	h, _ := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, 3, false)
	if _, err := h.Hypothesise(&state.Track{}, nil, epoch); err == nil {
		t.Error("empty track: want error")
	}
	if _, err := h.Hypothesise(nil, nil, epoch); err == nil {
		t.Error("nil track: want error")
	}
	bad := state.Detection{Z: mat.NewVecDense(3, nil), Time: epoch}
	if _, err := h.Hypothesise(trackAt(t, "a", 0, 0), []state.Detection{bad}, epoch); err == nil {
		t.Error("wrong-length detection: want error")
	}
}

func nn(t testing.TB, r rig, gate float64) *association.NearestNeighbour {
	t.Helper()
	h, err := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, gate, false)
	if err != nil {
		t.Fatal(err)
	}
	a, err := association.NewNearestNeighbour(h)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestNearestNeighbourBasic(t *testing.T) {
	r := newRig(t, 0.01, 1)
	tracks := []*state.Track{trackAt(t, "A", 0, 0), trackAt(t, "B", 20, 0)}
	dets := []state.Detection{det(t, 20.3, 0.1), det(t, -0.2, 0.1), det(t, 100, 100)}
	got, err := nn(t, r, association.MahalanobisGate(2, 0.99)).Associate(tracks, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Track != tracks[0] || got[1].Track != tracks[1] {
		t.Fatal("result must have one entry per input track, in input order")
	}
	if got[0].Hypothesis.Detection != &dets[1] || got[1].Hypothesis.Detection != &dets[0] {
		t.Errorf("wrong pairing: A→%v B→%v", got[0].Hypothesis.Detection, got[1].Hypothesis.Detection)
	}
}

// Two tracks, one detection: the closer track gets it, the other falls back to
// its missed hypothesis; whichever order the tracks are given in.
func TestNearestNeighbourOneDetectionTwoTracks(t *testing.T) {
	r := newRig(t, 0.01, 1)
	near, far := trackAt(t, "near", 0, 0), trackAt(t, "far", 2, 0)
	dets := []state.Detection{det(t, 0.4, 0)}
	for _, order := range [][]*state.Track{{near, far}, {far, near}} {
		got, err := nn(t, r, association.MahalanobisGate(2, 0.99)).Associate(order, dets, epoch)
		if err != nil {
			t.Fatal(err)
		}
		for _, a := range got {
			switch a.Track {
			case near:
				if a.Hypothesis.Missed() {
					t.Error("the nearer track should take the detection")
				}
			case far:
				if !a.Hypothesis.Missed() {
					t.Error("the farther track should be left with a missed detection")
				}
			}
		}
	}
}

// Greedy assignment takes the single best pair first even when that makes the
// total worse. This test pins that known behaviour; the optimal assignment
// (Phase 4's GNN) would pair A with d2 and B with d1.
func TestNearestNeighbourIsGreedyNotOptimal(t *testing.T) {
	r := newRig(t, 0.01, 1)
	a, b := trackAt(t, "A", 0, 0), trackAt(t, "B", 2, 0)
	// d1 at x=1 is 1.0 from both tracks' means; d2 at x=-1.4 is 1.4 from A and 3.4 from B.
	// Make d1 slightly closer to A so greedy gives it to A, leaving B with d2 (far).
	dets := []state.Detection{det(t, 0.9, 0), det(t, -1.4, 0)}
	got, err := nn(t, r, math.Inf(1)).Associate([]*state.Track{a, b}, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Hypothesis.Detection != &dets[0] {
		t.Fatal("greedy should give the globally best pair (A, d1) first")
	}
	if got[1].Hypothesis.Detection != &dets[1] {
		t.Fatal("B is then left with the remaining detection")
	}
	total := got[0].Hypothesis.Distance + got[1].Hypothesis.Distance
	optimal := math.Hypot(0-(-1.4), 0)/math.Sqrt2 + math.Hypot(2-0.9, 0)/math.Sqrt2
	if !(total > optimal) {
		t.Errorf("greedy total %v should exceed the optimal %v in this configuration", total, optimal)
	}
}

func TestNearestNeighbourNoTracksOrDetections(t *testing.T) {
	r := newRig(t, 0.01, 1)
	a := nn(t, r, 3)
	if got, err := a.Associate(nil, []state.Detection{det(t, 0, 0)}, epoch); err != nil || len(got) != 0 {
		t.Errorf("no tracks: got %v, %v", got, err)
	}
	tracks := []*state.Track{trackAt(t, "A", 0, 0)}
	got, err := a.Associate(tracks, nil, epoch)
	if err != nil || len(got) != 1 || !got[0].Hypothesis.Missed() {
		t.Errorf("no detections: every track should be missed; got %v, %v", got, err)
	}
	if _, err := association.NewNearestNeighbour(nil); err == nil {
		t.Error("nil hypothesiser: want error")
	}
}

// Exactly tied candidates resolve by track order, so repeated runs agree.
func TestNearestNeighbourDeterministicTies(t *testing.T) {
	r := newRig(t, 0.01, 1)
	a, b := trackAt(t, "A", -1, 0), trackAt(t, "B", 1, 0)
	dets := []state.Detection{det(t, 0, 0)} // exactly equidistant
	for i := 0; i < 20; i++ {
		got, _ := nn(t, r, math.Inf(1)).Associate([]*state.Track{a, b}, dets, epoch)
		if got[0].Hypothesis.Missed() || !got[1].Hypothesis.Missed() {
			t.Fatalf("run %d: tie should go to the first track", i)
		}
	}
}

func TestNearestNeighbourDoesNotMutateTracks(t *testing.T) {
	r := newRig(t, 0.01, 1)
	tr := trackAt(t, "A", 0, 0)
	before := tr.Last().Clone()
	n := tr.Len()
	if _, err := nn(t, r, 3).Associate([]*state.Track{tr}, []state.Detection{det(t, 0.1, 0)}, epoch.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if tr.Len() != n || !mat.Equal(tr.Last().Mean, before.Mean) || !mat.Equal(tr.Last().Covar, before.Covar) {
		t.Error("association must not modify tracks; the tracker does that")
	}
}

// --- global nearest neighbour ---------------------------------------------

func gnn(t testing.TB, r rig, gate float64) *association.GNN {
	t.Helper()
	h, err := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, gate, false)
	if err != nil {
		t.Fatal(err)
	}
	g, err := association.NewGNN(h)
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// The configuration on which greedy nearest neighbour is fooled (see
// TestNearestNeighbourIsGreedyNotOptimal): global assignment must find the
// pairing with the smaller total.
func TestGNNFindsTheOptimalPairing(t *testing.T) {
	r := newRig(t, 0.01, 1)
	a, b := trackAt(t, "A", 0, 0), trackAt(t, "B", 2, 0)
	dets := []state.Detection{det(t, 0.9, 0), det(t, -1.4, 0)}

	greedy, err := nn(t, r, math.Inf(1)).Associate([]*state.Track{a, b}, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	optimal, err := gnn(t, r, math.Inf(1)).Associate([]*state.Track{a, b}, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if optimal[0].Hypothesis.Detection != &dets[1] || optimal[1].Hypothesis.Detection != &dets[0] {
		t.Fatalf("GNN should pair A with d2 and B with d1; got A→%v B→%v", optimal[0].Hypothesis.Detection, optimal[1].Hypothesis.Detection)
	}
	total := func(as []association.Association) float64 {
		var s float64
		for _, x := range as {
			s += x.Hypothesis.Distance
		}
		return s
	}
	if !(total(optimal) < total(greedy)) {
		t.Errorf("GNN total %v should beat greedy %v here", total(optimal), total(greedy))
	}
}

// A track whose only candidates are worse than the gate is left unassigned
// rather than forced onto a bad detection.
func TestGNNLeavesTracksUnassignedBeyondTheGate(t *testing.T) {
	r := newRig(t, 0.01, 1)
	tracks := []*state.Track{trackAt(t, "A", 0, 0), trackAt(t, "B", 40, 40)}
	dets := []state.Detection{det(t, 0.3, 0.1)}
	got, err := gnn(t, r, association.MahalanobisGate(2, 0.99)).Associate(tracks, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Hypothesis.Missed() || !got[1].Hypothesis.Missed() {
		t.Errorf("A should take the detection and B should coast; got A missed=%v B missed=%v",
			got[0].Hypothesis.Missed(), got[1].Hypothesis.Missed())
	}
}

// When two tracks both gate a single detection, the nearer one takes it and
// the other coasts: one detection serves only one track.
func TestGNNGivesASharedDetectionToTheNearerTrack(t *testing.T) {
	r := newRig(t, 0.01, 1)
	a, b := trackAt(t, "A", 0, 0), trackAt(t, "B", 2.5, 0)
	dets := []state.Detection{det(t, 1.2, 0)} // 1.2 from A, 1.3 from B
	got, err := gnn(t, r, association.MahalanobisGate(2, 0.99)).Associate([]*state.Track{a, b}, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Hypothesis.Missed() || !got[1].Hypothesis.Missed() {
		t.Errorf("A (nearer) should take the detection and B coast; A missed=%v, B missed=%v",
			got[0].Hypothesis.Missed(), got[1].Hypothesis.Missed())
	}
}

// With an infinite gate the missed-detection option is unavailable, so more
// tracks than detections cannot be assigned: an error, as in Stone Soup.
func TestGNNInfiniteGateWithTooFewDetectionsIsInfeasible(t *testing.T) {
	r := newRig(t, 0.01, 1)
	tracks := []*state.Track{trackAt(t, "A", 0, 0), trackAt(t, "B", 5, 0)}
	if _, err := gnn(t, r, math.Inf(1)).Associate(tracks, []state.Detection{det(t, 1, 0)}, epoch); err == nil {
		t.Error("two tracks, one detection, no gate: want an infeasibility error")
	}
	// With a finite gate the same problem is fine.
	if _, err := gnn(t, r, association.MahalanobisGate(2, 0.99)).Associate(tracks, []state.Detection{det(t, 1, 0)}, epoch); err != nil {
		t.Errorf("finite gate: %v", err)
	}
}

func TestGNNEdgeCases(t *testing.T) {
	r := newRig(t, 0.01, 1)
	g := gnn(t, r, 3)
	if got, err := g.Associate(nil, []state.Detection{det(t, 0, 0)}, epoch); err != nil || len(got) != 0 {
		t.Errorf("no tracks: %v, %v", got, err)
	}
	tracks := []*state.Track{trackAt(t, "A", 0, 0)}
	if got, err := g.Associate(tracks, nil, epoch); err != nil || len(got) != 1 || !got[0].Hypothesis.Missed() {
		t.Errorf("no detections: %v, %v", got, err)
	}
	if _, err := association.NewGNN(nil); err == nil {
		t.Error("nil hypothesiser: want error")
	}
}

// Global assignment can never have a larger total cost than greedy; check it on
// many random problems, counting the missed-detection cost, and that it
// produces a valid assignment (no detection used twice).
func TestGNNNeverWorseThanGreedy(t *testing.T) {
	r := newRig(t, 0.05, 2)
	rng := rand.New(rand.NewPCG(5, 6))
	gate := association.MahalanobisGate(2, 0.99)
	better := 0
	for trial := 0; trial < 400; trial++ {
		nt, nd := 1+rng.IntN(5), rng.IntN(7)
		var tracks []*state.Track
		for i := 0; i < nt; i++ {
			tracks = append(tracks, trackAt(t, "t", rng.Float64()*8, rng.Float64()*8))
		}
		var dets []state.Detection
		for i := 0; i < nd; i++ {
			dets = append(dets, det(t, rng.Float64()*8, rng.Float64()*8))
		}
		cost := func(as []association.Association) float64 {
			seen := map[*state.Detection]bool{}
			var s float64
			for _, a := range as {
				if d := a.Hypothesis.Detection; d != nil {
					if seen[d] {
						t.Fatalf("trial %d: detection used twice", trial)
					}
					seen[d] = true
				}
				s += a.Hypothesis.Distance
			}
			return s
		}
		g, err := gnn(t, r, gate).Associate(tracks, dets, epoch)
		if err != nil {
			t.Fatal(err)
		}
		n, err := nn(t, r, gate).Associate(tracks, dets, epoch)
		if err != nil {
			t.Fatal(err)
		}
		cg, cn := cost(g), cost(n)
		if cg > cn+1e-9 {
			t.Fatalf("trial %d: GNN total %v exceeds greedy %v", trial, cg, cn)
		}
		if cg < cn-1e-9 {
			better++
		}
	}
	t.Logf("GNN beat greedy on %d of 400 random problems and never lost", better)
}
