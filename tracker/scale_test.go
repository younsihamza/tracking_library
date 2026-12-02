package tracker_test

import (
	"errors"
	"math"
	"math/rand/v2"
	"sync"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/metrics"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

// spyHypothesiser records, for each track of the current scan, which detections
// are candidates, so the test can measure how large the clusters of competing
// tracks get. It is safe for the concurrent calls of an associator built with
// association.WithWorkers.
type spyHypothesiser struct {
	inner association.WeightedHypothesiser
	mu    sync.Mutex
	calls [][]association.Weighted
}

func (s *spyHypothesiser) HypothesiseWeighted(tr *state.Track, dets []state.Detection, t time.Time) ([]association.Weighted, error) {
	h, err := s.inner.HypothesiseWeighted(tr, dets, t)
	s.mu.Lock()
	s.calls = append(s.calls, h)
	s.mu.Unlock()
	return h, err
}

// HypothesiseWeightedScan passes the prepared scan on when the hypothesiser
// behind the spy can use it, so the spy does not hide the index from the
// associators.
func (s *spyHypothesiser) HypothesiseWeightedScan(tr *state.Track, scan *association.Scan, t time.Time) ([]association.Weighted, error) {
	var h []association.Weighted
	var err error
	if si, ok := s.inner.(association.ScanWeightedHypothesiser); ok {
		h, err = si.HypothesiseWeightedScan(tr, scan, t)
	} else {
		h, err = s.inner.HypothesiseWeighted(tr, scan.Detections(), t)
	}
	s.mu.Lock()
	s.calls = append(s.calls, h)
	s.mu.Unlock()
	return h, err
}

// largestCluster returns the number of tracks in the largest group connected
// through shared candidate detections.
func (s *spyHypothesiser) largestCluster() int {
	n := len(s.calls)
	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	find := func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	owner := map[*state.Detection]int{}
	for i, hs := range s.calls {
		for _, h := range hs[1:] {
			if o, ok := owner[h.Hypothesis.Detection]; ok {
				parent[find(i)] = find(o)
			} else {
				owner[h.Hypothesis.Detection] = i
			}
		}
	}
	size := map[int]int{}
	best := 0
	for i := range s.calls {
		r := find(i)
		size[r]++
		best = max(best, size[r])
	}
	return best
}

// perSensor is a MixtureAssociator that uses a different JPDA for each sensor,
// since detection probability and clutter density belong to the sensor. The
// test selects the sensor before each Step. If a cluster of competing tracks
// is too large to enumerate, it falls back to PDA for that scan (and counts it).
type perSensor struct {
	jpda      []*association.JPDA
	pda       []*association.PDA
	spies     []*spyHypothesiser
	cur       int
	fallbacks int
}

func (p *perSensor) AssociateMixture(tracks []*state.Track, dets []state.Detection, t time.Time) ([]association.MixtureAssociation, error) {
	p.spies[p.cur].calls = p.spies[p.cur].calls[:0]
	out, err := p.jpda[p.cur].AssociateMixture(tracks, dets, t)
	if errors.Is(err, association.ErrTooManyHypotheses) {
		p.fallbacks++
		return p.pda[p.cur].AssociateMixture(tracks, dets, t)
	}
	return out, err
}

type scaleScene struct {
	name        string
	targets     int
	half        float64 // targets start uniformly in [−half, half]²
	speed       float64 // |velocity components| up to this, m/s
	scans       int
	maxJoint    int
	clutterEach float64 // clutter detections per sensor per scan
}

type scaleResult struct {
	gospa, missed, falseT        float64
	switches                     float64
	finalTracks, maxTracks       int
	stepMean, stepMax            time.Duration
	largestCluster, clusterMean  float64
	fallbacks, detectionsPerScan int
	failedScans, steps           int
	lateGOSPA                    float64
	trackedFraction              float64
}

// runScale tracks scene.targets targets seen by three sensors: a 3 m and a 5 m
// position sensor and a bearing-range radar off to one side. Each sensor's
// detections form their own scan at the same time, so a track can be updated
// by all three in one time step.
func runScale(t *testing.T, sc scaleScene, method string, seed uint64) scaleResult {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 7))
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	motion, err := models.NewCombined(cvx, cvy)
	if err != nil {
		t.Fatal(err)
	}

	margin := 150.0
	lo, hi := -sc.half-margin, sc.half+margin
	area := (hi - lo) * (hi - lo)
	radarAt := [2]float64{-sc.half - 200, 0}
	maxRange := math.Hypot(hi-radarAt[0], hi-radarAt[1]) + 50

	posA, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{9, 0, 0, 9}))
	posB, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{25, 0, 0, 25}))
	sd := 0.5 * math.Pi / 180
	radar, err := models.NewBearingRange(4, [2]int{0, 2}, radarAt, mat.NewSymDense(2, []float64{sd * sd, 0, 0, 25}))
	if err != nil {
		t.Fatal(err)
	}

	type sensor struct {
		model    models.MeasurementModel
		pd       float64
		density  float64
		detector *simulate.Detector
	}
	bearingLo, bearingHi := -1.5, 1.5 // the field of view of the radar
	mk := func(m models.MeasurementModel, pd float64, ranges [][2]float64, space float64) sensor {
		d, err := simulate.NewDetector(m, pd, sc.clutterEach, ranges, rng)
		if err != nil {
			t.Fatal(err)
		}
		return sensor{m, pd, sc.clutterEach / space, d}
	}
	sensors := []sensor{
		mk(posA, 0.9, [][2]float64{{lo, hi}, {lo, hi}}, area),
		mk(posB, 0.85, [][2]float64{{lo, hi}, {lo, hi}}, area),
		mk(radar, 0.9, [][2]float64{{bearingLo, bearingHi}, {0, maxRange}}, (bearingHi-bearingLo)*maxRange),
	}

	pred, _ := filter.NewExtendedKalmanPredictor(motion)
	upd, _ := filter.NewExtendedKalmanUpdater(posA)

	mix := &perSensor{}
	for _, s := range sensors {
		ph, err := association.NewPDAHypothesiser(pred, upd, association.PDAConfig{PDetect: s.pd, PGate: 0.99, ClutterDensity: s.density})
		if err != nil {
			t.Fatal(err)
		}
		spy := &spyHypothesiser{inner: ph}
		j, _ := association.NewJPDA(spy, sc.maxJoint)
		p, _ := association.NewPDA(spy)
		mix.jpda, mix.pda, mix.spies = append(mix.jpda, j), append(mix.pda, p), append(mix.spies, spy)
	}

	nnHyp, _ := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	nn, _ := association.NewNearestNeighbour(nnHyp)
	prior, _ := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, sc.speed * sc.speed, 0, 0, 0, 0, 0, 0, 0, 0, 0, sc.speed * sc.speed}), t0)
	start, err := lifecycle.NewSimpleMeasurementInitiator(prior, posA, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	tentative, _ := lifecycle.NewStepsSinceUpdateDeleter(3)
	initiator, err := lifecycle.NewMultiMeasurementInitiator(start, nn, upd, tentative, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	deleter, _ := lifecycle.NewStepsSinceUpdateDeleter(5)
	cfg := tracker.Config{Mixture: mix, ClaimBestOnly: method == "jpda-best", Updater: upd, Initiator: initiator, Deleter: deleter}
	if method == "gnn" {
		cfg.Mixture = nil
		cfg.Associator, err = association.NewGNN(nnHyp)
		if err != nil {
			t.Fatal(err)
		}
	}
	trk, err := tracker.NewMultiTarget(cfg)
	if err != nil {
		t.Fatal(err)
	}

	paths := make([][]simulate.Truth, sc.targets)
	for i := range paths {
		x0 := mat.NewVecDense(4, []float64{
			(rng.Float64()*2 - 1) * sc.half, (rng.Float64()*2 - 1) * sc.speed,
			(rng.Float64()*2 - 1) * sc.half, (rng.Float64()*2 - 1) * sc.speed})
		paths[i], err = simulate.Path("t", motion, x0, t0, time.Second, sc.scans, rng)
		if err != nil {
			t.Fatal(err)
		}
	}

	var res scaleResult
	var stepTotal time.Duration
	lastID := map[int]string{}
	lateScans := 0
	for k := 1; k <= sc.scans; k++ {
		now := paths[0][k].Time
		truthStates := make([]mat.Vector, sc.targets)
		truth2 := make([]mat.Vector, sc.targets)
		for i := range paths {
			truthStates[i] = paths[i][k].State
			truth2[i] = mat.NewVecDense(2, []float64{paths[i][k].State.AtVec(0), paths[i][k].State.AtVec(2)})
		}
		var tracks []*state.Track
		scanDets := 0
		for si, s := range sensors {
			scan := s.detector.Detect(now, truthStates)
			scanDets += len(scan.Detections)
			mix.cur = si
			began := time.Now()
			tracks, err = trk.Step(now, scan.Detections)
			el := time.Since(began)
			if err != nil {
				res.failedScans++
				t.Logf("scan %d sensor %d: %v", k, si, err)
				tracks = trk.Tracks()
				continue
			}
			stepTotal += el
			res.steps++
			res.stepMax = max(res.stepMax, el)
			res.largestCluster = math.Max(res.largestCluster, float64(mix.spies[si].largestCluster()))
			res.clusterMean += float64(mix.spies[si].largestCluster())
		}
		res.detectionsPerScan += scanDets / sc.scans

		est := make([]mat.Vector, len(tracks))
		for i, tk := range tracks {
			est[i] = mat.NewVecDense(2, []float64{tk.Last().Mean.AtVec(0), tk.Last().Mean.AtVec(2)})
		}
		g, err := metrics.GOSPA(est, truth2, 30, 2, metrics.Euclidean(nil))
		if err != nil {
			t.Fatal(err)
		}
		res.gospa += g.Distance / float64(sc.scans)
		res.missed += g.Missed / float64(sc.scans)
		res.falseT += g.False / float64(sc.scans)
		res.maxTracks = max(res.maxTracks, len(tracks))
		if k > sc.scans/2 { // after the tracks have settled
			lateScans++
			res.lateGOSPA += g.Distance
			matched := 0
			for _, e := range g.Assignment {
				if e >= 0 {
					matched++
				}
			}
			res.trackedFraction += float64(matched) / float64(sc.targets)
		}
		for j, e := range g.Assignment {
			if e < 0 {
				continue
			}
			if prev, ok := lastID[j]; ok && prev != tracks[e].ID {
				res.switches++
			}
			lastID[j] = tracks[e].ID
		}
		res.finalTracks = len(tracks)
	}
	res.lateGOSPA /= float64(lateScans)
	res.trackedFraction /= float64(lateScans)
	if res.steps > 0 {
		res.stepMean = stepTotal / time.Duration(res.steps)
		res.clusterMean /= float64(res.steps)
	}
	res.fallbacks = mix.fallbacks
	return res
}

// TestJPDAHundredTargetsThreeSensors tracks 100 targets seen by three different
// sensors, in a sparse and a crowded scene, with JPDA (Stone Soup's claiming
// rule and ClaimBestOnly) and with GNN for comparison.
//
// Measured over 5 seeds (the test uses seed 1, so a single run is bounded
// more loosely). Timings are only logged: they depend on the machine and are
// about eight times longer under the race detector.
//
//	sparse  (1000 m field): all three track every target, ≈102 tracks, JPDA's
//	        largest cluster of competing tracks is 3–4.
//	crowded (300 m field):  JPDA 131 tracks / GNN 119, GOSPA 81 vs 85; but
//	        ClaimBestOnly ends with ≈417 tracks: the detections its tracks do not
//	        claim feed the initiator, which starts duplicates of tracked targets
//	        that JPDA then keeps alive, and the clusters grow to 100+ tracks.
func TestJPDAHundredTargetsThreeSensors(t *testing.T) {
	if testing.Short() {
		t.Skip("scale test")
	}
	scenes := []scaleScene{
		{name: "sparse (1000 m field)", targets: 100, half: 500, speed: 6, scans: 40, maxJoint: 200000, clutterEach: 10},
		{name: "crowded (300 m field)", targets: 100, half: 150, speed: 3, scans: 40, maxJoint: 200000, clutterEach: 10},
	}
	for _, sc := range scenes {
		results := map[string]scaleResult{}
		for _, method := range []string{"jpda", "jpda-best", "gnn"} {
			r := runScale(t, sc, method, 1)
			results[method] = r
			t.Logf("%s, %s: ~%d detections per time step; %d tracks at the end (peak %d); targets with a track in the second half %.1f%%; GOSPA %.1f (missed %.0f, false %.0f in p² units); identity switches %.0f; sensor-step mean %v worst %v; largest cluster %.0f; PDA fallbacks %d",
				sc.name, method, r.detectionsPerScan, r.finalTracks, r.maxTracks, 100*r.trackedFraction, r.gospa, r.missed, r.falseT, r.switches,
				r.stepMean.Round(time.Microsecond), r.stepMax.Round(time.Microsecond), r.largestCluster, r.fallbacks)
			if r.failedScans > 0 {
				t.Errorf("%s, %s: %d sensor scans failed", sc.name, method, r.failedScans)
			}
		}
		jp, gn, best := results["jpda"], results["gnn"], results["jpda-best"]
		if sc.half == 500 {
			for m, r := range results {
				if r.trackedFraction < 0.95 || r.finalTracks > 125 {
					t.Errorf("sparse, %s: %.0f%% of targets tracked with %d tracks", m, 100*r.trackedFraction, r.finalTracks)
				}
			}
			if jp.fallbacks != 0 || jp.largestCluster > 8 {
				t.Errorf("sparse: JPDA clusters reached %.0f tracks with %d fallbacks; expected small, exactly enumerable clusters", jp.largestCluster, jp.fallbacks)
			}
			continue
		}
		if jp.trackedFraction < 0.9 || jp.finalTracks > 160 {
			t.Errorf("crowded, JPDA: %.0f%% tracked with %d tracks", 100*jp.trackedFraction, jp.finalTracks)
		}
		if jp.gospa > 1.25*gn.gospa {
			t.Errorf("crowded: JPDA GOSPA %.1f is more than 25%% above GNN's %.1f", jp.gospa, gn.gospa)
		}
		// The documented hazard of ClaimBestOnly with several sensors in a crowd.
		// If this stops holding the guide's warning (section 8.4) is out of date.
		if best.finalTracks < 2*sc.targets {
			t.Errorf("crowded, ClaimBestOnly ended with %d tracks; expected duplicate-track growth (> %d)", best.finalTracks, 2*sc.targets)
		}
	}
}
