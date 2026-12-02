package tracker_test

import (
	"math"
	"math/rand/v2"
	"runtime"
	"sort"
	"sync/atomic"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/association/mht"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

// A sea scene: vessels sail in a square field and are reported by two
// independent sources that reach one tracker as separate scans:
//
//   - a coastal radar off the west edge of the field, reporting bearing and range
//     (0.05° and 15 m noise), every 4 s, detecting 90% of vessels, with sea clutter;
//   - AIS position reports (10 m noise), each vessel every 6 s on a different
//     phase, 90% received, with a few erroneous reports.
//
// So the two sources differ in measurement model (nonlinear against linear),
// noise, rate, detection probability and clutter, and they arrive out of step
// (they coincide every 24 s, where the radar scan comes first). Each scan is
// passed to Step on its own, stamped with its own time.
type seaScene struct {
	vessels      int
	spacing      float64 // metres per vessel: the field has area vessels·spacing²
	seconds      int
	settle       int     // seconds before the scoring starts
	radarEvery   int     // seconds between radar scans
	aisEvery     int     // seconds between AIS scans
	aisPhase     int     // time of the first AIS scan
	radarClutter float64 // false plots per radar scan
	aisClutter   float64 // erroneous reports per AIS scan
	// without, if set to "radar" or "ais", leaves that source out, to show what
	// each contributes.
	without string
}

// seaMethod names the three associators under test.
type seaMethod string

const (
	seaGNN  seaMethod = "gnn"
	seaJPDA seaMethod = "jpda"
	seaMHT  seaMethod = "mht"
)

type seaResult struct {
	steps         int
	failedScans   int
	onErrors      int64
	dets          int // mean detections per scan
	wall          time.Duration
	stepMean      time.Duration
	stepMax       time.Duration
	matched       int     // matched vessel-scans, summed over the scored scans
	scored        int     // scans scored (after the settling time)
	tracked       float64 // mean fraction of vessels with a track, over the scored scans
	trackedLast   float64
	duplicates    float64 // mean number of extra tracks on an already tracked vessel
	falseTracks   float64 // mean number of tracks that are near no vessel
	rms           float64 // position error of matched tracks, metres
	switches      int     // identity switches over the scored scans
	finalTracks   int
	peakTracks    int
	largest       int // JPDA: largest cluster of competing tracks
	fallbacks     int // JPDA: scans where a cluster was too large and PDA was used
	mhtStats      mht.Stats
	mhtCommitted  int
	deletedTracks int
}

// seaScan is one sensor report time.
type seaScan struct {
	t      int // seconds
	sensor int // 0 radar, 1 AIS
}

// runSea runs one associator over the scene and scores it against the truth.
func runSea(t *testing.T, sc seaScene, method seaMethod, workers int, seed uint64) seaResult {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 10007))
	t0 := time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

	// A vessel's heading changes slowly: constant velocity with small noise.
	cvx, _ := models.NewConstantVelocity(0.02)
	cvy, _ := models.NewConstantVelocity(0.02)
	motion, err := models.NewCombined(cvx, cvy)
	if err != nil {
		t.Fatal(err)
	}

	side := sc.spacing * math.Sqrt(float64(sc.vessels))
	half := side / 2
	margin := 500.0
	lo, hi := -half-margin, half+margin
	area := (hi - lo) * (hi - lo)
	radarAt := [2]float64{-half - 5000, 0}
	maxRange := math.Hypot(hi-radarAt[0], hi-radarAt[1]) + 100
	fov := [2]float64{-1.5, 1.5}

	sd := 0.05 * math.Pi / 180
	radar, err := models.NewBearingRange(4, [2]int{0, 2}, radarAt, mat.NewSymDense(2, []float64{sd * sd, 0, 0, 15 * 15}))
	if err != nil {
		t.Fatal(err)
	}
	ais, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{100, 0, 0, 100}))
	if err != nil {
		t.Fatal(err)
	}
	const pd = 0.9
	radarDet, err := simulate.NewDetector(radar, pd, sc.radarClutter, [][2]float64{fov, {0, maxRange}}, rng)
	if err != nil {
		t.Fatal(err)
	}
	aisDet, err := simulate.NewDetector(ais, pd, sc.aisClutter, [][2]float64{{lo, hi}, {lo, hi}}, rng)
	if err != nil {
		t.Fatal(err)
	}
	detectors := []*simulate.Detector{radarDet, aisDet}
	// Clutter density in each sensor's own measurement space.
	density := []float64{sc.radarClutter / ((fov[1] - fov[0]) * maxRange), sc.aisClutter / area}

	pred, _ := filter.NewExtendedKalmanPredictor(motion)
	upd, _ := filter.NewExtendedKalmanUpdater(ais)

	hyp, err := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	if err != nil {
		t.Fatal(err)
	}
	nn, err := association.NewNearestNeighbour(hyp, association.WithWorkers(workers))
	if err != nil {
		t.Fatal(err)
	}
	prior, _ := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 36, 0, 0, 0, 0, 0, 0, 0, 0, 0, 36}), t0)
	start, err := lifecycle.NewSimpleMeasurementInitiator(prior, ais, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	tentative, _ := lifecycle.NewStepsSinceUpdateDeleter(3)
	initiator, err := lifecycle.NewMultiMeasurementInitiator(start, nn, upd, tentative, 3, true)
	if err != nil {
		t.Fatal(err)
	}
	deleter, _ := lifecycle.NewStepsSinceUpdateDeleter(5)

	var res seaResult
	var onErrors atomic.Int64
	cfg := tracker.Config{
		Updater: upd, Initiator: initiator, Deleter: deleter, Workers: workers,
		OnError:  func(*state.Track, error) { onErrors.Add(1) },
		OnDelete: func(*state.Track) { res.deletedTracks++ },
	}

	var mix *perSensor
	var mhtAssoc *mht.Associator
	switch method {
	case seaGNN:
		cfg.Associator, err = association.NewGNN(hyp, association.WithWorkers(workers))
	case seaJPDA:
		mix = &perSensor{}
		for s := range detectors {
			pdaH, e := association.NewPDAHypothesiser(pred, upd, association.PDAConfig{PDetect: pd, PGate: 0.99, ClutterDensity: density[s]})
			if e != nil {
				t.Fatal(e)
			}
			spy := &spyHypothesiser{inner: pdaH}
			j, _ := association.NewJPDA(spy, 200000, association.WithWorkers(workers))
			p, _ := association.NewPDA(spy, association.WithWorkers(workers))
			mix.jpda, mix.pda, mix.spies = append(mix.jpda, j), append(mix.pda, p), append(mix.spies, spy)
		}
		cfg.Mixture = mix
	case seaMHT:
		// MHT scores with one detection probability and one clutter density for
		// the whole stream, so it cannot be told that the two sources differ. The
		// density is the expected number of false reports of both sources per
		// scan, spread over the field.
		ph, e := association.NewPDAHypothesiser(pred, upd, association.PDAConfig{PDetect: pd, PGate: 0.99,
			ClutterDensity: (sc.radarClutter + sc.aisClutter) / area})
		if e != nil {
			t.Fatal(e)
		}
		mhtAssoc, err = mht.New(mht.Config{Hypothesiser: ph, Updater: upd, Window: 3, MaxLeavesPerTrack: 4, ScoreRatio: 12,
			OnCommit: func(mht.Commit) { res.mhtCommitted++ }})
		cfg.Associator = mhtAssoc
	default:
		t.Fatalf("unknown method %q", method)
	}
	if err != nil {
		t.Fatal(err)
	}
	trk, err := tracker.NewMultiTarget(cfg)
	if err != nil {
		t.Fatal(err)
	}

	// Truth: every vessel's path at one-second steps, from a random start inside
	// the field, moving at 1–12 m/s (2–23 knots) in a random direction.
	paths := make([][]simulate.Truth, sc.vessels)
	for i := range paths {
		speed := 1 + 11*rng.Float64()
		heading := 2 * math.Pi * rng.Float64()
		x0 := mat.NewVecDense(4, []float64{
			(rng.Float64()*2 - 1) * half, speed * math.Cos(heading),
			(rng.Float64()*2 - 1) * half, speed * math.Sin(heading)})
		paths[i], err = simulate.Path("v", motion, x0, t0, time.Second, sc.seconds, rng)
		if err != nil {
			t.Fatal(err)
		}
	}

	var scans []seaScan
	for s := 1; s <= sc.seconds; s++ {
		if s%sc.radarEvery == 0 {
			scans = append(scans, seaScan{s, 0})
		}
		if s >= sc.aisPhase && (s-sc.aisPhase)%sc.aisEvery == 0 {
			scans = append(scans, seaScan{s, 1})
		}
	}

	truth := make([]mat.Vector, sc.vessels)
	truthXY := make([][2]float64, sc.vessels)
	lastID := make([]string, sc.vessels)
	var stepTotal time.Duration
	var detTotal int
	wallStart := time.Now()
	for _, s := range scans {
		if (s.sensor == 0 && sc.without == "radar") || (s.sensor == 1 && sc.without == "ais") {
			continue
		}
		for i := range paths {
			truth[i] = paths[i][s.t].State
			truthXY[i] = [2]float64{truth[i].AtVec(0), truth[i].AtVec(2)}
		}
		scan := detectors[s.sensor].Detect(t0.Add(time.Duration(s.t)*time.Second), truth)
		detTotal += len(scan.Detections)
		if mix != nil {
			mix.cur = s.sensor
		}
		began := time.Now()
		tracks, err := trk.Step(scan.Time, scan.Detections)
		el := time.Since(began)
		if err != nil {
			res.failedScans++
			t.Logf("t=%ds sensor %d: %v", s.t, s.sensor, err)
			continue
		}
		res.steps++
		stepTotal += el
		res.stepMax = max(res.stepMax, el)
		res.peakTracks = max(res.peakTracks, len(tracks))
		res.finalTracks = len(tracks)
		if mix != nil {
			res.largest = max(res.largest, mix.spies[s.sensor].largestCluster())
		}
		if s.t < sc.settle {
			continue
		}
		sm := scoreSea(tracks, truthXY, 100)
		res.scored++
		res.tracked += sm.tracked
		res.trackedLast = sm.tracked
		res.duplicates += float64(sm.duplicates)
		res.falseTracks += float64(sm.falseTracks)
		res.rms += sm.sumSq
		res.switches += sm.countSwitches(tracks, lastID)
		res.matched += sm.matched
	}
	res.wall = time.Since(wallStart)
	if res.steps > 0 {
		res.stepMean = stepTotal / time.Duration(res.steps)
		res.dets = detTotal / res.steps
	}
	if res.scored > 0 {
		n := float64(res.scored)
		res.tracked /= n
		res.duplicates /= n
		res.falseTracks /= n
		res.rms = math.Sqrt(res.rms / float64(max(res.matched, 1)))
	}
	if mix != nil {
		res.fallbacks = mix.fallbacks
	}
	if mhtAssoc != nil {
		res.mhtStats = mhtAssoc.Stats()
	}
	res.onErrors = onErrors.Load()
	return res
}

// seaScore is the comparison of one scan's tracks with the truth.
type seaScore struct {
	tracked     float64
	duplicates  int
	falseTracks int
	sumSq       float64
	matched     int
	truthTrack  []int // for each vessel, the index of its matched track, or −1
}

// countSwitches counts the vessels whose matched track differs from the one
// they had at the previous scored scan, and remembers the new ones.
func (s seaScore) countSwitches(tracks []*state.Track, last []string) int {
	n := 0
	for i, k := range s.truthTrack {
		if k < 0 {
			continue
		}
		id := tracks[k].ID
		if last[i] != "" && last[i] != id {
			n++
		}
		last[i] = id
	}
	return n
}

// scoreSea matches tracks to vessels one to one by distance, nearest pair first,
// within cutoff metres, using a grid so that it is fast for 10,000 of each. This
// is not GOSPA (whose optimal assignment would take about 10¹² operations at
// this size), but with vessels about a kilometre apart and a 100 m cutoff the
// nearest-first assignment is the optimal one in all but pathological cases.
//
// A track left over that lies within cutoff of a vessel is a duplicate (a second
// track on a vessel that already has one); any other is a false track.
func scoreSea(tracks []*state.Track, truth [][2]float64, cutoff float64) seaScore {
	type cell [2]int
	grid := make(map[cell][]int, len(tracks))
	key := func(x, y float64) cell { return cell{int(math.Floor(x / cutoff)), int(math.Floor(y / cutoff))} }
	pos := make([][2]float64, len(tracks))
	for i, tr := range tracks {
		m := tr.Last().Mean
		pos[i] = [2]float64{m.AtVec(0), m.AtVec(2)}
		c := key(pos[i][0], pos[i][1])
		grid[c] = append(grid[c], i)
	}
	type pair struct {
		d      float64
		v, trk int
	}
	var pairs []pair
	nearVessel := make([]bool, len(tracks))
	for v, p := range truth {
		c := key(p[0], p[1])
		for dx := -1; dx <= 1; dx++ {
			for dy := -1; dy <= 1; dy++ {
				for _, k := range grid[cell{c[0] + dx, c[1] + dy}] {
					d := math.Hypot(pos[k][0]-p[0], pos[k][1]-p[1])
					if d <= cutoff {
						pairs = append(pairs, pair{d, v, k})
						nearVessel[k] = true
					}
				}
			}
		}
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].d != pairs[j].d {
			return pairs[i].d < pairs[j].d
		}
		if pairs[i].v != pairs[j].v {
			return pairs[i].v < pairs[j].v
		}
		return pairs[i].trk < pairs[j].trk
	})
	sc := seaScore{truthTrack: make([]int, len(truth))}
	for i := range sc.truthTrack {
		sc.truthTrack[i] = -1
	}
	used := make([]bool, len(tracks))
	for _, p := range pairs {
		if sc.truthTrack[p.v] >= 0 || used[p.trk] {
			continue
		}
		sc.truthTrack[p.v], used[p.trk] = p.trk, true
		sc.matched++
		sc.sumSq += p.d * p.d
	}
	sc.tracked = float64(sc.matched) / float64(len(truth))
	for k := range tracks {
		switch {
		case used[k]:
		case nearVessel[k]:
			sc.duplicates++
		default:
			sc.falseTracks++
		}
	}
	return sc
}

// seaWorkers is the number of workers the scale tests give the tracker and the
// associators.
func seaWorkers() int { return min(runtime.NumCPU(), 8) }

func logSea(t *testing.T, name string, sc seaScene, m seaMethod, r seaResult) {
	t.Helper()
	t.Logf("%s %s: %d scans of ~%d detections; wall %v, Step mean %v worst %v; after %d s: %.1f%% of vessels tracked (last scan %.1f%%), %.1f duplicate and %.1f false tracks per scan, RMS error %.1f m, %d identity switches; tracks at the end %d (peak %d, deleted %d); OnError %d",
		name, m, r.steps, r.dets, r.wall.Round(time.Millisecond), r.stepMean.Round(time.Millisecond), r.stepMax.Round(time.Millisecond),
		sc.settle, 100*r.tracked, 100*r.trackedLast, r.duplicates, r.falseTracks, r.rms, r.switches, r.finalTracks, r.peakTracks, r.deletedTracks, r.onErrors)
	switch m {
	case seaJPDA:
		t.Logf("%s jpda: largest cluster of competing tracks %d, scans that fell back to PDA %d", name, r.largest, r.fallbacks)
	case seaMHT:
		t.Logf("%s mht: %+v, associations committed %d", name, r.mhtStats, r.mhtCommitted)
	}
}

// checkSea holds every associator to the same bar. The bounds are loose
// against what the scene gives (see the comment on TestSeaTenThousandVessels):
// they catch a tracker that loses vessels, floods with false or duplicate
// tracks, or breaks down, and not small changes in quality.
func checkSea(t *testing.T, sc seaScene, m seaMethod, r seaResult) {
	t.Helper()
	v := float64(sc.vessels)
	if r.failedScans != 0 || r.onErrors != 0 {
		t.Errorf("%d scans failed and %d updates were refused", r.failedScans, r.onErrors)
	}
	// The scene is the size it claims: both sources report about one detection
	// per vessel (90% detected, plus clutter), so a scan holds roughly 0.9–1.1·v.
	if d := float64(r.dets); d < 0.85*v || d > 1.15*v {
		t.Errorf("a scan held %d detections on average for %d vessels", r.dets, sc.vessels)
	}
	if r.scored < 10 {
		t.Errorf("only %d scans were scored", r.scored)
	}
	if r.tracked < 0.99 || r.trackedLast < 0.99 {
		t.Errorf("%.2f%% of vessels tracked on average (%.2f%% at the last scan); want ≥ 99%%", 100*r.tracked, 100*r.trackedLast)
	}
	if r.duplicates+r.falseTracks > 0.01*v {
		t.Errorf("%.1f duplicate and %.1f false tracks per scan; want at most 1%% of the vessels together", r.duplicates, r.falseTracks)
	}
	if r.finalTracks > int(1.02*v) {
		t.Errorf("%d tracks at the end for %d vessels", r.finalTracks, sc.vessels)
	}
	if r.rms > 20 {
		t.Errorf("position error %.1f m; the sensors alone are 10–15 m", r.rms)
	}
	if r.switches*250 > r.matched { // 0.4% of matched vessel-scans
		t.Errorf("%d identity switches in %d matched vessel-scans", r.switches, r.matched)
	}
	switch m {
	case seaJPDA:
		if r.fallbacks != 0 || r.largest > 20 {
			t.Errorf("largest cluster %d with %d scans falling back to PDA; expected small, exactly enumerable clusters", r.largest, r.fallbacks)
		}
	case seaMHT:
		if r.mhtStats.BudgetExhausted != 0 || r.mhtStats.RefusedUpdates != 0 {
			t.Errorf("MHT search budget ran out %d times and %d updates were refused", r.mhtStats.BudgetExhausted, r.mhtStats.RefusedUpdates)
		}
		if r.mhtCommitted == 0 {
			t.Error("MHT committed no associations")
		}
	}
}

func testSea(t *testing.T, sc seaScene) {
	for _, m := range []seaMethod{seaGNN, seaJPDA, seaMHT} {
		t.Run(string(m), func(t *testing.T) {
			r := runSea(t, sc, m, seaWorkers(), 1)
			logSea(t, "sea", sc, m, r)
			checkSea(t, sc, m, r)
		})
	}
}

var (
	thousandVessels = seaScene{vessels: 1000, spacing: 1000, seconds: 60, settle: 24, radarEvery: 4, aisEvery: 6, aisPhase: 2, radarClutter: 100, aisClutter: 2}
	tenThousand     = seaScene{vessels: 10000, spacing: 1000, seconds: 60, settle: 24, radarEvery: 4, aisEvery: 6, aisPhase: 2, radarClutter: 1000, aisClutter: 20}
)

// TestSeaThousandVessels is the same scene as the 10,000-vessel test with ten
// times fewer vessels (and ten times less clutter), which runs in seconds.
func TestSeaThousandVessels(t *testing.T) {
	if testing.Short() {
		t.Skip("scale test")
	}
	testSea(t, thousandVessels)
}

// TestSeaTenThousandVessels tracks 10,000 vessels reported by a radar and by
// AIS (see seaScene) with GNN, JPDA and MHT, one tracker each, over 60 s: 15
// radar scans and 10 AIS scans of about 9,600 detections each.
//
// Measured with seed 1 on a 12-thread laptop with 8 workers. The scores are
// the same on every run; the timings are not (they moved by a factor of two
// between runs on a busier machine) and are only logged. The test takes about
// 12 seconds, is skipped under the race detector, and is skipped with -short.
// Scored from 24 s on, when the tracks have been confirmed, with a 100 m
// matching radius. The step times are one run each, back to back, first with
// every detection tested against every track and then with the scan index
// (association.Scan); the scores and tracks are identical in both:
//
//	        Step mean, all pairs   Step mean, indexed   tracked  duplicate/false per scan  RMS     switches
//	GNN     571 ms                 57 ms                100.0%   15.2 / 11.2                12.0 m  139
//	JPDA    777 ms                 68 ms                 99.9%   10.4 /  8.0                12.0 m  122
//	MHT-3   3.45 s                 268 ms               100.0%    9.9 / 10.1                12.0 m  121
//
// Switches are over about 140,000 matched vessel-scans (0.1%). One seed: the
// differences between the three methods in this table are within what another
// seed could change, so the test does not rank them. The scene is sparse (a
// vessel about a kilometre from its neighbours), so JPDA's clusters have at
// most 4 tracks and MHT's at most 5; the harder question of 10,000 vessels
// packed tightly is not asked here.
//
// GNN solves each cluster of competing tracks separately, which brought the
// peak memory of the whole run from about 4 GB (one matrix of 9,000 × 18,000
// floats a scan) to about 420 MB without changing any result. Its speed was
// unchanged by that: a CPU profile put about two thirds of the time in the
// gate's quick-reject loop over every track–detection pair (about 10⁸ a scan)
// and none in the assignment, which the scan index then removed.
func TestSeaTenThousandVessels(t *testing.T) {
	if testing.Short() {
		t.Skip("scale test")
	}
	if raceEnabled {
		t.Skip("10,000 vessels take about eight times longer under the race detector")
	}
	testSea(t, tenThousand)
}

// TestSeaBothSourcesMatter tracks the 1,000-vessel scene with GNN from the radar
// alone, from AIS alone, and from both. Both cover the whole field, and they
// err differently: the radar reports every 4 s with a cross-range error that
// grows with distance from it (about 100 m at the far edge), AIS every 6 s with
// a uniform 10 m. Measured: RMS error 10.8 m with both, 12.2 m with AIS alone
// and 17.9 m with the radar alone. Fusing must beat both, or the second source
// is not helping.
func TestSeaBothSourcesMatter(t *testing.T) {
	if testing.Short() {
		t.Skip("scale test")
	}
	var rms [3]float64
	for i, without := range []string{"", "radar", "ais"} {
		sc := thousandVessels
		sc.without = without
		r := runSea(t, sc, seaGNN, seaWorkers(), 1)
		rms[i] = r.rms
		t.Logf("without %q: %.1f%% tracked, RMS error %.1f m, %d identity switches, %.1f duplicate and %.1f false tracks per scan",
			without, 100*r.tracked, r.rms, r.switches, r.duplicates, r.falseTracks)
	}
	if !(rms[0] < rms[1] && rms[0] < rms[2]) {
		t.Errorf("RMS error: both sources %.1f m, AIS only %.1f m, radar only %.1f m; fusing should be best", rms[0], rms[1], rms[2])
	}
}

// TestSeaWorkersDoNotChangeTheTracks runs the 1,000-vessel scene with one
// worker and with eight: every score and count must be identical, for each
// associator, since parallelism only changes how the same numbers are computed.
func TestSeaWorkersDoNotChangeTheTracks(t *testing.T) {
	if testing.Short() {
		t.Skip("scale test")
	}
	for _, m := range []seaMethod{seaGNN, seaJPDA, seaMHT} {
		t.Run(string(m), func(t *testing.T) {
			a := runSea(t, thousandVessels, m, 1, 1)
			b := runSea(t, thousandVessels, m, 8, 1)
			for _, r := range []*seaResult{&a, &b} { // timings differ by nature
				r.wall, r.stepMean, r.stepMax = 0, 0, 0
			}
			if a != b {
				t.Errorf("1 worker and 8 workers differ:\n  1: %+v\n  8: %+v", a, b)
			}
		})
	}
}
