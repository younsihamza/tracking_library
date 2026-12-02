package tracker_test

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

// benchScene is a steady-state tracking scene for measuring the cost of one
// Step: n targets spread so that each has about 300 m of room (so clusters of
// competing tracks stay small, as in a real wide-area scene), one 5 m position
// sensor, and clutterPerTrack false detections per target per scan.
type benchScene struct {
	n               int
	clutterPerTrack float64
	filter          string // "kf" or "ukf"
	method          string // "gnn", "nn" or "jpda"
	motion          models.TransitionModel
	sensor          models.MeasurementModel
	trk             *tracker.MultiTarget
	det             *simulate.Detector
	pos, vel        [][2]float64
	half            float64
	now             time.Time
}

// benchOpts are the settings of a scene that benchmarks and tests vary.
type benchOpts struct {
	workers int
	// failEvery, if positive, makes the updater refuse every failEvery-th
	// detection (by a hash of its value), so the tracker's coasting and OnError
	// paths run.
	failEvery int
	onError   func(*state.Track, error)
	onDelete  func(*state.Track)
	// wrapUpdater, if set, wraps the updater the tracker itself uses.
	wrapUpdater func(filter.Updater) filter.Updater
}

// flakyUpdater refuses some detections, deterministically by value.
type flakyUpdater struct {
	filter.Updater
	every int
}

func (u flakyUpdater) Update(pred state.GaussianState, det state.Detection) (state.GaussianState, error) {
	h := math.Float64bits(det.Z.AtVec(0)) * 0x9E3779B97F4A7C15
	if int(h>>40)%u.every == 0 {
		return state.GaussianState{}, errors.New("refused for the test")
	}
	return u.Updater.Update(pred, det)
}

func newBenchScene(tb testing.TB, n int, filterKind, method string, opt ...benchOpts) *benchScene {
	tb.Helper()
	b := tb
	var o benchOpts
	if len(opt) > 0 {
		o = opt[0]
	}
	s := &benchScene{n: n, clutterPerTrack: 1, filter: filterKind, method: method}
	rng := rand.New(rand.NewPCG(uint64(n)*7919+1, 11))
	s.now = time.Date(2026, 1, 1, 12, 0, 0, 0, time.UTC)

	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	motion, err := models.NewCombined(cvx, cvy)
	if err != nil {
		b.Fatal(err)
	}
	s.motion = motion
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{25, 0, 0, 25}))
	if err != nil {
		b.Fatal(err)
	}
	s.sensor = sensor

	s.half = 150 * math.Sqrt(float64(n))
	lo, hi := -s.half-100, s.half+100
	area := (hi - lo) * (hi - lo)
	s.det, err = simulate.NewDetector(sensor, 0.9, s.clutterPerTrack*float64(n), [][2]float64{{lo, hi}, {lo, hi}}, rng)
	if err != nil {
		b.Fatal(err)
	}

	var pred filter.Predictor
	var upd filter.Updater
	switch filterKind {
	case "kf":
		pred, _ = filter.NewKalmanPredictor(motion)
		upd, _ = filter.NewKalmanUpdater(sensor)
	case "ukf":
		p := filter.UKFParams{Alpha: 0.5, Beta: 2, Kappa: 0}
		pred, err = filter.NewUnscentedKalmanPredictor(motion, p)
		if err != nil {
			b.Fatal(err)
		}
		upd, err = filter.NewUnscentedKalmanUpdater(sensor, p)
		if err != nil {
			b.Fatal(err)
		}
	default:
		b.Fatalf("unknown filter %q", filterKind)
	}

	hyp, err := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	if err != nil {
		b.Fatal(err)
	}
	nn, _ := association.NewNearestNeighbour(hyp, association.WithWorkers(o.workers))
	prior, _ := state.NewGaussianState(mat.NewVecDense(4, nil),
		mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9}), s.now)
	start, err := lifecycle.NewSimpleMeasurementInitiator(prior, sensor, false, 0)
	if err != nil {
		b.Fatal(err)
	}
	tentative, _ := lifecycle.NewStepsSinceUpdateDeleter(3)
	initiator, err := lifecycle.NewMultiMeasurementInitiator(start, nn, upd, tentative, 3, true)
	if err != nil {
		b.Fatal(err)
	}
	deleter, _ := lifecycle.NewStepsSinceUpdateDeleter(5)
	trackerUpd := upd
	if o.failEvery > 0 { // only the tracker's updates fail, not the initiator's
		trackerUpd = flakyUpdater{Updater: upd, every: o.failEvery}
	}
	if o.wrapUpdater != nil {
		trackerUpd = o.wrapUpdater(trackerUpd)
	}
	cfg := tracker.Config{Updater: trackerUpd, Initiator: initiator, Deleter: deleter, Workers: o.workers, OnError: o.onError, OnDelete: o.onDelete}
	switch method {
	case "gnn":
		cfg.Associator, err = association.NewGNN(hyp, association.WithWorkers(o.workers))
	case "nn":
		cfg.Associator = nn
	case "jpda":
		var ph *association.PDAHypothesiser
		ph, err = association.NewPDAHypothesiser(pred, upd, association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: s.clutterPerTrack * float64(n) / area})
		if err != nil {
			b.Fatal(err)
		}
		cfg.Mixture, err = association.NewJPDA(ph, 5000, association.WithWorkers(o.workers))
	default:
		b.Fatalf("unknown method %q", method)
	}
	if err != nil {
		b.Fatal(err)
	}
	s.trk, err = tracker.NewMultiTarget(cfg)
	if err != nil {
		b.Fatal(err)
	}

	s.pos = make([][2]float64, n)
	s.vel = make([][2]float64, n)
	for i := range s.pos {
		s.pos[i] = [2]float64{(rng.Float64()*2 - 1) * s.half, (rng.Float64()*2 - 1) * s.half}
		s.vel[i] = [2]float64{(rng.Float64()*2 - 1) * 2, (rng.Float64()*2 - 1) * 2}
	}
	return s
}

// advance moves the targets one second (bouncing off the edge of the field,
// which keeps the target count and density fixed) and returns the scan.
func (s *benchScene) advance() simulate.Scan {
	s.now = s.now.Add(time.Second)
	truth := make([]mat.Vector, s.n)
	for i := range s.pos {
		for k := 0; k < 2; k++ {
			s.pos[i][k] += s.vel[i][k]
			if math.Abs(s.pos[i][k]) > s.half {
				s.vel[i][k] = -s.vel[i][k]
				s.pos[i][k] += 2 * s.vel[i][k]
			}
		}
		truth[i] = mat.NewVecDense(4, []float64{s.pos[i][0], s.vel[i][0], s.pos[i][1], s.vel[i][1]})
	}
	return s.det.Detect(s.now, truth)
}

// benchSteps times Step on a scene in steady state: the tracks are established
// before timing starts, and the scans are generated outside the timed region, 32
// at a time. "tracks" is the number of live tracks at the end and "dets" the
// mean number of detections per scan, so a reader can see that the scene was
// the size it claims to be.
func benchSteps(b *testing.B, s *benchScene) {
	for i := 0; i < 5; i++ { // establish the tracks
		sc := s.advance()
		if _, err := s.trk.Step(sc.Time, sc.Detections); err != nil {
			b.Fatalf("warm-up scan %d: %v", i, err)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	var dets int
	for done := 0; done < b.N; {
		b.StopTimer()
		chunk := min(32, b.N-done)
		scans := make([]simulate.Scan, chunk)
		for i := range scans {
			scans[i] = s.advance()
			dets += len(scans[i].Detections)
		}
		b.StartTimer()
		for _, sc := range scans {
			if _, err := s.trk.Step(sc.Time, sc.Detections); err != nil {
				b.Fatalf("scan %d: %v", done, err)
			}
			done++
		}
	}
	b.ReportMetric(float64(len(s.trk.Tracks())), "tracks")
	b.ReportMetric(float64(dets)/float64(b.N), "dets")
}

// BenchmarkTrackerStep measures one MultiTarget.Step on one goroutine.
func BenchmarkTrackerStep(b *testing.B) {
	sizes := []int{10, 100, 500, 1000}
	if testing.Short() {
		sizes = []int{10, 100}
	}
	for _, kind := range []string{"kf", "ukf"} {
		for _, method := range []string{"gnn", "nn", "jpda"} {
			for _, n := range sizes {
				b.Run(fmt.Sprintf("%s/%s/%dtracks", kind, method, n), func(b *testing.B) {
					benchSteps(b, newBenchScene(b, n, kind, method))
				})
			}
		}
	}
}

// BenchmarkTrackerStepWorkers measures the same step with the associator and
// the tracker given several workers, to show where parallelism pays.
func BenchmarkTrackerStepWorkers(b *testing.B) {
	for _, kind := range []string{"kf", "ukf"} {
		for _, n := range []int{10, 100, 500, 1000} {
			for _, w := range []int{1, 2, 4, 8, 12} {
				b.Run(fmt.Sprintf("%s/gnn/%dtracks/w%d", kind, n, w), func(b *testing.B) {
					benchSteps(b, newBenchScene(b, n, kind, "gnn", benchOpts{workers: w}))
				})
			}
		}
	}
}
