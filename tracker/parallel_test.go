package tracker_test

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

// digest hashes everything a tracker produced: every track's ID and every
// state it ever held, to the last bit.
func digest(tracks []*state.Track) [32]byte {
	h := sha256.New()
	put := func(v float64) {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], math.Float64bits(v))
		h.Write(b[:])
	}
	for _, tr := range tracks {
		_, _ = fmt.Fprintf(h, "%s|%d|", tr.ID, tr.Len())
		for _, st := range tr.States {
			_, _ = fmt.Fprintf(h, "%d|", st.Time.UnixNano())
			for i := 0; i < st.Mean.Len(); i++ {
				put(st.Mean.AtVec(i))
			}
			n := st.Covar.SymmetricDim()
			for i := 0; i < n; i++ {
				for j := 0; j < n; j++ {
					put(st.Covar.At(i, j))
				}
			}
		}
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

type runResult struct {
	tracks  [32]byte
	errors  []string
	deleted []string
	n       int
}

// runScene tracks a seeded scene for the given number of scans.
func runScene(t *testing.T, targets int, kind, method string, workers, scans int) runResult {
	t.Helper()
	var res runResult
	opt := benchOpts{
		workers:   workers,
		failEvery: 9,
		onError:   func(tr *state.Track, err error) { res.errors = append(res.errors, tr.ID+": "+err.Error()) },
		onDelete:  func(tr *state.Track) { res.deleted = append(res.deleted, tr.ID) },
	}
	s := newBenchScene(t, targets, kind, method, opt)
	var tracks []*state.Track
	for k := 0; k < scans; k++ {
		sc := s.advance()
		var err error
		if tracks, err = s.trk.Step(sc.Time, sc.Detections); err != nil {
			t.Fatalf("%s/%s workers=%d scan %d: %v", kind, method, workers, k, err)
		}
	}
	res.tracks, res.n = digest(tracks), len(tracks)
	return res
}

// The number of workers must change how fast a scan runs and nothing else:
// not a track, not an estimate, not the order of the callbacks.
func TestWorkersDoNotChangeTheResult(t *testing.T) {
	scans, targets := 30, 60
	if testing.Short() {
		scans, targets = 15, 30
	}
	for _, kind := range []string{"kf", "ukf"} {
		for _, method := range []string{"gnn", "nn", "jpda"} {
			t.Run(kind+"/"+method, func(t *testing.T) {
				want := runScene(t, targets, kind, method, 0, scans)
				if want.n < targets/2 {
					t.Fatalf("only %d tracks for %d targets: the scene is not tracking", want.n, targets)
				}
				if len(want.errors) == 0 {
					t.Fatal("no update was refused: the error path is not exercised")
				}
				for _, workers := range []int{1, 2, 3, 8, 64} {
					got := runScene(t, targets, kind, method, workers, scans)
					if got.tracks != want.tracks {
						t.Errorf("workers=%d: tracks differ from the serial run (%d tracks, serial %d)", workers, got.n, want.n)
					}
					if fmt.Sprint(got.errors) != fmt.Sprint(want.errors) {
						t.Errorf("workers=%d: OnError calls differ from the serial run (%d, serial %d)", workers, len(got.errors), len(want.errors))
					}
					if fmt.Sprint(got.deleted) != fmt.Sprint(want.deleted) {
						t.Errorf("workers=%d: OnDelete calls differ from the serial run", workers)
					}
				}
			})
		}
	}
}

// overlapUpdater counts how many updates are in progress at once, and with a
// barrier holds each until a second has arrived.
type overlapUpdater struct {
	filter.Updater
	barrier bool
	inside  *atomic.Int32
	maxSeen *atomic.Int32
}

func (u overlapUpdater) Update(pred state.GaussianState, det state.Detection) (state.GaussianState, error) {
	now := u.inside.Add(1)
	for {
		old := u.maxSeen.Load()
		if now <= old || u.maxSeen.CompareAndSwap(old, now) {
			break
		}
	}
	if u.barrier {
		deadline := time.Now().Add(5 * time.Second)
		for u.maxSeen.Load() < 2 && time.Now().Before(deadline) {
			runtime.Gosched()
		}
	} else {
		runtime.Gosched()
	}
	defer u.inside.Add(-1)
	return u.Updater.Update(pred, det)
}

// Workers must really run the updates at the same time, and one worker must
// not. Without this a Workers setting that did nothing would pass every other
// test.
func TestWorkersRunUpdatesConcurrently(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 2 {
		t.Skip("needs two CPUs")
	}
	for _, method := range []string{"gnn", "jpda"} {
		for _, workers := range []int{1, 4} {
			var inside, maxSeen atomic.Int32
			opt := benchOpts{workers: workers, wrapUpdater: func(u filter.Updater) filter.Updater {
				return overlapUpdater{Updater: u, barrier: workers > 1, inside: &inside, maxSeen: &maxSeen}
			}}
			s := newBenchScene(t, 12, "kf", method, opt)
			for k := 0; k < 8; k++ {
				sc := s.advance()
				if _, err := s.trk.Step(sc.Time, sc.Detections); err != nil {
					t.Fatal(err)
				}
			}
			got := maxSeen.Load()
			if workers == 1 && got > 1 {
				t.Errorf("%s, 1 worker: %d updates overlapped", method, got)
			}
			if workers > 1 && got < 2 {
				t.Errorf("%s, %d workers: updates never overlapped", method, workers)
			}
		}
	}
}

// logUpdater appends "update" to a shared log for every update.
type logUpdater struct {
	filter.Updater
	log *[]string
	mu  *sync.Mutex
}

func (u logUpdater) Update(pred state.GaussianState, det state.Detection) (state.GaussianState, error) {
	u.mu.Lock()
	*u.log = append(*u.log, "update")
	u.mu.Unlock()
	return u.Updater.Update(pred, det)
}

// With one worker a refused update is reported as it happens, so later updates
// of the same scan come after it. With several, every update of a scan is
// computed before any is reported. Both are documented, and the second is what
// makes the callbacks safe to run on the calling goroutine.
func TestOnErrorTimingFollowsTheWorkerCount(t *testing.T) {
	for _, tc := range []struct {
		method  string
		workers int
	}{{"gnn", 1}, {"gnn", 4}, {"jpda", 1}, {"jpda", 4}} {
		method, workers := tc.method, tc.workers
		var log []string
		var mu sync.Mutex
		opt := benchOpts{
			workers:   workers,
			failEvery: 3,
			onError:   func(*state.Track, error) { log = append(log, "error") },
			wrapUpdater: func(u filter.Updater) filter.Updater {
				return logUpdater{Updater: u, log: &log, mu: &mu}
			},
		}
		s := newBenchScene(t, 30, "kf", method, opt)
		interleaved, separated := 0, 0
		for k := 0; k < 12; k++ {
			sc := s.advance()
			mu.Lock()
			log = log[:0]
			mu.Unlock()
			if _, err := s.trk.Step(sc.Time, sc.Detections); err != nil {
				t.Fatal(err)
			}
			firstErr, lastUpdate := -1, -1
			for i, e := range log {
				if e == "error" && firstErr < 0 {
					firstErr = i
				}
				if e == "update" {
					lastUpdate = i
				}
			}
			if firstErr >= 0 && lastUpdate > firstErr {
				interleaved++
			} else if firstErr >= 0 {
				separated++
			}
		}
		if workers == 1 && interleaved == 0 {
			t.Errorf("%s, 1 worker: no scan reported an error before its last update (%d separated)", method, separated)
		}
		if workers > 1 && (interleaved > 0 || separated == 0) {
			t.Errorf("%s, %d workers: %d scans reported an error before their last update, %d did not", method, workers, interleaved, separated)
		}
	}
}

func TestWorkersLeaveNoGoroutinesBehind(t *testing.T) {
	before := runtime.NumGoroutine()
	runScene(t, 30, "kf", "gnn", 8, 10)
	runScene(t, 30, "kf", "jpda", 8, 10)
	if after := runtime.NumGoroutine(); after > before {
		t.Errorf("%d goroutines before, %d after", before, after)
	}
}

func TestNegativeWorkersAreRejected(t *testing.T) {
	cv, _ := models.NewConstantVelocity(0.1)
	motion, _ := models.NewCombined(cv, cv)
	sensor, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{1, 0, 0, 1}))
	pred, _ := filter.NewKalmanPredictor(motion)
	upd, _ := filter.NewKalmanUpdater(sensor)
	hyp, _ := association.NewDistanceHypothesiser(pred, upd, association.Mahalanobis{}, 3, false)
	pda, _ := association.NewPDAHypothesiser(pred, upd, association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.01})
	bad := association.WithWorkers(-1)
	if _, err := association.NewGNN(hyp, bad); err == nil {
		t.Error("NewGNN accepted negative workers")
	}
	if _, err := association.NewNearestNeighbour(hyp, bad); err == nil {
		t.Error("NewNearestNeighbour accepted negative workers")
	}
	if _, err := association.NewPDA(pda, bad); err == nil {
		t.Error("NewPDA accepted negative workers")
	}
	if _, err := association.NewJPDA(pda, 0, bad); err == nil {
		t.Error("NewJPDA accepted negative workers")
	}
	if _, err := association.NewGNN(hyp, association.WithWorkers(0), association.WithWorkers(4), nil); err != nil {
		t.Errorf("valid options rejected: %v", err)
	}
	n, _ := association.NewNearestNeighbour(hyp)
	if _, err := tracker.NewMultiTarget(tracker.Config{Associator: n, Updater: upd, Initiator: nopInitiator{}, Deleter: nopDeleter{}, Workers: -1}); err == nil {
		t.Error("tracker accepted negative Workers")
	}
}

type nopInitiator struct{}

func (nopInitiator) Initiate([]state.Detection, time.Time) ([]*state.Track, error) { return nil, nil }

type nopDeleter struct{}

func (nopDeleter) ShouldDelete(*state.Track, time.Time) bool { return false }
