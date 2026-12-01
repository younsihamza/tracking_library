package association

import (
	"errors"
	"fmt"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/state"
)

// probe is a hypothesiser for testing how the associators call it. It can
// refuse chosen tracks, and it can hold each call until a second one is in
// progress, which can only happen if two calls really overlap.
type probe struct {
	failing map[*state.Track]error
	barrier bool
	inside  atomic.Int32
	maxSeen atomic.Int32
}

// wait records how many calls are in progress at once and, with a barrier,
// holds the call until a second one has arrived (or five seconds pass).
func (p *probe) wait() {
	now := p.inside.Add(1)
	for {
		old := p.maxSeen.Load()
		if now <= old || p.maxSeen.CompareAndSwap(old, now) {
			break
		}
	}
	if p.barrier {
		deadline := time.Now().Add(5 * time.Second)
		for p.maxSeen.Load() < 2 && time.Now().Before(deadline) {
			runtime.Gosched()
		}
	} else {
		runtime.Gosched() // give an overlapping call the chance to show itself
	}
	p.inside.Add(-1)
}

func (p *probe) Hypothesise(tr *state.Track, dets []state.Detection, t time.Time) ([]state.Hypothesis, error) {
	p.wait()
	if err := p.failing[tr]; err != nil {
		return nil, err
	}
	return []state.Hypothesis{{Distance: 1}}, nil
}

func (p *probe) HypothesiseWeighted(tr *state.Track, dets []state.Detection, t time.Time) ([]Weighted, error) {
	p.wait()
	if err := p.failing[tr]; err != nil {
		return nil, err
	}
	return []Weighted{{Hypothesis: state.Hypothesis{}, Weight: 1}}, nil
}

func probeTracks(n int) ([]*state.Track, []state.Detection) {
	tracks := make([]*state.Track, n)
	for i := range tracks {
		tracks[i] = &state.Track{ID: fmt.Sprint(i)}
	}
	return tracks, []state.Detection{{Z: mat.NewVecDense(1, []float64{0})}}
}

// With several tracks failing, the error returned is the first track's, for
// every number of workers: it does not depend on which goroutine finished first.
func TestAssociatorsReturnTheFirstTracksError(t *testing.T) {
	tracks, dets := probeTracks(40)
	p := &probe{failing: map[*state.Track]error{}}
	for _, i := range []int{31, 12, 33, 20} {
		p.failing[tracks[i]] = fmt.Errorf("track %d refused", i)
	}
	want := errors.New("track 12 refused")
	for _, workers := range []int{0, 1, 2, 8, 100} {
		gnn, _ := NewGNN(p, WithWorkers(workers))
		nn, _ := NewNearestNeighbour(p, WithWorkers(workers))
		pda, _ := NewPDA(p, WithWorkers(workers))
		jpda, _ := NewJPDA(p, 0, WithWorkers(workers))
		for name, f := range map[string]func() error{
			"GNN":  func() error { _, err := gnn.Associate(tracks, dets, time.Time{}); return err },
			"NN":   func() error { _, err := nn.Associate(tracks, dets, time.Time{}); return err },
			"PDA":  func() error { _, err := pda.AssociateMixture(tracks, dets, time.Time{}); return err },
			"JPDA": func() error { _, err := jpda.AssociateMixture(tracks, dets, time.Time{}); return err },
		} {
			if err := f(); err == nil || err.Error() != want.Error() {
				t.Errorf("%s with %d workers: error %v, want %v", name, workers, err, want)
			}
		}
	}
}

// Asking for workers must actually run tracks at the same time, and not asking
// must not. Without this the other tests could not tell an option that does
// nothing from one that works.
func TestWorkersRunTracksConcurrently(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 2 {
		t.Skip("needs two CPUs")
	}
	tracks, dets := probeTracks(16)
	build := map[string]func(p *probe, w int) func() error{
		"GNN": func(p *probe, w int) func() error {
			a, _ := NewGNN(p, WithWorkers(w))
			return func() error { _, err := a.Associate(tracks, dets, time.Time{}); return err }
		},
		"NN": func(p *probe, w int) func() error {
			a, _ := NewNearestNeighbour(p, WithWorkers(w))
			return func() error { _, err := a.Associate(tracks, dets, time.Time{}); return err }
		},
		"PDA": func(p *probe, w int) func() error {
			a, _ := NewPDA(p, WithWorkers(w))
			return func() error { _, err := a.AssociateMixture(tracks, dets, time.Time{}); return err }
		},
		"JPDA": func(p *probe, w int) func() error {
			a, _ := NewJPDA(p, 0, WithWorkers(w))
			return func() error { _, err := a.AssociateMixture(tracks, dets, time.Time{}); return err }
		},
	}
	for name, mk := range build {
		p := &probe{barrier: true}
		if err := mk(p, 4)(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if p.maxSeen.Load() < 2 {
			t.Errorf("%s with 4 workers never had two tracks in progress at once", name)
		}
		// One worker: the calls are sequential, so a barrier would only time out.
		// Count the overlap instead of waiting for it.
		q := &probe{}
		if err := mk(q, 1)(); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if q.maxSeen.Load() > 1 {
			t.Errorf("%s with 1 worker overlapped calls", name)
		}
	}
}
