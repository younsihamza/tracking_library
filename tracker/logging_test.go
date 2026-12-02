package tracker_test

import (
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/logging"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

// recorder keeps every event as "LEVEL message key=value ...".
type recorder struct {
	mu     sync.Mutex
	events []string
}

func (r *recorder) Log(level logging.Level, msg string, kv ...any) {
	var b strings.Builder
	b.WriteString(level.String() + " " + msg)
	for i := 0; i+1 < len(kv); i += 2 {
		fmt.Fprintf(&b, " %v=%v", kv[i], kv[i+1])
	}
	r.mu.Lock()
	r.events = append(r.events, b.String())
	r.mu.Unlock()
}

func (r *recorder) with(prefix string) []string {
	var out []string
	for _, e := range r.events {
		if strings.HasPrefix(e, prefix) {
			out = append(out, e)
		}
	}
	return out
}

func TestLoggerSeesTracksStartAndEnd(t *testing.T) {
	w := newWorld(t)
	rec := &recorder{}
	cfg := w.singlePoint(t, 2)
	cfg.Logger = rec
	tr, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0), w.det(t, 0, 50, 50)})
	mustStep(t, tr, secs(1), nil)
	mustStep(t, tr, secs(2), nil)

	started := rec.with("INFO track started")
	if len(started) != 2 || !strings.Contains(started[0], "track=T1") || !strings.Contains(started[1], "track=T2") {
		t.Errorf("started: %q", started)
	}
	deleted := rec.with("INFO track deleted")
	if len(deleted) != 2 || !strings.Contains(deleted[0], "track=T1") || !strings.Contains(deleted[0], "estimates=3") {
		t.Errorf("deleted: %q", deleted)
	}
	scans := rec.with("DEBUG scan")
	if len(scans) != 3 {
		t.Fatalf("%d scan summaries, want 3: %q", len(scans), scans)
	}
	for i, want := range []string{
		"detections=2 unclaimed=2 tracks=0 deleted=0 started=2",
		"detections=0 unclaimed=0 tracks=2 deleted=0 started=0",
		"detections=0 unclaimed=0 tracks=0 deleted=2 started=0",
	} {
		if !strings.Contains(scans[i], want) {
			t.Errorf("scan %d: %q lacks %q", i, scans[i], want)
		}
	}
}

func TestLoggerSeesARefusedUpdateAndOnErrorStillRuns(t *testing.T) {
	w := newWorld(t)
	rec := &recorder{}
	cfg := w.singlePoint(t, 10)
	cfg.Updater = failingUpdater{w.upd}
	cfg.Logger = rec
	called := 0
	cfg.OnError = func(*state.Track, error) { called++ }
	tr, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	mustStep(t, tr, secs(1), []state.Detection{w.det(t, 1, 0.1, 0.1)})
	warn := rec.with("WARN update refused")
	if len(warn) != 1 || !strings.Contains(warn[0], "track=T1") || !strings.Contains(warn[0], "refused") || called != 1 {
		t.Errorf("warnings %q, OnError called %d times", warn, called)
	}
}

func TestSingleTargetLogsItsTrack(t *testing.T) {
	w := newWorld(t)
	rec := &recorder{}
	cfg := w.singlePoint(t, 1)
	cfg.Logger = rec
	tr, _ := tracker.NewSingleTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	mustStep(t, tr, secs(1), nil)
	if s, d := rec.with("INFO track started"), rec.with("INFO track deleted"); len(s) != 1 || len(d) != 1 {
		t.Errorf("started %q, deleted %q", s, d)
	}
}

// With no Logger the tracker must behave exactly as before.
func TestNoLoggerChangesNothing(t *testing.T) {
	w := newWorld(t)
	run := func(l logging.Logger) []string {
		cfg := w.singlePoint(t, 2)
		cfg.Logger = l
		tr, _ := tracker.NewMultiTarget(cfg)
		var ids []string
		for k := 0; k < 5; k++ {
			dets := []state.Detection{w.det(t, float64(k), float64(k), 0)}
			if k == 3 {
				dets = nil
			}
			tracks, err := tr.Step(secs(float64(k)), dets)
			if err != nil {
				t.Fatal(err)
			}
			for _, x := range tracks {
				ids = append(ids, fmt.Sprintf("%d:%s:%d", k, x.ID, x.NumUpdates()))
			}
		}
		return ids
	}
	if a, b := run(nil), run(&recorder{}); !slices.Equal(a, b) {
		t.Fatalf("tracks differ with a logger:\n%v\n%v", a, b)
	}
}

// The probabilistic trackers report a refused update through the logger too.
func TestLoggerSeesARefusedUpdateInAMixtureTracker(t *testing.T) {
	w := newWorld(t)
	rec := &recorder{}
	cfg := w.singlePoint(t, 10)
	pdaH, err := association.NewPDAHypothesiser(w.pred, w.upd, association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	pda, err := association.NewPDA(pdaH)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Associator, cfg.Mixture = nil, pda
	cfg.Updater = failingUpdater{w.upd}
	cfg.Logger = rec
	tr, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	mustStep(t, tr, secs(1), []state.Detection{w.det(t, 1, 0.1, 0.1)})
	if warn := rec.with("WARN update refused"); len(warn) != 1 || !strings.Contains(warn[0], "track=T1") {
		t.Errorf("warnings %q, want one for T1", warn)
	}
}
