package logging_test

import (
	"bytes"
	"log/slog"
	"strings"
	"testing"

	"github.com/younsihamza/tracking_library/logging"
)

func TestSlogAdapterKeepsLevelMessageAndFields(t *testing.T) {
	var buf bytes.Buffer
	l := logging.Slog(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug})))
	l.Log(logging.Debug, "scan", "detections", 7)
	l.Log(logging.Info, "track started", "track", "T1")
	l.Log(logging.Warn, "update refused", "track", "T1", "error", "boom")
	l.Log(logging.Error, "failed")
	out := buf.String()
	for _, want := range []string{
		`level=DEBUG msg=scan detections=7`,
		`level=INFO msg="track started" track=T1`,
		`level=WARN msg="update refused" track=T1 error=boom`,
		`level=ERROR msg=failed`,
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
}

func TestSlogAdapterHonoursTheHandlersLevel(t *testing.T) {
	var buf bytes.Buffer
	l := logging.Slog(slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelWarn})))
	l.Log(logging.Debug, "quiet")
	l.Log(logging.Info, "quiet")
	l.Log(logging.Warn, "loud")
	if out := buf.String(); strings.Contains(out, "quiet") || !strings.Contains(out, "loud") {
		t.Fatalf("level filter wrong:\n%s", out)
	}
}

func TestOrAndNop(t *testing.T) {
	logging.Or(nil).Log(logging.Error, "discarded", "k", 1) // must not panic
	logging.Nop().Log(logging.Warn, "discarded")
	var got []string
	f := logging.Func(func(l logging.Level, msg string, kv ...any) { got = append(got, l.String()+" "+msg) })
	if logging.Or(f) == nil {
		t.Fatal("Or dropped a logger")
	}
	logging.Or(f).Log(logging.Warn, "kept")
	if len(got) != 1 || got[0] != "WARN kept" {
		t.Fatalf("got %v", got)
	}
}

func TestLevelsMatchSlogAndOrder(t *testing.T) {
	for l, s := range map[logging.Level]slog.Level{logging.Debug: slog.LevelDebug, logging.Info: slog.LevelInfo, logging.Warn: slog.LevelWarn, logging.Error: slog.LevelError} {
		if slog.Level(l) != s {
			t.Errorf("%v does not match slog's %v", l, s)
		}
	}
	if logging.Debug >= logging.Info || logging.Info >= logging.Warn || logging.Warn >= logging.Error {
		t.Error("levels out of order")
	}
	if logging.Level(-100).String() != "DEBUG" || logging.Level(100).String() != "ERROR" || logging.Level(2).String() != "WARN" {
		t.Error("String wrong at the edges")
	}
}
