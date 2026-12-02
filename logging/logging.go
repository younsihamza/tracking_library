// Package logging is the library's only logging surface: a one-method
// interface that a service implements with whatever logger it already uses.
//
// The library does not import a logger and writes nothing by default. A
// component that has a Logger option calls it for events that matter to an
// operator (a track refused an update, a search ran out of budget) and, at
// Debug level, for per-scan summaries. A nil Logger means silence.
//
// With the standard library's log/slog:
//
//	cfg.Logger = logging.Slog(slog.Default())
//
// With anything else, implement Log in a few lines:
//
//	type zapLogger struct{ l *zap.SugaredLogger }
//
//	func (z zapLogger) Log(level logging.Level, msg string, kv ...any) {
//		switch level {
//		case logging.Debug:
//			z.l.Debugw(msg, kv...)
//		case logging.Info:
//			z.l.Infow(msg, kv...)
//		case logging.Warn:
//			z.l.Warnw(msg, kv...)
//		default:
//			z.l.Errorw(msg, kv...)
//		}
//	}
package logging

import (
	"context"
	"log/slog"
)

// Level is the severity of an event.
type Level int

// The levels, from least to most severe. Their numbers match log/slog's.
const (
	Debug Level = -4
	Info  Level = 0
	Warn  Level = 4
	Error Level = 8
)

// String returns the level's name.
func (l Level) String() string {
	switch {
	case l <= Debug:
		return "DEBUG"
	case l <= Info:
		return "INFO"
	case l <= Warn:
		return "WARN"
	}
	return "ERROR"
}

// Logger receives the library's events. kv holds alternating keys (strings)
// and values, as in log/slog: Log(logging.Warn, "update refused", "track", id,
// "error", err).
//
// A Logger must be safe for concurrent use only if it is given to components
// documented as calling it from several goroutines; the components in this
// library call it from the goroutine that called Step or Associate.
type Logger interface {
	Log(level Level, msg string, kv ...any)
}

// Nop returns a Logger that discards everything. It is what a nil Logger
// means.
func Nop() Logger { return nop{} }

type nop struct{}

func (nop) Log(Level, string, ...any) {}

// Or returns l, or Nop if l is nil. Components call it once, at construction,
// so their hot paths need no nil check.
func Or(l Logger) Logger {
	if l == nil {
		return nop{}
	}
	return l
}

// Slog adapts a *slog.Logger. A nil l uses slog.Default().
func Slog(l *slog.Logger) Logger {
	if l == nil {
		l = slog.Default()
	}
	return slogLogger{l}
}

type slogLogger struct{ l *slog.Logger }

func (s slogLogger) Log(level Level, msg string, kv ...any) {
	s.l.Log(context.Background(), slog.Level(level), msg, kv...)
}

// Func adapts a function.
type Func func(level Level, msg string, kv ...any)

// Log implements Logger.
func (f Func) Log(level Level, msg string, kv ...any) { f(level, msg, kv...) }
