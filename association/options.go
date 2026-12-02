package association

import (
	"fmt"

	"github.com/younsihamza/tracking_library/internal/par"
	"github.com/younsihamza/tracking_library/state"
)

// Option configures an associator.
type Option func(*options) error

type options struct {
	workers int
}

// WithWorkers lets an associator predict and gate its tracks on up to n
// goroutines at once. The default, and any n up to 1, does it on the calling
// goroutine, as before. Zero means one.
//
// Only the per-track work runs side by side: predicting each track and scoring
// the detections against it. Choosing among the hypotheses (the assignment, the
// joint probabilities) still runs on the calling goroutine, so the result is
// the same for every n. The hypothesiser is called from several goroutines, so
// it must be safe for that: DistanceHypothesiser and PDAHypothesiser are, as
// long as the predictor, updater and measure they were built from are (the ones
// in this library are). A hypothesiser of your own that keeps state between
// calls is not.
//
// The per-track work is small, so a scan of a few tracks is faster without
// goroutines; the user guide says where it starts to pay.
func WithWorkers(n int) Option {
	return func(o *options) error {
		if n < 0 {
			return fmt.Errorf("association: negative number of workers %d", n)
		}
		o.workers = n
		return nil
	}
}

func applyOptions(opts []Option) (options, error) {
	var o options
	for _, f := range opts {
		if f == nil {
			continue
		}
		if err := f(&o); err != nil {
			return options{}, err
		}
	}
	return o, nil
}

// perTrack calls f for every track and collects the results in track order. On
// the calling goroutine it stops at the first error, as a plain loop does. On
// several it cannot stop the others, but it still returns the error of the
// lowest-numbered track, so the error does not depend on the number of workers.
func perTrack[T any](tracks []*state.Track, workers int, f func(tr *state.Track) (T, error)) ([]T, error) {
	out := make([]T, len(tracks))
	if workers <= 1 || len(tracks) < 2 {
		for i, tr := range tracks {
			v, err := f(tr)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	}
	errs := make([]error, len(tracks))
	par.ForEach(len(tracks), workers, func(i int) { out[i], errs[i] = f(tracks[i]) })
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
