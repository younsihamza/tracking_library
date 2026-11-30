package lifecycle

import (
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/younsihamza/tracking_library/state"
)

// CovarianceDeleter removes a track whose uncertainty has grown too large: the
// sum of the chosen diagonal entries of its latest covariance exceeds
// TraceThreshold (Stone Soup's CovarianceBasedDeleter). Restrict the sum to the
// state components you care about, typically position, with Mapping; an empty
// mapping sums the whole diagonal.
type CovarianceDeleter struct {
	traceThreshold float64
	mapping        []int
}

var _ Deleter = (*CovarianceDeleter)(nil)

// NewCovarianceDeleter returns a deleter. mapping lists state indices; for the
// interleaved 2D state [x, vx, y, vy], {0, 2} sums the position variances.
func NewCovarianceDeleter(traceThreshold float64, mapping []int) (*CovarianceDeleter, error) {
	if math.IsNaN(traceThreshold) || math.IsInf(traceThreshold, 0) || traceThreshold <= 0 {
		return nil, fmt.Errorf("lifecycle: covariance trace threshold must be finite and positive, got %v", traceThreshold)
	}
	for _, i := range mapping {
		if i < 0 {
			return nil, fmt.Errorf("lifecycle: negative mapping index %d", i)
		}
	}
	return &CovarianceDeleter{traceThreshold: traceThreshold, mapping: append([]int(nil), mapping...)}, nil
}

// ShouldDelete implements Deleter. It panics if the mapping reaches beyond the
// track's state dimension.
func (d *CovarianceDeleter) ShouldDelete(track *state.Track, _ time.Time) bool {
	cov := track.Last().Covar
	var trace float64
	if len(d.mapping) == 0 {
		for i := 0; i < cov.SymmetricDim(); i++ {
			trace += cov.At(i, i)
		}
	} else {
		for _, i := range d.mapping {
			trace += cov.At(i, i)
		}
	}
	return trace > d.traceThreshold
}

// StepsSinceUpdateDeleter removes a track once it has gone MaxSteps time steps
// without a detection (Stone Soup's UpdateTimeStepsDeleter). A step is a
// distinct timestamp, so two predictions at the same instant count once.
type StepsSinceUpdateDeleter struct {
	maxSteps int
}

var _ Deleter = (*StepsSinceUpdateDeleter)(nil)

// NewStepsSinceUpdateDeleter returns a deleter; maxSteps must be at least 1.
func NewStepsSinceUpdateDeleter(maxSteps int) (*StepsSinceUpdateDeleter, error) {
	if maxSteps < 1 {
		return nil, fmt.Errorf("lifecycle: maximum steps since update must be at least 1, got %d", maxSteps)
	}
	return &StepsSinceUpdateDeleter{maxSteps: maxSteps}, nil
}

// ShouldDelete implements Deleter.
//
// Stone Soup counts the distinct timestamps from the last update through now,
// inclusive of the update's own, and deletes when that exceeds maxSteps. That
// is "steps since the update ≥ maxSteps"; for a track that was never updated
// there is no update timestamp to include, so the threshold is one higher.
func (d *StepsSinceUpdateDeleter) ShouldDelete(track *state.Track, _ time.Time) bool {
	if _, ok := track.LastUpdate(); ok {
		return track.StepsSinceUpdate() >= d.maxSteps
	}
	return track.StepsSinceUpdate() > d.maxSteps
}

// TimeSinceUpdateDeleter removes a track that has gone longer than MaxAge
// without a detection (Stone Soup's UpdateTimeDeleter). A track that was never
// updated is removed.
type TimeSinceUpdateDeleter struct {
	maxAge time.Duration
}

var _ Deleter = (*TimeSinceUpdateDeleter)(nil)

// NewTimeSinceUpdateDeleter returns a deleter; maxAge must be positive.
func NewTimeSinceUpdateDeleter(maxAge time.Duration) (*TimeSinceUpdateDeleter, error) {
	if maxAge <= 0 {
		return nil, errors.New("lifecycle: maximum time since update must be positive")
	}
	return &TimeSinceUpdateDeleter{maxAge: maxAge}, nil
}

// ShouldDelete implements Deleter: true when the last update is strictly older
// than now − MaxAge.
func (d *TimeSinceUpdateDeleter) ShouldDelete(track *state.Track, now time.Time) bool {
	last, ok := track.LastUpdate()
	if !ok {
		return true
	}
	return last.Before(now.Add(-d.maxAge))
}
