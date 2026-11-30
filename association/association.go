// Package association decides which detection, if any, belongs to which track.
//
// It is built in three layers, as in Stone Soup:
//
//   - a Measure scores how well one detection matches a track's predicted
//     measurement (Mahalanobis, Euclidean);
//   - a Hypothesiser builds, for one track, the gated candidate detections plus
//     the missed-detection option, best first (DistanceHypothesiser);
//   - a DataAssociator chooses one hypothesis per track across all tracks
//     (NearestNeighbour).
package association

import (
	"time"

	"github.com/younsihamza/tracking_library/state"
)

// Hypothesiser lists the candidate explanations of one track's next
// measurement, best first. The list always contains the missed-detection
// hypothesis.
type Hypothesiser interface {
	Hypothesise(track *state.Track, dets []state.Detection, t time.Time) ([]state.Hypothesis, error)
}

// Association is the hypothesis chosen for one track.
type Association struct {
	Track      *state.Track
	Hypothesis state.Hypothesis
}

// DataAssociator picks one hypothesis per track. The result has one entry per
// input track, in the same order.
type DataAssociator interface {
	Associate(tracks []*state.Track, dets []state.Detection, t time.Time) ([]Association, error)
}
