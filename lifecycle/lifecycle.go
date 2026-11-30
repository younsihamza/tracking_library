// Package lifecycle creates and removes tracks: initiators turn detections into
// new tracks, deleters decide when a track is no longer worth keeping.
package lifecycle

import (
	"time"

	"github.com/younsihamza/tracking_library/state"
)

// Initiator creates tracks from detections that no existing track claimed.
// The tracks it returns have no ID yet; the tracker assigns one.
//
// A detection that cannot start a track (for instance because the update is
// refused) is skipped rather than reported: with clutter that is normal, and
// one bad detection must not stop the others from being considered.
type Initiator interface {
	Initiate(dets []state.Detection, now time.Time) ([]*state.Track, error)
}

// Deleter decides whether a track should be removed at time now.
type Deleter interface {
	ShouldDelete(track *state.Track, now time.Time) bool
}
