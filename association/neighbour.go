package association

import (
	"errors"
	"time"

	"github.com/younsihamza/tracking_library/state"
)

// NearestNeighbour is the greedy global nearest-neighbour associator. It
// repeatedly takes the single best (smallest-distance) hypothesis across all
// tracks that still lack one, assigns it, and removes its detection from
// further consideration, until every track has a hypothesis. A track whose
// candidates are all taken falls back to its missed-detection hypothesis.
//
// Greedy assignment is not optimal: two tracks can steal each other's best
// detection. Global nearest neighbour with Hungarian assignment (Phase 4) fixes
// that. Ties are broken by track order, then by hypothesis order, so results
// are deterministic (Stone Soup iterates a set, so its ties are arbitrary).
type NearestNeighbour struct {
	hypothesiser Hypothesiser
}

var _ DataAssociator = (*NearestNeighbour)(nil)

// NewNearestNeighbour returns an associator that gets its hypotheses from h.
func NewNearestNeighbour(h Hypothesiser) (*NearestNeighbour, error) {
	if h == nil {
		return nil, errors.New("association: nil hypothesiser")
	}
	return &NearestNeighbour{hypothesiser: h}, nil
}

// Associate implements DataAssociator.
func (n *NearestNeighbour) Associate(tracks []*state.Track, dets []state.Detection, t time.Time) ([]Association, error) {
	hyps := make([][]state.Hypothesis, len(tracks))
	for i, tr := range tracks {
		h, err := n.hypothesiser.Hypothesise(tr, dets, t)
		if err != nil {
			return nil, err
		}
		hyps[i] = h
	}

	out := make([]Association, len(tracks))
	assigned := make([]bool, len(tracks))
	taken := map[*state.Detection]bool{}

	for remaining := len(tracks); remaining > 0; remaining-- {
		bestTrack, bestIdx := -1, -1
		for i := range tracks {
			if assigned[i] {
				continue
			}
			for j, h := range hyps[i] {
				if h.Detection != nil && taken[h.Detection] {
					continue
				}
				// Strictly better only, so the earlier track/hypothesis wins ties.
				if bestTrack < 0 || h.Distance < hyps[bestTrack][bestIdx].Distance {
					bestTrack, bestIdx = i, j
				}
				break // hypotheses are sorted: the first usable one is this track's best
			}
		}
		if bestTrack < 0 {
			return nil, errors.New("association: a track has no usable hypothesis (hypothesiser returned no missed-detection hypothesis)")
		}
		chosen := hyps[bestTrack][bestIdx]
		out[bestTrack] = Association{Track: tracks[bestTrack], Hypothesis: chosen}
		assigned[bestTrack] = true
		if chosen.Detection != nil {
			taken[chosen.Detection] = true
		}
	}
	return out, nil
}
