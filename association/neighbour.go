package association

import (
	"container/heap"
	"errors"
	"math"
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
	workers      int
}

var _ DataAssociator = (*NearestNeighbour)(nil)

// NewNearestNeighbour returns an associator that gets its hypotheses from h.
// See WithWorkers for running the per-track work in parallel.
func NewNearestNeighbour(h Hypothesiser, opts ...Option) (*NearestNeighbour, error) {
	if h == nil {
		return nil, errors.New("association: nil hypothesiser")
	}
	o, err := applyOptions(opts)
	if err != nil {
		return nil, err
	}
	return &NearestNeighbour{hypothesiser: h, workers: o.workers}, nil
}

// Associate implements DataAssociator.
func (n *NearestNeighbour) Associate(tracks []*state.Track, dets []state.Detection, t time.Time) ([]Association, error) {
	hyps, err := perTrack(tracks, n.workers, func(tr *state.Track) ([]state.Hypothesis, error) {
		return n.hypothesiser.Hypothesise(tr, dets, t)
	})
	if err != nil {
		return nil, err
	}

	// A track's best usable hypothesis is its first one that is not taken only
	// if its hypotheses are sorted by distance, as the hypothesisers in this
	// package return them. For any other order, keep to the plain rescan.
	for _, hs := range hyps {
		for k := 1; k < len(hs); k++ {
			if hs[k].Distance < hs[k-1].Distance || math.IsNaN(hs[k].Distance) {
				return nearestByRescan(tracks, hyps)
			}
		}
		if len(hs) > 0 && math.IsNaN(hs[0].Distance) {
			return nearestByRescan(tracks, hyps)
		}
	}

	// Every track offers its first usable hypothesis, and the globally best
	// offer is taken, as if each round rescanned every track. A heap keyed by
	// (distance, track) finds that offer without the rescan. An offer in the
	// heap can have gone stale (its detection was taken since), but only by
	// becoming worse, so a stale offer is never ahead of its true place: when it
	// is popped it is replaced by the track's next usable hypothesis, and the
	// first fresh offer popped is the best of all. Ties go to the earlier track,
	// then to the earlier hypothesis, as before.
	out := make([]Association, len(tracks))
	taken := map[*state.Detection]bool{}
	offers := make(offerHeap, 0, len(tracks))
	for i := range tracks {
		if len(hyps[i]) == 0 {
			return nil, errNoUsableHypothesis
		}
		offers = append(offers, offer{track: i, idx: 0, dist: hyps[i][0].Distance})
	}
	heap.Init(&offers)

	for assigned := 0; assigned < len(tracks); {
		o := heap.Pop(&offers).(offer)
		hs := hyps[o.track]
		if d := hs[o.idx].Detection; d != nil && taken[d] {
			next := o.idx + 1
			for next < len(hs) && hs[next].Detection != nil && taken[hs[next].Detection] {
				next++
			}
			if next == len(hs) {
				return nil, errNoUsableHypothesis
			}
			heap.Push(&offers, offer{track: o.track, idx: next, dist: hs[next].Distance})
			continue
		}
		chosen := hs[o.idx]
		out[o.track] = Association{Track: tracks[o.track], Hypothesis: chosen}
		if chosen.Detection != nil {
			taken[chosen.Detection] = true
		}
		assigned++
	}
	return out, nil
}

// nearestByRescan is the greedy assignment for hypotheses in any order: every
// round rescans all unassigned tracks for the best first-usable hypothesis.
func nearestByRescan(tracks []*state.Track, hyps [][]state.Hypothesis) ([]Association, error) {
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
				break // the first usable one is this track's candidate
			}
		}
		if bestTrack < 0 {
			return nil, errNoUsableHypothesis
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

var errNoUsableHypothesis = errors.New("association: a track has no usable hypothesis (hypothesiser returned no missed-detection hypothesis)")

// offer is one track's best remaining hypothesis.
type offer struct {
	track, idx int
	dist       float64
}

type offerHeap []offer

func (h offerHeap) Len() int { return len(h) }
func (h offerHeap) Less(a, b int) bool {
	if h[a].dist != h[b].dist {
		return h[a].dist < h[b].dist
	}
	return h[a].track < h[b].track
}
func (h offerHeap) Swap(a, b int) { h[a], h[b] = h[b], h[a] }
func (h *offerHeap) Push(x any)   { *h = append(*h, x.(offer)) }
func (h *offerHeap) Pop() any {
	old := *h
	x := old[len(old)-1]
	*h = old[:len(old)-1]
	return x
}
