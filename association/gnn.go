package association

import (
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/younsihamza/tracking_library/internal/assign"
	"github.com/younsihamza/tracking_library/state"
)

// GNN is global nearest neighbour association: it chooses the assignment of
// detections to tracks that minimises the total distance over all tracks at
// once, found with the Hungarian algorithm (Stone Soup's
// GNNWith2DAssignment). Unlike NearestNeighbour, which grabs the single best
// pair first, it cannot be fooled into a worse overall pairing when two tracks
// compete for the same detection.
//
// Every track also has a missed-detection option whose cost is its
// missed-detection hypothesis's distance (the hypothesiser's gate), so a track
// is left unassigned when no detection is worth more than the gate.
//
// With a hypothesiser whose gate is +Inf the missed-detection option is
// infinitely costly, so every track must take a detection; if there are fewer
// detections than tracks that is infeasible and Associate returns an error, as
// Stone Soup does. Use a finite gate.
type GNN struct {
	hypothesiser Hypothesiser
}

var _ DataAssociator = (*GNN)(nil)

// NewGNN returns an associator that gets its hypotheses from h.
func NewGNN(h Hypothesiser) (*GNN, error) {
	if h == nil {
		return nil, errors.New("association: nil hypothesiser")
	}
	return &GNN{hypothesiser: h}, nil
}

// Associate implements DataAssociator.
func (g *GNN) Associate(tracks []*state.Track, dets []state.Detection, t time.Time) ([]Association, error) {
	hyps := make([][]state.Hypothesis, len(tracks))
	for i, tr := range tracks {
		h, err := g.hypothesiser.Hypothesise(tr, dets, t)
		if err != nil {
			return nil, err
		}
		hyps[i] = h
	}

	out := make([]Association, len(tracks))
	var detected []int // tracks with at least one candidate detection
	for i, hs := range hyps {
		var missed *state.Hypothesis
		hasDet := false
		for k := range hs {
			if hs[k].Missed() {
				if missed == nil {
					missed = &hs[k]
				}
			} else {
				hasDet = true
			}
		}
		switch {
		case hasDet:
			detected = append(detected, i)
		case missed != nil:
			out[i] = Association{Track: tracks[i], Hypothesis: *missed}
		default:
			return nil, errors.New("association: a track has no hypotheses (hypothesiser returned no missed-detection hypothesis)")
		}
	}
	if len(detected) == 0 {
		return out, nil
	}

	// Rows: tracks with candidates. Columns: the detections, then one
	// missed-detection column per row. Absent pairs are forbidden (+Inf).
	m, n := len(dets), len(detected)
	cost := make([][]float64, n)
	at := make([][]*state.Hypothesis, n)
	for r, ti := range detected {
		cost[r] = make([]float64, m+n)
		at[r] = make([]*state.Hypothesis, m+n)
		for c := range cost[r] {
			cost[r][c] = math.Inf(1)
		}
		for k := range hyps[ti] {
			h := &hyps[ti][k]
			col := m + r
			if !h.Missed() {
				col = detectionIndex(dets, h.Detection)
			}
			cost[r][col] = h.Distance
			at[r][col] = h
		}
	}

	cols, _, err := assign.Solve(cost)
	if err != nil {
		if errors.Is(err, assign.ErrInfeasible) {
			return nil, fmt.Errorf("association: GNN assignment is not feasible (every track needs a detection or a finite missed-detection distance): %w", err)
		}
		return nil, fmt.Errorf("association: GNN assignment: %w", err)
	}
	for r, ti := range detected {
		h := at[r][cols[r]]
		if h == nil {
			return nil, errors.New("association: GNN assigned a pair that has no hypothesis")
		}
		out[ti] = Association{Track: tracks[ti], Hypothesis: *h}
	}
	return out, nil
}

// detectionIndex returns the index of the element of dets that p points at.
func detectionIndex(dets []state.Detection, p *state.Detection) int {
	for i := range dets {
		if p == &dets[i] {
			return i
		}
	}
	panic("association: hypothesis does not point into the detection slice")
}
