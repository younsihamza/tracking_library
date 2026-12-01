package association

import (
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/younsihamza/tracking_library/internal/assign"
	"github.com/younsihamza/tracking_library/internal/ptrindex"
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
	workers      int
}

var _ DataAssociator = (*GNN)(nil)

// NewGNN returns an associator that gets its hypotheses from h. See
// WithWorkers for running the per-track work in parallel.
func NewGNN(h Hypothesiser, opts ...Option) (*GNN, error) {
	if h == nil {
		return nil, errors.New("association: nil hypothesiser")
	}
	o, err := applyOptions(opts)
	if err != nil {
		return nil, err
	}
	return &GNN{hypothesiser: h, workers: o.workers}, nil
}

// Associate implements DataAssociator.
func (g *GNN) Associate(tracks []*state.Track, dets []state.Detection, t time.Time) ([]Association, error) {
	hyps, err := perTrack(tracks, g.workers, func(tr *state.Track) ([]state.Hypothesis, error) {
		return g.hypothesiser.Hypothesise(tr, dets, t)
	})
	if err != nil {
		return nil, err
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

	// Rows: tracks with candidates. Columns: the detections that are a
	// candidate for some track, in their original order, then one
	// missed-detection column per row. Absent pairs are forbidden (+Inf). A
	// detection no track can take would be a column of +Inf, which no
	// assignment uses, so it is left out; with the dense matrix of every
	// detection the problem was as wide as the scan's clutter.
	n := len(detected)
	colOf := make([]int, len(dets))
	for i := range colOf {
		colOf[i] = -1
	}
	for _, ti := range detected {
		for k := range hyps[ti] {
			h := &hyps[ti][k]
			if h.Missed() {
				continue
			}
			d := ptrindex.Detection(dets, h.Detection)
			if d < 0 {
				panic("association: hypothesis does not point into the detection slice")
			}
			colOf[d] = 0
		}
	}
	m := 0
	for i := range colOf {
		if colOf[i] == 0 {
			colOf[i] = m
			m++
		}
	}
	width := m + n
	buf := make([]float64, n*width)
	for i := range buf {
		buf[i] = math.Inf(1)
	}
	cost := make([][]float64, n)
	type cell struct {
		col int
		h   *state.Hypothesis
	}
	at := make([][]cell, n) // the few hypotheses of each row, by column
	for r, ti := range detected {
		cost[r] = buf[r*width : (r+1)*width : (r+1)*width]
		for k := range hyps[ti] {
			h := &hyps[ti][k]
			col := m + r
			if !h.Missed() {
				col = colOf[ptrindex.Detection(dets, h.Detection)]
			}
			cost[r][col] = h.Distance
			at[r] = append(at[r], cell{col, h})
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
		var h *state.Hypothesis
		// A column can be hit by several hypotheses (the hypothesiser may return
		// a detection twice); the last one is the one the dense matrix kept.
		for _, c := range at[r] {
			if c.col == cols[r] {
				h = c.h
			}
		}
		if h == nil {
			return nil, errors.New("association: GNN assigned a pair that has no hypothesis")
		}
		out[ti] = Association{Track: tracks[ti], Hypothesis: *h}
	}
	return out, nil
}
