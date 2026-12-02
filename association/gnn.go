package association

import (
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/younsihamza/tracking_library/internal/assign"
	"github.com/younsihamza/tracking_library/internal/par"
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
// The tracks that share no candidate detection cannot affect each other, so
// each cluster of competing tracks is solved on its own (see assignClusters);
// the result is as optimal as one solve over all tracks.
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
	hyps, err := hypothesiseAll(g.hypothesiser, tracks, dets, t, g.workers)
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

	return g.assignClusters(tracks, dets, hyps, detected, out)
}

// gnnCluster is a group of tracks that compete for detections: every track
// shares a candidate detection with another of the group, directly or through
// others, and with none outside it.
type gnnCluster struct {
	rows []int // indices into detected, in order
	dets []int // the candidate detections of its tracks, as indices into the scan, in order

	cost [][]float64
	at   [][]gnnCell // the hypotheses of each row, by column
	cols []int
	err  error
}

type gnnCell struct {
	col int
	h   *state.Hypothesis
}

// assignClusters finds the assignment of minimum total cost for the tracks in
// detected (those with at least one candidate detection) and writes it to out.
//
// Tracks that share no candidate detection cannot affect each other: a
// detection one of them could take is out of reach of the others, and each has
// its own missed-detection option. The cost matrix is therefore made of
// independent blocks, the minimum total over all tracks is the sum of the
// minimum of each block, and each block can be solved on its own. The solution
// is as optimal as one solved over the whole matrix; the work is the sum of
// cubes of the block sizes instead of the cube of their total, and the
// matrices are the sum of the blocks' sizes instead of (tracks) × (detections
// + tracks). With a scene so crowded that the tracks form one cluster this is
// the whole problem again.
//
// When several assignments tie for the minimum, the one chosen can differ from
// the one a solver working on the whole matrix would have chosen; the total
// cost does not.
func (g *GNN) assignClusters(tracks []*state.Track, dets []state.Detection, hyps [][]state.Hypothesis, detected []int, out []Association) ([]Association, error) {
	n := len(detected)

	// The detection of each hypothesis, once; −1 for a missed detection.
	detOf := make([][]int, n)
	for r, ti := range detected {
		detOf[r] = make([]int, len(hyps[ti]))
		for k := range hyps[ti] {
			h := &hyps[ti][k]
			if h.Missed() {
				detOf[r][k] = -1
				continue
			}
			d := ptrindex.Detection(dets, h.Detection)
			if d < 0 {
				panic("association: hypothesis does not point into the detection slice")
			}
			detOf[r][k] = d
		}
	}

	// Tracks that share a candidate detection are in the same cluster.
	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	find := func(x int) int {
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	owner := make([]int, len(dets)) // a track that has the detection as a candidate, or −1
	for i := range owner {
		owner[i] = -1
	}
	for r := range detected {
		for _, d := range detOf[r] {
			if d < 0 {
				continue
			}
			if owner[d] < 0 {
				owner[d] = r
			} else if a, b := find(r), find(owner[d]); a != b {
				parent[a] = b
			}
		}
	}

	// Number the clusters by their first track, and give each its tracks and
	// its detections in their original order.
	clusterOf := make([]int, n) // by root
	for i := range clusterOf {
		clusterOf[i] = -1
	}
	var clusters []*gnnCluster
	for r := range detected {
		root := find(r)
		if clusterOf[root] < 0 {
			clusterOf[root] = len(clusters)
			clusters = append(clusters, &gnnCluster{})
		}
		c := clusters[clusterOf[root]]
		c.rows = append(c.rows, r)
	}
	localCol := make([]int, len(dets)) // column of a detection within its cluster
	for d, o := range owner {
		if o < 0 {
			continue
		}
		c := clusters[clusterOf[find(o)]]
		localCol[d] = len(c.dets)
		c.dets = append(c.dets, d)
	}

	// One cost matrix per cluster. Rows: its tracks. Columns: its candidate
	// detections, then one missed-detection column per row. Absent pairs are
	// forbidden (+Inf).
	var invalid *gnnCluster // the first cluster with a NaN or −Inf cost
	for _, c := range clusters {
		m, k := len(c.dets), len(c.rows)
		width := m + k
		buf := make([]float64, k*width)
		for i := range buf {
			buf[i] = math.Inf(1)
		}
		c.cost = make([][]float64, k)
		c.at = make([][]gnnCell, k)
		for rr, r := range c.rows {
			c.cost[rr] = buf[rr*width : (rr+1)*width : (rr+1)*width]
			for hk := range hyps[detected[r]] {
				h := &hyps[detected[r]][hk]
				col := m + rr
				if d := detOf[r][hk]; d >= 0 {
					col = localCol[d]
				}
				c.cost[rr][col] = h.Distance
				c.at[rr] = append(c.at[rr], gnnCell{col, h})
				if invalid == nil && (math.IsNaN(h.Distance) || math.IsInf(h.Distance, -1)) {
					invalid = c
				}
			}
		}
	}
	if invalid != nil { // the solver names the problem; report it as a solve over everything would
		_, _, err := assign.Solve(invalid.cost)
		return nil, fmt.Errorf("association: GNN assignment: %w", err)
	}

	par.ForEach(len(clusters), g.workers, func(i int) {
		c := clusters[i]
		c.cols, _, c.err = assign.Solve(c.cost)
	})
	for _, c := range clusters { // the first failing cluster, whatever the number of workers
		if c.err == nil {
			continue
		}
		if errors.Is(c.err, assign.ErrInfeasible) {
			return nil, fmt.Errorf("association: GNN assignment is not feasible (every track needs a detection or a finite missed-detection distance): %w", c.err)
		}
		return nil, fmt.Errorf("association: GNN assignment: %w", c.err)
	}

	for _, c := range clusters {
		for rr, r := range c.rows {
			ti := detected[r]
			var h *state.Hypothesis
			// A column can be hit by several hypotheses (the hypothesiser may return
			// a detection twice); the last one is the one a dense matrix keeps.
			for _, cell := range c.at[rr] {
				if cell.col == c.cols[rr] {
					h = cell.h
				}
			}
			if h == nil {
				return nil, errors.New("association: GNN assigned a pair that has no hypothesis")
			}
			out[ti] = Association{Track: tracks[ti], Hypothesis: *h}
		}
	}
	return out, nil
}
