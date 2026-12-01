package association

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/assign"
	"github.com/younsihamza/tracking_library/state"
)

// GNN used to build a cost matrix with a column for every detection and look
// each hypothesis's detection up by a linear search. It now leaves out the
// columns no track can use. These tests hold it, and the nearest-neighbour
// associator (which now picks from a heap instead of rescanning every track),
// to the old algorithms on random hypotheses, including ties and infeasible
// problems.

// candidateHyp describes one hypothesis of a synthetic track.
type candidateHyp struct {
	det  int // index into the detections, or −1 for the missed detection
	dist float64
}

// fixedHypothesiser returns prepared hypotheses, whatever the track.
type fixedHypothesiser struct {
	byTrack map[*state.Track][]candidateHyp
}

func (f fixedHypothesiser) Hypothesise(tr *state.Track, dets []state.Detection, t time.Time) ([]state.Hypothesis, error) {
	var out []state.Hypothesis
	for _, c := range f.byTrack[tr] {
		h := state.Hypothesis{Distance: c.dist}
		if c.det >= 0 {
			h.Detection = &dets[c.det]
		}
		out = append(out, h)
	}
	return out, nil
}

// randomProblem returns tracks, detections and a hypothesiser. Distances are
// small integers, so ties are common.
func randomProblem(rng *rand.Rand, sorted bool) ([]*state.Track, []state.Detection, fixedHypothesiser) {
	nt, nd := 1+rng.IntN(12), rng.IntN(16)
	dets := make([]state.Detection, nd)
	for i := range dets {
		dets[i] = state.Detection{Z: mat.NewVecDense(1, []float64{float64(i)})}
	}
	f := fixedHypothesiser{byTrack: map[*state.Track][]candidateHyp{}}
	tracks := make([]*state.Track, nt)
	density := []float64{0.1, 0.3, 0.7}[rng.IntN(3)]
	for i := range tracks {
		tracks[i] = &state.Track{ID: fmt.Sprint(i)}
		var hs []candidateHyp
		if rng.IntN(10) != 0 { // one track in ten has no missed-detection hypothesis
			miss := 8.0
			if rng.IntN(6) == 0 {
				miss = math.Inf(1) // no way out: the track needs a detection
			}
			hs = append(hs, candidateHyp{-1, miss})
		}
		for d := 0; d < nd; d++ {
			if rng.Float64() < density {
				hs = append(hs, candidateHyp{d, float64(1 + rng.IntN(6))})
			}
		}
		if len(hs) > 2 && rng.IntN(8) == 0 { // the same detection twice, at another distance
			last := hs[len(hs)-1]
			last.dist += float64(1 + rng.IntN(3))
			hs = append(hs, last)
		}
		if sorted {
			// As the hypothesisers in this package return them: best first, ties
			// in their original order.
			slices.SortStableFunc(hs, func(a, b candidateHyp) int { return cmp.Compare(a.dist, b.dist) })
		} else {
			rng.Shuffle(len(hs), func(a, b int) { hs[a], hs[b] = hs[b], hs[a] })
		}
		f.byTrack[tracks[i]] = hs
	}
	return tracks, dets, f
}

// refGNN is GNN.Associate as it was.
func refGNN(h Hypothesiser, tracks []*state.Track, dets []state.Detection, t time.Time) ([]Association, error) {
	hyps := make([][]state.Hypothesis, len(tracks))
	for i, tr := range tracks {
		hs, err := h.Hypothesise(tr, dets, t)
		if err != nil {
			return nil, err
		}
		hyps[i] = hs
	}
	out := make([]Association, len(tracks))
	var detected []int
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
				for i := range dets {
					if h.Detection == &dets[i] {
						col = i
					}
				}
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

// refNN is NearestNeighbour.Associate as it was: rescan every unassigned track
// for the best usable hypothesis, once per assignment.
func refNN(h Hypothesiser, tracks []*state.Track, dets []state.Detection, t time.Time) ([]Association, error) {
	hyps := make([][]state.Hypothesis, len(tracks))
	for i, tr := range tracks {
		hs, err := h.Hypothesise(tr, dets, t)
		if err != nil {
			return nil, err
		}
		hyps[i] = hs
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
			for j, hy := range hyps[i] {
				if hy.Detection != nil && taken[hy.Detection] {
					continue
				}
				if bestTrack < 0 || hy.Distance < hyps[bestTrack][bestIdx].Distance {
					bestTrack, bestIdx = i, j
				}
				break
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

func sameAssociations(a, b []Association) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Track != b[i].Track || a[i].Hypothesis.Detection != b[i].Hypothesis.Detection ||
			math.Float64bits(a[i].Hypothesis.Distance) != math.Float64bits(b[i].Hypothesis.Distance) {
			return false
		}
	}
	return true
}

func TestGNNAndNearestNeighbourEqualTheirPlainVersions(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 3))
	gnnOK, gnnErr, nnOK, nnErr := 0, 0, 0, 0
	for trial := 0; trial < 6000; trial++ {
		tracks, dets, f := randomProblem(rng, trial%2 == 0)
		gnn, _ := NewGNN(f)
		nn, _ := NewNearestNeighbour(f)

		got, gerr := gnn.Associate(tracks, dets, time.Time{})
		want, werr := refGNN(f, tracks, dets, time.Time{})
		if (gerr == nil) != (werr == nil) || (gerr != nil && gerr.Error() != werr.Error()) {
			t.Fatalf("trial %d: GNN error %v, plain version %v", trial, gerr, werr)
		}
		if gerr != nil {
			gnnErr++
		} else {
			gnnOK++
			if !sameAssociations(got, want) {
				t.Fatalf("trial %d: GNN chose differently from the plain version", trial)
			}
		}

		got, gerr = nn.Associate(tracks, dets, time.Time{})
		want, werr = refNN(f, tracks, dets, time.Time{})
		if (gerr == nil) != (werr == nil) || (gerr != nil && gerr.Error() != werr.Error()) {
			t.Fatalf("trial %d: NN error %v, plain version %v", trial, gerr, werr)
		}
		if gerr != nil {
			nnErr++
		} else {
			nnOK++
			if !sameAssociations(got, want) {
				t.Fatalf("trial %d: NN chose differently from the plain version", trial)
			}
		}
	}
	// Both outcomes must occur often, or the test says little.
	if gnnOK < 1000 || gnnErr < 100 || nnOK < 1000 || nnErr < 100 {
		t.Fatalf("scenes are lopsided: GNN %d ok / %d errors, NN %d ok / %d errors", gnnOK, gnnErr, nnOK, nnErr)
	}
	t.Logf("GNN: %d solved, %d errors; NN: %d solved, %d errors", gnnOK, gnnErr, nnOK, nnErr)
}
