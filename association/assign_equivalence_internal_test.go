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

// clusteredProblem is a larger problem whose tracks form clusters of different
// sizes, as in a scan of a wide area: each track sits at a position along the
// detections and has candidates only near it. Distances are small integers, so
// ties are common, and a track in eight has no way out (an infinite missed cost),
// which makes some clusters infeasible.
func clusteredProblem(rng *rand.Rand) ([]*state.Track, []state.Detection, fixedHypothesiser) {
	nt, nd := 20+rng.IntN(120), 20+rng.IntN(160)
	dets := make([]state.Detection, nd)
	for i := range dets {
		dets[i] = state.Detection{Z: mat.NewVecDense(1, []float64{float64(i)})}
	}
	reach := 1 + rng.IntN(4)                      // how far from its position a track sees detections
	each := []float64{0.2, 0.5, 0.9}[rng.IntN(3)] // chance of seeing a detection within reach
	f := fixedHypothesiser{byTrack: map[*state.Track][]candidateHyp{}}
	tracks := make([]*state.Track, nt)
	infeasibleOK := rng.IntN(2) == 0 // only half of the problems may contain a track with no way out
	for i := range tracks {
		tracks[i] = &state.Track{ID: fmt.Sprint(i)}
		var hs []candidateHyp
		miss := 8.0
		if infeasibleOK && rng.IntN(4) == 0 {
			miss = math.Inf(1)
		}
		hs = append(hs, candidateHyp{-1, miss})
		at := rng.IntN(nd)
		for d := max(0, at-reach); d <= min(nd-1, at+reach); d++ {
			if rng.Float64() < each {
				hs = append(hs, candidateHyp{d, float64(1 + rng.IntN(6))})
			}
		}
		if len(hs) > 2 && rng.IntN(8) == 0 { // the same detection twice, at another distance
			last := hs[len(hs)-1]
			last.dist += float64(1 + rng.IntN(3))
			hs = append(hs, last)
		}
		slices.SortStableFunc(hs, func(a, b candidateHyp) int { return cmp.Compare(a.dist, b.dist) })
		f.byTrack[tracks[i]] = hs
	}
	return tracks, dets, f
}

// clusterSizes finds the clusters of competing tracks independently of the
// implementation: the connected components of "shares a candidate detection",
// by breadth-first search. Tracks with no candidate detection are left out.
func clusterSizes(tracks []*state.Track, f fixedHypothesiser) []int {
	byDet := map[int][]int{}
	for i, tr := range tracks {
		for _, c := range f.byTrack[tr] {
			if c.det >= 0 {
				byDet[c.det] = append(byDet[c.det], i)
			}
		}
	}
	seen := make([]bool, len(tracks))
	var sizes []int
	for i, tr := range tracks {
		hasDet := false
		for _, c := range f.byTrack[tr] {
			hasDet = hasDet || c.det >= 0
		}
		if seen[i] || !hasDet {
			continue
		}
		queue, size := []int{i}, 0
		seen[i] = true
		for len(queue) > 0 {
			k := queue[0]
			queue = queue[1:]
			size++
			for _, c := range f.byTrack[tracks[k]] {
				if c.det < 0 {
					continue
				}
				for _, o := range byDet[c.det] {
					if !seen[o] {
						seen[o] = true
						queue = append(queue, o)
					}
				}
			}
		}
		sizes = append(sizes, size)
	}
	return sizes
}

// The clusters are solved one by one; the answer must be what one solve over
// everything gives, including which of several equally good assignments it
// picks, and the same errors (an infeasible cluster makes the whole problem
// infeasible), with any number of workers.
func TestGNNClustersGiveTheSameAnswerAsOneBigSolve(t *testing.T) {
	rng := rand.New(rand.NewPCG(23, 5))
	var solved, failed, multi, big, tracksTotal int
	largest := 0
	for trial := 0; trial < 1500; trial++ {
		tracks, dets, f := clusteredProblem(rng)
		sizes := clusterSizes(tracks, f)
		if len(sizes) >= 3 {
			multi++
		}
		for _, s := range sizes {
			largest = max(largest, s)
			if s >= 4 {
				big++
			}
		}
		tracksTotal += len(tracks)
		want, werr := refGNN(f, tracks, dets, time.Time{})
		for _, workers := range []int{1, 4} {
			gnn, _ := NewGNN(f, WithWorkers(workers))
			got, gerr := gnn.Associate(tracks, dets, time.Time{})
			if (gerr == nil) != (werr == nil) || (gerr != nil && gerr.Error() != werr.Error()) {
				t.Fatalf("trial %d, %d workers: error %v, one big solve %v", trial, workers, gerr, werr)
			}
			if gerr == nil && !sameAssociations(got, want) {
				t.Fatalf("trial %d, %d workers: the clusters were assigned differently from one big solve", trial, workers)
			}
		}
		if werr == nil {
			solved++
		} else {
			failed++
		}
	}
	// The problems must really split, into clusters of several sizes, and both
	// outcomes must occur, or the test says little.
	if solved < 800 || failed < 100 || multi < 1000 || big < 1000 || largest < 6 {
		t.Fatalf("problems are lopsided: %d solved, %d infeasible, %d with ≥3 clusters, %d clusters of ≥4 tracks, largest %d", solved, failed, multi, big, largest)
	}
	t.Logf("%d solved, %d infeasible; %d problems with ≥3 clusters; %d clusters of ≥4 tracks, largest %d; %d tracks in all",
		solved, failed, multi, big, largest, tracksTotal)
}

// A NaN distance is reported as such even when an earlier cluster is
// infeasible, as a solve over the whole matrix does (it checks the entries
// before it solves anything).
func TestGNNReportsANaNDistanceBeforeAnInfeasibleCluster(t *testing.T) {
	dets := []state.Detection{
		{Z: mat.NewVecDense(1, []float64{0})},
		{Z: mat.NewVecDense(1, []float64{1})},
	}
	tracks := []*state.Track{{ID: "a"}, {ID: "b"}, {ID: "c"}}
	f := fixedHypothesiser{byTrack: map[*state.Track][]candidateHyp{
		// a and b can only have detection 0 and have no missed-detection option: infeasible.
		tracks[0]: {{0, 1}},
		tracks[1]: {{0, 2}},
		// c is a cluster of its own, with a NaN distance.
		tracks[2]: {{-1, 8}, {1, math.NaN()}},
	}}
	gnn, _ := NewGNN(f)
	_, err := gnn.Associate(tracks, dets, time.Time{})
	_, want := refGNN(f, tracks, dets, time.Time{})
	if err == nil || want == nil || err.Error() != want.Error() {
		t.Fatalf("got %v, one big solve gives %v", err, want)
	}
	if errors.Is(err, assign.ErrInfeasible) {
		t.Fatalf("reported the infeasible cluster, not the NaN: %v", err)
	}
}

// BenchmarkGNNAssignment times the assignment alone (the hypotheses are
// prepared) for n tracks whose candidates are a few neighbouring detections,
// so they form many small clusters: the cluster-by-cluster GNN against the plain
// version that solves one matrix over everything.
func BenchmarkGNNAssignment(b *testing.B) {
	for _, n := range []int{100, 300, 1000} {
		rng := rand.New(rand.NewPCG(uint64(n), 9))
		dets := make([]state.Detection, n)
		for i := range dets {
			dets[i] = state.Detection{Z: mat.NewVecDense(1, []float64{float64(i)})}
		}
		f := fixedHypothesiser{byTrack: map[*state.Track][]candidateHyp{}}
		tracks := make([]*state.Track, n)
		for i := range tracks {
			tracks[i] = &state.Track{ID: fmt.Sprint(i)}
			hs := []candidateHyp{{-1, 20}}
			// A detection near the track's own: one per track, and sometimes a
			// neighbour, which joins the two tracks into a cluster.
			hs = append(hs, candidateHyp{i, 1 + 5*rng.Float64()})
			if rng.IntN(4) == 0 && i+1 < n {
				hs = append(hs, candidateHyp{i + 1, 1 + 5*rng.Float64()})
			}
			slices.SortStableFunc(hs, func(a, c candidateHyp) int { return cmp.Compare(a.dist, c.dist) })
			f.byTrack[tracks[i]] = hs
		}
		gnn, _ := NewGNN(f)
		b.Run(fmt.Sprintf("clusters/%dtracks", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := gnn.Associate(tracks, dets, time.Time{}); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("one-matrix/%dtracks", n), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, err := refGNN(f, tracks, dets, time.Time{}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
