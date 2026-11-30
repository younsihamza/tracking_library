package mht

import (
	"math"
	"math/rand/v2"
	"testing"
)

// randomTrees builds a cluster of trees whose histories span the scans
// 1..window. Each tree's first history is all misses, so a feasible choice
// always exists, as the associator guarantees in practice.
func randomTrees(rng *rand.Rand, nTrees, window, nDets int) []*tree {
	ts := make([]*tree, nTrees)
	for i := range ts {
		tr := &tree{}
		nLeaves := 1 + rng.IntN(8)
		for li := 0; li < nLeaves; li++ {
			l := leaf{logW: rng.NormFloat64() * 3}
			for s := 1; s <= window; s++ {
				d := -1
				if li > 0 && rng.Float64() < 0.6 {
					d = rng.IntN(nDets)
				}
				l.hist = append(l.hist, entry{scan: s, det: d})
			}
			tr.leaves = append(tr.leaves, l)
		}
		ts[i] = tr
	}
	return ts
}

func usesOf(l leaf) []usage {
	var u []usage
	for _, e := range l.hist {
		if e.det >= 0 {
			u = append(u, usage{e.scan, e.det})
		}
	}
	return u
}

func feasiblePick(ts []*tree, cl, pick []int) bool {
	used := map[usage]bool{}
	for k, ti := range cl {
		for _, u := range usesOf(ts[ti].leaves[pick[k]]) {
			if used[u] {
				return false
			}
			used[u] = true
		}
	}
	return true
}

func costOf(ts []*tree, cl, pick []int) float64 {
	var c float64
	for k, ti := range cl {
		c += -ts[ti].leaves[pick[k]].logW
	}
	return c
}

func bruteForce(ts []*tree, cl []int) float64 {
	best := math.Inf(1)
	pick := make([]int, len(cl))
	var rec func(k int)
	rec = func(k int) {
		if k == len(cl) {
			if feasiblePick(ts, cl, pick) {
				best = math.Min(best, costOf(ts, cl, pick))
			}
			return
		}
		for li := range ts[cl[k]].leaves {
			pick[k] = li
			rec(k + 1)
		}
	}
	rec(0)
	return best
}

func all(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = i
	}
	return out
}

func TestBranchAndBoundIsExact(t *testing.T) {
	rng := rand.New(rand.NewPCG(31, 32))
	var improved int
	for trial := 0; trial < 3000; trial++ {
		ts := randomTrees(rng, 1+rng.IntN(5), 1+rng.IntN(3), 1+rng.IntN(4))
		cl := all(len(ts))
		start := make([]int, len(cl)) // every tree's all-miss history
		pick, _, exhausted := branchAndBound(ts, cl, start, 1<<30)
		if exhausted {
			t.Fatal("budget exhausted")
		}
		if !feasiblePick(ts, cl, pick) {
			t.Fatalf("trial %d: infeasible choice %v", trial, pick)
		}
		got, want := costOf(ts, cl, pick), bruteForce(ts, cl)
		if math.Abs(got-want) > 1e-9 {
			t.Fatalf("trial %d: cost %v, brute force %v", trial, got, want)
		}
		if got < costOf(ts, cl, start)-1e-12 {
			improved++
		}
	}
	t.Logf("3000 random clusters solved to the brute-force optimum (%d improved on the all-miss start)", improved)
}

// A single-scan cluster solved as a 2D assignment must reach the same optimum.
func TestSolve2DIsExact(t *testing.T) {
	rng := rand.New(rand.NewPCG(33, 34))
	for trial := 0; trial < 3000; trial++ {
		const scan = 7
		ts := randomTrees(rng, 1+rng.IntN(6), 1, 1+rng.IntN(5))
		for _, tr := range ts {
			for li := range tr.leaves {
				tr.leaves[li].hist[0].scan = scan
			}
		}
		cl := all(len(ts))
		pick := solve2D(ts, cl, scan)
		if pick == nil {
			t.Fatalf("trial %d: no solution", trial)
		}
		if !feasiblePick(ts, cl, pick) {
			t.Fatalf("trial %d: infeasible choice", trial)
		}
		if got, want := costOf(ts, cl, pick), bruteForce(ts, cl); math.Abs(got-want) > 1e-9 {
			t.Fatalf("trial %d: cost %v, brute force %v", trial, got, want)
		}
	}
}

// Solving each cluster separately must give the global optimum.
func TestClustersAreIndependent(t *testing.T) {
	rng := rand.New(rand.NewPCG(35, 36))
	for trial := 0; trial < 1000; trial++ {
		ts := randomTrees(rng, 2+rng.IntN(4), 2, 6) // many detections: clusters split often
		var sum float64
		covered := map[int]bool{}
		for _, cl := range clusterTrees(ts) {
			sum += bruteForce(ts, cl)
			for _, ti := range cl {
				if covered[ti] {
					t.Fatalf("trial %d: tree %d in two clusters", trial, ti)
				}
				covered[ti] = true
			}
		}
		if len(covered) != len(ts) {
			t.Fatalf("trial %d: clusters cover %d of %d trees", trial, len(covered), len(ts))
		}
		if want := bruteForce(ts, all(len(ts))); math.Abs(sum-want) > 1e-9 {
			t.Fatalf("trial %d: per-cluster optimum %v, global %v", trial, sum, want)
		}
	}
}

func TestBranchAndBoundBudget(t *testing.T) {
	rng := rand.New(rand.NewPCG(37, 38))
	ts := randomTrees(rng, 5, 3, 3)
	cl := all(len(ts))
	start := make([]int, len(cl))
	pick, nodes, exhausted := branchAndBound(ts, cl, start, 2)
	if !exhausted || nodes < 2 {
		t.Fatalf("budget of 2 nodes not reported as exhausted (%d nodes)", nodes)
	}
	if !feasiblePick(ts, cl, pick) {
		t.Fatal("the fallback choice is infeasible")
	}
	if costOf(ts, cl, pick) > costOf(ts, cl, start)+1e-12 {
		t.Fatal("the fallback is worse than the starting solution")
	}
}
