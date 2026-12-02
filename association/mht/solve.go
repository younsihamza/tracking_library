package mht

import (
	"math"
	"sort"

	"github.com/younsihamza/tracking_library/internal/assign"
	"github.com/younsihamza/tracking_library/logging"
)

// usage identifies a detection of a scan within the window.
type usage struct{ scan, det int }

// choose picks one history per tree so that no detection is used twice within
// the window and the total cost (−log weight) is least. It sets tree.chosen.
//
// Trees that share no detection are independent, so each cluster is solved on
// its own. The search starts from a solution that is always feasible: every
// tree's previously chosen history, extended by a missed detection.
func (a *Associator) choose(ts []*tree) error {
	incumbent := make([]int, len(ts))
	for i, tr := range ts {
		incumbent[i] = -1
		for li, l := range tr.leaves {
			if l.parent == tr.chosen && l.det == nil {
				incumbent[i] = li
				break
			}
		}
		if incumbent[i] < 0 {
			panic("mht: the chosen history has no missed-detection child")
		}
	}
	for _, cl := range clusterTrees(ts) {
		a.stats.Clusters++
		if len(cl) > a.stats.LargestCluster {
			a.stats.LargestCluster = len(cl)
		}
		var pick []int
		if a.singleScan(ts, cl) {
			pick = solve2D(ts, cl, a.scan)
		}
		if pick == nil {
			start := make([]int, len(cl))
			for k, ti := range cl {
				start[k] = incumbent[ti]
			}
			var exhausted bool
			var nodes int
			pick, nodes, exhausted = branchAndBound(ts, cl, start, a.cfg.MaxSearchNodes)
			a.stats.SearchNodes += nodes
			if exhausted {
				a.stats.BudgetExhausted++
				a.log.Log(logging.Warn, "search budget exhausted, using the best solution found",
					"scan", a.scan, "cluster", len(cl), "nodes", nodes, "budget", a.cfg.MaxSearchNodes)
			}
		}
		for k, ti := range cl {
			ts[ti].chosen = pick[k]
		}
	}
	return nil
}

// clusterTrees groups trees connected through a shared detection anywhere in
// their histories, each group in ascending tree order.
func clusterTrees(ts []*tree) [][]int {
	parent := make([]int, len(ts))
	for i := range parent {
		parent[i] = i
	}
	find := func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	owner := map[usage]int{}
	for i, tr := range ts {
		for _, l := range tr.leaves {
			for _, e := range l.hist {
				if e.det < 0 {
					continue
				}
				u := usage{e.scan, e.det}
				if o, ok := owner[u]; ok {
					if a, b := find(o), find(i); a != b {
						if a < b {
							parent[b] = a
						} else {
							parent[a] = b
						}
					}
				} else {
					owner[u] = i
				}
			}
		}
	}
	byRoot := map[int][]int{}
	var roots []int
	for i := range ts {
		r := find(i)
		if _, ok := byRoot[r]; !ok {
			roots = append(roots, r)
		}
		byRoot[r] = append(byRoot[r], i)
	}
	out := make([][]int, len(roots))
	for k, r := range roots {
		out[k] = byRoot[r]
	}
	return out
}

// singleScan reports whether the cluster's histories use detections only in
// the current scan, which makes its problem a 2D assignment.
func (a *Associator) singleScan(ts []*tree, cl []int) bool {
	for _, ti := range cl {
		for _, l := range ts[ti].leaves {
			for _, e := range l.hist {
				if e.det >= 0 && e.scan != a.scan {
					return false
				}
			}
		}
	}
	return true
}

// solve2D solves a single-scan cluster as a 2D assignment, as Stone Soup's MFA
// does for each scan: rows are trees, columns the current detections plus one
// missed-detection column per tree; a cell holds the cheapest history of that
// tree with that outcome. It returns nil if the assignment fails, so the
// caller can fall back to branch and bound.
func solve2D(ts []*tree, cl []int, scan int) []int {
	col := map[int]int{} // detection index → column
	var detsUsed []int
	for _, ti := range cl {
		for _, l := range ts[ti].leaves {
			if d := lastDet(l, scan); d >= 0 {
				if _, ok := col[d]; !ok {
					col[d] = len(detsUsed)
					detsUsed = append(detsUsed, d)
				}
			}
		}
	}
	nd := len(detsUsed)
	cost := make([][]float64, len(cl))
	best := make([][]int, len(cl)) // leaf index per cell
	for k, ti := range cl {
		cost[k] = make([]float64, nd+len(cl))
		best[k] = make([]int, nd+len(cl))
		for j := range cost[k] {
			cost[k][j], best[k][j] = math.Inf(1), -1
		}
		for li, l := range ts[ti].leaves {
			j := nd + k // this tree's missed-detection column
			if d := lastDet(l, scan); d >= 0 {
				j = col[d]
			}
			if c := -l.logW; c < cost[k][j] {
				cost[k][j], best[k][j] = c, li
			}
		}
	}
	a, _, err := assign.Solve(cost)
	if err != nil {
		return nil
	}
	pick := make([]int, len(cl))
	for k, j := range a {
		pick[k] = best[k][j]
	}
	return pick
}

// lastDet is the detection the history took at scan, −1 for a miss (or if it
// has no entry for scan).
func lastDet(l leaf, scan int) int {
	if n := len(l.hist); n > 0 && l.hist[n-1].scan == scan {
		return l.hist[n-1].det
	}
	return -1
}

// branchAndBound finds the cheapest choice of one history per tree of the
// cluster with no detection used twice. start must be feasible; it is the
// first incumbent. The bound adds each remaining tree's cheapest history,
// ignoring conflicts. It returns the choice (indices into each tree's leaves),
// the nodes visited, and whether the node budget ran out (in which case the
// choice is the best found, not necessarily optimal).
func branchAndBound(ts []*tree, cl []int, start []int, budget int) (pick []int, nodes int, exhausted bool) {
	n := len(cl)
	// Search trees with fewer histories first, and each tree's histories
	// cheapest first.
	order := make([]int, n)
	for k := range order {
		order[k] = k
	}
	sort.SliceStable(order, func(x, y int) bool {
		return len(ts[cl[order[x]]].leaves) < len(ts[cl[order[y]]].leaves)
	})
	type option struct {
		leaf int
		cost float64
		uses []int // compact ids of the detections the history uses
	}
	ids := map[usage]int{}
	opts := make([][]option, n)
	minCost := make([]float64, n)
	for p, k := range order {
		tr := ts[cl[k]]
		for li, l := range tr.leaves {
			o := option{leaf: li, cost: -l.logW}
			for _, e := range l.hist {
				if e.det >= 0 {
					u := usage{e.scan, e.det}
					id, ok := ids[u]
					if !ok {
						id = len(ids)
						ids[u] = id
					}
					o.uses = append(o.uses, id)
				}
			}
			opts[p] = append(opts[p], o)
		}
		sort.SliceStable(opts[p], func(x, y int) bool { return opts[p][x].cost < opts[p][y].cost })
		minCost[p] = opts[p][0].cost
	}
	suffix := make([]float64, n+1)
	for p := n - 1; p >= 0; p-- {
		suffix[p] = suffix[p+1] + minCost[p]
	}

	best := append([]int(nil), start...)
	var bestCost float64
	for k, ti := range cl {
		bestCost += -ts[ti].leaves[start[k]].logW
	}

	cur := make([]int, n) // by search position
	used := make([]bool, len(ids))
	var walk func(p int, cost float64)
	walk = func(p int, cost float64) {
		if exhausted {
			return
		}
		nodes++
		if nodes > budget {
			exhausted = true
			return
		}
		if p == n {
			if cost < bestCost {
				bestCost = cost
				for q, k := range order {
					best[k] = opts[q][cur[q]].leaf
				}
			}
			return
		}
		for oi, o := range opts[p] {
			if cost+o.cost+suffix[p+1] >= bestCost {
				break // options are sorted, so no later one can do better
			}
			clash := false
			for _, u := range o.uses {
				if used[u] {
					clash = true
					break
				}
			}
			if clash {
				continue
			}
			for _, u := range o.uses {
				used[u] = true
			}
			cur[p] = oi
			walk(p+1, cost+o.cost)
			for _, u := range o.uses {
				used[u] = false
			}
		}
	}
	walk(0, 0)
	return best, nodes, exhausted
}

func sortByWeight(idx []int, leaves []leaf) {
	sort.SliceStable(idx, func(x, y int) bool { return leaves[idx[x]].logW > leaves[idx[y]].logW })
}
