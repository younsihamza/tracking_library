package assign

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
	"testing"
)

// allAssignments enumerates every complete assignment under Solve's contract
// (every row assigned when rows ≤ columns, every column otherwise) that avoids
// forbidden pairs, and returns them with their costs.
func allAssignments(cost [][]float64) []Solution {
	n := len(cost)
	m := len(cost[0])
	var out []Solution
	a := make([]int, n)
	for i := range a {
		a[i] = -1
	}
	usedCol := make([]bool, m)
	need := min(n, m) // assigned pairs in a complete assignment
	var rec func(i, assigned int, total float64)
	rec = func(i, assigned int, total float64) {
		if i == n {
			if assigned == need {
				out = append(out, Solution{Assignment: append([]int(nil), a...), Cost: total})
			}
			return
		}
		// Leave row i unassigned only when there are more rows than columns.
		if n > m && n-i-1 >= need-assigned {
			rec(i+1, assigned, total)
		}
		for j := 0; j < m; j++ {
			if usedCol[j] || math.IsInf(cost[i][j], 1) {
				continue
			}
			usedCol[j], a[i] = true, j
			rec(i+1, assigned+1, total+cost[i][j])
			usedCol[j], a[i] = false, -1
		}
	}
	rec(0, 0, 0)
	sort.SliceStable(out, func(x, y int) bool { return out[x].Cost < out[y].Cost })
	return out
}

func key(a []int) string { return fmt.Sprint(a) }

func TestKBestMatchesBruteForce(t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 22))
	var cases, withForbidden, rect, exhausted int
	for trial := 0; trial < 3000; trial++ {
		n, m := 1+rng.IntN(5), 1+rng.IntN(5)
		cost := make([][]float64, n)
		forbidP := []float64{0, 0.2, 0.5}[rng.IntN(3)]
		for i := range cost {
			cost[i] = make([]float64, m)
			for j := range cost[i] {
				if rng.Float64() < forbidP {
					cost[i][j] = math.Inf(1)
				} else if rng.Float64() < 0.3 {
					cost[i][j] = float64(rng.IntN(4)) // integer costs make ties common
				} else {
					cost[i][j] = rng.Float64()*10 - 3 // negative costs are allowed
				}
			}
		}
		all := allAssignments(cost)
		k := 1 + rng.IntN(30)
		got, err := KBest(cost, k)
		if err != nil {
			t.Fatalf("trial %d: %v", trial, err)
		}
		want := min(k, len(all))
		if len(got) != want {
			t.Fatalf("trial %d (%d×%d): %d solutions, want %d of %d feasible", trial, n, m, len(got), want, len(all))
		}
		seen := map[string]bool{}
		for r, s := range got {
			if math.Abs(s.Cost-all[r].Cost) > 1e-9 {
				t.Fatalf("trial %d: solution %d costs %v, the %d-th cheapest costs %v", trial, r, s.Cost, r+1, all[r].Cost)
			}
			// The assignment is valid, distinct, and its cost is what it says.
			var total float64
			usedCol := map[int]bool{}
			assigned := 0
			for i, j := range s.Assignment {
				if j < 0 {
					continue
				}
				if usedCol[j] || math.IsInf(cost[i][j], 1) {
					t.Fatalf("trial %d: solution %d is invalid: %v", trial, r, s.Assignment)
				}
				usedCol[j] = true
				assigned++
				total += cost[i][j]
			}
			if assigned != min(n, m) || len(s.Assignment) != n {
				t.Fatalf("trial %d: solution %d is incomplete: %v", trial, r, s.Assignment)
			}
			if math.Abs(total-s.Cost) > 1e-9 {
				t.Fatalf("trial %d: solution %d reports cost %v, its pairs sum to %v", trial, r, s.Cost, total)
			}
			if seen[key(s.Assignment)] {
				t.Fatalf("trial %d: solution %d repeats %v", trial, r, s.Assignment)
			}
			seen[key(s.Assignment)] = true
		}
		cases++
		if forbidP > 0 {
			withForbidden++
		}
		if n != m {
			rect++
		}
		if k > len(all) {
			exhausted++
		}
	}
	t.Logf("%d random problems agree with brute-force enumeration (%d rectangular, %d with forbidden pairs, %d asking for more solutions than exist)",
		cases, rect, withForbidden, exhausted)
}

func TestKBestFirstIsSolve(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 5))
	for trial := 0; trial < 300; trial++ {
		n, m := 1+rng.IntN(8), 1+rng.IntN(8)
		cost := make([][]float64, n)
		for i := range cost {
			cost[i] = make([]float64, m)
			for j := range cost[i] {
				cost[i][j] = rng.Float64()
			}
		}
		_, want, err := Solve(cost)
		if err != nil {
			t.Fatal(err)
		}
		got, err := KBest(cost, 1)
		if err != nil || len(got) != 1 || math.Abs(got[0].Cost-want) > 1e-12 {
			t.Fatalf("trial %d: KBest(1) = %v, %v; Solve cost %v", trial, got, err, want)
		}
	}
}

func TestKBestEdgeCases(t *testing.T) {
	inf := math.Inf(1)
	if got, err := KBest([][]float64{{inf, inf}, {inf, inf}}, 3); err != nil || len(got) != 0 {
		t.Errorf("all forbidden: %v, %v; want no solutions and no error", got, err)
	}
	if got, err := KBest([][]float64{{4}}, 5); err != nil || len(got) != 1 || got[0].Cost != 4 {
		t.Errorf("1×1: %v, %v", got, err)
	}
	if got, err := KBest([][]float64{{1, 2}}, 0); err != nil || got != nil {
		t.Errorf("k = 0: %v, %v", got, err)
	}
	if _, err := KBest([][]float64{{1, 2}}, -1); err == nil {
		t.Error("negative k accepted")
	}
	if _, err := KBest([][]float64{{1, 2}, {3}}, 2); err == nil {
		t.Error("ragged matrix accepted")
	}
	if _, err := KBest([][]float64{{math.NaN()}}, 2); err == nil || errors.Is(err, ErrInfeasible) {
		t.Errorf("NaN entry: %v", err)
	}
	// 3×3 identity-like: 6 permutations, the identity costs 0.
	c := [][]float64{{0, 1, 1}, {1, 0, 1}, {1, 1, 0}}
	got, _ := KBest(c, 10)
	if len(got) != 6 || got[0].Cost != 0 || key(got[0].Assignment) != key([]int{0, 1, 2}) {
		t.Errorf("permutations: %v", got)
	}
	// Input must not be modified.
	if c[0][0] != 0 || c[1][2] != 1 {
		t.Error("cost matrix modified")
	}
}

func BenchmarkKBest(b *testing.B) {
	b.ReportAllocs()
	rng := rand.New(rand.NewPCG(1, 1))
	for _, n := range []int{5, 10, 20} {
		cost := make([][]float64, n)
		for i := range cost {
			cost[i] = make([]float64, 2*n)
			for j := range cost[i] {
				cost[i][j] = rng.Float64()
			}
		}
		b.Run(fmt.Sprintf("%dx%d_k10", n, 2*n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := KBest(cost, 10); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkSolve is the Hungarian solver on the shape GNN gives it: n tracks
// against m detections plus n "missed" columns, with most pairs forbidden.
func BenchmarkSolve(b *testing.B) {
	rng := rand.New(rand.NewPCG(2, 2))
	inf := math.Inf(1)
	for _, n := range []int{10, 100, 300} {
		m := 2 * n
		cost := make([][]float64, n)
		for i := range cost {
			cost[i] = make([]float64, m+n)
			for j := range cost[i] {
				cost[i][j] = inf
			}
			cost[i][m+i] = 10 // the track's own "missed" column
			for k := 0; k < 3; k++ {
				cost[i][rng.IntN(m)] = rng.Float64() * 9
			}
		}
		b.Run(fmt.Sprintf("%dx%d", n, m+n), func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, _, err := Solve(cost); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
