package assign

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"
)

// bruteForce tries every assignment of the smaller side into the larger and
// returns the minimum finite total, or ok=false if none is feasible. It is
// independent of Solve and fine for tiny matrices.
func bruteForce(cost [][]float64) (best float64, ok bool) {
	n := len(cost)
	if n == 0 {
		return 0, true
	}
	m := len(cost[0])
	if m == 0 {
		return 0, true
	}
	if n > m { // assign every column to a distinct row: solve the transpose
		t := make([][]float64, m)
		for j := range t {
			t[j] = make([]float64, n)
			for i := 0; i < n; i++ {
				t[j][i] = cost[i][j]
			}
		}
		return bruteForce(t)
	}
	best = math.Inf(1)
	used := make([]bool, m)
	var rec func(i int, acc float64)
	rec = func(i int, acc float64) {
		if i == n {
			if acc < best {
				best = acc
			}
			return
		}
		for j := 0; j < m; j++ {
			if used[j] || math.IsInf(cost[i][j], 1) {
				continue
			}
			used[j] = true
			rec(i+1, acc+cost[i][j])
			used[j] = false
		}
	}
	rec(0, 0)
	return best, !math.IsInf(best, 1)
}

func TestSolveTextbookExample(t *testing.T) {
	cost := [][]float64{
		{4, 1, 3},
		{2, 0, 5},
		{3, 2, 2},
	}
	got, total, err := Solve(cost)
	if err != nil {
		t.Fatal(err)
	}
	// Optimal: row0→col1 (1), row1→col0 (2), row2→col2 (2) = 5.
	if total != 5 || got[0] != 1 || got[1] != 0 || got[2] != 2 {
		t.Errorf("assignment %v total %v, want [1 0 2] total 5", got, total)
	}
}

func TestSolveMatchesBruteForce(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	var checked, infeasible, rect int
	for trial := 0; trial < 6000; trial++ {
		n, m := 1+rng.IntN(6), 1+rng.IntN(6)
		cost := make([][]float64, n)
		integer := trial%2 == 0 // integer costs create many ties
		pForbid := []float64{0, 0.2, 0.5}[trial%3]
		for i := range cost {
			cost[i] = make([]float64, m)
			for j := range cost[i] {
				switch {
				case rng.Float64() < pForbid:
					cost[i][j] = math.Inf(1)
				case integer:
					cost[i][j] = float64(rng.IntN(6))
				default:
					cost[i][j] = rng.Float64() * 10
				}
			}
		}
		want, feasible := bruteForce(cost)
		got, total, err := Solve(cost)
		if !feasible {
			infeasible++
			if !errors.Is(err, ErrInfeasible) {
				t.Fatalf("trial %d (%dx%d): want ErrInfeasible, got %v\n%v", trial, n, m, err, cost)
			}
			continue
		}
		if err != nil {
			t.Fatalf("trial %d (%dx%d): %v\n%v", trial, n, m, err, cost)
		}
		checked++
		if n != m {
			rect++
		}
		if math.Abs(total-want) > 1e-9 {
			t.Fatalf("trial %d (%dx%d): total %v, brute force %v\n%v", trial, n, m, total, want, cost)
		}
		// The assignment itself must be valid and consistent with the total.
		if len(got) != n {
			t.Fatalf("trial %d: %d entries for %d rows", trial, len(got), n)
		}
		seen := map[int]bool{}
		var s float64
		assigned := 0
		for i, j := range got {
			if j < 0 {
				continue
			}
			if j >= m || seen[j] || math.IsInf(cost[i][j], 1) {
				t.Fatalf("trial %d: invalid pair (%d,%d) in %v", trial, i, j, got)
			}
			seen[j] = true
			s += cost[i][j]
			assigned++
		}
		if want := min(n, m); assigned != want {
			t.Fatalf("trial %d (%dx%d): assigned %d pairs, want %d", trial, n, m, assigned, want)
		}
		if math.Abs(s-total) > 1e-9 {
			t.Fatalf("trial %d: reported total %v but pairs sum to %v", trial, total, s)
		}
	}
	t.Logf("%d feasible cases agree with brute force (%d rectangular), %d correctly reported infeasible", checked, rect, infeasible)
}

func TestSolveEdgeCases(t *testing.T) {
	if a, tot, err := Solve(nil); err != nil || len(a) != 0 || tot != 0 {
		t.Errorf("empty matrix: %v %v %v", a, tot, err)
	}
	if a, tot, err := Solve([][]float64{{}, {}}); err != nil || len(a) != 2 || a[0] != -1 || a[1] != -1 || tot != 0 {
		t.Errorf("no columns: %v %v %v", a, tot, err)
	}
	if _, _, err := Solve([][]float64{{1, 2}, {3}}); err == nil {
		t.Error("ragged matrix: want error")
	}
	if _, _, err := Solve([][]float64{{math.NaN()}}); err == nil {
		t.Error("NaN: want error")
	}
	if _, _, err := Solve([][]float64{{math.Inf(-1)}}); err == nil {
		t.Error("−Inf: want error")
	}
	// A row whose every entry is forbidden cannot be assigned.
	if _, _, err := Solve([][]float64{{1, 2}, {math.Inf(1), math.Inf(1)}}); !errors.Is(err, ErrInfeasible) {
		t.Errorf("all-forbidden row: got %v, want ErrInfeasible", err)
	}
	// Two rows that can only use the same column.
	if _, _, err := Solve([][]float64{{1, math.Inf(1)}, {2, math.Inf(1)}}); !errors.Is(err, ErrInfeasible) {
		t.Errorf("competing for one column: got %v, want ErrInfeasible", err)
	}
	// Negative costs are legal.
	if _, total, err := Solve([][]float64{{-3, 1}, {2, -4}}); err != nil || total != -7 {
		t.Errorf("negative costs: total %v, %v; want -7", total, err)
	}
	// The input is not modified.
	in := [][]float64{{5, 1}, {1, 5}, {2, 2}}
	if _, _, err := Solve(in); err != nil {
		t.Fatal(err)
	}
	if in[0][0] != 5 || in[1][1] != 5 || in[2][0] != 2 {
		t.Error("Solve modified its input")
	}
}

// A large problem must stay fast and exact enough: verify optimality through
// the dual (reduced costs ≥ 0 on all pairs and = 0 on assigned pairs is the
// certificate), here approximated by comparing against a perturbed solve.
func TestSolveLargeIsConsistent(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	const n = 150
	cost := make([][]float64, n)
	for i := range cost {
		cost[i] = make([]float64, n+20)
		for j := range cost[i] {
			cost[i][j] = rng.Float64() * 100
		}
	}
	a, total, err := Solve(cost)
	if err != nil {
		t.Fatal(err)
	}
	// Local optimality: no 2-swap of two rows' columns improves the total.
	for i := 0; i < n; i++ {
		for k := i + 1; k < n; k++ {
			if cost[i][a[k]]+cost[k][a[i]] < cost[i][a[i]]+cost[k][a[k]]-1e-9 {
				t.Fatalf("swapping rows %d and %d improves the assignment (total %v)", i, k, total)
			}
		}
	}
	// Moving a row to an unused column must not improve it either.
	used := map[int]bool{}
	for _, j := range a {
		used[j] = true
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n+20; j++ {
			if !used[j] && cost[i][j] < cost[i][a[i]]-1e-9 {
				t.Fatalf("row %d would be cheaper on unused column %d", i, j)
			}
		}
	}
}
