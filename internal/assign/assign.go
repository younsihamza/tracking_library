// Package assign solves the linear assignment problem: pair rows with columns
// at minimum total cost. It is the engine behind global-nearest-neighbour
// association and the OSPA/GOSPA metrics.
package assign

import (
	"errors"
	"math"
)

// ErrInfeasible is returned when no complete assignment avoids the forbidden
// (infinite-cost) pairs.
var ErrInfeasible = errors.New("assign: no feasible assignment")

// Solve finds the assignment of minimum total cost for a rectangular cost
// matrix, the same contract as SciPy's linear_sum_assignment: every row is
// paired with a distinct column if there are at least as many columns as rows;
// otherwise every column is paired with a distinct row. Entries equal to +Inf
// are forbidden pairs.
//
// It returns, for each row, the column assigned to it, or −1 for a row left
// unassigned (which happens only when there are more rows than columns), and
// the total cost. It returns ErrInfeasible if forbidden pairs make a complete
// assignment impossible, and an error for NaN or negative-infinite entries or
// ragged input. The matrix is not modified.
//
// This is the shortest-augmenting-path form of the Hungarian algorithm,
// O(n²m) for n ≤ m. When several assignments tie for the optimum, which one
// is returned is deterministic but arbitrary.
func Solve(cost [][]float64) (assignment []int, total float64, err error) {
	n := len(cost)
	if n == 0 {
		return nil, 0, nil
	}
	m := len(cost[0])
	for _, row := range cost {
		if len(row) != m {
			return nil, 0, errors.New("assign: ragged cost matrix")
		}
		for _, c := range row {
			if math.IsNaN(c) || math.IsInf(c, -1) {
				return nil, 0, errors.New("assign: cost entries must not be NaN or −Inf")
			}
		}
	}
	if m == 0 {
		out := make([]int, n)
		for i := range out {
			out[i] = -1
		}
		return out, 0, nil
	}

	if n <= m {
		cols, err := solveWide(cost, n, m)
		if err != nil {
			return nil, 0, err
		}
		return cols, sum(cost, cols), nil
	}

	// More rows than columns: solve the transpose, then map back.
	t := make([][]float64, m)
	for j := range t {
		t[j] = make([]float64, n)
		for i := 0; i < n; i++ {
			t[j][i] = cost[i][j]
		}
	}
	rowOfCol, err := solveWide(t, m, n)
	if err != nil {
		return nil, 0, err
	}
	out := make([]int, n)
	for i := range out {
		out[i] = -1
	}
	for j, i := range rowOfCol {
		out[i] = j
	}
	return out, sum(cost, out), nil
}

func sum(cost [][]float64, cols []int) float64 {
	var s float64
	for i, j := range cols {
		if j >= 0 {
			s += cost[i][j]
		}
	}
	return s
}

// solveWide assigns each of the n rows of an n×m matrix (n ≤ m) a distinct
// column. It uses Jonker–Volgenant-style potentials and shortest augmenting
// paths; infinite entries simply never offer a path.
func solveWide(a [][]float64, n, m int) ([]int, error) {
	inf := math.Inf(1)
	u := make([]float64, n+1)
	v := make([]float64, m+1)
	p := make([]int, m+1)   // p[j] = row matched to column j (1-based), 0 = free
	way := make([]int, m+1) // way[j] = previous column on the augmenting path
	minv := make([]float64, m+1)
	used := make([]bool, m+1)

	for i := 1; i <= n; i++ {
		p[0] = i
		j0 := 0
		for j := range minv { // reset for this row; one allocation serves every row
			minv[j] = inf
			used[j] = false
		}
		for {
			used[j0] = true
			i0 := p[j0]
			delta, j1 := inf, -1
			for j := 1; j <= m; j++ {
				if used[j] {
					continue
				}
				if cur := a[i0-1][j-1] - u[i0] - v[j]; cur < minv[j] {
					minv[j], way[j] = cur, j0
				}
				if minv[j] < delta {
					delta, j1 = minv[j], j
				}
			}
			if j1 < 0 || math.IsInf(delta, 1) {
				return nil, ErrInfeasible
			}
			for j := 0; j <= m; j++ {
				if used[j] {
					u[p[j]] += delta
					v[j] -= delta
				} else {
					minv[j] -= delta
				}
			}
			j0 = j1
			if p[j0] == 0 {
				break
			}
		}
		for j0 != 0 {
			j1 := way[j0]
			p[j0] = p[j1]
			j0 = j1
		}
	}
	cols := make([]int, n)
	for j := 1; j <= m; j++ {
		if p[j] != 0 {
			cols[p[j]-1] = j - 1
		}
	}
	return cols, nil
}
