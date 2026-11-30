package assign_test

import (
	"errors"
	"math"
	"testing"

	"github.com/younsihamza/tracking_library/internal/assign"
	"github.com/younsihamza/tracking_library/internal/fixtures"
)

// TestSolveMatchesSciPy compares Solve with SciPy's linear_sum_assignment on
// random rectangular matrices, some with forbidden entries. Totals must always
// agree. Where costs are continuous the optimum is unique, so the assignment
// must be identical too; integer-cost matrices have ties, so only their totals
// are compared. Infeasibility must be reported on exactly the same matrices.
func TestSolveMatchesSciPy(t *testing.T) {
	var file fixtures.AssignFile
	if err := fixtures.LoadPhase4("assign", &file); err != nil {
		t.Fatal(err)
	}
	var feasible, infeasible, exact int
	for ci, c := range file.Cases {
		cost := make([][]float64, len(c.Cost))
		for i, row := range c.Cost {
			cost[i] = make([]float64, len(row))
			for j, v := range row {
				if v == nil {
					cost[i][j] = math.Inf(1)
				} else {
					cost[i][j] = *v
				}
			}
		}
		got, total, err := assign.Solve(cost)
		if !c.Feasible {
			infeasible++
			if !errors.Is(err, assign.ErrInfeasible) {
				t.Errorf("case %d (%dx%d): SciPy says infeasible, got %v", ci, len(cost), len(cost[0]), err)
			}
			continue
		}
		feasible++
		if err != nil {
			t.Errorf("case %d (%dx%d): %v (SciPy found an assignment)", ci, len(cost), len(cost[0]), err)
			continue
		}
		if math.Abs(total-c.Total) > 1e-9*(1+math.Abs(c.Total)) {
			t.Errorf("case %d (%dx%d): total %.12g, SciPy %.12g", ci, len(cost), len(cost[0]), total, c.Total)
		}
		if !c.Ties {
			exact++
			for i := range got {
				if got[i] != c.Assignment[i] {
					t.Errorf("case %d (%dx%d): row %d → column %d, SciPy chose %d", ci, len(cost), len(cost[0]), i, got[i], c.Assignment[i])
					break
				}
			}
		}
	}
	t.Logf("%d feasible matrices agree with SciPy %s (%d compared assignment by assignment), %d infeasible ones reported infeasible",
		feasible, file.SciPyVer, exact, infeasible)
}
