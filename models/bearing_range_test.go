package models

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/mat"
)

// bearingVar is the variance of a 0.5° bearing measurement.
const bearingVar = (0.5 * math.Pi / 180) * (0.5 * math.Pi / 180)

func newBR(t *testing.T, sensor [2]float64) *BearingRange {
	t.Helper()
	m, err := NewBearingRange(4, [2]int{0, 2}, sensor,
		mat.NewSymDense(2, []float64{bearingVar, 0, 0, 1}))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestBearingRangeFunction(t *testing.T) {
	cases := []struct {
		name         string
		sensor       [2]float64
		x, y         float64
		bearing, rng float64
	}{
		{"+x axis", [2]float64{0, 0}, 3, 0, 0, 3},
		{"+y axis", [2]float64{0, 0}, 0, 2, math.Pi / 2, 2},
		{"-y axis", [2]float64{0, 0}, 0, -2, -math.Pi / 2, 2},
		{"3-4-5", [2]float64{0, 0}, 3, 4, math.Atan2(4, 3), 5},
		{"third quadrant", [2]float64{0, 0}, -1, -1, -3 * math.Pi / 4, math.Sqrt2},
		{"-x axis is -π (range [−π, π))", [2]float64{0, 0}, -5, 0, -math.Pi, 5},
		{"offset sensor", [2]float64{10, 20}, 13, 24, math.Atan2(4, 3), 5},
		{"offset puts target behind sensor", [2]float64{10, 0}, 7, 0, -math.Pi, 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			z := newBR(t, tc.sensor).Function(mat.NewVecDense(4, []float64{tc.x, 99, tc.y, -99}))
			if math.Abs(z.AtVec(0)-tc.bearing) > 1e-12 || math.Abs(z.AtVec(1)-tc.rng) > 1e-12 {
				t.Errorf("got [bearing %v, range %v], want [%v, %v]", z.AtVec(0), z.AtVec(1), tc.bearing, tc.rng)
			}
		})
	}
}

// Velocities and other non-position state must not influence the measurement.
func TestBearingRangeIgnoresVelocity(t *testing.T) {
	m := newBR(t, [2]float64{1, 1})
	a := m.Function(mat.NewVecDense(4, []float64{5, 0, 7, 0}))
	b := m.Function(mat.NewVecDense(4, []float64{5, 100, 7, -50}))
	if !mat.Equal(a, b) {
		t.Errorf("measurement depends on velocity: %v vs %v", mat.Formatted(a), mat.Formatted(b))
	}
}

// The analytic Jacobian must agree with central differences everywhere,
// including near the ±π branch cut where a naive derivative of a wrapped angle
// would blow up.
func TestBearingRangeJacobianMatchesFiniteDifferences(t *testing.T) {
	m := newBR(t, [2]float64{2, -3})
	points := [][]float64{
		{50, 1, 50, 1}, {-40, 0, 10, -2}, {-40, 0, 1e-9, 0}, {-40, 0, -1e-9, 0},
		{0, 0, 100, 0}, {2.5, 0, -3.5, 0}, {1e3, 0, -1e3, 0}, {-7, 3, -7, 3},
	}
	for _, p := range points {
		x := mat.NewVecDense(4, p)
		got := m.Jacobian(x)
		const eps = 1e-6
		for j := 0; j < 4; j++ {
			xp, xm := mat.VecDenseCopyOf(x), mat.VecDenseCopyOf(x)
			xp.SetVec(j, x.AtVec(j)+eps)
			xm.SetVec(j, x.AtVec(j)-eps)
			zp, zm := m.Function(xp), m.Function(xm)
			// Difference through Residual so the branch cut cancels.
			d := m.Residual(zp, zm)
			for i := 0; i < 2; i++ {
				want := d.AtVec(i) / (2 * eps)
				// The finite difference is limited by round-off in z, about
				// ulp(z)/eps, plus a small truncation term; the analytic value
				// is exact. Scale the tolerance to that, not to a loose
				// absolute figure (the entries are as small as ~1e-2).
				ulp := math.Nextafter(math.Abs(zp.AtVec(i)), math.Inf(1)) - math.Abs(zp.AtVec(i))
				tol := 8*ulp/eps + 1e-7*math.Abs(want) + 1e-10
				if g := got.At(i, j); math.Abs(g-want) > tol {
					t.Errorf("x=%v J[%d][%d] = %.12g, finite difference %.12g (tol %.2g)", p, i, j, g, want, tol)
				}
			}
		}
	}
}

func TestBearingRangeJacobianAtZeroRangeIsNaN(t *testing.T) {
	m := newBR(t, [2]float64{3, 4})
	j := m.Jacobian(mat.NewVecDense(4, []float64{3, 1, 4, 1}))
	if !math.IsNaN(j.At(0, 0)) || !math.IsNaN(j.At(1, 2)) {
		t.Errorf("want NaN at zero range, got %v", mat.Formatted(j))
	}
}

func TestBearingRangeResidualWraps(t *testing.T) {
	m := newBR(t, [2]float64{0, 0})
	// Measured just past +π (as -π+0.1) vs predicted just below +π.
	r := m.Residual(mat.NewVecDense(2, []float64{-math.Pi + 0.1, 10}), mat.NewVecDense(2, []float64{math.Pi - 0.1, 9}))
	if math.Abs(r.AtVec(0)-0.2) > 1e-12 {
		t.Errorf("bearing residual = %v, want 0.2 (not %v)", r.AtVec(0), -2*math.Pi+0.2)
	}
	if r.AtVec(1) != 1 {
		t.Errorf("range residual = %v, want 1", r.AtVec(1))
	}
	if got := m.AngleIndices(); len(got) != 1 || got[0] != 0 {
		t.Errorf("AngleIndices = %v, want [0]", got)
	}
}

func TestBearingRangeCovarIsACopy(t *testing.T) {
	m := newBR(t, [2]float64{0, 0})
	m.Covar().(*mat.SymDense).SetSym(1, 1, 999)
	if m.Covar().At(1, 1) != 1 {
		t.Error("Covar aliases internal state")
	}
}

func TestBearingRangeConstructorErrors(t *testing.T) {
	ok := mat.NewSymDense(2, []float64{1, 0, 0, 1})
	cases := []struct {
		name    string
		n       int
		mapping [2]int
		sensor  [2]float64
		noise   mat.Symmetric
	}{
		{"state too small", 1, [2]int{0, 0}, [2]float64{}, ok},
		{"index out of range", 4, [2]int{0, 4}, [2]float64{}, ok},
		{"negative index", 4, [2]int{-1, 2}, [2]float64{}, ok},
		{"same index", 4, [2]int{1, 1}, [2]float64{}, ok},
		{"NaN sensor", 4, [2]int{0, 2}, [2]float64{math.NaN(), 0}, ok},
		{"wrong noise size", 4, [2]int{0, 2}, [2]float64{}, mat.NewSymDense(3, nil)},
		{"noise not PD", 4, [2]int{0, 2}, [2]float64{}, mat.NewSymDense(2, []float64{1, 2, 2, 1})},
		{"nil noise", 4, [2]int{0, 2}, [2]float64{}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewBearingRange(tc.n, tc.mapping, tc.sensor, tc.noise); err == nil {
				t.Error("want error")
			}
		})
	}
}

// The inverse must undo the forward model, including with a sensor offset and
// bearings on either side of the ±π cut.
func TestInverseUndoesFunction(t *testing.T) {
	br := newBR(t, [2]float64{10, -20})
	lin, err := NewLinearGaussian(4, []int{2, 0}, mat.NewSymDense(2, []float64{1, 0, 0, 1}))
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range [][]float64{{50, 7, 60, 7}, {-40, 1, -19, 1}, {-30, 0, -20.01, 0}, {10, 0, -80, 0}} {
		state := mat.NewVecDense(4, x)
		for name, m := range map[string]Invertible{"bearing-range": br, "linear": lin} {
			inv := m.InverseFunction(m.Function(state))
			for _, idx := range m.Mapping() {
				if d := math.Abs(inv.AtVec(idx) - state.AtVec(idx)); d > 1e-10 {
					t.Errorf("%s x=%v: inverse[%d] = %v, want %v", name, x, idx, inv.AtVec(idx), state.AtVec(idx))
				}
			}
		}
	}
	// Unobserved components are zero.
	inv := br.InverseFunction(br.Function(mat.NewVecDense(4, []float64{5, 9, 6, 9})))
	if inv.AtVec(1) != 0 || inv.AtVec(3) != 0 {
		t.Errorf("unobserved components not zero: %v", mat.Formatted(inv))
	}
}
