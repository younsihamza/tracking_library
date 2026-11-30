package models

import (
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"
)

func sec(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

func mustT(t *testing.T) func(TransitionModel, error) TransitionModel {
	return func(m TransitionModel, err error) TransitionModel {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
}

func matClose(t *testing.T, name string, got mat.Matrix, want []float64) {
	t.Helper()
	r, c := got.Dims()
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			if g, w := got.At(i, j), want[i*c+j]; math.Abs(g-w) > 1e-12 {
				t.Errorf("%s[%d][%d] = %v, want %v", name, i, j, g, w)
			}
		}
	}
}

func TestTransitionMatrices(t *testing.T) {
	must := mustT(t)
	const q = 0.5
	cases := []struct {
		name  string
		model TransitionModel
		dt    float64
		f, qm []float64
	}{
		{"cv dt=2", must(NewConstantVelocity(q)), 2,
			[]float64{1, 2, 0, 1},
			[]float64{q * 8.0 / 3, q * 2, q * 2, q * 2}},
		{"cv dt=0", must(NewConstantVelocity(q)), 0,
			[]float64{1, 0, 0, 1},
			[]float64{0, 0, 0, 0}},
		{"ca dt=2", must(NewConstantAcceleration(q)), 2,
			[]float64{1, 2, 2, 0, 1, 2, 0, 0, 1},
			[]float64{q * 32.0 / 20, q * 16.0 / 8, q * 8.0 / 6,
				q * 16.0 / 8, q * 8.0 / 3, q * 4.0 / 2,
				q * 8.0 / 6, q * 4.0 / 2, q * 2}},
		{"rw dt=3", must(NewRandomWalk(q)), 3, []float64{1}, []float64{q * 3}},
		{"rw dt=0", must(NewRandomWalk(q)), 0, []float64{1}, []float64{0}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := mat.NewVecDense(tc.model.NDim(), nil)
			matClose(t, "F", tc.model.Jacobian(x, sec(tc.dt)), tc.f)
			matClose(t, "Q", tc.model.Covar(sec(tc.dt)), tc.qm)
		})
	}
}

func TestFunctionMatchesJacobian(t *testing.T) {
	cv1, _ := NewConstantVelocity(0.1)
	cv2, _ := NewConstantVelocity(0.1)
	m, err := NewCombined(cv1, cv2)
	if err != nil {
		t.Fatal(err)
	}
	x := mat.NewVecDense(4, []float64{1, 2, 3, 4})
	got := m.Function(x, sec(2))
	want := []float64{1 + 2*2, 2, 3 + 4*2, 4} // interleaved [x, vx, y, vy]
	for i, w := range want {
		if got.AtVec(i) != w {
			t.Errorf("Function[%d] = %v, want %v", i, got.AtVec(i), w)
		}
	}
	var viaF mat.VecDense
	viaF.MulVec(m.Jacobian(x, sec(2)), x)
	if !mat.EqualApprox(&viaF, got, 1e-12) {
		t.Errorf("F·x = %v, Function = %v", mat.Formatted(&viaF), mat.Formatted(got))
	}
}

func TestCombinedIsBlockDiagonal(t *testing.T) {
	cv, _ := NewConstantVelocity(1)
	ca, _ := NewConstantAcceleration(1)
	m, err := NewCombined(cv, ca)
	if err != nil {
		t.Fatal(err)
	}
	if m.NDim() != 5 {
		t.Fatalf("NDim = %d, want 5", m.NDim())
	}
	q := m.Covar(sec(1))
	for i := 0; i < 5; i++ {
		for j := 0; j < 5; j++ {
			cross := (i < 2) != (j < 2)
			if cross && q.At(i, j) != 0 {
				t.Errorf("Q[%d][%d] = %v, want 0 (off-block)", i, j, q.At(i, j))
			}
		}
	}
	if q.At(2, 2) != 1.0/20 {
		t.Errorf("CA block Q[2][2] = %v, want 1/20", q.At(2, 2))
	}
}

func TestTransitionConstructorErrors(t *testing.T) {
	for _, q := range []float64{-1, math.NaN(), math.Inf(1)} {
		if _, err := NewConstantVelocity(q); err == nil {
			t.Errorf("NewConstantVelocity(%v): want error", q)
		}
		if _, err := NewConstantAcceleration(q); err == nil {
			t.Errorf("NewConstantAcceleration(%v): want error", q)
		}
		if _, err := NewRandomWalk(q); err == nil {
			t.Errorf("NewRandomWalk(%v): want error", q)
		}
	}
	if _, err := NewCombined(); err == nil {
		t.Error("NewCombined(): want error")
	}
	if _, err := NewCombined(nil); err == nil {
		t.Error("NewCombined(nil): want error")
	}
}

func TestLinearGaussian(t *testing.T) {
	r := mat.NewSymDense(2, []float64{4, 0, 0, 9})
	m, err := NewLinearGaussian(4, []int{0, 2}, r)
	if err != nil {
		t.Fatal(err)
	}
	if m.NDimState() != 4 || m.NDimMeas() != 2 {
		t.Fatalf("dims = %d,%d", m.NDimState(), m.NDimMeas())
	}
	x := mat.NewVecDense(4, []float64{1, 2, 3, 4})
	z := m.Function(x)
	if z.AtVec(0) != 1 || z.AtVec(1) != 3 {
		t.Errorf("Function = %v, want [1 3]", mat.Formatted(z))
	}
	matClose(t, "H", m.Jacobian(x), []float64{1, 0, 0, 0, 0, 0, 1, 0})
	matClose(t, "R", m.Covar(), []float64{4, 0, 0, 9})
	res := m.Residual(mat.NewVecDense(2, []float64{5, 5}), z)
	if res.AtVec(0) != 4 || res.AtVec(1) != 2 {
		t.Errorf("Residual = %v, want [4 2]", mat.Formatted(res))
	}

	// The model must not alias the caller's noise matrix or its own R.
	r.SetSym(0, 0, 100)
	m.Covar().(*mat.SymDense).SetSym(1, 1, 100)
	matClose(t, "R after mutation", m.Covar(), []float64{4, 0, 0, 9})
}

func TestLinearGaussianConstructorErrors(t *testing.T) {
	r2 := mat.NewSymDense(2, []float64{1, 0, 0, 1})
	notPD := mat.NewSymDense(2, []float64{1, 2, 2, 1})
	cases := []struct {
		name    string
		n       int
		mapping []int
		noise   mat.Symmetric
	}{
		{"zero state dim", 0, []int{0}, r2},
		{"empty mapping", 4, nil, r2},
		{"index out of range", 4, []int{0, 4}, r2},
		{"negative index", 4, []int{-1, 0}, r2},
		{"repeated index", 4, []int{1, 1}, r2},
		{"noise size mismatch", 4, []int{0, 2, 3}, r2},
		{"noise not PD", 4, []int{0, 2}, notPD},
		{"nil noise", 4, []int{0, 2}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewLinearGaussian(tc.n, tc.mapping, tc.noise); err == nil {
				t.Error("want error")
			}
		})
	}
}
