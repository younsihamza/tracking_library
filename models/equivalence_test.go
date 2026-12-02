package models

import (
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"
)

// The transition models are evaluated straight into their results, without
// building the intermediate matrices and vectors they used to. These tests keep
// a copy of the plain construction (the code as it was) and require the same
// numbers to the last bit.

type refPoly struct {
	n  int
	q  float64
	f  func(dt float64) []float64
	qm func(dt float64) []float64
}

func (m *refPoly) NDim() int { return m.n }
func (m *refPoly) Function(x mat.Vector, dt time.Duration) *mat.VecDense {
	var out mat.VecDense
	out.MulVec(mat.NewDense(m.n, m.n, m.f(dt.Seconds())), x)
	return &out
}
func (m *refPoly) Jacobian(x mat.Vector, dt time.Duration) mat.Matrix {
	return mat.NewDense(m.n, m.n, m.f(dt.Seconds()))
}
func (m *refPoly) Covar(dt time.Duration) mat.Symmetric {
	d := m.qm(dt.Seconds())
	for i := range d {
		d[i] *= m.q
	}
	return mat.NewSymDense(m.n, d)
}

func refCV(q float64) *refPoly {
	return &refPoly{n: 2, q: q,
		f: func(dt float64) []float64 { return []float64{1, dt, 0, 1} },
		qm: func(dt float64) []float64 {
			dt2, dt3 := dt*dt, dt*dt*dt
			return []float64{dt3 / 3, dt2 / 2, dt2 / 2, dt}
		}}
}

func refCA(q float64) *refPoly {
	return &refPoly{n: 3, q: q,
		f: func(dt float64) []float64 { return []float64{1, dt, dt * dt / 2, 0, 1, dt, 0, 0, 1} },
		qm: func(dt float64) []float64 {
			dt2, dt3, dt4, dt5 := dt*dt, dt*dt*dt, dt*dt*dt*dt, dt*dt*dt*dt*dt
			return []float64{dt5 / 20, dt4 / 8, dt3 / 6, dt4 / 8, dt3 / 3, dt2 / 2, dt3 / 6, dt2 / 2, dt}
		}}
}

func refRW(q float64) *refPoly {
	return &refPoly{n: 1, q: q,
		f:  func(dt float64) []float64 { return []float64{1} },
		qm: func(dt float64) []float64 { return []float64{dt} }}
}

// refCombined is the generic block-diagonal construction.
type refCombined struct {
	models  []TransitionModel
	offsets []int
	n       int
}

func newRefCombined(ms ...TransitionModel) *refCombined {
	c := &refCombined{models: ms}
	for _, m := range ms {
		c.offsets = append(c.offsets, c.n)
		c.n += m.NDim()
	}
	return c
}

func (c *refCombined) NDim() int { return c.n }
func (c *refCombined) Function(x mat.Vector, dt time.Duration) *mat.VecDense {
	out := mat.NewVecDense(c.n, nil)
	for i, m := range c.models {
		sub := mat.NewVecDense(m.NDim(), nil)
		for k := 0; k < m.NDim(); k++ {
			sub.SetVec(k, x.AtVec(c.offsets[i]+k))
		}
		y := m.Function(sub, dt)
		for k := 0; k < m.NDim(); k++ {
			out.SetVec(c.offsets[i]+k, y.AtVec(k))
		}
	}
	return out
}
func (c *refCombined) Jacobian(x mat.Vector, dt time.Duration) mat.Matrix {
	out := mat.NewDense(c.n, c.n, nil)
	for i, m := range c.models {
		sub := mat.NewVecDense(m.NDim(), nil)
		j := m.Jacobian(sub, dt)
		for r := 0; r < m.NDim(); r++ {
			for col := 0; col < m.NDim(); col++ {
				out.Set(c.offsets[i]+r, c.offsets[i]+col, j.At(r, col))
			}
		}
	}
	return out
}
func (c *refCombined) Covar(dt time.Duration) mat.Symmetric {
	out := mat.NewSymDense(c.n, nil)
	for i, m := range c.models {
		q := m.Covar(dt)
		for r := 0; r < m.NDim(); r++ {
			for col := r; col < m.NDim(); col++ {
				out.SetSym(c.offsets[i]+r, c.offsets[i]+col, q.At(r, col))
			}
		}
	}
	return out
}

func bitsEqual(a, b mat.Matrix) (bool, int, int) {
	ar, ac := a.Dims()
	br, bc := b.Dims()
	if ar != br || ac != bc {
		return false, -1, -1
	}
	for i := 0; i < ar; i++ {
		for j := 0; j < ac; j++ {
			if math.Float64bits(a.At(i, j)) != math.Float64bits(b.At(i, j)) {
				return false, i, j
			}
		}
	}
	return true, 0, 0
}

func TestTransitionModelsMatchThePlainConstructionExactly(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 8))
	cv, _ := NewConstantVelocity(0.37)
	ca, _ := NewConstantAcceleration(0.012)
	rw, _ := NewRandomWalk(1.9)
	cases := []struct {
		name string
		got  TransitionModel
		want TransitionModel
	}{
		{"cv", cv, refCV(0.37)},
		{"ca", ca, refCA(0.012)},
		{"rw", rw, refRW(1.9)},
	}
	mk := func(ms ...TransitionModel) TransitionModel { c, _ := NewCombined(ms...); return c }
	cases = append(cases,
		struct {
			name      string
			got, want TransitionModel
		}{"cv+cv", mk(cv, cv), newRefCombined(refCV(0.37), refCV(0.37))},
		struct {
			name      string
			got, want TransitionModel
		}{"cv+ca+rw", mk(cv, ca, rw), newRefCombined(refCV(0.37), refCA(0.012), refRW(1.9))},
		struct {
			name      string
			got, want TransitionModel
		}{"ca+ca+ca", mk(ca, ca, ca), newRefCombined(refCA(0.012), refCA(0.012), refCA(0.012))},
	)
	dts := []time.Duration{0, time.Nanosecond, time.Millisecond, 333 * time.Millisecond, time.Second, 7 * time.Second, -2 * time.Second, 3 * time.Hour}
	for _, c := range cases {
		n := c.got.NDim()
		for _, dt := range dts {
			for trial := 0; trial < 200; trial++ {
				x := mat.NewVecDense(n, nil)
				for i := 0; i < n; i++ {
					x.SetVec(i, rng.NormFloat64()*math.Pow(10, rng.Float64()*8-3))
				}
				if ok, i, _ := bitsEqual(c.got.Function(x, dt), c.want.Function(x, dt)); !ok {
					t.Fatalf("%s Function(dt=%v) differs at %d: %v vs %v", c.name, dt, i, c.got.Function(x, dt), c.want.Function(x, dt))
				}
			}
			x := mat.NewVecDense(n, nil)
			if ok, i, j := bitsEqual(c.got.Jacobian(x, dt), c.want.Jacobian(x, dt)); !ok {
				t.Fatalf("%s Jacobian(dt=%v) differs at (%d,%d)", c.name, dt, i, j)
			}
			if ok, i, j := bitsEqual(c.got.Covar(dt), c.want.Covar(dt)); !ok {
				t.Fatalf("%s Covar(dt=%v) differs at (%d,%d)", c.name, dt, i, j)
			}
		}
	}
}

// Every call returns a matrix of its own: callers may modify it.
func TestTransitionModelResultsAreNotShared(t *testing.T) {
	cv, _ := NewConstantVelocity(0.1)
	m, _ := NewCombined(cv, cv)
	x := mat.NewVecDense(4, []float64{1, 2, 3, 4})
	j1 := m.Jacobian(x, time.Second).(*mat.Dense)
	j1.Set(0, 0, 99)
	if m.Jacobian(x, time.Second).At(0, 0) != 1 {
		t.Error("Jacobian results share storage")
	}
	f1 := m.Function(x, time.Second)
	f1.SetVec(0, -1)
	if m.Function(x, time.Second).AtVec(0) != 3 {
		t.Error("Function results share storage")
	}
	if x.AtVec(0) != 1 {
		t.Error("Function modified its input")
	}
}
