package models

import (
	"errors"
	"fmt"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"
)

func validateNoise(name string, q float64) error {
	if math.IsNaN(q) || math.IsInf(q, 0) || q < 0 {
		return fmt.Errorf("models: %s noise diffusion coefficient must be finite and >= 0, got %v", name, q)
	}
	return nil
}

func checkDim(name string, x mat.Vector, n int) {
	if x.Len() != n {
		panic(fmt.Sprintf("models: %s expects state of length %d, got %d", name, n, x.Len()))
	}
}

// polyModel is a single-axis linear model with a polynomial F and a
// continuous white-noise Q, both built from closures over dt in seconds.
type polyModel struct {
	name string
	n    int
	q    float64
	f    func(dt float64) []float64 // row-major n×n
	qm   func(dt float64) []float64 // row-major n×n, unscaled by q
}

func (m *polyModel) NDim() int { return m.n }

func (m *polyModel) Function(x mat.Vector, dt time.Duration) *mat.VecDense {
	checkDim(m.name, x, m.n)
	var out mat.VecDense
	out.MulVec(mat.NewDense(m.n, m.n, m.f(dt.Seconds())), x)
	return &out
}

func (m *polyModel) Jacobian(x mat.Vector, dt time.Duration) mat.Matrix {
	return mat.NewDense(m.n, m.n, m.f(dt.Seconds()))
}

func (m *polyModel) Covar(dt time.Duration) mat.Symmetric {
	d := m.qm(dt.Seconds())
	for i := range d {
		d[i] *= m.q
	}
	return mat.NewSymDense(m.n, d)
}

// NewConstantVelocity returns a one-axis constant-velocity model with state
// [position, velocity] and continuous white-noise acceleration of diffusion
// coefficient q (Stone Soup's ConstantVelocity). Combine axes with NewCombined:
// two of them give the interleaved state [x, vx, y, vy].
func NewConstantVelocity(q float64) (TransitionModel, error) {
	if err := validateNoise("constant velocity", q); err != nil {
		return nil, err
	}
	return &polyModel{
		name: "constant velocity", n: 2, q: q,
		f: func(dt float64) []float64 {
			return []float64{1, dt, 0, 1}
		},
		qm: func(dt float64) []float64 {
			dt2, dt3 := dt*dt, dt*dt*dt
			return []float64{dt3 / 3, dt2 / 2, dt2 / 2, dt}
		},
	}, nil
}

// NewConstantAcceleration returns a one-axis constant-acceleration model with
// state [position, velocity, acceleration] and white-noise jerk of diffusion
// coefficient q (Stone Soup's ConstantAcceleration).
func NewConstantAcceleration(q float64) (TransitionModel, error) {
	if err := validateNoise("constant acceleration", q); err != nil {
		return nil, err
	}
	return &polyModel{
		name: "constant acceleration", n: 3, q: q,
		f: func(dt float64) []float64 {
			return []float64{
				1, dt, dt * dt / 2,
				0, 1, dt,
				0, 0, 1,
			}
		},
		qm: func(dt float64) []float64 {
			dt2, dt3, dt4, dt5 := dt*dt, dt*dt*dt, dt*dt*dt*dt, dt*dt*dt*dt*dt
			return []float64{
				dt5 / 20, dt4 / 8, dt3 / 6,
				dt4 / 8, dt3 / 3, dt2 / 2,
				dt3 / 6, dt2 / 2, dt,
			}
		},
	}, nil
}

// NewRandomWalk returns a one-axis random-walk model with state [position]
// and Q = q·dt (Stone Soup's RandomWalk).
func NewRandomWalk(q float64) (TransitionModel, error) {
	if err := validateNoise("random walk", q); err != nil {
		return nil, err
	}
	return &polyModel{
		name: "random walk", n: 1, q: q,
		f:  func(dt float64) []float64 { return []float64{1} },
		qm: func(dt float64) []float64 { return []float64{dt} },
	}, nil
}

// combined stacks independent models block-diagonally.
type combined struct {
	models  []TransitionModel
	offsets []int // start index of each model's block
	n       int
}

// NewCombined stacks models block-diagonally in state, F and Q. The state
// ordering follows the argument order, so two constant-velocity models give
// [x, vx, y, vy].
func NewCombined(models ...TransitionModel) (TransitionModel, error) {
	if len(models) == 0 {
		return nil, errors.New("models: NewCombined needs at least one model")
	}
	c := &combined{models: append([]TransitionModel(nil), models...)}
	for i, m := range models {
		if m == nil {
			return nil, fmt.Errorf("models: NewCombined model %d is nil", i)
		}
		c.offsets = append(c.offsets, c.n)
		c.n += m.NDim()
	}
	return c, nil
}

func (c *combined) NDim() int { return c.n }

func (c *combined) Function(x mat.Vector, dt time.Duration) *mat.VecDense {
	checkDim("combined", x, c.n)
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

func (c *combined) Jacobian(x mat.Vector, dt time.Duration) mat.Matrix {
	checkDim("combined", x, c.n)
	out := mat.NewDense(c.n, c.n, nil)
	for i, m := range c.models {
		sub := mat.NewVecDense(m.NDim(), nil)
		for k := 0; k < m.NDim(); k++ {
			sub.SetVec(k, x.AtVec(c.offsets[i]+k))
		}
		j := m.Jacobian(sub, dt)
		for r := 0; r < m.NDim(); r++ {
			for col := 0; col < m.NDim(); col++ {
				out.Set(c.offsets[i]+r, c.offsets[i]+col, j.At(r, col))
			}
		}
	}
	return out
}

func (c *combined) Covar(dt time.Duration) mat.Symmetric {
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
