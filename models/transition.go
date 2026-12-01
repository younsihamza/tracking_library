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
// continuous white-noise Q, both written by closures over dt in seconds into a
// caller-supplied row-major n×n slice (n is at most 3), so that evaluating the
// model allocates nothing but its result.
type polyModel struct {
	name string
	n    int
	q    float64
	f    func(dt float64, dst []float64) // F, row-major n×n
	qm   func(dt float64, dst []float64) // Q before scaling by q, row-major n×n
}

// maxPoly is the largest n of a polyModel, the size of its scratch arrays.
const maxPoly = 3

func (m *polyModel) NDim() int { return m.n }

// applyAt writes the first m.n components of F(dt)·x[off:off+n] into dst.
func (m *polyModel) applyAt(dst []float64, x mat.Vector, off int, dt float64) {
	var f [maxPoly * maxPoly]float64
	var xs [maxPoly]float64
	m.f(dt, f[:m.n*m.n])
	for c := 0; c < m.n; c++ {
		xs[c] = x.AtVec(off + c)
	}
	for r := 0; r < m.n; r++ {
		var sum float64
		for c := 0; c < m.n; c++ {
			sum += f[r*m.n+c] * xs[c]
		}
		dst[r] = sum
	}
}

func (m *polyModel) Function(x mat.Vector, dt time.Duration) *mat.VecDense {
	checkDim(m.name, x, m.n)
	out := mat.NewVecDense(m.n, nil)
	m.applyAt(out.RawVector().Data, x, 0, dt.Seconds())
	return out
}

func (m *polyModel) Jacobian(x mat.Vector, dt time.Duration) mat.Matrix {
	out := mat.NewDense(m.n, m.n, nil)
	m.f(dt.Seconds(), out.RawMatrix().Data)
	return out
}

func (m *polyModel) Covar(dt time.Duration) mat.Symmetric {
	out := mat.NewSymDense(m.n, nil)
	d := out.RawSymmetric().Data
	m.qm(dt.Seconds(), d)
	for i := range d {
		d[i] *= m.q
	}
	return out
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
		f: func(dt float64, d []float64) {
			d[0], d[1], d[2], d[3] = 1, dt, 0, 1
		},
		qm: func(dt float64, d []float64) {
			dt2, dt3 := dt*dt, dt*dt*dt
			d[0], d[1], d[2], d[3] = dt3/3, dt2/2, dt2/2, dt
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
		f: func(dt float64, d []float64) {
			copy(d, []float64{
				1, dt, dt * dt / 2,
				0, 1, dt,
				0, 0, 1,
			})
		},
		qm: func(dt float64, d []float64) {
			dt2, dt3, dt4, dt5 := dt*dt, dt*dt*dt, dt*dt*dt*dt, dt*dt*dt*dt*dt
			copy(d, []float64{
				dt5 / 20, dt4 / 8, dt3 / 6,
				dt4 / 8, dt3 / 3, dt2 / 2,
				dt3 / 6, dt2 / 2, dt,
			})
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
		f:  func(dt float64, d []float64) { d[0] = 1 },
		qm: func(dt float64, d []float64) { d[0] = dt },
	}, nil
}

// combined stacks independent models block-diagonally.
type combined struct {
	models  []TransitionModel
	offsets []int // start index of each model's block
	n       int
	// polys is set when every block is a polyModel, which are evaluated
	// directly into the result, with no intermediate vectors or matrices.
	polys []*polyModel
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
	c.polys = make([]*polyModel, len(models))
	for i, m := range models {
		p, ok := m.(*polyModel)
		if !ok {
			c.polys = nil
			break
		}
		c.polys[i] = p
	}
	return c, nil
}

func (c *combined) NDim() int { return c.n }

func (c *combined) Function(x mat.Vector, dt time.Duration) *mat.VecDense {
	checkDim("combined", x, c.n)
	out := mat.NewVecDense(c.n, nil)
	if c.polys != nil {
		data, secs := out.RawVector().Data, dt.Seconds()
		for i, p := range c.polys {
			p.applyAt(data[c.offsets[i]:], x, c.offsets[i], secs)
		}
		return out
	}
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
	if c.polys != nil {
		data, secs := out.RawMatrix().Data, dt.Seconds()
		var f [maxPoly * maxPoly]float64
		for i, p := range c.polys {
			p.f(secs, f[:p.n*p.n])
			for r := 0; r < p.n; r++ {
				copy(data[(c.offsets[i]+r)*c.n+c.offsets[i]:], f[r*p.n:(r+1)*p.n])
			}
		}
		return out
	}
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
	if c.polys != nil {
		secs := dt.Seconds()
		var q [maxPoly * maxPoly]float64
		for i, p := range c.polys {
			p.qm(secs, q[:p.n*p.n])
			for r := 0; r < p.n; r++ {
				for col := r; col < p.n; col++ {
					out.SetSym(c.offsets[i]+r, c.offsets[i]+col, q[r*p.n+col]*p.q)
				}
			}
		}
		return out
	}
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
