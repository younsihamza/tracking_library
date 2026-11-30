package models

import (
	"fmt"
	"math"
	"time"

	"gonum.org/v1/gonum/mat"
)

// knownTurnRate is a 2D constant-velocity model with a known, constant turn
// rate: the velocity vector rotates at ω rad/s and the position follows the
// circle that produces.
type knownTurnRate struct {
	qx, qy, omega float64
}

// NewKnownTurnRate returns Stone Soup's KnownTurnRate: a coordinated turn at the
// known rate omega (radians per second; positive is counter-clockwise, zero
// degenerates to constant velocity) with white-noise acceleration of diffusion
// coefficients qx and qy on the two axes. The state is [x, vx, y, vy], the same
// interleaved order as two constant-velocity axes, so it can be combined with
// them in an IMM, which switches between such models to follow a manoeuvring
// target.
//
// With θ = ω·dt the transition is
//
//	[ 1  sinθ/ω   0  −(1−cosθ)/ω ]
//	[ 0  cosθ     0  −sinθ       ]
//	[ 0  (1−cosθ)/ω 1  sinθ/ω    ]
//	[ 0  sinθ     0  cosθ        ]
//
// and the process noise is that of two constant-velocity axes. The model is
// linear in the state for a fixed ω, so its Jacobian is F.
func NewKnownTurnRate(qx, qy, omega float64) (TransitionModel, error) {
	if err := validateNoise("known turn rate (x)", qx); err != nil {
		return nil, err
	}
	if err := validateNoise("known turn rate (y)", qy); err != nil {
		return nil, err
	}
	if math.IsNaN(omega) || math.IsInf(omega, 0) {
		return nil, fmt.Errorf("models: turn rate must be finite, got %v", omega)
	}
	return &knownTurnRate{qx: qx, qy: qy, omega: omega}, nil
}

func (m *knownTurnRate) NDim() int { return 4 }

// terms returns sinθ/ω, (1−cosθ)/ω, sinθ and cosθ for a step of dt seconds,
// without dividing by a small ω: the first two are dt·sinc(θ) and
// dt·(1−cosθ)/θ, computed by their Taylor series when |θ| is small.
func (m *knownTurnRate) terms(dt float64) (sOverW, cmOverW, s, c float64) {
	theta := m.omega * dt
	s, c = math.Sin(theta), math.Cos(theta)
	if math.Abs(theta) < 1e-4 {
		t2 := theta * theta
		return dt * (1 - t2/6), dt * theta / 2 * (1 - t2/12), s, c
	}
	return s / m.omega, (1 - c) / m.omega, s, c
}

func (m *knownTurnRate) matrix(dt float64) *mat.Dense {
	sw, cw, s, c := m.terms(dt)
	return mat.NewDense(4, 4, []float64{
		1, sw, 0, -cw,
		0, c, 0, -s,
		0, cw, 1, sw,
		0, s, 0, c,
	})
}

func (m *knownTurnRate) Function(x mat.Vector, dt time.Duration) *mat.VecDense {
	checkDim("known turn rate", x, 4)
	var out mat.VecDense
	out.MulVec(m.matrix(dt.Seconds()), x)
	return &out
}

func (m *knownTurnRate) Jacobian(x mat.Vector, dt time.Duration) mat.Matrix {
	return m.matrix(dt.Seconds())
}

func (m *knownTurnRate) Covar(dt time.Duration) mat.Symmetric {
	d := dt.Seconds()
	d2, d3 := d*d, d*d*d
	q := mat.NewSymDense(4, nil)
	q.SetSym(0, 0, m.qx*d3/3)
	q.SetSym(0, 1, m.qx*d2/2)
	q.SetSym(1, 1, m.qx*d)
	q.SetSym(2, 2, m.qy*d3/3)
	q.SetSym(2, 3, m.qy*d2/2)
	q.SetSym(3, 3, m.qy*d)
	return q
}

var _ TransitionModel = (*knownTurnRate)(nil)
