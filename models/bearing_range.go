package models

import (
	"errors"
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
)

// BearingRange measures a 2D Cartesian position from a sensor at a known
// location as [bearing, range] (bearing first, as in Stone Soup's
// CartesianToBearingRange):
//
//	z = [atan2(y − sy, x − sx), hypot(x − sx, y − sy)] + v,  v ~ N(0, R)
//
// Bearing is in radians, wrapped to [−π, π), and measured from the +x axis.
type BearingRange struct {
	ndimState int
	mapping   [2]int
	offset    [2]float64
	r         *mat.SymDense
}

var (
	_ MeasurementModel   = (*BearingRange)(nil)
	_ AngularMeasurement = (*BearingRange)(nil)
)

// NewBearingRange returns a bearing-range model. mapping holds the state
// indices of the x and y position (for the interleaved state [x, vx, y, vy]
// that is {0, 2}); sensor is the sensor position (sx, sy) in the same frame
// (Stone Soup's translation_offset). noise is the 2×2 covariance of
// [bearing (rad²), range (m²)] and must be symmetric positive definite. Sensor
// rotation is not supported.
func NewBearingRange(ndimState int, mapping [2]int, sensor [2]float64, noise mat.Symmetric) (*BearingRange, error) {
	if ndimState < 2 {
		return nil, fmt.Errorf("models: bearing-range needs a state of at least 2 dimensions, got %d", ndimState)
	}
	for _, idx := range mapping {
		if idx < 0 || idx >= ndimState {
			return nil, fmt.Errorf("models: mapping index %d out of range [0,%d)", idx, ndimState)
		}
	}
	if mapping[0] == mapping[1] {
		return nil, errors.New("models: mapping x and y indices must differ")
	}
	for _, v := range sensor {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, errors.New("models: sensor position must be finite")
		}
	}
	if noise == nil || noise.SymmetricDim() != 2 {
		return nil, errors.New("models: noise covariance must be 2×2")
	}
	r := mathutil.CopySym(noise)
	var chol mat.Cholesky
	if !chol.Factorize(r) {
		return nil, errors.New("models: noise covariance is not positive definite")
	}
	return &BearingRange{ndimState: ndimState, mapping: mapping, offset: sensor, r: r}, nil
}

// NDimState implements MeasurementModel.
func (m *BearingRange) NDimState() int { return m.ndimState }

// NDimMeas implements MeasurementModel.
func (m *BearingRange) NDimMeas() int { return 2 }

// AngleIndices implements AngularMeasurement: the bearing, index 0.
func (m *BearingRange) AngleIndices() []int { return []int{0} }

func (m *BearingRange) delta(x mat.Vector) (dx, dy float64) {
	checkDim("bearing-range", x, m.ndimState)
	return x.AtVec(m.mapping[0]) - m.offset[0], x.AtVec(m.mapping[1]) - m.offset[1]
}

// Function implements MeasurementModel, returning [bearing, range].
func (m *BearingRange) Function(x mat.Vector) *mat.VecDense {
	dx, dy := m.delta(x)
	return mat.NewVecDense(2, []float64{
		mathutil.WrapAngle(math.Atan2(dy, dx)),
		math.Hypot(dx, dy),
	})
}

// Jacobian implements MeasurementModel with the analytic derivative:
//
//	∂θ/∂x = −dy/r²   ∂θ/∂y = dx/r²
//	∂r/∂x =  dx/r    ∂r/∂y = dy/r
//
// All other columns are zero. At zero range (the target on top of the sensor)
// the derivative is undefined and the entries are NaN; filters report that as
// an error instead of producing a silently wrong estimate.
//
// Stone Soup instead differentiates numerically (forward differences with a
// step of about 1e8 ulp), so the two agree to roughly 1e-8 relative, not to
// machine precision.
func (m *BearingRange) Jacobian(x mat.Vector) mat.Matrix {
	dx, dy := m.delta(x)
	r2 := dx*dx + dy*dy
	r := math.Sqrt(r2)
	h := mat.NewDense(2, m.ndimState, nil)
	if r == 0 {
		h.Set(0, m.mapping[0], math.NaN())
		h.Set(0, m.mapping[1], math.NaN())
		h.Set(1, m.mapping[0], math.NaN())
		h.Set(1, m.mapping[1], math.NaN())
		return h
	}
	h.Set(0, m.mapping[0], -dy/r2)
	h.Set(0, m.mapping[1], dx/r2)
	h.Set(1, m.mapping[0], dx/r)
	h.Set(1, m.mapping[1], dy/r)
	return h
}

// Covar implements MeasurementModel. The result is a copy.
func (m *BearingRange) Covar() mat.Symmetric { return mathutil.CopySym(m.r) }

// Residual implements MeasurementModel: z − zPred with the bearing difference
// wrapped to [−π, π).
func (m *BearingRange) Residual(z, zPred mat.Vector) *mat.VecDense {
	return mat.NewVecDense(2, []float64{
		mathutil.WrapAngle(z.AtVec(0) - zPred.AtVec(0)),
		z.AtVec(1) - zPred.AtVec(1),
	})
}

var _ Invertible = (*BearingRange)(nil)

// Mapping implements Invertible: the state indices of x and y.
func (m *BearingRange) Mapping() []int { return []int{m.mapping[0], m.mapping[1]} }

// InverseFunction implements Invertible: the Cartesian position that would give
// the measurement [bearing, range], offset by the sensor position, with every
// other state component zero.
func (m *BearingRange) InverseFunction(z mat.Vector) *mat.VecDense {
	if z.Len() != 2 {
		panic(fmt.Sprintf("models: bearing-range inverse expects a measurement of length 2, got %d", z.Len()))
	}
	bearing, rng := z.AtVec(0), z.AtVec(1)
	out := mat.NewVecDense(m.ndimState, nil)
	out.SetVec(m.mapping[0], m.offset[0]+rng*math.Cos(bearing))
	out.SetVec(m.mapping[1], m.offset[1]+rng*math.Sin(bearing))
	return out
}
