package models

import (
	"errors"
	"fmt"

	"gonum.org/v1/gonum/mat"
)

// LinearGaussian measures a subset of the state with additive Gaussian noise:
// z = H x + v, v ~ N(0, R), where H selects the state indices in mapping.
type LinearGaussian struct {
	ndimState int
	mapping   []int
	r         *mat.SymDense
}

// NewLinearGaussian returns a model measuring the state components listed in
// mapping. For the interleaved 2D state [x, vx, y, vy], mapping {0, 2}
// measures position. noise must be len(mapping)×len(mapping) and symmetric
// positive definite. The inputs are copied.
func NewLinearGaussian(ndimState int, mapping []int, noise mat.Symmetric) (*LinearGaussian, error) {
	if ndimState <= 0 {
		return nil, fmt.Errorf("models: state dimension must be positive, got %d", ndimState)
	}
	if len(mapping) == 0 {
		return nil, errors.New("models: mapping must not be empty")
	}
	seen := make(map[int]bool, len(mapping))
	for _, idx := range mapping {
		if idx < 0 || idx >= ndimState {
			return nil, fmt.Errorf("models: mapping index %d out of range [0,%d)", idx, ndimState)
		}
		if seen[idx] {
			return nil, fmt.Errorf("models: mapping index %d repeated", idx)
		}
		seen[idx] = true
	}
	if noise == nil || noise.SymmetricDim() != len(mapping) {
		return nil, fmt.Errorf("models: noise covariance must be %d×%d", len(mapping), len(mapping))
	}
	r := mat.NewSymDense(len(mapping), nil)
	for i := 0; i < len(mapping); i++ {
		for j := i; j < len(mapping); j++ {
			r.SetSym(i, j, noise.At(i, j))
		}
	}
	var chol mat.Cholesky
	if !chol.Factorize(r) {
		return nil, errors.New("models: noise covariance is not positive definite")
	}
	return &LinearGaussian{ndimState: ndimState, mapping: append([]int(nil), mapping...), r: r}, nil
}

// NDimState implements MeasurementModel.
func (m *LinearGaussian) NDimState() int { return m.ndimState }

// NDimMeas implements MeasurementModel.
func (m *LinearGaussian) NDimMeas() int { return len(m.mapping) }

// Function implements MeasurementModel.
func (m *LinearGaussian) Function(x mat.Vector) *mat.VecDense {
	checkDim("linear Gaussian", x, m.ndimState)
	out := mat.NewVecDense(len(m.mapping), nil)
	for i, idx := range m.mapping {
		out.SetVec(i, x.AtVec(idx))
	}
	return out
}

// Jacobian implements MeasurementModel; it returns the constant H.
func (m *LinearGaussian) Jacobian(x mat.Vector) mat.Matrix {
	h := mat.NewDense(len(m.mapping), m.ndimState, nil)
	for i, idx := range m.mapping {
		h.Set(i, idx, 1)
	}
	return h
}

// Covar implements MeasurementModel. The result is a copy.
func (m *LinearGaussian) Covar() mat.Symmetric {
	out := mat.NewSymDense(len(m.mapping), nil)
	out.CopySym(m.r)
	return out
}

// Residual implements MeasurementModel. There are no angular components.
func (m *LinearGaussian) Residual(z, zPred mat.Vector) *mat.VecDense {
	var out mat.VecDense
	out.SubVec(z, zPred)
	return &out
}

var _ Invertible = (*LinearGaussian)(nil)

// Mapping implements Invertible. The result is a copy.
func (m *LinearGaussian) Mapping() []int { return append([]int(nil), m.mapping...) }

// InverseFunction implements Invertible: the observed state components are set
// to the measurement and the rest are zero.
func (m *LinearGaussian) InverseFunction(z mat.Vector) *mat.VecDense {
	if z.Len() != len(m.mapping) {
		panic(fmt.Sprintf("models: linear Gaussian inverse expects a measurement of length %d, got %d", len(m.mapping), z.Len()))
	}
	out := mat.NewVecDense(m.ndimState, nil)
	for i, idx := range m.mapping {
		out.SetVec(idx, z.AtVec(i))
	}
	return out
}
