// Package models provides transition and measurement models.
//
// Models operate on gonum vectors only and never import the state package, so
// that state.Detection can carry a MeasurementModel without an import cycle.
// Model Function methods are always noiseless; noise sampling belongs in the
// simulate package.
package models

import (
	"time"

	"gonum.org/v1/gonum/mat"
)

// TransitionModel describes how a state evolves over a time interval.
type TransitionModel interface {
	// NDim is the state dimension.
	NDim() int
	// Function propagates x over dt without noise.
	Function(x mat.Vector, dt time.Duration) *mat.VecDense
	// Jacobian returns F = ∂f/∂x at x. Linear models return their constant F.
	Jacobian(x mat.Vector, dt time.Duration) mat.Matrix
	// Covar returns the process noise covariance Q for dt.
	Covar(dt time.Duration) mat.Symmetric
}

// MeasurementModel maps a state to the measurement space.
type MeasurementModel interface {
	// NDimState is the state dimension the model accepts.
	NDimState() int
	// NDimMeas is the measurement dimension.
	NDimMeas() int
	// Function returns the noiseless measurement h(x).
	Function(x mat.Vector) *mat.VecDense
	// Jacobian returns H = ∂h/∂x at x. Linear models return their constant H.
	Jacobian(x mat.Vector) mat.Matrix
	// Covar returns the measurement noise covariance R.
	Covar() mat.Symmetric
	// Residual returns z - zPred, wrapping angular components to [−π, π).
	Residual(z, zPred mat.Vector) *mat.VecDense
}

// AngularMeasurement is implemented by measurement models whose output has
// angular components (bearing, elevation). Filters use it to take circular
// means of angular components.
type AngularMeasurement interface {
	// AngleIndices lists the indices of angular components in the output.
	AngleIndices() []int
}

// Invertible is implemented by measurement models that can reconstruct the
// state components they observe from a measurement, which lets an initiator
// start a track from a single detection (Stone Soup's LinearModel and
// ReversibleModel).
type Invertible interface {
	MeasurementModel
	// InverseFunction returns a state vector in which the observed components
	// are filled from z and every other component is zero.
	InverseFunction(z mat.Vector) *mat.VecDense
	// Mapping lists the state indices the measurement observes.
	Mapping() []int
}
