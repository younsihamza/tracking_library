// Package simulate generates ground truth and detections for tests, demos and
// tuning: targets that move under a motion model with process noise, and a
// sensor that detects them with some probability, adds measurement noise and
// sprinkles in clutter.
//
// Everything draws from an explicit *rand.Rand, so a seed reproduces a run
// exactly. Go's generator is not NumPy's, so results can never be compared
// number for number with Stone Soup's simulators; compare statistics instead.
package simulate

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// Truth is the true state of one target at one time.
type Truth struct {
	ID    string
	State *mat.VecDense
	Time  time.Time
}

// noiseSampler draws zero-mean Gaussian vectors with a given covariance.
type noiseSampler struct {
	l   *mat.TriDense // lower Cholesky factor; nil means no noise
	n   int
	rng *rand.Rand
}

func newNoiseSampler(cov mat.Symmetric, rng *rand.Rand) (*noiseSampler, error) {
	n := cov.SymmetricDim()
	zero := true
	for i := 0; i < n && zero; i++ {
		for j := i; j < n; j++ {
			if cov.At(i, j) != 0 {
				zero = false
				break
			}
		}
	}
	if zero {
		return &noiseSampler{n: n, rng: rng}, nil
	}
	var chol mat.Cholesky
	if !chol.Factorize(cov) {
		return nil, errors.New("simulate: noise covariance is not positive definite")
	}
	var l mat.TriDense
	chol.LTo(&l)
	return &noiseSampler{l: &l, n: n, rng: rng}, nil
}

// sample returns a draw; the zero vector if the covariance is zero.
func (s *noiseSampler) sample() *mat.VecDense {
	out := mat.NewVecDense(s.n, nil)
	if s.l == nil {
		return out
	}
	z := mat.NewVecDense(s.n, nil)
	for i := 0; i < s.n; i++ {
		z.SetVec(i, s.rng.NormFloat64())
	}
	out.MulVec(s.l, z)
	return out
}

// Path simulates one target: starting from start at t0, it takes steps steps of
// length dt under the motion model, with process noise drawn from the model's
// covariance for dt. The first element is the start state itself, so the path
// has steps+1 entries.
func Path(id string, tm models.TransitionModel, start mat.Vector, t0 time.Time, dt time.Duration, steps int, rng *rand.Rand) ([]Truth, error) {
	switch {
	case tm == nil:
		return nil, errors.New("simulate: nil transition model")
	case start == nil || start.Len() != tm.NDim():
		return nil, fmt.Errorf("simulate: start state must have length %d", tm.NDim())
	case dt <= 0:
		return nil, errors.New("simulate: time step must be positive")
	case steps < 0:
		return nil, errors.New("simulate: negative number of steps")
	case rng == nil:
		return nil, errors.New("simulate: nil random generator")
	}
	noise, err := newNoiseSampler(tm.Covar(dt), rng)
	if err != nil {
		return nil, err
	}
	x := mat.VecDenseCopyOf(start)
	out := make([]Truth, 0, steps+1)
	out = append(out, Truth{ID: id, State: mat.VecDenseCopyOf(x), Time: t0})
	for k := 1; k <= steps; k++ {
		x = tm.Function(x, dt)
		x.AddVec(x, noise.sample())
		out = append(out, Truth{ID: id, State: mat.VecDenseCopyOf(x), Time: t0.Add(time.Duration(k) * dt)})
	}
	return out, nil
}

// Scan is one sensor sweep: the detections made at one time, and where each
// came from.
type Scan struct {
	Time       time.Time
	Detections []state.Detection
	// Source[i] is the index into the targets passed to Detect of the target
	// that produced Detections[i], or −1 if it is clutter.
	Source []int
}

// Detector simulates a sensor. Each target is detected with probability Pd,
// with measurement noise from the model's covariance; clutter detections,
// uniform over Range with a Poisson-distributed count, are added on top.
type Detector struct {
	model       models.MeasurementModel
	pd          float64
	clutterRate float64
	ranges      [][2]float64
	noise       *noiseSampler
	angular     map[int]bool
	rng         *rand.Rand
}

// NewDetector returns a simulated sensor. clutterRate is the mean number of
// clutter detections per scan. ranges gives, for each measurement component,
// the interval clutter is drawn from (for a bearing-range sensor, for example,
// {−π, π} and {0, 500}); it must have NDimMeas entries with lo < hi.
func NewDetector(model models.MeasurementModel, pd, clutterRate float64, ranges [][2]float64, rng *rand.Rand) (*Detector, error) {
	switch {
	case model == nil:
		return nil, errors.New("simulate: nil measurement model")
	case rng == nil:
		return nil, errors.New("simulate: nil random generator")
	case math.IsNaN(pd) || pd < 0 || pd > 1:
		return nil, fmt.Errorf("simulate: detection probability must be in [0, 1], got %v", pd)
	case math.IsNaN(clutterRate) || math.IsInf(clutterRate, 0) || clutterRate < 0:
		return nil, fmt.Errorf("simulate: clutter rate must be finite and ≥ 0, got %v", clutterRate)
	case len(ranges) != model.NDimMeas():
		return nil, fmt.Errorf("simulate: need %d clutter ranges, got %d", model.NDimMeas(), len(ranges))
	}
	for i, r := range ranges {
		if !(r[0] < r[1]) || math.IsInf(r[0], 0) || math.IsInf(r[1], 0) {
			return nil, fmt.Errorf("simulate: clutter range %d must be finite with lo < hi, got %v", i, r)
		}
	}
	noise, err := newNoiseSampler(model.Covar(), rng)
	if err != nil {
		return nil, err
	}
	angular := map[int]bool{}
	if am, ok := model.(models.AngularMeasurement); ok {
		for _, i := range am.AngleIndices() {
			angular[i] = true
		}
	}
	return &Detector{model: model, pd: pd, clutterRate: clutterRate, ranges: append([][2]float64(nil), ranges...),
		noise: noise, angular: angular, rng: rng}, nil
}

// Detect produces the scan at time t for targets (their true states at t). The
// detections carry the sensor's measurement model and are shuffled, so their
// order says nothing about their origin.
func (d *Detector) Detect(t time.Time, targets []mat.Vector) Scan {
	var dets []state.Detection
	var src []int
	for i, x := range targets {
		if d.rng.Float64() >= d.pd {
			continue
		}
		z := d.model.Function(x)
		z.AddVec(z, d.noise.sample())
		for idx := range d.angular {
			z.SetVec(idx, mathutil.WrapAngle(z.AtVec(idx)))
		}
		dets = append(dets, state.Detection{Z: z, Time: t, Model: d.model})
		src = append(src, i)
	}
	for k, n := 0, poisson(d.rng, d.clutterRate); k < n; k++ {
		z := mat.NewVecDense(len(d.ranges), nil)
		for i, r := range d.ranges {
			z.SetVec(i, r[0]+d.rng.Float64()*(r[1]-r[0]))
		}
		dets = append(dets, state.Detection{Z: z, Time: t, Model: d.model})
		src = append(src, -1)
	}
	d.rng.Shuffle(len(dets), func(i, j int) {
		dets[i], dets[j] = dets[j], dets[i]
		src[i], src[j] = src[j], src[i]
	})
	return Scan{Time: t, Detections: dets, Source: src}
}

// poisson draws from a Poisson distribution by Knuth's method, splitting a large
// mean into pieces (the sum of independent Poissons is Poisson) to avoid
// underflow of exp(−λ).
func poisson(rng *rand.Rand, lambda float64) int {
	if lambda <= 0 {
		return 0
	}
	total := 0
	for lambda > 0 {
		part := math.Min(lambda, 30)
		lambda -= part
		limit, p, k := math.Exp(-part), 1.0, 0
		for {
			p *= rng.Float64()
			if p <= limit {
				break
			}
			k++
		}
		total += k
	}
	return total
}
