package association

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// gateSlack widens the cheap pre-gate test (see reject) so that rounding can
// never make it stricter than the exact test that follows it. The pre-gate only
// has to be right to within a relative 1e-3 of the threshold; anything it lets
// through is decided by the exact test.
const gateSlack = 1e-3

// scanCache holds what one track needs, within one call to a hypothesiser,
// to be compared with many detections: its predictions (one per distinct
// detection time) and, for each (time, measurement model), the measurement
// prediction with the Cholesky factor of its innovation covariance S. All of
// these are the same for every detection that shares the key, so computing them
// once per key, not once per detection, saves one factorisation per
// track–detection pair without changing any value.
//
// A scanCache belongs to one call and one goroutine; it is never shared.
type scanCache struct {
	predictor filter.Predictor
	updater   filter.Updater
	last      state.GaussianState

	preds []predEntry
	meas  []*measEntry

	defModel      models.MeasurementModel
	defResolved   bool
	defComparable bool
	lastDefault   *measEntry // the entry the previous model-less detection used

	// The entry the previous detection with a model of its own used, and that
	// model's dynamic type. A scan is mostly detections of one sensor, so the
	// next detection nearly always matches; the type check makes the == safe,
	// since only comparable models are ever stored.
	recent     *measEntry
	recentType reflect.Type
}

type predEntry struct {
	t time.Time
	p state.GaussianState
}

// measEntry is a measurement prediction prepared for scoring detections.
type measEntry struct {
	t     time.Time
	model models.MeasurementModel
	pred  state.GaussianState
	mp    state.MeasurementPrediction

	chol  mat.Cholesky
	facOK bool         // S is positive definite
	sol   mat.VecDense // scratch for solves with S

	// For the cheap pre-gate (reject): the prediction's mean, the diagonal of S,
	// and which components are angles (whose differences wrap).
	fast    bool
	mean    []float64
	diag    []float64
	angular []bool

	threshold    float64 // chi-square gate of the PDA hypothesiser, once computed
	thresholdSet bool
}

func newScanCache(p filter.Predictor, u filter.Updater, last state.GaussianState) *scanCache {
	return &scanCache{predictor: p, updater: u, last: last}
}

// predict returns the track predicted to time at, once per distinct time.
func (c *scanCache) predict(at time.Time) state.GaussianState {
	for i := range c.preds {
		if c.preds[i].t.Equal(at) {
			return c.preds[i].p
		}
	}
	p := c.predictor.Predict(c.last, at)
	c.preds = append(c.preds, predEntry{at, p})
	return p
}

// entry returns the prepared measurement prediction for a detection: the
// track predicted to the detection's time, seen through the detection's
// measurement model (or the updater's default).
func (c *scanCache) entry(det *state.Detection) *measEntry {
	model := det.Model
	if model == nil {
		if c.lastDefault != nil && c.lastDefault.t.Equal(det.Time) {
			return c.lastDefault
		}
		if !c.defResolved {
			c.defModel = c.updater.DefaultModel()
			c.defComparable = reflect.TypeOf(c.defModel).Comparable()
			c.defResolved = true
		}
		model = c.defModel
		e := c.find(det.Time, model, c.defComparable)
		if e == nil {
			e = c.build(det.Time, model, c.defComparable)
		}
		c.lastDefault = e
		return e
	}
	typ := reflect.TypeOf(model)
	if c.recent != nil && typ == c.recentType && model == c.recent.model && c.recent.t.Equal(det.Time) {
		return c.recent
	}
	comparable := typ.Comparable()
	e := c.find(det.Time, model, comparable)
	if e == nil {
		e = c.build(det.Time, model, comparable)
	}
	if comparable {
		c.recent, c.recentType = e, typ
	}
	return e
}

func (c *scanCache) find(t time.Time, model models.MeasurementModel, comparable bool) *measEntry {
	if !comparable { // a model that cannot be compared is never shared
		return nil
	}
	for _, e := range c.meas { // only comparable models are ever stored
		if e.model == model && e.t.Equal(t) {
			return e
		}
	}
	return nil
}

func (c *scanCache) build(t time.Time, model models.MeasurementModel, comparable bool) *measEntry {
	pred := c.predict(t)
	mp := c.updater.PredictMeasurement(pred, model)
	e := &measEntry{t: t, model: model, pred: pred, mp: mp}
	e.facOK = e.chol.Factorize(mp.Covar)
	e.prepareGate(model)
	if comparable {
		c.meas = append(c.meas, e)
	}
	return e
}

// prepareGate records what the pre-gate needs. It leaves fast false (so the
// pre-gate never rejects, and the exact path reports any problem) unless the
// prediction is finite and S has a positive finite diagonal.
func (e *measEntry) prepareGate(model models.MeasurementModel) {
	if !e.facOK || e.mp.Mean == nil || e.mp.Covar == nil {
		return
	}
	n := e.mp.Mean.Len()
	if e.mp.Covar.SymmetricDim() != n {
		return
	}
	mean := make([]float64, n)
	diag := make([]float64, n)
	for j := 0; j < n; j++ {
		mean[j] = e.mp.Mean.AtVec(j)
		diag[j] = e.mp.Covar.At(j, j)
		if math.IsNaN(mean[j]) || math.IsInf(mean[j], 0) || !(diag[j] > 0) || math.IsInf(diag[j], 0) {
			return
		}
	}
	// Which components are angles? A model may list them (AngularMeasurement),
	// but a wrapper can hide that, and a wrongly plain bearing would make the
	// pre-gate reject detections the exact test accepts. So also ask the model:
	// a component whose residual is not the plain difference for large offsets
	// wraps. Components that wrap are left out of the pre-gate.
	angular := make([]bool, n)
	if am, ok := model.(models.AngularMeasurement); ok {
		for _, k := range am.AngleIndices() {
			if k >= 0 && k < n {
				angular[k] = true
			}
		}
	}
	for _, delta := range []float64{4, 1000} {
		zp := mat.NewVecDense(n, nil)
		for j := 0; j < n; j++ {
			zp.SetVec(j, mean[j]+delta)
		}
		res := model.Residual(zp, e.mp.Mean)
		for j := 0; j < n; j++ {
			if math.Abs(res.AtVec(j)-(zp.AtVec(j)-mean[j])) > 1e-9*(1+delta) {
				angular[j] = true
			}
		}
	}
	e.angular = angular
	e.mean, e.diag, e.fast = mean, diag, true
}

// reject reports whether the detection is certainly beyond a Mahalanobis gate
// of squared radius bound, using one coordinate at a time. For any
// coordinate j, ν_j²/S_jj ≤ νᵀS⁻¹ν, so a detection whose single-coordinate
// score already exceeds the bound cannot pass the full test; and the test is
// widened by gateSlack so rounding cannot reject a detection the full test
// would accept. It never rejects a detection that has the wrong length or a
// non-finite value, which the exact path reports as errors. Angular
// coordinates are skipped, since their differences wrap.
//
// It runs once for every track–detection pair of a scan, so it reads the
// detection's storage directly.
func (e *measEntry) reject(z *mat.VecDense, bound float64) bool {
	if !e.fast || z == nil {
		return false
	}
	n := len(e.mean)
	if z.Len() != n {
		return false
	}
	raw := z.RawVector()
	data, inc := raw.Data, raw.Inc
	for j := 0; j < n; j++ {
		if v := data[j*inc]; v-v != 0 { // NaN or ±Inf
			return false
		}
	}
	lim := bound * (1 + gateSlack)
	for j := 0; j < n; j++ {
		if e.angular[j] {
			continue
		}
		nu := data[j*inc] - e.mean[j]
		if nu*nu > lim*e.diag[j] {
			return true
		}
	}
	return false
}

// squaredMahalanobis scores a detection against the prepared prediction: the
// same value as the free function of that name, to the last bit, with the same
// errors. prefix is put in front of the factorisation and solve errors, so each
// caller keeps the text it always had.
func (e *measEntry) squaredMahalanobis(det state.Detection, prefix string) (float64, error) {
	nu, err := innovation(e.mp, det, e.model)
	if err != nil {
		return 0, err
	}
	if !e.facOK {
		return 0, errors.New(prefix + "innovation covariance is not positive definite")
	}
	if err := e.chol.SolveVecTo(&e.sol, nu); err != nil {
		return 0, fmt.Errorf(prefix+"solving with the innovation covariance: %w", err)
	}
	return mat.Dot(nu, &e.sol), nil
}
