package filter_test

import (
	"fmt"
	"math"
	"sort"
	"testing"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// sweepRule says what a kind of sweep must satisfy. Deviations are normalised:
// |got − want| / (1 + |want|).
type sweepRule struct {
	// gapTol bounds the deviation of Go from Stone Soup.
	gapTol float64
	// ssAllowance, if set, widens gapTol by twice Stone Soup's own deviation from
	// the exact answer in that scenario. It is used where Stone Soup runs its
	// default short-form covariance update P − K S Kᵀ, which is less accurate
	// than the Joseph form Go uses; it is never used where Stone Soup runs the
	// same algorithm as Go.
	ssAllowance bool
	// exactTol, if non-zero, bounds the deviation of Go from the exact 60-digit
	// reference stored in the fixture (linear scenarios only).
	exactTol float64
	// informational kinds are reported but only held to gapTol as a smoke test.
	informational bool
}

// sweepRules were fixed before the sweep was first run, apart from where noted.
//
//   - *_joseph, ekf_bearing_exact: Stone Soup runs the same algorithm as Go
//     (Joseph form; for ekf_bearing_exact also an exact analytic Jacobian), so
//     only rounding may differ: 1e-9, the skill's KF/EKF tolerance.
//   - kf, ekf_linear: Stone Soup's default short form carries its own round-off
//     (seen up to ~1e-6 on ill-conditioned scenarios), so the gap may be that
//     large, while Go must still match the exact answer to 1e-9.
//   - ukf_linear: the unscented filter is exact on linear models, so it is held
//     to the exact reference too. exactTol 1e-6 was set after seeing that the
//     worst ill-conditioned scenario (30 s gaps, alpha 0.3) is accurate to
//     2e-8 in Go and 1.5e-6 in Stone Soup.
//   - ukf_bearing: 1e-8.
//   - ekf_bearing_stock: Stone Soup differentiates numerically with forward
//     differences whose step is clamped to 1e-8 for negative coordinates, so
//     its Jacobian error grows with range (round-off ≈ ulp(z)/1e-8) and its
//     results drift from any exact implementation. Reported, not tuned to.
var sweepRules = map[string]sweepRule{
	"kf_joseph":         {gapTol: 1e-9},
	"ekf_linear_joseph": {gapTol: 1e-9},
	"ekf_bearing_exact": {gapTol: 1e-9},
	"kf":                {gapTol: 1e-9, ssAllowance: true, exactTol: 1e-9},
	"ekf_linear":        {gapTol: 1e-9, ssAllowance: true, exactTol: 1e-9},
	"ukf_linear":        {gapTol: 1e-8, ssAllowance: true, exactTol: 1e-6},
	"ukf_bearing":       {gapTol: 1e-8},
	"ekf_bearing_stock": {gapTol: 0.1, informational: true},
}

// dev is the normalised deviation of got from want.
func dev(got, want float64) float64 { return math.Abs(got-want) / (1 + math.Abs(want)) }

// allow converts the gap tolerance's widening into a divisor so every noted
// deviation can be compared against the single base tolerance: a deviation of
// d with allowance a passes iff d ≤ gapTol + 2a, i.e. d/(1 + 2a/gapTol) ≤ gapTol.
func allow(r sweepRule, ssErr float64) float64 {
	if !r.ssAllowance {
		return 0
	}
	return 2 * ssErr / r.gapTol
}

// worst tracks the largest deviation seen per compared quantity.
type worst struct {
	val  float64
	desc string
}

type sweepStats struct {
	scenarios, steps, updates, missed int
	byField                           map[string]worst
	// indefinite counts updates Go refused because Stone Soup's own innovation
	// covariance was numerically indefinite (see runSweepScenario).
	indefinite []string
	// worstSSAllow is the largest Stone Soup-vs-exact deviation of any
	// scenario, which widens the gap tolerance where allowed.
	exactSS, exactGo float64
}

func (s *sweepStats) note(field string, d float64, desc string) {
	if w, ok := s.byField[field]; !ok || d > w.val {
		s.byField[field] = worst{d, desc}
	}
}

func buildSweepTransition(t *testing.T, sc fixtures.SweepScenario) models.TransitionModel {
	t.Helper()
	var parts []models.TransitionModel
	for _, a := range sc.Transition {
		var m models.TransitionModel
		var err error
		switch a.Type {
		case "cv":
			m, err = models.NewConstantVelocity(a.Q)
		case "ca":
			m, err = models.NewConstantAcceleration(a.Q)
		case "rw":
			m, err = models.NewRandomWalk(a.Q)
		default:
			t.Fatalf("%s: unknown axis type %q", sc.Name, a.Type)
		}
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}
		parts = append(parts, m)
	}
	tm, err := models.NewCombined(parts...)
	if err != nil {
		t.Fatalf("%s: %v", sc.Name, err)
	}
	if tm.NDim() != sc.NDim {
		t.Fatalf("%s: model dimension %d, fixture says %d", sc.Name, tm.NDim(), sc.NDim)
	}
	return tm
}

func buildSweepSensor(t *testing.T, sc fixtures.SweepScenario, d fixtures.SweepSensor) models.MeasurementModel {
	t.Helper()
	n := len(d.NoiseCovar)
	noise := mat.NewSymDense(n, flatten(d.NoiseCovar))
	switch d.Type {
	case "linear_gaussian":
		m, err := models.NewLinearGaussian(sc.NDim, d.Mapping, noise)
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}
		return m
	case "bearing_range":
		m, err := models.NewBearingRange(sc.NDim, [2]int{d.Mapping[0], d.Mapping[1]},
			[2]float64{d.TranslationOffset[0], d.TranslationOffset[1]}, noise)
		if err != nil {
			t.Fatalf("%s: %v", sc.Name, err)
		}
		return m
	}
	t.Fatalf("%s: unknown sensor type %q", sc.Name, d.Type)
	return nil
}

func buildSweepFilter(t *testing.T, sc fixtures.SweepScenario, tm models.TransitionModel, def models.MeasurementModel) (filter.Predictor, filter.Updater) {
	t.Helper()
	var p filter.Predictor
	var u filter.Updater
	var err1, err2 error
	switch sc.Filter.Type {
	case "kalman":
		p, err1 = filter.NewKalmanPredictor(tm)
		u, err2 = filter.NewKalmanUpdater(def)
	case "extended_kalman":
		p, err1 = filter.NewExtendedKalmanPredictor(tm)
		u, err2 = filter.NewExtendedKalmanUpdater(def)
	case "unscented_kalman":
		params := filter.UKFParams{Alpha: sc.Filter.Alpha, Beta: sc.Filter.Beta, Kappa: sc.Filter.Kappa}
		p, err1 = filter.NewUnscentedKalmanPredictor(tm, params)
		u, err2 = filter.NewUnscentedKalmanUpdater(def, params)
	default:
		t.Fatalf("%s: unknown filter %q", sc.Name, sc.Filter.Type)
	}
	if err1 != nil || err2 != nil {
		t.Fatalf("%s: constructing filter: %v %v", sc.Name, err1, err2)
	}
	return p, u
}

// runSweepScenario replays one scenario and records deviations. Every number
// that Stone Soup produced is compared: the posterior mean and covariance at
// every step and, on update steps, the measurement prediction (ẑ, innovation
// covariance S, cross covariance Pxz) that gating and association depend on.
func runSweepScenario(t *testing.T, sc fixtures.SweepScenario, rule sweepRule, st *sweepStats) {
	t.Helper()
	tm := buildSweepTransition(t, sc)
	sensors := map[string]models.MeasurementModel{}
	for name, d := range sc.Sensors {
		sensors[name] = buildSweepSensor(t, sc, d)
	}
	pred, upd := buildSweepFilter(t, sc, tm, sensors["A"])

	n := sc.NDim
	cur, err := state.NewGaussianState(mat.NewVecDense(n, sc.Prior.Mean), mat.NewSymDense(n, flatten(sc.Prior.Covar)), at(0))
	if err != nil {
		t.Fatalf("%s: %v", sc.Name, err)
	}
	st.scenarios++

	// With an exact reference, first measure how far Stone Soup itself is from
	// the truth in this scenario; that bounds how closely Go can be expected to
	// track it when Stone Soup uses a less accurate algorithm.
	var ssErr float64
	if rule.ssAllowance {
		for k, s := range sc.Steps {
			if s.RefMean == nil {
				t.Fatalf("%s step %d: kind needs an exact reference", sc.Name, k)
			}
			refCov, _ := fixtures.SymFromUpper(n, s.RefCovar)
			ssCov, _ := fixtures.SymFromUpper(n, s.Covar)
			for i := 0; i < n; i++ {
				ssErr = math.Max(ssErr, dev(s.Mean[i], s.RefMean[i]))
				for j := 0; j < n; j++ {
					ssErr = math.Max(ssErr, dev(ssCov[i][j], refCov[i][j]))
				}
			}
		}
		st.exactSS = math.Max(st.exactSS, ssErr)
	}

	for k, s := range sc.Steps {
		st.steps++
		ts := at(s.T)
		p := pred.Predict(cur, ts)
		post := p
		where := func(field string, i int) string { return fmt.Sprintf("%s step %d %s[%d]", sc.Name, k, field, i) }

		if s.Detection == nil {
			st.missed++
		} else {
			st.updates++
			model := sensors[s.Sensor]
			det, err := state.NewDetection(mat.NewVecDense(len(s.Detection), s.Detection), ts, model)
			if err != nil {
				t.Fatalf("%s step %d: %v", sc.Name, k, err)
			}

			mp := upd.PredictMeasurement(p, model)
			zdiff := model.Residual(mp.Mean, mat.NewVecDense(len(s.ZPred), s.ZPred)) // wraps bearings
			for i := 0; i < zdiff.Len(); i++ {
				d := math.Abs(zdiff.AtVec(i)) / (1 + math.Abs(s.ZPred[i]))
				st.note("zpred", d/(1+allow(rule, ssErr)), where("zpred", i))
			}
			m := len(s.ZPred)
			sFull, err := fixtures.SymFromUpper(m, s.S)
			if err != nil {
				t.Fatalf("%s step %d: %v", sc.Name, k, err)
			}
			for i := 0; i < m; i++ {
				for j := 0; j < m; j++ {
					st.note("S", dev(mp.Covar.At(i, j), sFull[i][j])/(1+allow(rule, ssErr)), fmt.Sprintf("%s step %d S[%d][%d]", sc.Name, k, i, j))
				}
			}
			for i := range s.Pxz {
				for j := range s.Pxz[i] {
					st.note("Pxz", dev(mp.CrossCovar.At(i, j), s.Pxz[i][j])/(1+allow(rule, ssErr)), fmt.Sprintf("%s step %d Pxz[%d][%d]", sc.Name, k, i, j))
				}
			}

			if post, err = upd.Update(p, det); err != nil {
				// Go refuses to update through an innovation covariance that is
				// not positive definite; Stone Soup inverts it regardless and
				// carries on with a meaningless result. That is an intended
				// difference, but it must only ever happen when Stone Soup's own
				// S is numerically indefinite (it can be, for a UKF with the
				// negative sigma-point weights of small alpha). Anything else is
				// a real discrepancy.
				var eig mat.EigenSym
				if !eig.Factorize(mat.NewSymDense(m, flatten(sFull)), false) {
					t.Fatalf("%s step %d: Update: %v (eigen decomposition of S failed)", sc.Name, k, err)
				}
				vals := eig.Values(nil)
				if lo, hi := vals[0], vals[len(vals)-1]; sc.Filter.Type != "unscented_kalman" || lo > 1e-12*math.Abs(hi) {
					t.Fatalf("%s step %d: Update failed (%v) although Stone Soup's S is positive definite (eigenvalues %.3g … %.3g)",
						sc.Name, k, err, lo, hi)
				}
				st.indefinite = append(st.indefinite, fmt.Sprintf("%s step %d (min eigenvalue of Stone Soup's S: %.3g)", sc.Name, k, vals[0]))
				return // the chains diverge from here on by design
			}
		}

		covFull, err := fixtures.SymFromUpper(n, s.Covar)
		if err != nil {
			t.Fatalf("%s step %d: %v", sc.Name, k, err)
		}
		for i, w := range s.Mean {
			st.note("mean", dev(post.Mean.AtVec(i), w)/(1+allow(rule, ssErr)), where("mean", i))
		}
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				st.note("covar", dev(post.Covar.At(i, j), covFull[i][j])/(1+allow(rule, ssErr)), fmt.Sprintf("%s step %d covar[%d][%d]", sc.Name, k, i, j))
			}
		}
		if s.RefMean != nil {
			refCov, err := fixtures.SymFromUpper(n, s.RefCovar)
			if err != nil {
				t.Fatalf("%s step %d: %v", sc.Name, k, err)
			}
			for i := 0; i < n; i++ {
				e := dev(post.Mean.AtVec(i), s.RefMean[i])
				st.exactGo = math.Max(st.exactGo, e)
				st.note("exact", e, where("mean vs exact", i))
				for j := 0; j < n; j++ {
					e := dev(post.Covar.At(i, j), refCov[i][j])
					st.exactGo = math.Max(st.exactGo, e)
					st.note("exact", e, fmt.Sprintf("%s step %d covar[%d][%d] vs exact", sc.Name, k, i, j))
				}
			}
		}
		cur = post
	}
}

// TestSweepMatchesStoneSoup replays randomised scenarios generated by Stone
// Soup (scripts/gen_sweep.py) through every Go filter and requires agreement on
// every posterior and every measurement prediction, plus accuracy against an
// exact reference where one exists.
func TestSweepMatchesStoneSoup(t *testing.T) {
	kinds := make([]string, 0, len(sweepRules))
	for k := range sweepRules {
		kinds = append(kinds, k)
	}
	sort.Strings(kinds)

	for _, kind := range kinds {
		t.Run(kind, func(t *testing.T) {
			sw, err := fixtures.LoadSweep(kind)
			if err != nil {
				t.Fatal(err)
			}
			rule := sweepRules[kind]
			st := &sweepStats{byField: map[string]worst{}}
			for _, sc := range sw.Scenarios {
				runSweepScenario(t, sc, rule, st)
			}
			t.Logf("%s: %d scenarios, %d steps (%d updates, %d missed detections), Stone Soup %s",
				kind, st.scenarios, st.steps, st.updates, st.missed, sw.StoneSoupVer)
			fields := []string{"zpred", "S", "Pxz", "mean", "covar"}
			for _, field := range fields {
				w := st.byField[field]
				note := ""
				if rule.ssAllowance {
					note = " (after allowing for Stone Soup's own error)"
				}
				t.Logf("  gap to Stone Soup %-5s max %.2e%s   at %s", field, w.val, note, w.desc)
			}
			for _, field := range fields {
				// Normalised deviations are compared against the base tolerance.
				if w := st.byField[field]; w.val > rule.gapTol {
					t.Errorf("%s: %s deviates from Stone Soup by %.3g (tolerance %g) at %s", kind, field, w.val, rule.gapTol, w.desc)
				}
			}
			if rule.exactTol > 0 {
				t.Logf("  vs exact 60-digit reference: Go max %.2e   Stone Soup max %.2e", st.exactGo, st.exactSS)
				if st.exactGo > rule.exactTol {
					t.Errorf("%s: Go deviates from the exact reference by %.3g (tolerance %g) at %s",
						kind, st.exactGo, rule.exactTol, st.byField["exact"].desc)
				}
			}
			if len(st.indefinite) > 0 {
				t.Logf("  %d scenario(s) stopped where Go refuses an indefinite innovation covariance that Stone Soup inverts anyway:", len(st.indefinite))
				for _, d := range st.indefinite {
					t.Logf("    %s", d)
				}
			}
		})
	}
}
