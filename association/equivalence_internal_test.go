package association

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// The hypothesisers share one factorisation of the innovation covariance
// between detections and reject far detections with a cheap one-coordinate
// test. These tests hold them to the plain algorithm they replaced: one
// prediction, one measurement prediction and one factorisation per detection,
// no pre-gate. The results must be identical to the last bit, including which
// detections pass, their order, and the errors.

// refHypothesise is DistanceHypothesiser.Hypothesise as it was before the
// shared factorisation: nothing cached except the predictions themselves.
func refHypothesise(h *DistanceHypothesiser, track *state.Track, dets []state.Detection, t time.Time) ([]state.Hypothesis, error) {
	last := track.Last()
	out := []state.Hypothesis{{Prediction: h.predictor.Predict(last, t), Distance: h.missed}}
	for i := range dets {
		det := &dets[i]
		model := det.Model
		if model == nil {
			model = h.updater.DefaultModel()
		}
		pred := h.predictor.Predict(last, det.Time)
		mp := h.updater.PredictMeasurement(pred, model)
		d, err := h.measure.Distance(mp, *det, model)
		if err != nil {
			return nil, fmt.Errorf("association: detection %d: %w", i, err)
		}
		if h.includeAll || d < h.missed {
			mpCopy := mp
			out = append(out, state.Hypothesis{Prediction: pred, Detection: det, MeasPred: &mpCopy, Distance: d})
		}
	}
	slices.SortStableFunc(out, func(a, b state.Hypothesis) int {
		switch {
		case a.Distance < b.Distance:
			return -1
		case b.Distance < a.Distance:
			return 1
		}
		return 0
	})
	return out, nil
}

// refLogWeights is PDAHypothesiser.logWeights as it was: the chi-square gate
// and the factorisation redone for every detection.
func refLogWeights(h *PDAHypothesiser, track *state.Track, dets []state.Detection, t time.Time) ([]Weighted, error) {
	last := track.Last()
	type candidate struct {
		hyp    state.Hypothesis
		logW   float64
		logVol float64
	}
	var cands []candidate
	validated := 0
	logPD := math.Log(h.cfg.PDetect)
	for i := range dets {
		det := &dets[i]
		model := det.Model
		if model == nil {
			model = h.updater.DefaultModel()
		}
		pred := h.predictor.Predict(last, det.Time)
		mp := h.updater.PredictMeasurement(pred, model)
		d2, logDet, err := gaussianTerms(mp, *det, model)
		if err != nil {
			return nil, fmt.Errorf("association: detection %d: %w", i, err)
		}
		dim := float64(mp.Mean.Len())
		threshold := SquaredMahalanobisGate(mp.Mean.Len(), h.cfg.PGate)
		gated := d2 <= threshold
		if gated {
			validated++
		}
		if !h.cfg.IncludeAll && !gated {
			continue
		}
		logPDF := -0.5 * (logDet + d2 + dim*math.Log(2*math.Pi))
		logW := logPDF + logPD
		if h.cfg.ClutterDensity > 0 {
			logW -= math.Log(h.cfg.ClutterDensity)
		}
		logVol := 0.5*dim*math.Log(math.Pi) - lgamma(0.5*dim+1) + 0.5*dim*math.Log(threshold) + 0.5*logDet
		mpCopy := mp
		cands = append(cands, candidate{
			hyp:    state.Hypothesis{Prediction: pred, Detection: det, MeasPred: &mpCopy},
			logW:   logW,
			logVol: logVol,
		})
	}
	if h.cfg.ClutterDensity == 0 {
		for i := range cands {
			cands[i].logW += cands[i].logVol - math.Log(float64(validated))
		}
	}
	out := make([]Weighted, 0, len(cands)+1)
	out = append(out, Weighted{Hypothesis: state.Hypothesis{Prediction: h.predictor.Predict(last, t)}, Weight: math.Log1p(-h.cfg.PDetect * h.cfg.PGate)})
	for _, c := range cands {
		out = append(out, Weighted{Hypothesis: c.hyp, Weight: c.logW})
	}
	return out, nil
}

func sameBits(a, b float64) bool { return math.Float64bits(a) == math.Float64bits(b) }

func sameGaussian(a, b state.GaussianState) bool {
	return a.Time.Equal(b.Time) && mat.Equal(a.Mean, b.Mean) && mat.Equal(a.Covar, b.Covar)
}

func sameHypothesis(a, b state.Hypothesis) bool {
	if a.Detection != b.Detection || !sameBits(a.Distance, b.Distance) || !sameGaussian(a.Prediction, b.Prediction) {
		return false
	}
	if (a.MeasPred == nil) != (b.MeasPred == nil) {
		return false
	}
	return a.MeasPred == nil || (mat.Equal(a.MeasPred.Mean, b.MeasPred.Mean) && mat.Equal(a.MeasPred.Covar, b.MeasPred.Covar))
}

// nonComparable wraps a model in a type that cannot be a map key or compared
// with ==, which the hypothesisers must handle (they cannot share its
// prediction between detections).
type nonComparable struct {
	models.MeasurementModel
	_ []int
}

type equivScene struct {
	pred    filter.Predictor
	upd     filter.Updater
	dets    []state.Detection
	track   *state.Track
	t       time.Time
	general string
}

var equivEpoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

// equivScenes builds random scenes: a track, and detections that are a mix of
// near the track (so many pass the gate), moderately far, and far; some with
// their own measurement model, some at another time. kind selects the sensor.
func equivScenes(t *testing.T, kind string, n int, seed uint64) []equivScene {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 99))
	cvx, _ := models.NewConstantVelocity(0.1)
	cvy, _ := models.NewConstantVelocity(0.1)
	motion, err := models.NewCombined(cvx, cvy)
	if err != nil {
		t.Fatal(err)
	}
	var out []equivScene
	for k := 0; k < n; k++ {
		var def, other, other2 models.MeasurementModel
		var pred filter.Predictor
		var upd filter.Updater
		var x, y float64
		switch kind {
		case "linear":
			// Noise varies by orders of magnitude, so S is sometimes badly conditioned.
			r1, r2 := math.Pow(10, rng.Float64()*6-3), math.Pow(10, rng.Float64()*6-3)
			def, _ = models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{r1, 0, 0, r2}))
			other, _ = models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{r2 * 4, 0.1 * math.Sqrt(r1*r2), 0.1 * math.Sqrt(r1*r2), r1 * 4}))
			other2, _ = models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{r1 * 9, 0, 0, r2 * 0.25}))
			pred, _ = filter.NewKalmanPredictor(motion)
			upd, _ = filter.NewKalmanUpdater(def)
			x, y = rng.NormFloat64()*50, rng.NormFloat64()*50
		case "bearing":
			// A radar at the origin and a target near the −x axis, where the
			// bearing sits at ±π and wraps.
			sd := math.Pow(10, rng.Float64()*2-3)
			def, _ = models.NewBearingRange(4, [2]int{0, 2}, [2]float64{0, 0}, mat.NewSymDense(2, []float64{sd * sd, 0, 0, 1 + 20*rng.Float64()}))
			other, _ = models.NewBearingRange(4, [2]int{0, 2}, [2]float64{5, -3}, mat.NewSymDense(2, []float64{4 * sd * sd, 0, 0, 30}))
			other2, _ = models.NewBearingRange(4, [2]int{0, 2}, [2]float64{-4, 7}, mat.NewSymDense(2, []float64{sd * sd / 4, 0, 0, 12}))
			pred, _ = filter.NewExtendedKalmanPredictor(motion)
			upd, _ = filter.NewExtendedKalmanUpdater(def)
			x, y = -200-rng.Float64()*100, (rng.Float64()*2-1)*3
		}
		p := mat.NewSymDense(4, []float64{
			1 + 30*rng.Float64(), 0, 0, 0,
			0, 0.1 + rng.Float64(), 0, 0,
			0, 0, 1 + 30*rng.Float64(), 0,
			0, 0, 0, 0.1 + rng.Float64()})
		s0, err := state.NewGaussianState(mat.NewVecDense(4, []float64{x, rng.NormFloat64(), y, rng.NormFloat64()}), p, equivEpoch)
		if err != nil {
			t.Fatal(err)
		}
		track := state.NewTrack("t", s0, true)
		scan := equivEpoch.Add(time.Second)

		var dets []state.Detection
		for i := 0; i < 8+rng.IntN(50); i++ {
			spread := []float64{1, 3, 10, 300}[rng.IntN(4)]
			var z *mat.VecDense
			var model models.MeasurementModel
			switch rng.IntN(6) {
			case 0:
				model = other
			case 1:
				model = nonComparable{MeasurementModel: def}
			case 2:
				// The same type as other, at the same time, so that a cache keyed
				// on the type alone would hand one model's prediction to the other.
				model = other2
			}
			use := def
			if model != nil {
				use = model
			}
			// Truth is the track's own position, so the measurement lands near the
			// prediction by a controlled amount.
			base := use.Function(mat.NewVecDense(4, []float64{x, 0, y, 0}))
			z = mat.NewVecDense(2, []float64{
				base.AtVec(0) + rng.NormFloat64()*spread*math.Max(0.02, math.Min(1, math.Sqrt(use.Covar().At(0, 0)))),
				base.AtVec(1) + rng.NormFloat64()*spread*math.Max(0.02, math.Min(1, math.Sqrt(use.Covar().At(1, 1))))})
			if kind == "bearing" {
				z.SetVec(0, z.AtVec(0)+rng.NormFloat64()*0.01*spread) // spread the bearing; the residual wraps it
			}
			at := scan
			if rng.IntN(4) == 0 {
				at = scan.Add(500 * time.Millisecond)
			}
			d, err := state.NewDetection(z, at, model)
			if err != nil {
				t.Fatal(err)
			}
			dets = append(dets, d)
		}
		out = append(out, equivScene{pred: pred, upd: upd, dets: dets, track: track, t: scan, general: fmt.Sprintf("%s seed %d scene %d", kind, seed, k)})
	}
	return out
}

func TestDistanceHypothesiserEqualsThePlainAlgorithm(t *testing.T) {
	measures := map[string]Measure{"Mahalanobis": Mahalanobis{}, "SquaredMahalanobis": SquaredMahalanobis{}, "Euclidean": Euclidean{}}
	passed, total := 0, 0
	for _, kind := range []string{"linear", "bearing"} {
		for _, sc := range equivScenes(t, kind, 120, 1) {
			for mname, m := range measures {
				for _, includeAll := range []bool{false, true} {
					gates := []float64{0.5, MahalanobisGate(2, 0.9), MahalanobisGate(2, 0.99), 6, math.Inf(1)}
					if mname == "SquaredMahalanobis" {
						gates = []float64{0.3, SquaredMahalanobisGate(2, 0.9), SquaredMahalanobisGate(2, 0.99), 30, math.Inf(1)}
					}
					if mname == "Euclidean" {
						gates = []float64{0.5, 5, 50, math.Inf(1)}
					}
					for _, gate := range gates {
						h, err := NewDistanceHypothesiser(sc.pred, sc.upd, m, gate, includeAll)
						if err != nil {
							t.Fatal(err)
						}
						got, gerr := h.Hypothesise(sc.track, sc.dets, sc.t)
						want, werr := refHypothesise(h, sc.track, sc.dets, sc.t)
						label := fmt.Sprintf("%s %s includeAll=%v gate=%v", sc.general, mname, includeAll, gate)
						if (gerr == nil) != (werr == nil) || (gerr != nil && gerr.Error() != werr.Error()) {
							t.Fatalf("%s: error %v, plain algorithm %v", label, gerr, werr)
						}
						if len(got) != len(want) {
							t.Fatalf("%s: %d hypotheses, plain algorithm %d", label, len(got), len(want))
						}
						for i := range got {
							if !sameHypothesis(got[i], want[i]) {
								t.Fatalf("%s: hypothesis %d differs\n got  %+v\n want %+v", label, i, got[i].Distance, want[i].Distance)
							}
						}
						if mname == "Mahalanobis" && !includeAll {
							total += len(sc.dets)
							passed += len(got) - 1
						}
					}
				}
			}
		}
	}
	// The scenes must exercise both outcomes, or the test proves little.
	if passed == 0 || passed >= total {
		t.Fatalf("degenerate scenes: %d detections passed the gate out of %d", passed, total)
	}
	t.Logf("Mahalanobis, gated: %d of %d detection-gate pairs passed", passed, total)
}

func TestPDAHypothesiserEqualsThePlainAlgorithm(t *testing.T) {
	for _, kind := range []string{"linear", "bearing"} {
		for _, sc := range equivScenes(t, kind, 120, 2) {
			for _, cfg := range []PDAConfig{
				{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.01},
				{PDetect: 0.8, PGate: 0.95},
				{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.02, IncludeAll: true},
			} {
				h, err := NewPDAHypothesiser(sc.pred, sc.upd, cfg)
				if err != nil {
					t.Fatal(err)
				}
				got, gerr := h.logWeights(sc.track, sc.dets, sc.t, nil)
				want, werr := refLogWeights(h, sc.track, sc.dets, sc.t)
				label := fmt.Sprintf("%s %+v", sc.general, cfg)
				if (gerr == nil) != (werr == nil) || (gerr != nil && gerr.Error() != werr.Error()) {
					t.Fatalf("%s: error %v, plain algorithm %v", label, gerr, werr)
				}
				if len(got) != len(want) {
					t.Fatalf("%s: %d hypotheses, plain algorithm %d", label, len(got), len(want))
				}
				for i := range got {
					if !sameBits(got[i].Weight, want[i].Weight) || !sameHypothesis(got[i].Hypothesis, want[i].Hypothesis) {
						t.Fatalf("%s: hypothesis %d differs: log weight %v, plain algorithm %v", label, i, got[i].Weight, want[i].Weight)
					}
				}
			}
		}
	}
}

// Bad input must produce the errors it always did, not be skipped by the
// pre-gate: a non-finite or wrong-length detection far outside the gate, and a
// covariance that is not positive definite.
func TestGateReportsBadInputLikeThePlainAlgorithm(t *testing.T) {
	sc := equivScenes(t, "linear", 1, 7)[0]
	far := func(vals ...float64) state.Detection {
		return state.Detection{Z: mat.NewVecDense(len(vals), vals), Time: sc.t}
	}
	inf, nan := math.Inf(1), math.NaN()
	for name, bad := range map[string]state.Detection{
		"+Inf, far":    far(1e9, inf),
		"NaN":          far(nan, 1e9),
		"wrong length": far(1e9, 1e9, 1e9),
		"nil Z":        {Time: sc.t},
	} {
		dets := append(slices.Clone(sc.dets), bad)
		h, _ := NewDistanceHypothesiser(sc.pred, sc.upd, Mahalanobis{}, MahalanobisGate(2, 0.99), false)
		_, gerr := h.Hypothesise(sc.track, dets, sc.t)
		_, werr := refHypothesise(h, sc.track, dets, sc.t)
		if gerr == nil || werr == nil || gerr.Error() != werr.Error() {
			t.Errorf("%s: error %v, plain algorithm %v", name, gerr, werr)
		}
		pda, _ := NewPDAHypothesiser(sc.pred, sc.upd, PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.01})
		_, gerr = pda.logWeights(sc.track, dets, sc.t, nil)
		_, werr = refLogWeights(pda, sc.track, dets, sc.t)
		if gerr == nil || werr == nil || gerr.Error() != werr.Error() {
			t.Errorf("%s (PDA): error %v, plain algorithm %v", name, gerr, werr)
		}
	}
}

// The cheap rejection must never turn away a detection the exact test accepts.
// Detections are placed along a ray at distances that straddle the gate, with
// both a diagonal and a strongly correlated S, and the pre-gate is compared
// with the exact squared distance.
func TestPreGateNeverRejectsWhatTheExactTestAccepts(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 5))
	checked, rejected := 0, 0
	for trial := 0; trial < 3000; trial++ {
		a, b := math.Pow(10, rng.Float64()*8-4), math.Pow(10, rng.Float64()*8-4)
		rho := (rng.Float64()*2 - 1) * 0.999999
		cov := mat.NewSymDense(2, []float64{a, rho * math.Sqrt(a*b), rho * math.Sqrt(a*b), b})
		var chol mat.Cholesky
		if !chol.Factorize(cov) {
			continue
		}
		mean := []float64{rng.NormFloat64() * 100, rng.NormFloat64() * 100}
		e := &measEntry{mp: state.MeasurementPrediction{Mean: mat.NewVecDense(2, mean), Covar: cov}, facOK: true, chol: chol}
		e.prepareGate(plainModel{})
		if !e.fast {
			t.Fatal("pre-gate not prepared")
		}
		bound := []float64{0.5, 4, 9.21, 25}[rng.IntN(4)]
		for k := 0; k < 20; k++ {
			dir := rng.Float64() * 2 * math.Pi
			r := math.Sqrt(bound) * (0.2 + 2.5*rng.Float64()) * math.Sqrt(math.Max(a, b))
			z := mat.NewVecDense(2, []float64{mean[0] + r*math.Cos(dir), mean[1] + r*math.Sin(dir)})
			nu := mat.NewVecDense(2, []float64{z.AtVec(0) - mean[0], z.AtVec(1) - mean[1]})
			var sol mat.VecDense
			if err := chol.SolveVecTo(&sol, nu); err != nil {
				continue
			}
			d2 := mat.Dot(nu, &sol)
			checked++
			if e.reject(z, bound) {
				rejected++
				if d2 <= bound {
					t.Fatalf("pre-gate rejected a detection with d² = %.17g ≤ bound %v (S = %v)", d2, bound, mat.Formatted(cov))
				}
			}
		}
	}
	if rejected == 0 || rejected == checked {
		t.Fatalf("degenerate: %d of %d rejected", rejected, checked)
	}
	t.Logf("%d of %d detections rejected early; none of them passed the exact test", rejected, checked)
}

// plainModel is a 2-component model whose residual is the plain difference.
type plainModel struct{ models.MeasurementModel }

func (plainModel) Residual(z, zp mat.Vector) *mat.VecDense {
	r := mat.NewVecDense(z.Len(), nil)
	for i := 0; i < z.Len(); i++ {
		r.SetVec(i, z.AtVec(i)-zp.AtVec(i))
	}
	return r
}
