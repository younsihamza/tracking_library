package association

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// Setting TRACKING_SCAN_INDEX_ALWAYS runs the whole package's tests with the
// scan index on for every associator call, however small, so that every
// association test also covers the index path.
func init() {
	if os.Getenv("TRACKING_SCAN_INDEX_ALWAYS") != "" {
		scanIndexMin = 0
	}
}

func sameHypotheses(label string, got []state.Hypothesis, gerr error, want []state.Hypothesis, werr error) error {
	if (gerr == nil) != (werr == nil) || (gerr != nil && gerr.Error() != werr.Error()) {
		return fmt.Errorf("%s: error %v, plain algorithm %v", label, gerr, werr)
	}
	if len(got) != len(want) {
		return fmt.Errorf("%s: %d hypotheses, plain algorithm %d", label, len(got), len(want))
	}
	for i := range got {
		if !sameHypothesis(got[i], want[i]) {
			return fmt.Errorf("%s: hypothesis %d differs: distance %v, plain algorithm %v", label, i, got[i].Distance, want[i].Distance)
		}
	}
	return nil
}

func sameWeighted(label string, got []Weighted, gerr error, want []Weighted, werr error) error {
	if (gerr == nil) != (werr == nil) || (gerr != nil && gerr.Error() != werr.Error()) {
		return fmt.Errorf("%s: error %v, plain algorithm %v", label, gerr, werr)
	}
	if len(got) != len(want) {
		return fmt.Errorf("%s: %d hypotheses, plain algorithm %d", label, len(got), len(want))
	}
	for i := range got {
		if !sameBits(got[i].Weight, want[i].Weight) || !sameHypothesis(got[i].Hypothesis, want[i].Hypothesis) {
			return fmt.Errorf("%s: hypothesis %d differs: log weight %v, plain algorithm %v", label, i, got[i].Weight, want[i].Weight)
		}
	}
	return nil
}

// The prepared scan must give exactly what the plain algorithm gives: the same
// detections, in the same order, to the last bit, and the same errors. The
// scenes mix linear and bearing sensors (the bearing wraps), detections with
// their own model, models that cannot be compared, and two detection times.
func TestScanHypothesisersEqualThePlainAlgorithm(t *testing.T) {
	skipped, kept, total := 0, 0, 0
	for _, kind := range []string{"linear", "bearing"} {
		for _, sc := range equivScenes(t, kind, 150, 11) {
			scan := NewScan(sc.dets)
			for _, mname := range []string{"Mahalanobis", "SquaredMahalanobis", "Euclidean"} {
				measure := map[string]Measure{"Mahalanobis": Mahalanobis{}, "SquaredMahalanobis": SquaredMahalanobis{}, "Euclidean": Euclidean{}}[mname]
				for _, includeAll := range []bool{false, true} {
					gates := []float64{0.5, MahalanobisGate(2, 0.9), MahalanobisGate(2, 0.99), 6, math.Inf(1)}
					if mname == "SquaredMahalanobis" {
						gates = []float64{0.3, SquaredMahalanobisGate(2, 0.9), SquaredMahalanobisGate(2, 0.99), 30, math.Inf(1)}
					}
					if mname == "Euclidean" {
						gates = []float64{0.5, 5, 50, math.Inf(1)}
					}
					for _, gate := range gates {
						h, err := NewDistanceHypothesiser(sc.pred, sc.upd, measure, gate, includeAll)
						if err != nil {
							t.Fatal(err)
						}
						got, gerr := h.HypothesiseScan(sc.track, scan, sc.t)
						want, werr := refHypothesise(h, sc.track, sc.dets, sc.t)
						label := fmt.Sprintf("%s %s includeAll=%v gate=%v", sc.general, mname, includeAll, gate)
						if err := sameHypotheses(label, got, gerr, want, werr); err != nil {
							t.Fatal(err)
						}
					}
				}
			}
			for _, cfg := range []PDAConfig{
				{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.01},
				{PDetect: 0.8, PGate: 0.95},
				{PDetect: 0.9, PGate: 0.5, ClutterDensity: 0.02},
				{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.02, IncludeAll: true},
			} {
				h, err := NewPDAHypothesiser(sc.pred, sc.upd, cfg)
				if err != nil {
					t.Fatal(err)
				}
				label := fmt.Sprintf("%s %+v", sc.general, cfg)
				got, gerr := h.logWeights(sc.track, sc.dets, sc.t, scan)
				want, werr := refLogWeights(h, sc.track, sc.dets, sc.t)
				if err := sameWeighted(label, got, gerr, want, werr); err != nil {
					t.Fatal(err)
				}
				if cfg.ClutterDensity > 0 {
					got, gerr = h.HypothesiseLogScan(sc.track, scan, sc.t)
					if err := sameWeighted(label+" (log)", got, gerr, want, werr); err != nil {
						t.Fatal(err)
					}
				}
				// The normalised weights too.
				plain, perr := h.HypothesiseWeighted(sc.track, sc.dets, sc.t)
				viaScan, serr := h.HypothesiseWeightedScan(sc.track, scan, sc.t)
				if err := sameWeighted(label+" (weighted)", viaScan, serr, plain, perr); err != nil {
					t.Fatal(err)
				}
				if !cfg.IncludeAll && cfg.ClutterDensity > 0 {
					total += len(sc.dets)
					kept += len(got) - 1
				}
			}
			// How much the index narrows the work, so the test can tell that it does.
			cache := newScanCache(sc.pred, sc.upd, sc.track.Last())
			c := scan.candidates(cache, func(e *measEntry) float64 { return 9.21 })
			skipped += len(sc.dets) - len(c)
		}
	}
	if skipped == 0 {
		t.Fatal("the index never left a detection out, so the test proves little")
	}
	if kept == 0 || kept >= total {
		t.Fatalf("degenerate scenes: %d detections passed the gate out of %d", kept, total)
	}
	t.Logf("the index left out %d detections before the pre-gate; %d of %d passed the PDA gate", skipped, kept, total)
}

// Bad detections are never skipped by the index: the plain algorithm reports
// them, so must the indexed one, with the same text.
func TestScanReportsBadInputLikeThePlainAlgorithm(t *testing.T) {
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
		for _, at := range []int{0, len(sc.dets) / 2, len(sc.dets)} { // first, middle, last
			dets := slices.Insert(slices.Clone(sc.dets), at, bad)
			scan := NewScan(dets)
			h, _ := NewDistanceHypothesiser(sc.pred, sc.upd, Mahalanobis{}, MahalanobisGate(2, 0.99), false)
			got, gerr := h.HypothesiseScan(sc.track, scan, sc.t)
			want, werr := refHypothesise(h, sc.track, dets, sc.t)
			if gerr == nil || werr == nil {
				t.Fatalf("%s at %d: no error (%v, %v)", name, at, gerr, werr)
			}
			if err := sameHypotheses(name, got, gerr, want, werr); err != nil {
				t.Error(err)
			}
			pda, _ := NewPDAHypothesiser(sc.pred, sc.upd, PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.01})
			gw, gerr := pda.HypothesiseLogScan(sc.track, scan, sc.t)
			ww, werr := refLogWeights(pda, sc.track, dets, sc.t)
			if gerr == nil || werr == nil {
				t.Fatalf("%s (PDA) at %d: no error", name, at)
			}
			if err := sameWeighted(name+" (PDA)", gw, gerr, ww, werr); err != nil {
				t.Error(err)
			}
		}
	}
}

// The candidates must include every detection the pre-gate does not reject,
// for detections placed on both sides of the gate edge along each coordinate.
func TestScanCandidatesAreASupersetOfWhatThePreGateKeeps(t *testing.T) {
	kept, left := 0, 0
	for _, kind := range []string{"linear", "bearing"} {
		for _, sc := range equivScenes(t, kind, 200, 21) {
			scan := NewScan(sc.dets)
			cache := newScanCache(sc.pred, sc.upd, sc.track.Last())
			for _, bound := range []float64{0.5, 4, 9.21, 25, math.Inf(1)} {
				cand := scan.candidates(cache, func(*measEntry) float64 { return bound })
				if !slices.IsSorted(cand) || len(slices.Compact(slices.Clone(cand))) != len(cand) {
					t.Fatalf("%s: candidates not strictly ascending: %v", sc.general, cand)
				}
				in := map[int]bool{}
				for _, i := range cand {
					in[i] = true
				}
				for i := range sc.dets {
					e := cache.entry(&sc.dets[i])
					if e.reject(sc.dets[i].Z, bound) {
						left++
						continue
					}
					kept++
					if !in[i] {
						t.Fatalf("%s bound %v: detection %d passes the pre-gate but is not a candidate", sc.general, bound, i)
					}
				}
			}
		}
	}
	if kept == 0 || left == 0 {
		t.Fatalf("degenerate: kept %d, left out %d", kept, left)
	}
}

// Detections placed exactly on the edge of the gate along one coordinate must
// not be lost to rounding in the index.
func TestScanKeepsDetectionsOnTheGateEdge(t *testing.T) {
	sc := equivScenes(t, "linear", 1, 3)[0]
	cache := newScanCache(sc.pred, sc.upd, sc.track.Last())
	e0 := cache.entry(&sc.dets[0])
	for _, bound := range []float64{1, 4, 9.21} {
		var dets []state.Detection
		for _, f := range []float64{-1, 1} {
			for _, scale := range []float64{1 - 1e-12, 1, 1 + 1e-12, 1 + 1e-6, 1 - 1e-6} {
				r := math.Sqrt(bound*(1+gateSlack)*e0.diag[0]) * scale
				z := mat.NewVecDense(2, []float64{e0.mean[0] + f*r, e0.mean[1]})
				dets = append(dets, state.Detection{Z: z, Time: sc.dets[0].Time, Model: sc.dets[0].Model})
			}
		}
		scan := NewScan(dets)
		cache := newScanCache(sc.pred, sc.upd, sc.track.Last())
		cand := scan.candidates(cache, func(*measEntry) float64 { return bound })
		for i := range dets {
			e := cache.entry(&dets[i])
			if !e.reject(dets[i].Z, bound) && !slices.Contains(cand, i) {
				t.Fatalf("bound %v: detection %d at the gate edge passes the pre-gate but was left out", bound, i)
			}
		}
	}
}

// With no scan to share, a hypothesiser's scan methods and its plain ones agree
// for a scan with no detections.
func TestScanOfNoDetections(t *testing.T) {
	sc := equivScenes(t, "linear", 1, 5)[0]
	h, _ := NewDistanceHypothesiser(sc.pred, sc.upd, Mahalanobis{}, 3, false)
	got, err := h.HypothesiseScan(sc.track, NewScan(nil), sc.t)
	if err != nil || len(got) != 1 || !got[0].Missed() {
		t.Fatalf("got %v, %v; want only the missed detection", got, err)
	}
}

// allAngles makes both components of a model wrap, so that no coordinate can be
// used to narrow the search and every detection must be a candidate.
type allAngles struct{ models.MeasurementModel }

func (allAngles) AngleIndices() []int { return []int{0, 1} }

func (allAngles) Residual(z, zp mat.Vector) *mat.VecDense {
	r := mat.NewVecDense(z.Len(), nil)
	for i := 0; i < z.Len(); i++ {
		r.SetVec(i, math.Remainder(z.AtVec(i)-zp.AtVec(i), 2*math.Pi))
	}
	return r
}

func TestScanWithOnlyWrappingCoordinates(t *testing.T) {
	sc := equivScenes(t, "linear", 1, 9)[0]
	model := allAngles{sc.upd.DefaultModel()}
	dets := make([]state.Detection, len(sc.dets))
	for i, d := range sc.dets {
		dets[i] = state.Detection{Z: d.Z, Time: sc.t, Model: model}
	}
	scan := NewScan(dets)
	h, _ := NewDistanceHypothesiser(sc.pred, sc.upd, Mahalanobis{}, MahalanobisGate(2, 0.99), false)
	got, gerr := h.HypothesiseScan(sc.track, scan, sc.t)
	want, werr := refHypothesise(h, sc.track, dets, sc.t)
	if err := sameHypotheses("wrapping", got, gerr, want, werr); err != nil {
		t.Fatal(err)
	}
	cache := newScanCache(sc.pred, sc.upd, sc.track.Last())
	if c := scan.candidates(cache, func(*measEntry) float64 { return 9.21 }); len(c) != len(dets) {
		t.Fatalf("%d candidates of %d detections; with every coordinate wrapping there is nothing to narrow by", len(c), len(dets))
	}
}

// The index must narrow by the most selective coordinate: here the first
// coordinate holds the detections in a wide spread and the second in a narrow
// band around the prediction, so only the second can help.
func TestScanNarrowsByTheMostSelectiveCoordinate(t *testing.T) {
	sc := equivScenes(t, "linear", 1, 4)[0]
	cache := newScanCache(sc.pred, sc.upd, sc.track.Last())
	e := cache.entry(&sc.dets[0])
	var dets []state.Detection
	for i := 0; i < 400; i++ {
		x := e.mean[0] + (float64(i)-200)*math.Sqrt(e.diag[0])*0.05 // spread over ±10 σ
		y := e.mean[1] + 1000*math.Sqrt(e.diag[1])*(1+float64(i))   // all far in y
		dets = append(dets, state.Detection{Z: mat.NewVecDense(2, []float64{x, y}), Time: sc.dets[0].Time, Model: sc.dets[0].Model})
	}
	cache = newScanCache(sc.pred, sc.upd, sc.track.Last())
	c := NewScan(dets).candidates(cache, func(*measEntry) float64 { return 9.21 })
	if len(c) != 0 {
		t.Fatalf("%d candidates; every detection is far in y, so the second coordinate leaves none", len(c))
	}
}

// Detections a few units in the last place either side of the gate edge: the
// index must return every one the pre-gate keeps, whichever way rounding went.
func TestScanKeepsDetectionsWithinRoundingOfTheGateEdge(t *testing.T) {
	for _, seed := range []uint64{1, 2, 3, 4, 5, 6} {
		sc := equivScenes(t, "linear", 1, seed)[0]
		cache := newScanCache(sc.pred, sc.upd, sc.track.Last())
		e := cache.entry(&sc.dets[0])
		for _, bound := range []float64{1, 4, 9.21, 25} {
			edge := e.mean[0] + math.Sqrt(bound*(1+gateSlack)*e.diag[0])
			for _, side := range []float64{-1, 1} {
				var dets []state.Detection
				for _, start := range []float64{edge, e.mean[0] - (edge - e.mean[0])} {
					z := start
					for k := 0; k < 24; k++ { // 24 steps outwards then inwards
						z = math.Nextafter(z, start+side*1)
						dets = append(dets, state.Detection{Z: mat.NewVecDense(2, []float64{z, e.mean[1]}), Time: sc.dets[0].Time, Model: sc.dets[0].Model})
					}
					z = start
					for k := 0; k < 24; k++ {
						z = math.Nextafter(z, start-side*1)
						dets = append(dets, state.Detection{Z: mat.NewVecDense(2, []float64{z, e.mean[1]}), Time: sc.dets[0].Time, Model: sc.dets[0].Model})
					}
				}
				cache := newScanCache(sc.pred, sc.upd, sc.track.Last())
				cand := NewScan(dets).candidates(cache, func(*measEntry) float64 { return bound })
				for i := range dets {
					if !cache.entry(&dets[i]).reject(dets[i].Z, bound) && !slices.Contains(cand, i) {
						t.Fatalf("seed %d bound %v: detection %d (%v) passes the pre-gate but was left out", seed, bound, i, dets[i].Z.AtVec(0))
					}
				}
			}
		}
	}
}
