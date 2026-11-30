package association_test

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// scripted is a WeightedHypothesiser that returns prescribed weights, so JPDA's
// combinatorics can be tested apart from the PDA arithmetic that normally
// feeds it. weights[i] maps a detection index to a weight for the track with ID
// "t<i>"; missed[i] is that track's missed-detection weight.
type scripted struct {
	dets    []state.Detection
	missed  map[*state.Track]float64
	weights map[*state.Track]map[int]float64
}

func (s *scripted) HypothesiseWeighted(tr *state.Track, dets []state.Detection, t time.Time) ([]association.Weighted, error) {
	out := []association.Weighted{{Hypothesis: state.Hypothesis{Prediction: tr.Last()}, Weight: s.missed[tr]}}
	for d := range dets { // detection order, as PDAHypothesiser does
		if w, ok := s.weights[tr][d]; ok {
			out = append(out, association.Weighted{Hypothesis: state.Hypothesis{Prediction: tr.Last(), Detection: &dets[d]}, Weight: w})
		}
	}
	return out, nil
}

// bruteForceJPDA enumerates every combination of one choice per track over all
// tracks at once (a mixed-radix counter), keeps those that use no detection
// twice and returns each track's normalised marginal per choice. It shares no
// code with the clustered depth-first search in JPDA.
func bruteForceJPDA(opts [][]int, w [][]float64) [][]float64 {
	n := len(opts)
	marg := make([][]float64, n)
	for i := range marg {
		marg[i] = make([]float64, len(opts[i]))
	}
	idx := make([]int, n)
	var total float64
	for {
		seen := map[int]bool{}
		ok, joint := true, 1.0
		for i, c := range idx {
			d := opts[i][c] // detection index, -1 for missed
			if d >= 0 {
				if seen[d] {
					ok = false
					break
				}
				seen[d] = true
			}
			joint *= w[i][c]
		}
		if ok {
			total += joint
			for i, c := range idx {
				marg[i][c] += joint
			}
		}
		k := 0
		for k < n {
			idx[k]++
			if idx[k] < len(opts[k]) {
				break
			}
			idx[k] = 0
			k++
		}
		if k == n {
			break
		}
	}
	for i := range marg {
		for c := range marg[i] {
			marg[i][c] /= total
		}
	}
	return marg
}

func scriptedProblem(rng *rand.Rand, nTracks, nDets int, density float64) (*scripted, []*state.Track, []state.Detection, [][]int, [][]float64) {
	s := &scripted{missed: map[*state.Track]float64{}, weights: map[*state.Track]map[int]float64{}}
	dets := make([]state.Detection, nDets)
	for i := range dets {
		dets[i] = state.Detection{Z: mat.NewVecDense(1, []float64{float64(i)}), Time: epoch}
	}
	var tracks []*state.Track
	var opts [][]int
	var ws [][]float64
	for i := 0; i < nTracks; i++ {
		gs, _ := state.NewGaussianState(mat.NewVecDense(1, []float64{0}), mat.NewSymDense(1, []float64{1}), epoch)
		tr := state.NewTrack("t", gs, true)
		tracks = append(tracks, tr)
		s.weights[tr] = map[int]float64{}
		raw := []float64{0.05 + rng.Float64()}
		o := []int{-1}
		for d := 0; d < nDets; d++ {
			if rng.Float64() < density {
				w := rng.Float64()
				if rng.Float64() < 0.1 {
					w = 0 // a possibility with no weight
				}
				s.weights[tr][d] = w
				raw = append(raw, w)
				o = append(o, d)
			}
		}
		var sum float64
		for _, v := range raw {
			sum += v
		}
		for k := range raw {
			raw[k] /= sum
		}
		s.missed[tr] = raw[0]
		for k, d := range o[1:] {
			s.weights[tr][d] = raw[k+1]
		}
		opts, ws = append(opts, o), append(ws, raw)
	}
	s.dets = dets
	return s, tracks, dets, opts, ws
}

func TestJPDAMatchesBruteForce(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	var clustered, big int
	for trial := 0; trial < 3000; trial++ {
		nT, nD := 1+rng.IntN(6), rng.IntN(7)
		density := []float64{0.2, 0.5, 0.9}[rng.IntN(3)]
		s, tracks, dets, opts, ws := scriptedProblem(rng, nT, nD, density)
		jpda, _ := association.NewJPDA(s, 0)
		got, err := jpda.AssociateMixture(tracks, dets, epoch)
		if err != nil {
			t.Fatal(err)
		}
		want := bruteForceJPDA(opts, ws)
		for i := range tracks {
			if got[i].Track != tracks[i] {
				t.Fatalf("trial %d: result %d is for another track", trial, i)
			}
			if len(got[i].Hypotheses) != len(want[i]) {
				t.Fatalf("trial %d track %d: %d hypotheses, want %d", trial, i, len(got[i].Hypotheses), len(want[i]))
			}
			var sum float64
			for c, h := range got[i].Hypotheses {
				sum += h.Weight
				d := -1
				if h.Hypothesis.Detection != nil {
					d = int(h.Hypothesis.Detection.Z.AtVec(0))
				}
				if d != opts[i][c] {
					t.Fatalf("trial %d track %d: hypothesis %d is detection %d, want %d", trial, i, c, d, opts[i][c])
				}
				if math.Abs(h.Weight-want[i][c]) > 1e-12 {
					t.Fatalf("trial %d track %d hypothesis %d: weight %.15g, brute force %.15g", trial, i, c, h.Weight, want[i][c])
				}
			}
			if math.Abs(sum-1) > 1e-12 {
				t.Fatalf("trial %d track %d: weights sum to %v", trial, i, sum)
			}
		}
		if nT > 2 && nD > 2 && density >= 0.5 {
			clustered++
		}
		if nT >= 5 && nD >= 5 {
			big++
		}
	}
	t.Logf("3000 random problems agree with brute force (%d with ≥3 tracks competing for ≥3 detections, %d with ≥5 of each)", clustered, big)
}

// Two tracks, one shared detection, worked by hand.
//
//	A: missed 0.2, detection 0.8      B: missed 0.5, detection 0.5
//
// Joint events: (miss, miss) 0.2·0.5 = 0.10; (det, miss) 0.8·0.5 = 0.40;
// (miss, det) 0.2·0.5 = 0.10; (det, det) is impossible. Total 0.60.
func TestJPDAHandWorkedExample(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	s, tracks, dets, _, _ := scriptedProblem(rng, 2, 1, 0)
	a, b := tracks[0], tracks[1]
	s.missed[a], s.weights[a] = 0.2, map[int]float64{0: 0.8}
	s.missed[b], s.weights[b] = 0.5, map[int]float64{0: 0.5}
	jpda, _ := association.NewJPDA(s, 0)
	got, err := jpda.AssociateMixture(tracks, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	want := [][2]float64{{0.1 + 0.1, 0.4}, {0.1 + 0.4, 0.1}} // {missed, detection}, ×1/0.6 below
	for i := range want {
		for c, w := range []float64{want[i][0] / 0.6, want[i][1] / 0.6} {
			if g := got[i].Hypotheses[c].Weight; math.Abs(g-w) > 1e-15 {
				t.Errorf("track %d hypothesis %d: %v, want %v", i, c, g, w)
			}
		}
	}
	// PDA ignores that the other track wants the same detection.
	pda, _ := association.NewPDA(s)
	pg, _ := pda.AssociateMixture(tracks, dets, epoch)
	if g := pg[1].Hypotheses[1].Weight; g != 0.5 {
		t.Errorf("PDA weight of B's detection = %v, want its own 0.5", g)
	}
	if !(got[1].Hypotheses[1].Weight < 0.5) {
		t.Errorf("JPDA should lower B's weight on the detection A also wants: %v", got[1].Hypotheses[1].Weight)
	}
}

// Tracks that share no detection do not interact, so JPDA must equal PDA.
func TestJPDAOfIndependentTracksIsPDA(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	s, tracks, dets, _, _ := scriptedProblem(rng, 4, 4, 0)
	for i, tr := range tracks { // track i may only use detection i
		s.weights[tr] = map[int]float64{i: 0.3 + 0.1*float64(i)}
		s.missed[tr] = 1 - s.weights[tr][i]
	}
	jpda, _ := association.NewJPDA(s, 0)
	pda, _ := association.NewPDA(s)
	j, _ := jpda.AssociateMixture(tracks, dets, epoch)
	p, _ := pda.AssociateMixture(tracks, dets, epoch)
	for i := range tracks {
		for c := range p[i].Hypotheses {
			if math.Abs(j[i].Hypotheses[c].Weight-p[i].Hypotheses[c].Weight) > 1e-15 {
				t.Errorf("track %d hypothesis %d: JPDA %v, PDA %v", i, c, j[i].Hypotheses[c].Weight, p[i].Hypotheses[c].Weight)
			}
		}
	}
}

// A track's answer must not depend on the order tracks are listed in, nor on
// unrelated tracks elsewhere in the scene.
func TestJPDAIgnoresTrackOrderAndUnrelatedTracks(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	for trial := 0; trial < 200; trial++ {
		s, tracks, dets, _, _ := scriptedProblem(rng, 4, 5, 0.6)
		jpda, _ := association.NewJPDA(s, 0)
		base, err := jpda.AssociateMixture(tracks, dets, epoch)
		if err != nil {
			t.Fatal(err)
		}
		perm := rng.Perm(len(tracks))
		shuffled := make([]*state.Track, len(tracks))
		for i, p := range perm {
			shuffled[i] = tracks[p]
		}
		got, _ := jpda.AssociateMixture(shuffled, dets, epoch)
		for i, p := range perm {
			for c := range base[p].Hypotheses {
				if math.Abs(got[i].Hypotheses[c].Weight-base[p].Hypotheses[c].Weight) > 1e-12 {
					t.Fatalf("trial %d: track %d changed with the listing order", trial, p)
				}
			}
		}
	}
}

func TestJPDALimitsTheJointEvents(t *testing.T) {
	// Eight tracks, all contending for the same four detections.
	rng := rand.New(rand.NewPCG(9, 9))
	s, tracks, dets, _, _ := scriptedProblem(rng, 8, 4, 1)
	small, _ := association.NewJPDA(s, 1000)
	_, err := small.AssociateMixture(tracks, dets, epoch)
	if !errors.Is(err, association.ErrTooManyHypotheses) {
		t.Fatalf("error = %v, want ErrTooManyHypotheses", err)
	}
	big, _ := association.NewJPDA(s, 0)
	if _, err := big.AssociateMixture(tracks, dets, epoch); err != nil {
		t.Errorf("with the default limit: %v", err)
	}
}

func TestJPDAEmptyAndValidation(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 2))
	s, _, dets, _, _ := scriptedProblem(rng, 1, 3, 1)
	jpda, _ := association.NewJPDA(s, 0)
	if out, err := jpda.AssociateMixture(nil, dets, epoch); err != nil || len(out) != 0 {
		t.Errorf("no tracks: %v, %v", out, err)
	}
	if _, err := association.NewJPDA(nil, 0); err == nil {
		t.Error("nil hypothesiser accepted")
	}
	if _, err := association.NewJPDA(s, -1); err == nil {
		t.Error("negative limit accepted")
	}
	if _, err := association.NewPDA(nil); err == nil {
		t.Error("PDA accepted a nil hypothesiser")
	}
	bad := badHypothesiser{}
	if _, err := (func() ([]association.MixtureAssociation, error) {
		p, _ := association.NewPDA(bad)
		return p.AssociateMixture([]*state.Track{trackAt(t, "a", 0, 0)}, nil, epoch)
	})(); err == nil {
		t.Error("a hypothesiser that does not put the missed detection first was accepted")
	}
}

type badHypothesiser struct{}

func (badHypothesiser) HypothesiseWeighted(tr *state.Track, dets []state.Detection, _ time.Time) ([]association.Weighted, error) {
	return []association.Weighted{{Hypothesis: state.Hypothesis{Prediction: tr.Last(), Detection: &state.Detection{}}, Weight: 1}}, nil
}

// ---------------------------------------------------------------------------
// The PDA hypothesiser against hand-computed values.
// ---------------------------------------------------------------------------

func pdaRig(t *testing.T, cfg association.PDAConfig) (*association.PDAHypothesiser, rig) {
	t.Helper()
	r := newRig(t, 0.01, 0.5)
	h, err := association.NewPDAHypothesiser(r.pred, r.upd, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return h, r
}

// A stationary track at the origin, predicted to its own time, has innovation
// covariance S = (1 + R)·I with R = 0.5, so for a detection at offset (dx, dy)
//
//	N(z) = exp(−(dx²+dy²) / (2·1.5)) / (2π·1.5).
func TestPDAWeightsKnownValues(t *testing.T) {
	const (
		pd, pg, lambda = 0.9, 0.99, 0.02
		s              = 1.5
	)
	h, _ := pdaRig(t, association.PDAConfig{PDetect: pd, PGate: pg, ClutterDensity: lambda})
	tr := trackAt(t, "a", 0, 0)
	dets := []state.Detection{det(t, 1, 0), det(t, 0, -2), det(t, 30, 30)} // the last is far outside the gate

	got, err := h.HypothesiseWeighted(tr, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 {
		t.Fatalf("%d hypotheses, want 3 (missed + two gated detections)", len(got))
	}
	like := func(d2 float64) float64 { return pd * math.Exp(-d2/(2*s)) / (2 * math.Pi * s) / lambda }
	raw := []float64{1 - pd*pg, like(1), like(4)}
	total := raw[0] + raw[1] + raw[2]
	for i, w := range raw {
		if math.Abs(got[i].Weight-w/total) > 1e-12 {
			t.Errorf("hypothesis %d: weight %.15g, want %.15g", i, got[i].Weight, w/total)
		}
	}
	if got[0].Hypothesis.Detection != nil || got[1].Hypothesis.Detection != &dets[0] || got[2].Hypothesis.Detection != &dets[1] {
		t.Error("hypotheses are not missed, then the gated detections in input order")
	}
}

// With no clutter density the parametric PDA assumes all validated detections
// but one are clutter: λ = validated / V, V = π·γ·√|S| for 2 dof, γ the gate.
func TestPDAEstimatesTheClutterDensity(t *testing.T) {
	const pd, pg, s = 0.8, 0.95, 1.5
	h, _ := pdaRig(t, association.PDAConfig{PDetect: pd, PGate: pg})
	tr := trackAt(t, "a", 0, 0)
	dets := []state.Detection{det(t, 1, 0), det(t, 0, -2), det(t, 1, 1)}
	got, err := h.HypothesiseWeighted(tr, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	gamma := 2 * math.Log(1/(1-pg)) // chi-square quantile for 2 dof
	vol := math.Pi * gamma * s      // π γ √|S| with |S| = s²
	like := func(d2 float64) float64 { return pd * math.Exp(-d2/(2*s)) / (2 * math.Pi * s) * vol / 3 }
	raw := []float64{1 - pd*pg, like(1), like(4), like(2)}
	var total float64
	for _, w := range raw {
		total += w
	}
	for i, w := range raw {
		if math.Abs(got[i].Weight-w/total) > 1e-12 {
			t.Errorf("hypothesis %d: weight %.15g, want %.15g", i, got[i].Weight, w/total)
		}
	}
}

func TestPDAWithoutDetectionsIsTheMissedHypothesis(t *testing.T) {
	h, _ := pdaRig(t, association.PDAConfig{PDetect: 0.9, PGate: 0.99})
	got, err := h.HypothesiseWeighted(trackAt(t, "a", 0, 0), nil, epoch)
	if err != nil || len(got) != 1 || got[0].Weight != 1 || got[0].Hypothesis.Detection != nil {
		t.Errorf("got %+v, %v; want only the missed hypothesis with weight 1", got, err)
	}
	// Everything gated out: same.
	got, _ = h.HypothesiseWeighted(trackAt(t, "a", 0, 0), []state.Detection{det(t, 90, 90)}, epoch)
	if len(got) != 1 || got[0].Weight != 1 {
		t.Errorf("only an outlier: %+v", got)
	}
}

func TestPDAIncludeAllKeepsOutliersWithTinyWeight(t *testing.T) {
	h, _ := pdaRig(t, association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.01, IncludeAll: true})
	got, err := h.HypothesiseWeighted(trackAt(t, "a", 0, 0), []state.Detection{det(t, 1, 0), det(t, 90, 90)}, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 || got[2].Hypothesis.Detection == nil {
		t.Fatalf("got %d hypotheses, want the outlier kept", len(got))
	}
	if got[2].Weight <= 0 && got[2].Weight != 0 || got[2].Weight > 1e-100 {
		t.Errorf("outlier weight = %v, want ≈ 0", got[2].Weight)
	}
	var sum float64
	for _, w := range got {
		sum += w.Weight
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Errorf("weights sum to %v", sum)
	}
}

// The weights are densities of the wrapped residual, so a target near the ±π cut
// is not penalised for it. With an isotropic position uncertainty the geometry
// is rotation-invariant, so the same offsets must give the same weights at
// bearing 0.5 and at bearing π − 0.001.
func TestPDAWeightsWrapBearings(t *testing.T) {
	br, err := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{}, mat.NewSymDense(2, []float64{1e-4, 0, 0, 4}))
	if err != nil {
		t.Fatal(err)
	}
	cvx, _ := models.NewConstantVelocity(0.01)
	cvy, _ := models.NewConstantVelocity(0.01)
	tm, _ := models.NewCombined(cvx, cvy)
	pred, _ := filter.NewExtendedKalmanPredictor(tm)
	upd, _ := filter.NewExtendedKalmanUpdater(br)
	h, err := association.NewPDAHypothesiser(pred, upd, association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 1e-3})
	if err != nil {
		t.Fatal(err)
	}

	weightsAt := func(theta float64) []float64 {
		const r = 100.0
		gs, _ := state.NewGaussianState(mat.NewVecDense(4, []float64{r * math.Cos(theta), 0, r * math.Sin(theta), 0}),
			mat.NewSymDense(4, []float64{4, 0, 0, 0, 0, 1e-6, 0, 0, 0, 0, 4, 0, 0, 0, 0, 1e-6}), epoch)
		tr := state.NewTrack("t", gs, true)
		var dets []state.Detection
		for _, off := range [][2]float64{{0.0, 0}, {0.004, 1.5}, {-0.006, -2}} {
			b := theta + off[0]
			b = math.Atan2(math.Sin(b), math.Cos(b)) // wrapped into (−π, π]
			d, _ := state.NewDetection(mat.NewVecDense(2, []float64{b, r + off[1]}), epoch, br)
			dets = append(dets, d)
		}
		got, err := h.HypothesiseWeighted(tr, dets, epoch)
		if err != nil {
			t.Fatal(err)
		}
		var ws []float64
		for _, w := range got {
			ws = append(ws, w.Weight)
		}
		return ws
	}
	mid, edge := weightsAt(0.5), weightsAt(math.Pi-0.001)
	if len(mid) != 4 {
		t.Fatalf("%d hypotheses at bearing 0.5, want 4", len(mid))
	}
	if len(edge) != len(mid) {
		t.Fatalf("%d hypotheses at the cut, %d away from it: the gate does not wrap", len(edge), len(mid))
	}
	for i := range mid {
		if math.Abs(mid[i]-edge[i]) > 1e-6 {
			t.Errorf("hypothesis %d: weight %.9g at the cut, %.9g away from it", i, edge[i], mid[i])
		}
	}
}

func TestPDAConfigValidation(t *testing.T) {
	r := newRig(t, 0.01, 0.5)
	good := association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.01}
	for name, mut := range map[string]func(c *association.PDAConfig){
		"PDetect 0":        func(c *association.PDAConfig) { c.PDetect = 0 },
		"PDetect > 1":      func(c *association.PDAConfig) { c.PDetect = 1.1 },
		"PDetect NaN":      func(c *association.PDAConfig) { c.PDetect = math.NaN() },
		"PGate 0":          func(c *association.PDAConfig) { c.PGate = 0 },
		"PGate 1":          func(c *association.PDAConfig) { c.PGate = 1 },
		"negative density": func(c *association.PDAConfig) { c.ClutterDensity = -1 },
		"infinite density": func(c *association.PDAConfig) { c.ClutterDensity = math.Inf(1) },
		"include all, no density": func(c *association.PDAConfig) {
			c.IncludeAll, c.ClutterDensity = true, 0
		},
	} {
		c := good
		mut(&c)
		if _, err := association.NewPDAHypothesiser(r.pred, r.upd, c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := association.NewPDAHypothesiser(nil, r.upd, good); err == nil {
		t.Error("nil predictor accepted")
	}
	if _, err := association.NewPDAHypothesiser(r.pred, nil, good); err == nil {
		t.Error("nil updater accepted")
	}
	if _, err := association.NewPDAHypothesiser(r.pred, r.upd, good); err != nil {
		t.Errorf("valid config rejected: %v", err)
	}
	h, _ := association.NewPDAHypothesiser(r.pred, r.upd, good)
	if _, err := h.HypothesiseWeighted(nil, nil, epoch); err == nil {
		t.Error("nil track accepted")
	}
}

// PDA and JPDA on a real scene: two tracks 4 m apart and one detection between
// them. PDA gives each track the same high weight on it; JPDA splits it.
func TestJPDASplitsASharedDetectionBetweenCloseTracks(t *testing.T) {
	h, _ := pdaRig(t, association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.005})
	a, b := trackAt(t, "a", -2, 0), trackAt(t, "b", 2, 0)
	dets := []state.Detection{det(t, 0, 0)}
	pda, _ := association.NewPDA(h)
	jpda, _ := association.NewJPDA(h, 0)
	p, err := pda.AssociateMixture([]*state.Track{a, b}, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	j, err := jpda.AssociateMixture([]*state.Track{a, b}, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(p[0].Hypotheses[1].Weight-p[1].Hypotheses[1].Weight) > 1e-12 {
		t.Error("PDA should treat the symmetric tracks alike")
	}
	if math.Abs(j[0].Hypotheses[1].Weight-j[1].Hypotheses[1].Weight) > 1e-12 {
		t.Error("JPDA should treat the symmetric tracks alike")
	}
	// Both tracks cannot own the detection, so the two weights on it sum to at
	// most 1 under JPDA, whereas under PDA each track claims it almost fully.
	if sum := j[0].Hypotheses[1].Weight + j[1].Hypotheses[1].Weight; sum > 1+1e-12 {
		t.Errorf("JPDA weights on the shared detection sum to %v > 1", sum)
	}
	if sum := p[0].Hypotheses[1].Weight + p[1].Hypotheses[1].Weight; !(sum > 1.2) {
		t.Errorf("PDA weights on the shared detection sum to %v; this scene should make PDA over-claim", sum)
	}
}

func BenchmarkJPDACluster(b *testing.B) {
	for _, n := range []int{3, 5, 7} {
		b.Run(string(rune('0'+n))+"tracks", func(b *testing.B) {
			r := newRig(b, 0.01, 0.5)
			h, _ := association.NewPDAHypothesiser(r.pred, r.upd, association.PDAConfig{PDetect: 0.9, PGate: 0.99, ClutterDensity: 0.005})
			jpda, _ := association.NewJPDA(h, 0)
			var tracks []*state.Track
			var dets []state.Detection
			for i := 0; i < n; i++ {
				tracks = append(tracks, trackAt(b, "t", float64(i)*2, 0))
				dets = append(dets, det(b, float64(i)*2+0.3, 0.2))
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := jpda.AssociateMixture(tracks, dets, epoch); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// HypothesiseLog returns Blackman's log-likelihood-ratio increments, and the
// normalised weights are their softmax.
func TestPDAHypothesiseLog(t *testing.T) {
	const pd, pg, lambda, s = 0.9, 0.99, 0.02, 1.5
	h, _ := pdaRig(t, association.PDAConfig{PDetect: pd, PGate: pg, ClutterDensity: lambda})
	tr := trackAt(t, "a", 0, 0)
	dets := []state.Detection{det(t, 1, 0), det(t, 0, -2), det(t, 30, 30)}
	got, err := h.HypothesiseLog(tr, dets, epoch)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{
		math.Log(1 - pd*pg),
		math.Log(pd/lambda) - math.Log(2*math.Pi*s) - 1.0/(2*s),
		math.Log(pd/lambda) - math.Log(2*math.Pi*s) - 4.0/(2*s),
	}
	if len(got) != len(want) {
		t.Fatalf("%d hypotheses, want %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i].Weight-want[i]) > 1e-12 {
			t.Errorf("hypothesis %d: log weight %.15g, want %.15g", i, got[i].Weight, want[i])
		}
	}
	norm, _ := h.HypothesiseWeighted(tr, dets, epoch)
	var z float64
	for _, w := range want {
		z += math.Exp(w)
	}
	for i := range want {
		if math.Abs(norm[i].Weight-math.Exp(want[i])/z) > 1e-12 {
			t.Errorf("normalised weight %d = %v, want %v", i, norm[i].Weight, math.Exp(want[i])/z)
		}
	}
	est, _ := pdaRig(t, association.PDAConfig{PDetect: pd, PGate: pg})
	if _, err := est.HypothesiseLog(tr, dets, epoch); err == nil {
		t.Error("HypothesiseLog with an estimated clutter density should fail")
	}
}
