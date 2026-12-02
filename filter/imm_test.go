package filter_test

import (
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
	"github.com/younsihamza/tracking_library/state"
)

// immRig is a position sensor (σ = 3 m per axis) and constant-velocity /
// coordinated-turn motion models for a manoeuvring target.
type immRig struct {
	sensor *models.LinearGaussian
	upd    filter.Updater
	cv     models.TransitionModel
	turn   func(omega float64) models.TransitionModel
}

func newIMMRig(t testing.TB) immRig {
	t.Helper()
	sensor, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{9, 0, 0, 9}))
	if err != nil {
		t.Fatal(err)
	}
	upd, _ := filter.NewKalmanUpdater(sensor)
	cvx, _ := models.NewConstantVelocity(0.05)
	cvy, _ := models.NewConstantVelocity(0.05)
	cv, _ := models.NewCombined(cvx, cvy)
	return immRig{sensor, upd, cv, func(omega float64) models.TransitionModel {
		m, err := models.NewKnownTurnRate(0.05, 0.05, omega)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}}
}

func (r immRig) mode(tm models.TransitionModel) filter.Mode {
	p, _ := filter.NewKalmanPredictor(tm)
	return filter.Mode{Predictor: p, Updater: r.upd}
}

func (r immRig) prior(t testing.TB, modes int, probs []float64) filter.IMMState {
	t.Helper()
	gs, err := state.NewGaussianState(mat.NewVecDense(4, []float64{0, 3, 0, 1}),
		mat.NewSymDense(4, []float64{9, 0, 0, 0, 0, 1, 0, 0, 0, 0, 9, 0, 0, 0, 0, 1}), smootherEpoch)
	if err != nil {
		t.Fatal(err)
	}
	ms := make([]state.GaussianState, modes)
	for i := range ms {
		ms[i] = gs
	}
	s, err := filter.NewIMMState(ms, probs)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func (r immRig) det(t testing.TB, now time.Time, x, y float64) state.Detection {
	t.Helper()
	d, err := state.NewDetection(mat.NewVecDense(2, []float64{x, y}), now, r.sensor)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func stepTime(k int) time.Time { return smootherEpoch.Add(time.Duration(k) * time.Second) }

// An IMM with one mode is the Kalman filter.
func TestIMMWithOneModeIsTheKalmanFilter(t *testing.T) {
	r := newIMMRig(t)
	imm, err := filter.NewIMM([]filter.Mode{r.mode(r.cv)}, [][]float64{{1}})
	if err != nil {
		t.Fatal(err)
	}
	pred, _ := filter.NewKalmanPredictor(r.cv)
	rng := rand.New(rand.NewPCG(71, 72))
	cur := r.prior(t, 1, []float64{1})
	kf := cur.Modes[0]
	for k := 1; k <= 60; k++ {
		d := r.det(t, stepTime(k), float64(3*k)+rng.NormFloat64()*3, float64(k)+rng.NormFloat64()*3)
		p := imm.Predict(cur, stepTime(k))
		var err error
		if cur, err = imm.Update(p, d); err != nil {
			t.Fatal(err)
		}
		kfp := pred.Predict(kf, stepTime(k))
		if kf, err = r.upd.Update(kfp, d); err != nil {
			t.Fatal(err)
		}
		if cur.Probs[0] != 1 {
			t.Fatalf("a single mode has probability %v", cur.Probs[0])
		}
		for i := 0; i < 4; i++ {
			if cur.Modes[0].Mean.AtVec(i) != kf.Mean.AtVec(i) {
				t.Fatalf("step %d: mean[%d] differs from the Kalman filter", k, i)
			}
		}
	}
}

// Modes that are all the same model never disagree, so the combined estimate is
// the Kalman filter's whatever the switching matrix, and the probabilities do
// not move from their start.
func TestIMMOfIdenticalModesIsTheKalmanFilter(t *testing.T) {
	r := newIMMRig(t)
	sw := [][]float64{{0.7, 0.2, 0.1}, {0.1, 0.8, 0.1}, {0.3, 0.3, 0.4}}
	imm, _ := filter.NewIMM([]filter.Mode{r.mode(r.cv), r.mode(r.cv), r.mode(r.cv)}, sw)
	pred, _ := filter.NewKalmanPredictor(r.cv)
	rng := rand.New(rand.NewPCG(73, 74))
	// Start at the stationary distribution of sw, so the predicted probabilities equal the prior ones.
	cur := r.prior(t, 3, stationary(sw))
	kf := cur.Modes[0]
	for k := 1; k <= 40; k++ {
		d := r.det(t, stepTime(k), float64(3*k)+rng.NormFloat64()*3, float64(k)+rng.NormFloat64()*3)
		var err error
		if cur, err = imm.Update(imm.Predict(cur, stepTime(k)), d); err != nil {
			t.Fatal(err)
		}
		if kf, err = r.upd.Update(pred.Predict(kf, stepTime(k)), d); err != nil {
			t.Fatal(err)
		}
		c := cur.Combined()
		for i := 0; i < 4; i++ {
			if math.Abs(c.Mean.AtVec(i)-kf.Mean.AtVec(i)) > 1e-9 {
				t.Fatalf("step %d: combined mean[%d] = %v, Kalman %v", k, i, c.Mean.AtVec(i), kf.Mean.AtVec(i))
			}
			for j := 0; j < 4; j++ {
				if math.Abs(c.Covar.At(i, j)-kf.Covar.At(i, j)) > 1e-9 {
					t.Fatalf("step %d: combined covar[%d][%d] differs", k, i, j)
				}
			}
		}
	}
}

// stationary returns the stationary distribution of a row-stochastic matrix by
// power iteration.
func stationary(p [][]float64) []float64 {
	n := len(p)
	mu := make([]float64, n)
	for i := range mu {
		mu[i] = 1 / float64(n)
	}
	for it := 0; it < 10000; it++ {
		next := make([]float64, n)
		for j := 0; j < n; j++ {
			for i := 0; i < n; i++ {
				next[j] += mu[i] * p[i][j]
			}
		}
		mu = next
	}
	return mu
}

// When the target never switches (π = identity) the modes are independent
// Kalman filters, and the mode probabilities are the prior times the product of
// the likelihoods. Computed here from separate Kalman filters and the Gaussian
// density written out by hand, so the IMM's probability bookkeeping is checked
// by something that shares none of it.
func TestIMMWithoutSwitchingIsABankOfFilters(t *testing.T) {
	r := newIMMRig(t)
	tms := []models.TransitionModel{r.cv, r.turn(0.2), r.turn(-0.2)}
	imm, _ := filter.NewIMM([]filter.Mode{r.mode(tms[0]), r.mode(tms[1]), r.mode(tms[2])},
		[][]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}})
	prior := []float64{0.5, 0.3, 0.2}
	cur := r.prior(t, 3, prior)

	preds := make([]*filter.KalmanPredictor, 3)
	bank := make([]state.GaussianState, 3)
	logP := make([]float64, 3)
	for j := range tms {
		preds[j], _ = filter.NewKalmanPredictor(tms[j])
		bank[j] = cur.Modes[j]
		logP[j] = math.Log(prior[j])
	}
	rng := rand.New(rand.NewPCG(75, 76))
	for k := 1; k <= 40; k++ {
		d := r.det(t, stepTime(k), float64(3*k)+rng.NormFloat64()*4, float64(k)+rng.NormFloat64()*4)
		var err error
		if cur, err = imm.Update(imm.Predict(cur, stepTime(k)), d); err != nil {
			t.Fatal(err)
		}
		for j := range tms {
			p := preds[j].Predict(bank[j], stepTime(k))
			mp := r.upd.PredictMeasurement(p, r.sensor)
			// ln N(ν; 0, S) for a 2-vector, with S inverted by hand.
			nu0, nu1 := d.Z.AtVec(0)-mp.Mean.AtVec(0), d.Z.AtVec(1)-mp.Mean.AtVec(1)
			a, b, c := mp.Covar.At(0, 0), mp.Covar.At(0, 1), mp.Covar.At(1, 1)
			det := a*c - b*b
			maha := (c*nu0*nu0 - 2*b*nu0*nu1 + a*nu1*nu1) / det
			logP[j] += -math.Log(2*math.Pi) - 0.5*math.Log(det) - 0.5*maha
			if bank[j], err = r.upd.Update(p, d); err != nil {
				t.Fatal(err)
			}
		}
		maxL := math.Max(logP[0], math.Max(logP[1], logP[2]))
		var z float64
		for j := range logP {
			z += math.Exp(logP[j] - maxL)
		}
		for j := range logP {
			want := math.Exp(logP[j]-maxL) / z
			if math.Abs(cur.Probs[j]-want) > 1e-12 {
				t.Fatalf("step %d mode %d: probability %.15g, product of likelihoods gives %.15g", k, j, cur.Probs[j], want)
			}
			for i := 0; i < 4; i++ {
				if math.Abs(cur.Modes[j].Mean.AtVec(i)-bank[j].Mean.AtVec(i)) > 1e-12 {
					t.Fatalf("step %d mode %d: estimate differs from an independent Kalman filter", k, j)
				}
			}
		}
	}
}

// Coasting (Predict without Update) carries the mode probabilities through the
// Markov chain: after k coasts they are μπᵏ, computed here by matrix power.
func TestIMMCoastPropagatesModeProbabilities(t *testing.T) {
	r := newIMMRig(t)
	sw := [][]float64{{0.9, 0.06, 0.04}, {0.1, 0.85, 0.05}, {0.2, 0.1, 0.7}}
	imm, _ := filter.NewIMM([]filter.Mode{r.mode(r.cv), r.mode(r.turn(0.2)), r.mode(r.turn(-0.2))}, sw)
	mu := []float64{0.1, 0.6, 0.3}
	cur := r.prior(t, 3, mu)
	want := append([]float64(nil), mu...)
	for k := 1; k <= 8; k++ {
		cur = imm.Predict(cur, stepTime(k))
		next := make([]float64, 3)
		for j := 0; j < 3; j++ {
			for i := 0; i < 3; i++ {
				next[j] += want[i] * sw[i][j]
			}
		}
		want = next
		var sum float64
		for j := range want {
			sum += cur.Probs[j]
			if math.Abs(cur.Probs[j]-want[j]) > 1e-14 {
				t.Fatalf("coast %d mode %d: probability %v, μπᵏ gives %v", k, j, cur.Probs[j], want[j])
			}
		}
		if math.Abs(sum-1) > 1e-14 {
			t.Fatalf("coast %d: probabilities sum to %v", k, sum)
		}
	}
	// Long coasting forgets the evidence and approaches the chain's stationary distribution.
	for k := 9; k <= 300; k++ {
		cur = imm.Predict(cur, stepTime(k))
	}
	for j, p := range stationary(sw) {
		if math.Abs(cur.Probs[j]-p) > 1e-6 {
			t.Errorf("after a long coast mode %d has probability %v, stationary %v", j, cur.Probs[j], p)
		}
	}
}

// Over a long noisy run the probabilities stay a distribution and every mode's
// covariance stays symmetric positive definite, with a detection that is far
// from every mode (a clutter point) and a mode driven to ~zero probability.
func TestIMMInvariants(t *testing.T) {
	r := newIMMRig(t)
	sw := [][]float64{{0.95, 0.025, 0.025}, {0.05, 0.9, 0.05}, {0.05, 0.05, 0.9}}
	imm, _ := filter.NewIMM([]filter.Mode{r.mode(r.cv), r.mode(r.turn(0.3)), r.mode(r.turn(-0.3))}, sw)
	cur := r.prior(t, 3, []float64{1.0 / 3, 1.0 / 3, 1.0 / 3})
	rng := rand.New(rand.NewPCG(77, 78))
	x, y := 0.0, 0.0
	for k := 1; k <= 1000; k++ {
		x, y = x+3, y+1
		z0, z1 := x+rng.NormFloat64()*3, y+rng.NormFloat64()*3
		if k%97 == 0 {
			z0, z1 = z0+500, z1-500 // a wild detection
		}
		p := imm.Predict(cur, stepTime(k))
		if k%5 == 0 {
			cur = p // a missed detection
		} else {
			var err error
			if cur, err = imm.Update(p, r.det(t, stepTime(k), z0, z1)); err != nil {
				t.Fatalf("step %d: %v", k, err)
			}
		}
		var sum float64
		for j, pr := range cur.Probs {
			if !(pr >= 0 && pr <= 1) {
				t.Fatalf("step %d: probability %d is %v", k, j, pr)
			}
			sum += pr
			var chol mat.Cholesky
			if !chol.Factorize(cur.Modes[j].Covar) {
				t.Fatalf("step %d: mode %d covariance is not positive definite", k, j)
			}
		}
		if math.Abs(sum-1) > 1e-12 {
			t.Fatalf("step %d: probabilities sum to %v", k, sum)
		}
	}
}

func TestIMMDoesNotModifyItsInput(t *testing.T) {
	r := newIMMRig(t)
	imm, _ := filter.NewIMM([]filter.Mode{r.mode(r.cv), r.mode(r.turn(0.2))}, [][]float64{{0.9, 0.1}, {0.2, 0.8}})
	cur := r.prior(t, 2, []float64{0.7, 0.3})
	snap := func(s filter.IMMState) []float64 {
		out := append([]float64(nil), s.Probs...)
		for _, m := range s.Modes {
			out = append(out, m.Mean.RawVector().Data...)
			out = append(out, m.Covar.RawSymmetric().Data...)
		}
		return out
	}
	before := snap(cur)
	p := imm.Predict(cur, stepTime(1))
	predBefore := snap(p)
	if _, err := imm.Update(p, r.det(t, stepTime(1), 3, 1)); err != nil {
		t.Fatal(err)
	}
	for i, v := range snap(cur) {
		if v != before[i] {
			t.Fatal("Predict modified its input")
		}
	}
	for i, v := range snap(p) {
		if v != predBefore[i] {
			t.Fatal("Update modified its input")
		}
	}
	_ = cur.Time()
}

func TestIMMValidation(t *testing.T) {
	r := newIMMRig(t)
	m := r.mode(r.cv)
	good := [][]float64{{0.9, 0.1}, {0.1, 0.9}}
	if _, err := filter.NewIMM(nil, nil); err == nil {
		t.Error("no modes accepted")
	}
	if _, err := filter.NewIMM([]filter.Mode{m, {}}, good); err == nil {
		t.Error("a mode without filters accepted")
	}
	for name, sw := range map[string][][]float64{
		"wrong size":     {{1}},
		"ragged":         {{0.9, 0.1}, {1}},
		"row not 1":      {{0.9, 0.2}, {0.1, 0.9}},
		"negative":       {{1.1, -0.1}, {0.1, 0.9}},
		"NaN":            {{math.NaN(), 0.5}, {0.1, 0.9}},
		"greater than 1": {{0.5, 1.5}, {0.1, 0.9}},
	} {
		if _, err := filter.NewIMM([]filter.Mode{m, m}, sw); err == nil {
			t.Errorf("switching matrix %q accepted", name)
		}
	}
	if _, err := filter.NewIMM([]filter.Mode{m, m}, good); err != nil {
		t.Errorf("valid IMM rejected: %v", err)
	}

	gs, _ := state.NewGaussianState(mat.NewVecDense(4, nil), mat.NewSymDense(4, []float64{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}), smootherEpoch)
	later := gs
	later.Time = smootherEpoch.Add(time.Second)
	small, _ := state.NewGaussianState(mat.NewVecDense(2, nil), mat.NewSymDense(2, []float64{1, 0, 0, 1}), smootherEpoch)
	for name, c := range map[string]struct {
		s []state.GaussianState
		p []float64
	}{
		"empty":           {nil, nil},
		"count mismatch":  {[]state.GaussianState{gs}, []float64{0.5, 0.5}},
		"negative":        {[]state.GaussianState{gs, gs}, []float64{1.5, -0.5}},
		"NaN":             {[]state.GaussianState{gs, gs}, []float64{math.NaN(), 1}},
		"zero sum":        {[]state.GaussianState{gs, gs}, []float64{0, 0}},
		"different dims":  {[]state.GaussianState{gs, small}, []float64{0.5, 0.5}},
		"different times": {[]state.GaussianState{gs, later}, []float64{0.5, 0.5}},
	} {
		if _, err := filter.NewIMMState(c.s, c.p); err == nil {
			t.Errorf("state %q accepted", name)
		}
	}
	s, _ := filter.NewIMMState([]state.GaussianState{gs, gs}, []float64{2, 6})
	if s.Probs[0] != 0.25 || s.Probs[1] != 0.75 {
		t.Errorf("probabilities not normalised: %v", s.Probs)
	}

	imm, _ := filter.NewIMM([]filter.Mode{m, m}, good)
	defer func() {
		if recover() == nil {
			t.Error("a state with the wrong number of modes should panic")
		}
	}()
	imm.Predict(r.prior(t, 3, []float64{1, 1, 1}), stepTime(1))
}

// A detection of the wrong length is refused, and the input is untouched.
func TestIMMUpdateRefusesBadDetections(t *testing.T) {
	r := newIMMRig(t)
	imm, _ := filter.NewIMM([]filter.Mode{r.mode(r.cv), r.mode(r.turn(0.2))}, [][]float64{{0.9, 0.1}, {0.2, 0.8}})
	p := imm.Predict(r.prior(t, 2, []float64{0.5, 0.5}), stepTime(1))
	bad := state.Detection{Z: mat.NewVecDense(3, []float64{1, 2, 3}), Time: stepTime(1)}
	if _, err := imm.Update(p, bad); err == nil {
		t.Error("a detection of the wrong length was accepted")
	}
}

// manoeuvreRun simulates a target that flies straight for 20 s, turns at
// ω = 0.15 rad/s for 20 s, then flies straight for 20 s, measured every second
// with a 3 m position sensor. It returns the truth and the measurements.
func manoeuvreRun(t testing.TB, r immRig, seed uint64) (truth []mat.Vector, zs [][2]float64) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 79))
	start := mat.NewVecDense(4, []float64{0, 20, 0, 0})
	build := func(tm models.TransitionModel, from mat.Vector, n int) []simulate.Truth {
		p, err := simulate.Path("x", tm, from, smootherEpoch, time.Second, n, rng)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	seg1 := build(r.cv, start, 20)
	seg2 := build(r.turn(0.15), seg1[20].State, 20)
	seg3 := build(r.cv, seg2[20].State, 20)
	truth = append(truth, seg1[0].State)
	for _, seg := range [][]simulate.Truth{seg1, seg2, seg3} {
		for k := 1; k < len(seg); k++ {
			truth = append(truth, seg[k].State)
		}
	}
	for _, x := range truth {
		zs = append(zs, [2]float64{x.AtVec(0) + rng.NormFloat64()*3, x.AtVec(2) + rng.NormFloat64()*3})
	}
	return truth, zs
}

// TestIMMFollowsAManoeuvringTarget measures what the IMM buys. A target flies
// straight, turns, and flies straight again; four filters track it: a
// constant-velocity Kalman filter tuned for the straight legs, the same with the
// process noise raised to follow the turn, a Kalman filter that assumes the
// turn all the time, and an IMM of the constant-velocity mode and both turn
// directions. The IMM must beat the single filters over the whole run, and the
// turn mode must take over while the target is turning.
//
// Measured over 200 runs (RMS position error in metres; the first straight leg,
// the turn, the second straight leg; then the whole run):
//
//	IMM                          2.64   2.70   2.78    2.71
//	constant velocity            2.44  24.28  15.06   16.67
//	constant velocity, q × 16    2.84   6.69   3.73    4.73
//	turn assumed throughout     23.74  16.30  26.86   22.79
//
// A constant-velocity filter tuned for straight flight is best on the first leg
// (2.44 m against the IMM's 2.64: switching between modes costs a little) and
// then loses the target in the turn and takes the rest of the run to recover.
// Raising its noise follows the turn but gives up accuracy everywhere. The
// IMM's mean probability on the left-turn mode is 0.90 well inside the turn and
// on the constant-velocity mode 0.88 well inside the first straight leg.
func TestIMMFollowsAManoeuvringTarget(t *testing.T) {
	r := newIMMRig(t)
	const runs = 200
	hiq1, _ := models.NewConstantVelocity(0.8)
	hiq2, _ := models.NewConstantVelocity(0.8)
	cvHigh, _ := models.NewCombined(hiq1, hiq2)

	type single struct {
		name string
		tm   models.TransitionModel
	}
	singles := []single{{"cv", r.cv}, {"cv, raised noise", cvHigh}, {"turn only", r.turn(0.15)}}
	imm, _ := filter.NewIMM([]filter.Mode{r.mode(r.cv), r.mode(r.turn(0.15)), r.mode(r.turn(-0.15))},
		[][]float64{{0.94, 0.03, 0.03}, {0.06, 0.94, 0}, {0.06, 0, 0.94}})

	segSE := map[string][3]float64{}
	var segN [3]int
	var turnProb, straightProb float64
	var turnN, straightN int
	for seed := uint64(1); seed <= runs; seed++ {
		truth, zs := manoeuvreRun(t, r, seed)
		segment := func(k int) int { return min(k/20, 2) } // 1–19 straight, 20–39 turn, 40+ straight (k=0 is the start)
		// The filters start knowing roughly where the target is and how fast it flies.
		gs, err := state.NewGaussianState(mat.NewVecDense(4, []float64{0, 20, 0, 0}),
			mat.NewSymDense(4, []float64{9, 0, 0, 0, 0, 1, 0, 0, 0, 0, 9, 0, 0, 0, 0, 1}), smootherEpoch)
		if err != nil {
			t.Fatal(err)
		}
		prior, err := filter.NewIMMState([]state.GaussianState{gs, gs, gs}, []float64{0.8, 0.1, 0.1})
		if err != nil {
			t.Fatal(err)
		}

		// IMM.
		cur := prior
		var se [3]float64
		for k := 1; k < len(truth); k++ {
			var err error
			if cur, err = imm.Update(imm.Predict(cur, stepTime(k)), r.det(t, stepTime(k), zs[k][0], zs[k][1])); err != nil {
				t.Fatal(err)
			}
			c := cur.Combined()
			e := math.Hypot(c.Mean.AtVec(0)-truth[k].AtVec(0), c.Mean.AtVec(2)-truth[k].AtVec(2))
			se[segment(k)] += e * e
			if k > 25 && k < 40 { // well inside the turn
				turnProb += cur.Probs[1]
				turnN++
			}
			if k > 5 && k < 18 {
				straightProb += cur.Probs[0]
				straightN++
			}
			if seed == 1 {
				segN[segment(k)]++
			}
		}
		acc := segSE["imm"]
		for i := range acc {
			acc[i] += se[i]
		}
		segSE["imm"] = acc

		for _, s := range singles {
			pred, _ := filter.NewKalmanPredictor(s.tm)
			est := prior.Modes[0]
			var se [3]float64
			for k := 1; k < len(truth); k++ {
				var err error
				if est, err = r.upd.Update(pred.Predict(est, stepTime(k)), r.det(t, stepTime(k), zs[k][0], zs[k][1])); err != nil {
					t.Fatal(err)
				}
				e := math.Hypot(est.Mean.AtVec(0)-truth[k].AtVec(0), est.Mean.AtVec(2)-truth[k].AtVec(2))
				se[segment(k)] += e * e
			}
			acc := segSE[s.name]
			for i := range acc {
				acc[i] += se[i]
			}
			segSE[s.name] = acc
		}
	}
	rms := func(name string, seg int) float64 {
		return math.Sqrt(segSE[name][seg] / float64(runs*segN[seg]))
	}
	whole := func(name string) float64 {
		var s float64
		var n int
		for i := 0; i < 3; i++ {
			s += segSE[name][i]
			n += segN[i]
		}
		return math.Sqrt(s / float64(runs*n))
	}
	for _, name := range []string{"imm", "cv", "cv, raised noise", "turn only"} {
		t.Logf("%-18s RMS position error: whole run %.2f m, straight %.2f / turn %.2f / straight %.2f", name, whole(name), rms(name, 0), rms(name, 1), rms(name, 2))
	}
	t.Logf("mean probability of the left-turn mode mid-turn %.2f; of the constant-velocity mode mid-straight %.2f", turnProb/float64(turnN), straightProb/float64(straightN))

	for _, name := range []string{"cv", "cv, raised noise", "turn only"} {
		if !(whole("imm") < 0.9*whole(name)) {
			t.Errorf("IMM (%.2f m) should be clearly better than %s (%.2f m) over the whole run", whole("imm"), name, whole(name))
		}
	}
	if !(rms("imm", 1) < 0.6*rms("cv", 1)) {
		t.Errorf("in the turn the IMM (%.2f m) should be far better than constant velocity (%.2f m)", rms("imm", 1), rms("cv", 1))
	}
	if !(turnProb/float64(turnN) > 0.6) {
		t.Errorf("the turn mode's probability mid-turn is only %.2f", turnProb/float64(turnN))
	}
	if !(straightProb/float64(straightN) > 0.6) {
		t.Errorf("the constant-velocity mode's probability on the straight leg is only %.2f", straightProb/float64(straightN))
	}
}

func BenchmarkIMMStep(b *testing.B) {
	r := newIMMRig(b)
	imm, _ := filter.NewIMM([]filter.Mode{r.mode(r.cv), r.mode(r.turn(0.2)), r.mode(r.turn(-0.2))},
		[][]float64{{0.9, 0.05, 0.05}, {0.1, 0.9, 0}, {0.1, 0, 0.9}})
	prior := r.prior(b, 3, []float64{0.6, 0.2, 0.2})
	d := r.det(b, stepTime(1), 3, 1)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		// One predict and update cycle from the same prior each time.
		if _, err := imm.Update(imm.Predict(prior, stepTime(1)), d); err != nil {
			b.Fatal(err)
		}
	}
}
