package filter_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/filter"
	"github.com/younsihamza/tracking_library/internal/mathutil"
	"github.com/younsihamza/tracking_library/internal/testutil"
	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// denseLinear is a linear measurement model with an arbitrary dense H, which
// models.LinearGaussian (index selection only) cannot express.
type denseLinear struct {
	h *mat.Dense
	r *mat.SymDense
}

func (d denseLinear) NDimState() int { _, c := d.h.Dims(); return c }
func (d denseLinear) NDimMeas() int  { r, _ := d.h.Dims(); return r }
func (d denseLinear) Function(x mat.Vector) *mat.VecDense {
	var out mat.VecDense
	out.MulVec(d.h, x)
	return &out
}
func (d denseLinear) Jacobian(mat.Vector) mat.Matrix { return d.h }
func (d denseLinear) Covar() mat.Symmetric           { return d.r }
func (d denseLinear) Residual(z, zp mat.Vector) *mat.VecDense {
	var out mat.VecDense
	out.SubVec(z, zp)
	return &out
}

var _ models.MeasurementModel = denseLinear{}

func randVec(rng *rand.Rand, n int) *mat.VecDense {
	v := mat.NewVecDense(n, nil)
	for i := 0; i < n; i++ {
		v.SetVec(i, rng.NormFloat64()*2)
	}
	return v
}

func randDense(rng *rand.Rand, r, c int) *mat.Dense {
	d := mat.NewDense(r, c, nil)
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			d.Set(i, j, rng.NormFloat64())
		}
	}
	return d
}

// randPD returns a random symmetric positive definite n×n matrix with a
// moderate condition number: A Aᵀ + 0.5 I.
func randPD(rng *rand.Rand, n int) *mat.SymDense {
	a := randDense(rng, n, n)
	var aat mat.Dense
	aat.Mul(a, a.T())
	aat.Add(&aat, scaledEye(n, 0.5))
	return mathutil.Symmetrize(&aat)
}

func scaledEye(n int, v float64) *mat.Dense {
	e := mathutil.Eye(n)
	e.Scale(v, e)
	return e
}

func gaussian(t testing.TB, mean mat.Vector, cov *mat.SymDense) state.GaussianState {
	t.Helper()
	s, err := state.NewGaussianState(mean, cov, epoch)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func updaterFor(t testing.TB, m models.MeasurementModel) *filter.KalmanUpdater {
	t.Helper()
	u, err := filter.NewKalmanUpdater(m)
	if err != nil {
		t.Fatal(err)
	}
	return u
}

// naiveUpdate is an independent textbook implementation: explicit S⁻¹ and the
// short-form covariance (I − K H) P. It exists only to cross-check the
// production Joseph/Cholesky path.
func naiveUpdate(t testing.TB, x mat.Vector, p mat.Matrix, h, r mat.Matrix, z mat.Vector) (*mat.VecDense, *mat.Dense) {
	t.Helper()
	var ph, s, sInv, k, kh, ikh, pn mat.Dense
	ph.Mul(p, h.T())
	s.Mul(h, &ph)
	s.Add(&s, r)
	if err := sInv.Inverse(&s); err != nil {
		t.Fatalf("naive: %v", err)
	}
	k.Mul(&ph, &sInv)
	var hxv, nu, dx mat.VecDense
	hxv.MulVec(h, x)
	nu.SubVec(z, &hxv)
	dx.MulVec(&k, &nu)
	xn := mat.NewVecDense(x.Len(), nil)
	xn.AddVec(x, &dx)
	kh.Mul(&k, h)
	ikh.Sub(mathutil.Eye(x.Len()), &kh)
	pn.Mul(&ikh, p)
	return xn, &pn
}

// The production update must agree with the naive textbook update on random
// problems of varying shape, including general (non-selection) H and
// correlated R.
func TestUpdateMatchesNaiveReference(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	for trial := 0; trial < 300; trial++ {
		n := 2 + rng.IntN(5) // 2..6
		m := 1 + rng.IntN(n) // 1..n
		model := denseLinear{h: randDense(rng, m, n), r: randPD(rng, m)}
		prior := gaussian(t, randVec(rng, n), randPD(rng, n))
		z := randVec(rng, m)

		det, _ := state.NewDetection(z, epoch, nil)
		got, err := updaterFor(t, model).Update(prior, det)
		if err != nil {
			t.Fatalf("trial %d (n=%d m=%d): %v", trial, n, m, err)
		}
		wantX, wantP := naiveUpdate(t, prior.Mean, prior.Covar, model.h, model.r, z)

		ctx := fmt.Sprintf("trial %d (n=%d m=%d)", trial, n, m)
		testutil.CompareVec(t, ctx+" mean", got.Mean, wantX.RawVector().Data, 1e-8)
		testutil.CompareMat(t, ctx+" covar", got.Covar, denseRows(wantP), 1e-8)
		if t.Failed() {
			return
		}
	}
}

func denseRows(d *mat.Dense) [][]float64 {
	r, c := d.Dims()
	out := make([][]float64, r)
	for i := range out {
		out[i] = make([]float64, c)
		for j := range out[i] {
			out[i][j] = d.At(i, j)
		}
	}
	return out
}

// For independent measurements, updating sequentially must equal a single
// joint update with stacked H and block-diagonal R, and must not depend on the
// order of the two updates.
func TestSequentialUpdatesEqualJointUpdate(t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 22))
	for trial := 0; trial < 200; trial++ {
		n := 3 + rng.IntN(4)
		m1, m2 := 1+rng.IntN(3), 1+rng.IntN(3)
		s1 := denseLinear{h: randDense(rng, m1, n), r: randPD(rng, m1)}
		s2 := denseLinear{h: randDense(rng, m2, n), r: randPD(rng, m2)}
		prior := gaussian(t, randVec(rng, n), randPD(rng, n))
		z1, z2 := randVec(rng, m1), randVec(rng, m2)

		// Joint model.
		hj := mat.NewDense(m1+m2, n, nil)
		hj.Slice(0, m1, 0, n).(*mat.Dense).Copy(s1.h)
		hj.Slice(m1, m1+m2, 0, n).(*mat.Dense).Copy(s2.h)
		rj := mat.NewSymDense(m1+m2, nil)
		for i := 0; i < m1; i++ {
			for j := i; j < m1; j++ {
				rj.SetSym(i, j, s1.r.At(i, j))
			}
		}
		for i := 0; i < m2; i++ {
			for j := i; j < m2; j++ {
				rj.SetSym(m1+i, m1+j, s2.r.At(i, j))
			}
		}
		zj := mat.NewVecDense(m1+m2, append(append([]float64{}, z1.RawVector().Data...), z2.RawVector().Data...))

		upd := updaterFor(t, s1)
		apply := func(p state.GaussianState, m models.MeasurementModel, z *mat.VecDense) state.GaussianState {
			det, _ := state.NewDetection(z, epoch, m)
			out, err := upd.Update(p, det)
			if err != nil {
				t.Fatalf("trial %d: %v", trial, err)
			}
			return out
		}
		joint := apply(prior, denseLinear{h: hj, r: rj}, zj)
		seq12 := apply(apply(prior, s1, z1), s2, z2)
		seq21 := apply(apply(prior, s2, z2), s1, z1)

		ctx := fmt.Sprintf("trial %d (n=%d m1=%d m2=%d)", trial, n, m1, m2)
		for name, got := range map[string]state.GaussianState{"seq 1→2": seq12, "seq 2→1": seq21} {
			testutil.CompareVec(t, ctx+" "+name+" mean", got.Mean, joint.Mean.RawVector().Data, 1e-8)
			testutil.CompareMat(t, ctx+" "+name+" covar", got.Covar, denseRows(mat.DenseCopyOf(joint.Covar)), 1e-8)
		}
		if t.Failed() {
			return
		}
	}
}

// Predicting over [0, T] in one step must equal predicting over any partition
// of it (Chapman–Kolmogorov). This holds exactly for the continuous
// white-noise models, so it validates every F and Q formula and their
// block-diagonal combination at once.
func TestPredictionIsPartitionInvariant(t *testing.T) {
	cv := func(q float64) models.TransitionModel { m, _ := models.NewConstantVelocity(q); return m }
	ca := func(q float64) models.TransitionModel { m, _ := models.NewConstantAcceleration(q); return m }
	rw := func(q float64) models.TransitionModel { m, _ := models.NewRandomWalk(q); return m }
	combo := func(ms ...models.TransitionModel) models.TransitionModel {
		m, err := models.NewCombined(ms...)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	cases := []struct {
		name string
		tm   models.TransitionModel
	}{
		{"cv", cv(0.3)},
		{"ca", ca(0.3)},
		{"rw", rw(0.3)},
		{"cv×cv", combo(cv(0.1), cv(0.4))},
		{"ca×cv×rw", combo(ca(0.2), cv(0.05), rw(1.5))},
	}
	partitions := map[string][]float64{
		"10×1s":       {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
		"irregular":   {0.5, 0, 2.25, 0.125, 3, 0, 4.125},
		"with 0s gap": {0, 0, 10, 0},
	}
	rng := rand.New(rand.NewPCG(5, 6))
	for _, tc := range cases {
		n := tc.tm.NDim()
		pred, err := filter.NewKalmanPredictor(tc.tm)
		if err != nil {
			t.Fatal(err)
		}
		prior := gaussian(t, randVec(rng, n), randPD(rng, n))
		whole := pred.Predict(prior, epoch.Add(10*time.Second))
		for pname, parts := range partitions {
			t.Run(tc.name+"/"+pname, func(t *testing.T) {
				cur, elapsed := prior, 0.0
				for _, dt := range parts {
					elapsed += dt
					cur = pred.Predict(cur, at(elapsed))
				}
				if elapsed != 10 {
					t.Fatalf("partition sums to %v, want 10", elapsed)
				}
				testutil.CompareVec(t, "mean", cur.Mean, whole.Mean.RawVector().Data, 1e-9)
				testutil.CompareMat(t, "covar", cur.Covar, denseRows(mat.DenseCopyOf(whole.Covar)), 1e-9)
			})
		}
	}
}

// Hostile numerical regimes: an almost uninformative prior against very precise
// measurements. Measured with the short-form covariance update (I − K H) P,
// both cases lose positive definiteness at the very first update through
// cancellation; the Joseph form must keep every posterior symmetric positive
// definite and the estimate sane for the whole run. (Beyond roughly P ~ 1e16
// the condition number exceeds float64 and nothing survives; that is not
// tested.)
func TestUpdateIsStableWithHugePriorAndTinyNoise(t *testing.T) {
	cases := []struct {
		name          string
		p0, r, q      float64
		firstVarBelow float64 // one precise fix must collapse position variance to ~R
	}{
		{"P0=1e8 R=1e-8", 1e8, 1e-8, 1e-3, 1.01e-8},
		{"P0=1e12 R=1e-4", 1e12, 1e-4, 1e-3, 1.01e-4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			pred, upd, tm, mm := cvScenario(t, tc.q, tc.r)
			rng := rand.New(rand.NewPCG(31, 32))
			sd := math.Sqrt(tc.r)

			cur := gaussian(t, mat.NewVecDense(4, nil), mat.NewSymDense(4, []float64{
				tc.p0, 0, 0, 0,
				0, tc.p0, 0, 0,
				0, 0, tc.p0, 0,
				0, 0, 0, tc.p0}))
			truth := mat.NewVecDense(4, []float64{100, 3, -50, -2})
			for k := 1; k <= 500; k++ {
				ts := epoch.Add(time.Duration(k) * time.Second)
				truth = tm.Function(truth, time.Second)
				z := mm.Function(truth)
				z.SetVec(0, z.AtVec(0)+rng.NormFloat64()*sd)
				z.SetVec(1, z.AtVec(1)+rng.NormFloat64()*sd)
				det, _ := state.NewDetection(z, ts, nil)

				var err error
				if cur, err = upd.Update(pred.Predict(cur, ts), det); err != nil {
					t.Fatalf("step %d: %v", k, err)
				}
				requirePD(t, k, cur.Covar)
				if k == 1 {
					if v := cur.Covar.At(0, 0); !(v > 0 && v < tc.firstVarBelow) {
						t.Fatalf("step 1: position variance = %v, want in (0, %v)", v, tc.firstVarBelow)
					}
				}
			}
			for i, want := range truth.RawVector().Data {
				if got := cur.Mean.AtVec(i); got-want > 1 || want-got > 1 {
					t.Errorf("final mean[%d] = %v, truth %v", i, got, want)
				}
			}
		})
	}
}
