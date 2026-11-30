package simulate_test

import (
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/simulate"
)

var epoch = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

func cv2D(t testing.TB, q float64) models.TransitionModel {
	t.Helper()
	a, _ := models.NewConstantVelocity(q)
	b, _ := models.NewConstantVelocity(q)
	m, err := models.NewCombined(a, b)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func posSensor(t testing.TB, r float64) *models.LinearGaussian {
	t.Helper()
	m, err := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{r, 0, 0, r}))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestPathWithoutProcessNoiseIsDeterministic(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	path, err := simulate.Path("a", cv2D(t, 0), mat.NewVecDense(4, []float64{0, 1, 10, -2}), epoch, 2*time.Second, 5, rng)
	if err != nil {
		t.Fatal(err)
	}
	if len(path) != 6 {
		t.Fatalf("%d points, want steps+1 = 6", len(path))
	}
	for k, p := range path {
		wantX, wantY := float64(k)*2*1, 10+float64(k)*2*-2
		if p.State.AtVec(0) != wantX || p.State.AtVec(2) != wantY || p.ID != "a" ||
			!p.Time.Equal(epoch.Add(time.Duration(k)*2*time.Second)) {
			t.Errorf("point %d = %v at %v, want (%v, %v)", k, mat.Formatted(p.State), p.Time, wantX, wantY)
		}
	}
}

// The simulated process noise must have the model's covariance: the sample
// covariance of one-step deviations from the noiseless prediction ≈ Q.
func TestPathProcessNoiseHasTheModelCovariance(t *testing.T) {
	tm := cv2D(t, 0.4)
	dt := 1500 * time.Millisecond
	rng := rand.New(rand.NewPCG(3, 4))
	const n = 40000
	var sum, sumSq [4][4]float64
	start := mat.NewVecDense(4, []float64{0, 1, 0, 1})
	want := tm.Function(start, dt)
	for i := 0; i < n; i++ {
		path, err := simulate.Path("x", tm, start, epoch, dt, 1, rng)
		if err != nil {
			t.Fatal(err)
		}
		var e mat.VecDense
		e.SubVec(path[1].State, want)
		for a := 0; a < 4; a++ {
			sum[a][0] += e.AtVec(a)
			for b := 0; b < 4; b++ {
				sumSq[a][b] += e.AtVec(a) * e.AtVec(b)
			}
		}
	}
	q := tm.Covar(dt)
	for a := 0; a < 4; a++ {
		if m := sum[a][0] / n; math.Abs(m) > 0.03 {
			t.Errorf("mean of noise[%d] = %v, want 0", a, m)
		}
		for b := 0; b < 4; b++ {
			got := sumSq[a][b] / n
			if math.Abs(got-q.At(a, b)) > 0.04*math.Max(1, math.Abs(q.At(a, b)))+0.02 {
				t.Errorf("cov[%d][%d] = %.4f, want Q = %.4f", a, b, got, q.At(a, b))
			}
		}
	}
}

func TestPathSameSeedSameResult(t *testing.T) {
	run := func(seed uint64) float64 {
		p, _ := simulate.Path("a", cv2D(t, 0.5), mat.NewVecDense(4, nil), epoch, time.Second, 20, rand.New(rand.NewPCG(seed, 9)))
		return p[20].State.AtVec(0)
	}
	if run(5) != run(5) {
		t.Error("same seed gave different paths")
	}
	if run(5) == run(6) {
		t.Error("different seeds gave the same path")
	}
}

func TestPathErrors(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	tm := cv2D(t, 0.1)
	ok := mat.NewVecDense(4, nil)
	for name, f := range map[string]func() error{
		"nil model": func() error { _, e := simulate.Path("a", nil, ok, epoch, time.Second, 1, rng); return e },
		"wrong start": func() error {
			_, e := simulate.Path("a", tm, mat.NewVecDense(3, nil), epoch, time.Second, 1, rng)
			return e
		},
		"zero step":      func() error { _, e := simulate.Path("a", tm, ok, epoch, 0, 1, rng); return e },
		"negative steps": func() error { _, e := simulate.Path("a", tm, ok, epoch, time.Second, -1, rng); return e },
		"nil rng":        func() error { _, e := simulate.Path("a", tm, ok, epoch, time.Second, 1, nil); return e },
	} {
		if f() == nil {
			t.Errorf("%s: want error", name)
		}
	}
}

func TestDetectorRatesAndNoise(t *testing.T) {
	const pd, lambda, r = 0.8, 2.5, 4.0
	sensor := posSensor(t, r)
	rng := rand.New(rand.NewPCG(7, 8))
	d, err := simulate.NewDetector(sensor, pd, lambda, [][2]float64{{-50, 50}, {-20, 20}}, rng)
	if err != nil {
		t.Fatal(err)
	}
	target := mat.NewVecDense(4, []float64{10, 0, -5, 0})
	const scans = 30000
	var real, clutter int
	var sx, sxx float64
	var cx, cxx, cy, cyy float64
	for i := 0; i < scans; i++ {
		s := d.Detect(epoch, []mat.Vector{target})
		if len(s.Detections) != len(s.Source) {
			t.Fatal("Source must parallel Detections")
		}
		for k, det := range s.Detections {
			if det.Model != sensor || !det.Time.Equal(epoch) {
				t.Fatal("detections must carry the sensor model and the scan time")
			}
			switch s.Source[k] {
			case 0:
				real++
				e := det.Z.AtVec(0) - 10
				sx += e
				sxx += e * e
			case -1:
				clutter++
				x, y := det.Z.AtVec(0), det.Z.AtVec(1)
				if x < -50 || x > 50 || y < -20 || y > 20 {
					t.Fatalf("clutter %v outside its range", det.Z)
				}
				cx, cxx, cy, cyy = cx+x, cxx+x*x, cy+y, cyy+y*y
			default:
				t.Fatalf("source %d out of range", s.Source[k])
			}
		}
	}
	if got := float64(real) / scans; math.Abs(got-pd) > 0.01 {
		t.Errorf("detection rate %.3f, want %v", got, pd)
	}
	if got := float64(clutter) / scans; math.Abs(got-lambda) > 0.05 {
		t.Errorf("clutter per scan %.3f, want %v", got, lambda)
	}
	if mean := sx / float64(real); math.Abs(mean) > 0.05 {
		t.Errorf("measurement error mean %.3f, want 0", mean)
	}
	if v := sxx / float64(real); math.Abs(v-r) > 0.1 {
		t.Errorf("measurement error variance %.3f, want R = %v", v, r)
	}
	// Uniform on [−50, 50]: mean 0, variance 100²/12; on [−20, 20]: variance 40²/12.
	n := float64(clutter)
	if m := cx / n; math.Abs(m) > 0.6 {
		t.Errorf("clutter x mean %.2f, want 0", m)
	}
	if v := cxx/n - (cx/n)*(cx/n); math.Abs(v-100.0*100/12) > 15 {
		t.Errorf("clutter x variance %.1f, want %.1f", v, 100.0*100/12)
	}
	if v := cyy/n - (cy/n)*(cy/n); math.Abs(v-40.0*40/12) > 3 {
		t.Errorf("clutter y variance %.1f, want %.1f", v, 40.0*40/12)
	}
}

func TestDetectorPoissonCountMatchesVariance(t *testing.T) {
	// For a Poisson count, variance equals the mean; check at a rate high
	// enough to exercise the splitting of large means.
	sensor := posSensor(t, 1)
	for _, lambda := range []float64{0.3, 4, 45} {
		d, _ := simulate.NewDetector(sensor, 0, lambda, [][2]float64{{0, 1}, {0, 1}}, rand.New(rand.NewPCG(11, 12)))
		var sum, sumSq float64
		const n = 20000
		for i := 0; i < n; i++ {
			c := float64(len(d.Detect(epoch, nil).Detections))
			sum, sumSq = sum+c, sumSq+c*c
		}
		mean := sum / n
		variance := sumSq/n - mean*mean
		if math.Abs(mean-lambda) > 0.03*math.Max(1, lambda) || math.Abs(variance-lambda) > 0.08*math.Max(1, lambda) {
			t.Errorf("λ=%v: mean %.3f variance %.3f", lambda, mean, variance)
		}
	}
}

// Bearings the detector reports are wrapped into [−π, π) and clutter bearings
// stay in range, so a track can be formed across the cut.
func TestDetectorBearingsAreWrapped(t *testing.T) {
	br, err := models.NewBearingRange(4, [2]int{0, 2}, [2]float64{}, mat.NewSymDense(2, []float64{0.01, 0, 0, 1}))
	if err != nil {
		t.Fatal(err)
	}
	d, err := simulate.NewDetector(br, 1, 1, [][2]float64{{-math.Pi, math.Pi}, {10, 200}}, rand.New(rand.NewPCG(1, 3)))
	if err != nil {
		t.Fatal(err)
	}
	target := mat.NewVecDense(4, []float64{-100, 0, 0.0, 0}) // bearing ≈ π, noise straddles the cut
	var pos, neg int
	for i := 0; i < 5000; i++ {
		for _, det := range d.Detect(epoch, []mat.Vector{target}).Detections {
			b := det.Z.AtVec(0)
			if b < -math.Pi || b >= math.Pi {
				t.Fatalf("bearing %v outside [−π, π)", b)
			}
			if det.Z.AtVec(1) > 50 { // a real detection (range ≈ 100)
				if b > 0 {
					pos++
				} else {
					neg++
				}
			}
		}
	}
	if pos < 500 || neg < 500 {
		t.Errorf("detections near the cut should fall on both sides: %d positive, %d negative", pos, neg)
	}
}

func TestDetectorSameSeedAndShuffle(t *testing.T) {
	sensor := posSensor(t, 1)
	run := func(seed uint64) []float64 {
		d, _ := simulate.NewDetector(sensor, 1, 3, [][2]float64{{0, 10}, {0, 10}}, rand.New(rand.NewPCG(seed, 1)))
		var zs []float64
		for i := 0; i < 5; i++ {
			for _, det := range d.Detect(epoch, []mat.Vector{mat.NewVecDense(4, []float64{5, 0, 5, 0})}).Detections {
				zs = append(zs, det.Z.AtVec(0))
			}
		}
		return zs
	}
	a, b := run(3), run(3)
	if len(a) != len(b) {
		t.Fatal("same seed, different counts")
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("same seed, different detections")
		}
	}
	// Shuffled: the real detection is not always first.
	d, _ := simulate.NewDetector(sensor, 1, 3, [][2]float64{{0, 10}, {0, 10}}, rand.New(rand.NewPCG(2, 2)))
	firstReal, total := 0, 0
	for i := 0; i < 2000; i++ {
		s := d.Detect(epoch, []mat.Vector{mat.NewVecDense(4, []float64{5, 0, 5, 0})})
		if len(s.Detections) > 1 {
			total++
			if s.Source[0] == 0 {
				firstReal++
			}
		}
	}
	if frac := float64(firstReal) / float64(total); frac > 0.8 || frac < 0.1 {
		t.Errorf("the real detection comes first %.0f%% of the time; order should carry no information", frac*100)
	}
}

func TestDetectorErrors(t *testing.T) {
	sensor := posSensor(t, 1)
	rng := rand.New(rand.NewPCG(1, 1))
	good := [][2]float64{{0, 1}, {0, 1}}
	for name, f := range map[string]func() error{
		"nil model":     func() error { _, e := simulate.NewDetector(nil, 0.9, 1, good, rng); return e },
		"nil rng":       func() error { _, e := simulate.NewDetector(sensor, 0.9, 1, good, nil); return e },
		"pd > 1":        func() error { _, e := simulate.NewDetector(sensor, 1.1, 1, good, rng); return e },
		"pd < 0":        func() error { _, e := simulate.NewDetector(sensor, -0.1, 1, good, rng); return e },
		"negative rate": func() error { _, e := simulate.NewDetector(sensor, 0.9, -1, good, rng); return e },
		"NaN rate":      func() error { _, e := simulate.NewDetector(sensor, 0.9, math.NaN(), good, rng); return e },
		"missing range": func() error { _, e := simulate.NewDetector(sensor, 0.9, 1, good[:1], rng); return e },
		"empty range": func() error {
			_, e := simulate.NewDetector(sensor, 0.9, 1, [][2]float64{{1, 1}, {0, 1}}, rng)
			return e
		},
		"infinite range": func() error {
			_, e := simulate.NewDetector(sensor, 0.9, 1, [][2]float64{{0, math.Inf(1)}, {0, 1}}, rng)
			return e
		},
	} {
		if f() == nil {
			t.Errorf("%s: want error", name)
		}
	}
}
