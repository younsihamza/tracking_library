package metrics_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/metrics"
)

func pts(xs ...float64) []mat.Vector {
	out := make([]mat.Vector, len(xs))
	for i, x := range xs {
		out[i] = mat.NewVecDense(1, []float64{x})
	}
	return out
}

func close(a, b float64) bool { return math.Abs(a-b) <= 1e-12*(1+math.Abs(b)) }

var euc = metrics.Euclidean(nil)

func TestOSPAHandComputed(t *testing.T) {
	for _, tc := range []struct {
		name       string
		est, truth []mat.Vector
		c, p, want float64
	}{
		{"both empty", nil, nil, 1, 1, 0},
		{"identical", pts(1, 5, 9), pts(9, 1, 5), 2, 2, 0},
		{"one empty is the cutoff", pts(1, 2), nil, 3, 2, 3},
		{"other empty is the cutoff", nil, pts(7), 4, 1, 4},
		{"single pair p=1", pts(0), pts(0.5), 1, 1, 0.5},
		{"pair beyond the cutoff is capped", pts(0), pts(10), 2, 1, 2},
		// est {0}, truth {0.5, 3}, c=1: pair 0.5, one unmatched (c). N=2.
		{"cardinality p=1", pts(0), pts(0.5, 3), 1, 1, (0.5 + 1) / 2},
		{"cardinality p=2", pts(0), pts(0.5, 3), 1, 2, math.Sqrt((0.25 + 1) / 2)},
		{"two pairs p=2", pts(0, 10), pts(0.3, 10.4), 5, 2, math.Sqrt((0.09 + 0.16) / 2)},
	} {
		got, err := metrics.OSPA(tc.est, tc.truth, tc.c, tc.p, euc)
		if err != nil || !close(got, tc.want) {
			t.Errorf("%s: OSPA = %v, %v; want %v", tc.name, got, err, tc.want)
		}
	}
}

func TestGOSPAHandComputed(t *testing.T) {
	type want struct{ dist, loc, missed, false_ float64 }
	for _, tc := range []struct {
		name       string
		est, truth []mat.Vector
		c, p       float64
		w          want
	}{
		{"both empty", nil, nil, 1, 1, want{}},
		{"all false tracks", pts(1, 2, 3), nil, 2, 1, want{3, 0, 0, 3}},     // 3·(c/2) = 3
		{"all missed", nil, pts(1, 2), 4, 2, want{math.Sqrt(16), 0, 16, 0}}, // 2·(16/2) = 16
		{"one good pair", pts(0), pts(0.5), 1, 1, want{0.5, 0.5, 0, 0}},
		{"missed target", pts(0), pts(0.5, 3), 1, 1, want{1, 0.5, 0.5, 0}},
		{"false track", pts(0, 10), pts(0.5), 1, 1, want{1, 0.5, 0, 0.5}},
		// A pair at or beyond the cutoff is a miss plus a false track.
		{"pair beyond the cutoff", pts(0), pts(5), 1, 1, want{1, 0, 0.5, 0.5}},
		{"p=2 mix", pts(0, 20), pts(0.5, 6), 2, 2, want{math.Sqrt(0.25 + 2 + 2), 0.25, 2, 2}},
	} {
		got, err := metrics.GOSPA(tc.est, tc.truth, tc.c, tc.p, euc)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if !close(got.Distance, tc.w.dist) || !close(got.Localisation, tc.w.loc) ||
			!close(got.Missed, tc.w.missed) || !close(got.False, tc.w.false_) {
			t.Errorf("%s: got %+v, want %+v", tc.name, got, tc.w)
		}
		if !close(math.Pow(got.Distance, tc.p), got.Localisation+got.Missed+got.False) {
			t.Errorf("%s: components do not sum to Distance^p", tc.name)
		}
	}
}

func TestGOSPAReportsTheAssignment(t *testing.T) {
	// truth 0 ↔ est 1, truth 1 missed (far), est 0 is false.
	got, err := metrics.GOSPA(pts(50, 0.2), pts(0, 99), 3, 1, euc)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Assignment) != 2 || got.Assignment[0] != 1 || got.Assignment[1] != -1 {
		t.Errorf("assignment = %v, want [1 -1]", got.Assignment)
	}
}

// --- independent brute force ---------------------------------------------

// bruteOSPA tries every injection of the smaller set into the larger.
func bruteOSPA(est, truth []float64, c, p float64) float64 {
	m, n := len(est), len(truth)
	if m == 0 && n == 0 {
		return 0
	}
	if m > n { // symmetric: put the smaller set first
		return bruteOSPA(truth, est, c, p)
	}
	best := math.Inf(1)
	used := make([]bool, n)
	var rec func(i int, acc float64)
	rec = func(i int, acc float64) {
		if i == m {
			best = math.Min(best, acc)
			return
		}
		for j := 0; j < n; j++ {
			if !used[j] {
				used[j] = true
				rec(i+1, acc+math.Pow(math.Min(math.Abs(est[i]-truth[j]), c), p))
				used[j] = false
			}
		}
	}
	rec(0, 0)
	best += float64(n-m) * math.Pow(c, p)
	return math.Pow(best/float64(n), 1/p)
}

// bruteGOSPA tries every partial matching (each point used at most once).
func bruteGOSPA(est, truth []float64, c, p float64) float64 {
	m, n := len(est), len(truth)
	dummy := math.Pow(c, p) / 2
	best := math.Inf(1)
	used := make([]bool, n)
	var rec func(i int, acc float64, matched int)
	rec = func(i int, acc float64, matched int) {
		if i == m {
			total := acc + dummy*float64(m+n-2*matched)
			best = math.Min(best, total)
			return
		}
		rec(i+1, acc, matched) // leave est[i] unmatched
		for j := 0; j < n; j++ {
			if d := math.Abs(est[i] - truth[j]); !used[j] && d < c {
				used[j] = true
				rec(i+1, acc+math.Pow(d, p), matched+1)
				used[j] = false
			}
		}
	}
	rec(0, 0, 0)
	return math.Pow(best, 1/p)
}

func vec(xs []float64) []mat.Vector { return pts(xs...) }

func randSet(rng *rand.Rand, max int) []float64 {
	xs := make([]float64, rng.IntN(max+1))
	for i := range xs {
		xs[i] = rng.Float64() * 10
	}
	return xs
}

func TestMatchesBruteForce(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for trial := 0; trial < 3000; trial++ {
		est, truth := randSet(rng, 5), randSet(rng, 5)
		c := []float64{0.5, 1, 2, 5}[rng.IntN(4)]
		p := []float64{1, 2, 3}[rng.IntN(3)]
		if got, err := metrics.OSPA(vec(est), vec(truth), c, p, euc); err != nil || math.Abs(got-bruteOSPA(est, truth, c, p)) > 1e-9 {
			t.Fatalf("trial %d: OSPA %v (%v), brute force %v\nest %v truth %v c=%v p=%v", trial, got, err, bruteOSPA(est, truth, c, p), est, truth, c, p)
		}
		g, err := metrics.GOSPA(vec(est), vec(truth), c, p, euc)
		if err != nil || math.Abs(g.Distance-bruteGOSPA(est, truth, c, p)) > 1e-9 {
			t.Fatalf("trial %d: GOSPA %v (%v), brute force %v\nest %v truth %v c=%v p=%v", trial, g.Distance, err, bruteGOSPA(est, truth, c, p), est, truth, c, p)
		}
	}
}

func TestMetricProperties(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for trial := 0; trial < 1500; trial++ {
		a, b, d := randSet(rng, 4), randSet(rng, 4), randSet(rng, 4)
		c, p := []float64{1, 3}[rng.IntN(2)], []float64{1, 2}[rng.IntN(2)]
		ospa := func(x, y []float64) float64 {
			v, err := metrics.OSPA(vec(x), vec(y), c, p, euc)
			if err != nil {
				t.Fatal(err)
			}
			return v
		}
		gospa := func(x, y []float64) float64 {
			v, err := metrics.GOSPA(vec(x), vec(y), c, p, euc)
			if err != nil {
				t.Fatal(err)
			}
			return v.Distance
		}
		for name, f := range map[string]func(x, y []float64) float64{"OSPA": ospa, "GOSPA": gospa} {
			if v := f(a, a); v > 1e-12 {
				t.Fatalf("%s(X,X) = %v, want 0", name, v)
			}
			if math.Abs(f(a, b)-f(b, a)) > 1e-9 {
				t.Fatalf("%s is not symmetric: %v vs %v", name, f(a, b), f(b, a))
			}
			if f(a, b) < 0 {
				t.Fatalf("%s negative", name)
			}
			if f(a, d) > f(a, b)+f(b, d)+1e-9 {
				t.Fatalf("%s violates the triangle inequality: d(a,d)=%v > %v + %v", name, f(a, d), f(a, b), f(b, d))
			}
		}
		if v := ospa(a, b); v > c+1e-12 {
			t.Fatalf("OSPA %v exceeds the cutoff %v", v, c)
		}
	}
}

func TestEuclideanMapping(t *testing.T) {
	a := mat.NewVecDense(4, []float64{1, 99, 2, 99})
	b := mat.NewVecDense(4, []float64{4, -5, 6, 7})
	if got := metrics.Euclidean([]int{0, 2})(a, b); !close(got, 5) {
		t.Errorf("position distance = %v, want 5", got)
	}
	if got := metrics.Euclidean(nil)(mat.NewVecDense(2, []float64{0, 0}), mat.NewVecDense(2, []float64{3, 4})); !close(got, 5) {
		t.Errorf("full distance = %v, want 5", got)
	}
}

func TestValidation(t *testing.T) {
	one := pts(1)
	for name, f := range map[string]func() error{
		"nil distance": func() error { _, e := metrics.OSPA(one, one, 1, 1, nil); return e },
		"zero cutoff":  func() error { _, e := metrics.OSPA(one, one, 0, 1, euc); return e },
		"NaN cutoff":   func() error { _, e := metrics.GOSPA(one, one, math.NaN(), 1, euc); return e },
		"p below 1":    func() error { _, e := metrics.OSPA(one, one, 1, 0.5, euc); return e },
		"infinite p":   func() error { _, e := metrics.GOSPA(one, one, 1, math.Inf(1), euc); return e },
		"bad distance": func() error {
			_, e := metrics.OSPA(one, one, 1, 1, func(a, b mat.Vector) float64 { return math.NaN() })
			return e
		},
	} {
		if f() == nil {
			t.Errorf("%s: want error", name)
		}
	}
}
