package metrics_test

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/fixtures"
	"github.com/younsihamza/tracking_library/metrics"
)

// bruteForceOSPA is an independent reference for sets of vectors: it tries every
// injection of the smaller set into the larger, minimising the sum of p-th
// powers (the definition).
func bruteForceOSPA(est, truth []mat.Vector, c, p float64, dist metrics.Distance) float64 {
	if len(est) > len(truth) {
		est, truth = truth, est
	}
	m, n := len(est), len(truth)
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
				rec(i+1, acc+math.Pow(math.Min(dist(est[i], truth[j]), c), p))
				used[j] = false
			}
		}
	}
	rec(0, 0)
	best += float64(n-m) * math.Pow(c, p)
	return math.Pow(best/float64(n), 1/p)
}

func vecs(rows [][]float64) []mat.Vector {
	out := make([]mat.Vector, len(rows))
	for i, r := range rows {
		out[i] = mat.NewVecDense(len(r), r)
	}
	return out
}

// TestMetricsMatchStoneSoup compares OSPA and GOSPA with Stone Soup's on random
// point sets.
//
// GOSPA is Stone Soup's own definition and must agree in every component.
//
// OSPA agrees exactly for p = 1. For p > 1 Stone Soup picks the assignment that
// minimises the sum of distances and only then takes the p-th power mean, which
// is not the minimum of that quantity, so its value can be larger than the true
// OSPA. The test therefore requires: Go equals the independent brute-force
// optimum; Stone Soup is never below it; and where Stone Soup differs it is
// above Go's value, never below.
func TestMetricsMatchStoneSoup(t *testing.T) {
	var file fixtures.MetricsFile
	if err := fixtures.LoadPhase4("metrics", &file); err != nil {
		t.Fatal(err)
	}
	const tol = 1e-9
	var exactOSPA, p1, higher int
	var worstGap float64

	for ci, c := range file.Cases {
		dist := metrics.Euclidean(c.Mapping)
		est, truth := vecs(c.Est), vecs(c.Truth)

		g, err := metrics.GOSPA(est, truth, c.C, c.P, dist)
		if err != nil {
			t.Fatalf("case %d: %v", ci, err)
		}
		for name, pair := range map[string][2]float64{
			"distance":     {g.Distance, c.GOSPA.Distance},
			"localisation": {g.Localisation, c.GOSPA.Localisation},
			"missed":       {g.Missed, c.GOSPA.Missed},
			"false":        {g.False, c.GOSPA.False},
		} {
			if math.Abs(pair[0]-pair[1]) > tol*(1+math.Abs(pair[1])) {
				t.Errorf("case %d (c=%v p=%v, %d est, %d truth): GOSPA %s = %.12g, Stone Soup %.12g",
					ci, c.C, c.P, len(est), len(truth), name, pair[0], pair[1])
			}
		}
		// Truths Stone Soup left unmatched must be the ones Go left unmatched.
		// (With an empty set Stone Soup returns an empty list, not one entry per
		// truth, so there is nothing to compare.)
		for j := range g.Assignment {
			if len(c.Assignment) != len(g.Assignment) {
				break
			}
			if (g.Assignment[j] < 0) != (c.Assignment[j] < 0) {
				t.Errorf("case %d: truth %d matched=%v in Go, Stone Soup matched=%v", ci, j, g.Assignment[j] >= 0, c.Assignment[j] >= 0)
			}
		}

		o, err := metrics.OSPA(est, truth, c.C, c.P, dist)
		if err != nil {
			t.Fatalf("case %d: %v", ci, err)
		}
		if want := bruteForceOSPA(est, truth, c.C, c.P, dist); math.Abs(o-want) > tol*(1+want) {
			t.Errorf("case %d: OSPA %.12g differs from the brute-force optimum %.12g", ci, o, want)
		}
		switch {
		case math.Abs(o-c.OSPA) <= tol*(1+c.OSPA):
			exactOSPA++
			if c.P == 1 {
				p1++
			}
		case c.P == 1:
			t.Errorf("case %d: OSPA with p=1 is %.12g, Stone Soup %.12g; they should agree", ci, o, c.OSPA)
		case c.OSPA < o:
			t.Errorf("case %d (p=%v): Stone Soup's OSPA %.12g is below the true minimum %.12g", ci, c.P, c.OSPA, o)
		default:
			higher++
			worstGap = math.Max(worstGap, (c.OSPA-o)/o)
		}
	}
	t.Logf("%d cases: GOSPA agrees in all four components on every one; OSPA agrees on %d (%d with p=1), "+
		"and on the other %d (p>1) Stone Soup is higher than the true minimum, by up to %.1f%%",
		len(file.Cases), exactOSPA, p1, higher, 100*worstGap)
}
