// Package metrics scores a tracker against ground truth with the OSPA and GOSPA
// metrics.
//
// Both compare two sets of points (estimated and true target positions at one
// time) in a single number that penalises localisation error and
// cardinality error (missed targets and false tracks) together. Compute them
// scan by scan and average over time.
package metrics

import (
	"errors"
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/internal/assign"
)

// Distance is the distance between an estimated and a true point.
type Distance func(a, b mat.Vector) float64

// Euclidean returns the Euclidean distance on the listed components of both
// vectors (the same indices in each), for example {0, 2} for the position of
// [x, vx, y, vy]. A nil mapping uses every component.
func Euclidean(mapping []int) Distance {
	return func(a, b mat.Vector) float64 {
		var s float64
		if mapping == nil {
			for i := 0; i < a.Len(); i++ {
				d := a.AtVec(i) - b.AtVec(i)
				s += d * d
			}
		} else {
			for _, i := range mapping {
				d := a.AtVec(i) - b.AtVec(i)
				s += d * d
			}
		}
		return math.Sqrt(s)
	}
}

func validate(c, p float64, dist Distance) error {
	switch {
	case dist == nil:
		return errors.New("metrics: nil distance")
	case math.IsNaN(c) || math.IsInf(c, 0) || c <= 0:
		return fmt.Errorf("metrics: cutoff c must be finite and positive, got %v", c)
	case math.IsNaN(p) || math.IsInf(p, 0) || p < 1:
		return fmt.Errorf("metrics: order p must be finite and at least 1, got %v", p)
	}
	return nil
}

// clampedPowers returns the matrix of min(d, c)^p between est (rows) and truth
// (columns).
func clampedPowers(est, truth []mat.Vector, c, p float64, dist Distance) ([][]float64, error) {
	cp := math.Pow(c, p)
	out := make([][]float64, len(est))
	for i, e := range est {
		out[i] = make([]float64, len(truth))
		for j, t := range truth {
			d := dist(e, t)
			if math.IsNaN(d) || d < 0 {
				return nil, fmt.Errorf("metrics: distance between estimate %d and truth %d is %v", i, j, d)
			}
			if d < c {
				out[i][j] = math.Pow(d, p)
			} else {
				out[i][j] = cp
			}
		}
	}
	return out, nil
}

// OSPA is the optimal sub-pattern assignment distance of order p and cutoff c
// between the estimated and true point sets:
//
//	d = ( (1/N) · ( min over assignments of Σ min(dᵢⱼ, c)ᵖ  +  cᵖ·|m − n| ) )^(1/p),   N = max(m, n)
//
// Each pair is scored by its distance, capped at c; every unmatched point counts
// as c. It is 0 for identical sets, at most c, and a true metric. Both sets
// empty give 0. The order p must be finite and at least 1.
//
// The assignment minimises the sum of the p-th powers, which is the definition.
// Stone Soup's OSPAMetric instead minimises the plain sum of distances and then
// takes the p-th power mean, which for p > 1 can pick a worse assignment and
// report a slightly larger value; the two agree for p = 1.
func OSPA(est, truth []mat.Vector, c, p float64, dist Distance) (float64, error) {
	if err := validate(c, p, dist); err != nil {
		return 0, err
	}
	m, n := len(est), len(truth)
	if m == 0 && n == 0 {
		return 0, nil
	}
	big := m
	if n > big {
		big = n
	}
	// Pad to a square matrix; padding entries cost c^p (an unmatched point).
	cp := math.Pow(c, p)
	pw, err := clampedPowers(est, truth, c, p, dist)
	if err != nil {
		return 0, err
	}
	cost := make([][]float64, big)
	for i := range cost {
		cost[i] = make([]float64, big)
		for j := range cost[i] {
			if i < m && j < n {
				cost[i][j] = pw[i][j]
			} else {
				cost[i][j] = cp
			}
		}
	}
	_, total, err := assign.Solve(cost)
	if err != nil {
		return 0, fmt.Errorf("metrics: assignment: %w", err)
	}
	return math.Pow(total/float64(big), 1/p), nil
}

// GOSPAResult is the generalised OSPA distance and its breakdown.
type GOSPAResult struct {
	// Distance is the GOSPA distance: (Localisation + Missed + False)^(1/p).
	Distance float64
	// Localisation is Σ dᵖ over the true targets matched to an estimate within
	// the cutoff.
	Localisation float64
	// Missed is cᵖ/2 for each true target with no estimate within the cutoff.
	Missed float64
	// False is cᵖ/2 for each estimate matching no true target within the cutoff.
	False float64
	// Assignment gives, for each true target, the index of the estimate it was
	// matched to, or −1 if it was missed.
	Assignment []int
}

// GOSPA is the generalised optimal sub-pattern assignment metric with α = 2, of
// order p and cutoff c:
//
//	d = ( min over assignments of  Σ dᵖ  +  (cᵖ/2)·(missed targets + false tracks) )^(1/p)
//
// where a pair at distance ≥ c is better treated as one missed target plus one
// false track. It separates the three kinds of error, which OSPA mixes. All
// three components are returned in p-th-power units, so Localisation + Missed +
// False equals Distance^p; this matches Stone Soup's GOSPAMetric. Stone Soup's
// optional switching penalty is not implemented (its default of zero gives the
// same result).
func GOSPA(est, truth []mat.Vector, c, p float64, dist Distance) (GOSPAResult, error) {
	if err := validate(c, p, dist); err != nil {
		return GOSPAResult{}, err
	}
	m, n := len(est), len(truth)
	res := GOSPAResult{Assignment: make([]int, n)}
	for i := range res.Assignment {
		res.Assignment[i] = -1
	}
	cp := math.Pow(c, p)
	dummy := cp / 2

	switch {
	case m == 0 && n == 0:
		return res, nil
	case n == 0:
		res.False = float64(m) * dummy
	case m == 0:
		res.Missed = float64(n) * dummy
	default:
		pw, err := clampedPowers(est, truth, c, p, dist)
		if err != nil {
			return GOSPAResult{}, err
		}
		cols, _, err := assign.Solve(pw) // pairs min(m, n) estimates with truths
		if err != nil {
			return GOSPAResult{}, fmt.Errorf("metrics: assignment: %w", err)
		}
		matchedEst := 0
		for i, j := range cols {
			if j < 0 {
				continue
			}
			matchedEst++
			if pw[i][j] >= cp { // at or beyond the cutoff: a miss and a false track
				res.Missed += dummy
				res.False += dummy
				continue
			}
			res.Localisation += pw[i][j]
			res.Assignment[j] = i
		}
		// Truths and estimates the assignment left over (when the counts differ).
		res.Missed += float64(n-matchedEst) * dummy
		res.False += float64(m-matchedEst) * dummy
	}
	res.Distance = math.Pow(res.Localisation+res.Missed+res.False, 1/p)
	return res, nil
}
