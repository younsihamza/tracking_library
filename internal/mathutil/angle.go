package mathutil

import "math"

// WrapAngle maps a to [−π, π), matching Stone Soup's Bearing. Values already
// in range are returned unchanged, bit for bit.
func WrapAngle(a float64) float64 {
	if a >= -math.Pi && a < math.Pi {
		return a
	}
	r := math.Mod(a+math.Pi, 2*math.Pi)
	if r < 0 {
		r += 2 * math.Pi
	}
	return r - math.Pi
}

// CircularMean returns the weighted circular mean atan2(Σ wᵢ sin aᵢ, Σ wᵢ cos aᵢ)
// of angles, with the sums normalised by Σ wᵢ as Stone Soup does. Weights may
// be negative (UKF weights can be), provided they do not sum to zero. A nil
// weights slice means equal weights.
func CircularMean(angles, weights []float64) float64 {
	var s, c, wsum float64
	for i, a := range angles {
		w := 1.0
		if weights != nil {
			w = weights[i]
		}
		s += w * math.Sin(a)
		c += w * math.Cos(a)
		wsum += w
	}
	return math.Atan2(s/wsum, c/wsum)
}
