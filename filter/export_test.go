package filter

import "gonum.org/v1/gonum/mat"

// SigmaSetForTest exposes a sigma point set and its weighted statistics to the
// external test package.
type SigmaSetForTest struct {
	Wm, Wc []float64
	Mean   *mat.VecDense // the distribution the points were drawn from
	Covar  *mat.SymDense
	set    sigmaSet
	n      int
}

// SigmaPointsForTest draws sigma points and returns them with the source
// distribution.
func SigmaPointsForTest(mean *mat.VecDense, covar *mat.SymDense, p UKFParams) SigmaSetForTest {
	s := sigmaPoints(mean, covar, p)
	return SigmaSetForTest{Wm: s.wm, Wc: s.wc, Mean: mean, Covar: covar, set: s, n: mean.Len()}
}

// WeightedMean returns Σ Wmᵢ χᵢ.
func (s SigmaSetForTest) WeightedMean() []float64 {
	out := make([]float64, s.n)
	for r := 0; r < s.n; r++ {
		row := make([]float64, len(s.Wm))
		for i := range row {
			row[i] = s.set.at(r, i)
		}
		out[r] = weightedMean(row, s.Wm)
	}
	return out
}

// WeightedCovar returns Σ Wcᵢ (χᵢ − x)(χᵢ − x)ᵀ with x the source mean.
func (s SigmaSetForTest) WeightedCovar() [][]float64 {
	out := make([][]float64, s.n)
	for i := range out {
		out[i] = make([]float64, s.n)
		for j := range out[i] {
			for k := range s.Wc {
				out[i][j] += s.Wc[k] * (s.set.at(i, k) - s.Mean.AtVec(i)) * (s.set.at(j, k) - s.Mean.AtVec(j))
			}
		}
	}
	return out
}
