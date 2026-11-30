package filter_test

import (
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/state"
)

func BenchmarkKalmanPredict(b *testing.B) {
	pred, _, _, _ := cvScenario(b, 0.05, 5)
	prior := testPrior(b)
	ts := epoch.Add(time.Second)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		pred.Predict(prior, ts)
	}
}

func BenchmarkKalmanUpdate(b *testing.B) {
	pred, upd, _, _ := cvScenario(b, 0.05, 5)
	p := pred.Predict(testPrior(b), epoch.Add(time.Second))
	det, _ := state.NewDetection(mat.NewVecDense(2, []float64{1, 1}), p.Time, nil)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := upd.Update(p, det); err != nil {
			b.Fatal(err)
		}
	}
}

func benchNonlinear(b *testing.B, name string) {
	tm, mm := brScenario(b, 0.05)
	var f namedFilter
	for _, nf := range nonlinearFilters(b, tm, mm) {
		if nf.name == name {
			f = nf
		}
	}
	prior := crossingPrior(b)
	ts := epoch.Add(time.Second)
	p := f.p.Predict(prior, ts)
	det := state.Detection{Z: mat.NewVecDense(2, []float64{2.9, 14}), Time: ts}

	b.Run("predict", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			f.p.Predict(prior, ts)
		}
	})
	b.Run("update", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := f.u.Update(p, det); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkEKF(b *testing.B) { benchNonlinear(b, "EKF") }
func BenchmarkUKF(b *testing.B) { benchNonlinear(b, "UKF") }
