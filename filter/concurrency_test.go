package filter_test

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/state"
)

// One predictor/updater pair holds only immutable configuration, so it can be
// shared by many goroutines each tracking its own target. Run with -race. Each
// goroutine's result must also equal a serial run of the same inputs.
func TestFiltersAreSafeForConcurrentUse(t *testing.T) {
	tm, mm := brScenario(t, 0.05)
	for _, f := range nonlinearFilters(t, tm, mm) {
		t.Run(f.name, func(t *testing.T) {
			run := func(seed int) []float64 {
				cur := gaussianFrom(t, []float64{-50 - float64(seed), 1, 20, -1}, 2, 1, 2, 1)
				for k := 1; k <= 200; k++ {
					ts := epoch.Add(time.Duration(k) * time.Second)
					z := mat.NewVecDense(2, []float64{3.0 - 0.01*float64(k+seed), 55 + 0.1*float64(k)})
					det, err := state.NewDetection(z, ts, nil)
					if err != nil {
						panic(err)
					}
					if cur, err = f.u.Update(f.p.Predict(cur, ts), det); err != nil {
						panic(fmt.Sprintf("seed %d step %d: %v", seed, k, err))
					}
				}
				return append(append([]float64{}, cur.Mean.RawVector().Data...), cur.Covar.At(0, 0))
			}

			const workers = 16
			want := make([][]float64, workers)
			for i := range want {
				want[i] = run(i)
			}
			got := make([][]float64, workers)
			var wg sync.WaitGroup
			for i := 0; i < workers; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					got[i] = run(i)
				}()
			}
			wg.Wait()
			for i := range want {
				for j := range want[i] {
					if got[i][j] != want[i][j] {
						t.Fatalf("worker %d: concurrent result differs from serial at %d: %v vs %v", i, j, got[i][j], want[i][j])
					}
				}
			}
		})
	}
}
