// Package par runs independent per-item work on several goroutines.
//
// The library's parallelism is deliberately this narrow. A scan's per-track work
// (predicting a track and gating the detections against it) does not depend on
// the other tracks, so it can run side by side; everything that couples tracks
// (the assignment, the joint probabilities, track identifiers, callbacks) runs
// afterwards on the calling goroutine. Each call to the function writes only
// to its own slot of a result slice, so the result does not depend on the
// order the items ran in, and is identical for every worker count.
package par

import (
	"sync"
	"sync/atomic"
)

// ForEach calls fn(i) once for every i in [0, n).
//
// With workers <= 1, or fewer than two items, it runs them in order on the
// calling goroutine and starts nothing. Otherwise it uses at most workers
// goroutines, which take items in small batches as they become free, so a few
// slow items do not leave the others idle. ForEach returns when every call has
// returned. If calls panic, the panic of the lowest index is raised again in
// the caller, as it would have been without goroutines.
func ForEach(n, workers int, fn func(i int)) {
	if workers <= 1 || n < 2 {
		for i := 0; i < n; i++ {
			fn(i)
		}
		return
	}
	workers = min(workers, n)
	batch := max(1, n/(workers*8))

	var (
		next     atomic.Int64
		wg       sync.WaitGroup
		mu       sync.Mutex
		panicked = -1 // lowest index whose call panicked
		value    any
	)
	run := func() {
		defer wg.Done()
		for {
			start := int(next.Add(int64(batch))) - batch
			if start >= n {
				return
			}
			for i := start; i < min(start+batch, n); i++ {
				func() {
					defer func() {
						if r := recover(); r != nil {
							mu.Lock()
							if panicked < 0 || i < panicked {
								panicked, value = i, r
							}
							mu.Unlock()
						}
					}()
					fn(i)
				}()
			}
		}
	}
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go run()
	}
	wg.Wait()
	if panicked >= 0 {
		panic(value)
	}
}
