package par

import (
	"runtime"
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

func TestForEachCallsEveryIndexOnce(t *testing.T) {
	for _, n := range []int{0, 1, 2, 3, 7, 8, 9, 64, 100, 1000} {
		for _, workers := range []int{-3, 0, 1, 2, 3, 8, 64, 5000} {
			hits := make([]int32, n)
			ForEach(n, workers, func(i int) { atomic.AddInt32(&hits[i], 1) })
			for i, h := range hits {
				if h != 1 {
					t.Fatalf("n=%d workers=%d: index %d called %d times", n, workers, i, h)
				}
			}
		}
	}
}

func TestForEachSerialRunsInOrderOnTheCallingGoroutine(t *testing.T) {
	before := runtime.NumGoroutine()
	var order []int
	var during int
	for _, workers := range []int{0, 1} {
		order = order[:0]
		ForEach(20, workers, func(i int) {
			order = append(order, i) // unsynchronised on purpose: the race detector would object to a goroutine
			during = max(during, runtime.NumGoroutine())
		})
		if !slices.IsSorted(order) || len(order) != 20 {
			t.Fatalf("workers=%d: order %v", workers, order)
		}
	}
	if during > before {
		t.Errorf("serial ForEach started goroutines (%d, were %d)", during, before)
	}
}

func TestForEachActuallyRunsInParallel(t *testing.T) {
	if runtime.GOMAXPROCS(0) < 2 {
		t.Skip("needs two CPUs")
	}
	// Two calls that each wait for the other can only finish if they overlap.
	var arrived atomic.Int32
	done := make(chan struct{})
	go func() {
		ForEach(2, 2, func(int) {
			arrived.Add(1)
			for arrived.Load() < 2 {
				runtime.Gosched()
			}
		})
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("the two calls never overlapped")
	}
}

func TestForEachBalancesUnevenWork(t *testing.T) {
	// A slow item holds up only the few items batched with it: every item in
	// other batches is finished by the other workers while it runs. Checked by
	// counting, not by timing, with a timeout so a regression fails, not hangs.
	if runtime.GOMAXPROCS(0) < 2 {
		t.Skip("needs two CPUs")
	}
	const n, workers = 200, 4
	batch := max(1, n/(workers*8)) // ForEach's batch size
	var cheapDone atomic.Int32
	release := make(chan struct{})
	go func() {
		for int(cheapDone.Load()) < n-batch {
			runtime.Gosched()
		}
		close(release)
	}()
	finished := make(chan struct{})
	go func() {
		ForEach(n, workers, func(i int) {
			if i == 0 {
				<-release // blocks until every item outside its batch is done
				return
			}
			if i >= batch {
				cheapDone.Add(1)
			}
		})
		close(finished)
	}()
	select {
	case <-finished:
	case <-time.After(10 * time.Second):
		t.Fatal("the other workers did not finish their items while item 0 was blocked")
	}
}

func TestForEachRaisesTheLowestPanicInTheCaller(t *testing.T) {
	for _, workers := range []int{1, 4} {
		func() {
			defer func() {
				if r := recover(); r != 7 {
					t.Errorf("workers=%d: recovered %v, want 7 (the lowest index that panicked)", workers, r)
				}
			}()
			ForEach(100, workers, func(i int) {
				if i == 7 || i == 70 || i == 99 {
					panic(i)
				}
			})
			t.Errorf("workers=%d: no panic", workers)
		}()
	}
}

func TestForEachLeavesNoGoroutinesBehind(t *testing.T) {
	before := runtime.NumGoroutine()
	for i := 0; i < 200; i++ {
		ForEach(50, 8, func(int) {})
		func() {
			defer func() { _ = recover() }()
			ForEach(50, 8, func(i int) {
				if i == 3 {
					panic("x")
				}
			})
		}()
	}
	// ForEach returns once every worker has finished its work, but a worker may
	// still be on its way out of the scheduler for a moment, so allow it a short
	// time to disappear. A leaked goroutine never does.
	after := runtime.NumGoroutine()
	for deadline := time.Now().Add(2 * time.Second); after > before && time.Now().Before(deadline); {
		time.Sleep(5 * time.Millisecond)
		after = runtime.NumGoroutine()
	}
	if after > before {
		t.Errorf("%d goroutines before, %d after", before, after)
	}
}
