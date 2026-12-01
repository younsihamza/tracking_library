package association_test

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/state"
)

// wideScene returns n tracks on a grid with 300 m spacing, one detection near
// each, and clutterEach uniformly placed false detections per track: the shape
// of a wide-area scene, where each track's gate catches few detections but the
// gate still has to look at all of them.
func wideScene(tb testing.TB, n int, clutterEach float64) ([]*state.Track, []state.Detection) {
	tb.Helper()
	rng := rand.New(rand.NewPCG(uint64(n), 3))
	side := 1
	for side*side < n {
		side++
	}
	extent := float64(side) * 300
	var tracks []*state.Track
	var dets []state.Detection
	for i := 0; i < n; i++ {
		x, y := float64(i%side)*300, float64(i/side)*300
		tracks = append(tracks, trackAt(tb, fmt.Sprintf("t%d", i), x, y))
		dets = append(dets, det(tb, x+rng.NormFloat64()*2, y+rng.NormFloat64()*2))
	}
	for i := 0; i < int(clutterEach*float64(n)); i++ {
		dets = append(dets, det(tb, rng.Float64()*extent, rng.Float64()*extent))
	}
	return tracks, dets
}

// BenchmarkHypothesise is the gate: one track against d detections.
func BenchmarkHypothesise(b *testing.B) {
	r := newRig(b, 0.01, 4)
	h, _ := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	for _, d := range []int{10, 100, 1000} {
		b.Run(fmt.Sprintf("%ddets", d), func(b *testing.B) {
			tracks, dets := wideScene(b, d, 0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := h.Hypothesise(tracks[0], dets, epoch); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkAssociate runs a whole association (every track against every
// detection) for GNN and nearest neighbour.
func BenchmarkAssociate(b *testing.B) {
	r := newRig(b, 0.01, 4)
	h, _ := association.NewDistanceHypothesiser(r.pred, r.upd, association.Mahalanobis{}, association.MahalanobisGate(2, 0.99), false)
	gnn, _ := association.NewGNN(h)
	nn, _ := association.NewNearestNeighbour(h)
	for _, n := range []int{10, 100, 300} {
		tracks, dets := wideScene(b, n, 1)
		for _, a := range []struct {
			name string
			f    association.DataAssociator
		}{{"gnn", gnn}, {"nn", nn}} {
			b.Run(fmt.Sprintf("%s/%dtracks", a.name, n), func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if _, err := a.f.Associate(tracks, dets, epoch); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
