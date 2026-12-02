package association

import (
	"math"
	"reflect"
	"slices"
	"sort"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/models"
	"github.com/younsihamza/tracking_library/state"
)

// scanIndexMin is the number of detections from which an associator prepares a
// Scan for its hypothesiser. Below it the plain loop over all detections is
// cheaper than building the index. Tests lower it to exercise the index on
// small problems.
var scanIndexMin = 64

// indexSlack widens the range the index returns, relatively, so that rounding
// at its edge can never leave out a detection the pre-gate would let through.
// The index only has to return a superset; the pre-gate and the exact test
// still decide every detection it returns.
const indexSlack = 1e-9

// Scan is the detections of one scan, prepared so that many tracks can be gated
// against them without every track looking at every detection.
//
// The gate of a hypothesiser rejects a detection whose distance from the
// track's predicted measurement already exceeds the gate along one coordinate
// (see measEntry.reject). Without help, that test runs for every track and
// every detection, which at ten thousand tracks and ten thousand detections is
// 10⁸ pairs per scan. A Scan sorts the detections by each coordinate once, so
// a track finds, by binary search, the few detections that are within the gate
// along its most selective coordinate, and only those are tested in full.
// Detections the index cannot place (a missing, malformed or non-finite
// measurement) are always returned, so the errors the plain loop reports are
// reported by this path too.
//
// A Scan returns the same hypotheses as the plain loop, in the same order. It
// is read-only once built and safe for use by many goroutines. The detections
// must stay in place, and unchanged, while it is in use.
type Scan struct {
	dets   []state.Detection
	groups []*scanGroup
	loose  []int // detections that belong to no group, ascending
}

// scanKey identifies detections that share one measurement prediction: the
// same time and the same (comparable) measurement model, nil meaning the
// updater's own.
type scanKey struct {
	sec   int64
	nsec  int
	model models.MeasurementModel
}

type scanGroup struct {
	rep     int   // a member, used to look up the track's measurement prediction
	members []int // every detection of the group, ascending
	dim     int   // measurement length of the indexed detections
	odd     []int // members that are not indexed and so always candidates, ascending
	coords  []sortedCoord
}

// sortedCoord holds one coordinate of the indexed detections in ascending order.
type sortedCoord struct {
	val []float64
	idx []int
}

// NewScan prepares dets for gating. See Scan.
func NewScan(dets []state.Detection) *Scan {
	s := &Scan{dets: dets}
	byKey := map[scanKey]*scanGroup{}
	for i := range dets {
		d := &dets[i]
		if d.Model != nil && !reflect.TypeOf(d.Model).Comparable() {
			s.loose = append(s.loose, i)
			continue
		}
		k := scanKey{d.Time.Unix(), d.Time.Nanosecond(), d.Model}
		g := byKey[k]
		if g == nil {
			g = &scanGroup{rep: i, dim: -1}
			byKey[k] = g
			s.groups = append(s.groups, g)
		}
		g.members = append(g.members, i)
	}
	for _, g := range s.groups {
		g.build(dets)
	}
	return s
}

// Detections returns the detections the Scan was built from.
func (s *Scan) Detections() []state.Detection { return s.dets }

func (g *scanGroup) build(dets []state.Detection) {
	for _, i := range g.members {
		if z := dets[i].Z; z != nil {
			g.dim = z.Len()
			break
		}
	}
	var clean []int
	for _, i := range g.members {
		if finiteMeasurement(dets[i].Z, g.dim) {
			clean = append(clean, i)
		} else {
			g.odd = append(g.odd, i)
		}
	}
	if g.dim <= 0 {
		return
	}
	g.coords = make([]sortedCoord, g.dim)
	for j := range g.coords {
		idx := slices.Clone(clean)
		sort.Slice(idx, func(a, b int) bool {
			va, vb := dets[idx[a]].Z.AtVec(j), dets[idx[b]].Z.AtVec(j)
			if va != vb {
				return va < vb
			}
			return idx[a] < idx[b]
		})
		val := make([]float64, len(idx))
		for k, i := range idx {
			val[k] = dets[i].Z.AtVec(j)
		}
		g.coords[j] = sortedCoord{val: val, idx: idx}
	}
}

// finiteMeasurement reports whether z has n components, all finite: the
// detections the pre-gate may reject.
func finiteMeasurement(z *mat.VecDense, n int) bool {
	if z == nil || z.Len() != n {
		return false
	}
	for j := 0; j < n; j++ {
		if v := z.AtVec(j); v-v != 0 {
			return false
		}
	}
	return true
}

// candidates returns, in ascending order, the detections the pre-gate would not
// reject for this track: the ones within the gate along every coordinate that
// does not wrap, plus every detection the pre-gate never rejects. bound gives
// the squared gate radius for a measurement prediction, as reject takes it. The
// result is a superset of what passes the exact test, never a subset.
func (s *Scan) candidates(cache *scanCache, bound func(e *measEntry) float64) []int {
	out := make([]int, 0, 16)
	out = append(out, s.loose...)
	for _, g := range s.groups {
		e := cache.entry(&s.dets[g.rep])
		out = g.collect(out, e, bound(e))
	}
	slices.Sort(out)
	return out
}

func (g *scanGroup) collect(out []int, e *measEntry, bound float64) []int {
	if !e.fast || len(e.mean) != g.dim || g.dim <= 0 {
		return append(out, g.members...)
	}
	lim := bound * (1 + gateSlack)
	best, bestLo, bestHi := -1, 0, 0
	for j := 0; j < g.dim; j++ {
		if e.angular[j] {
			continue
		}
		r := math.Sqrt(lim * e.diag[j])
		r += r * indexSlack
		if math.IsNaN(r) {
			return append(out, g.members...)
		}
		val := g.coords[j].val
		lo := sort.SearchFloat64s(val, e.mean[j]-r)
		hi := sort.Search(len(val), func(k int) bool { return val[k] > e.mean[j]+r })
		if best < 0 || hi-lo < bestHi-bestLo {
			best, bestLo, bestHi = j, lo, hi
		}
	}
	if best < 0 { // every coordinate wraps: nothing to narrow by
		return append(out, g.members...)
	}
	out = append(out, g.odd...)
	return append(out, g.coords[best].idx[bestLo:bestHi]...)
}

// ScanHypothesiser is a Hypothesiser that can use a prepared Scan. Associators
// prepare one Scan per call and hand it to every track. The result must equal
// Hypothesise on scan.Detections().
type ScanHypothesiser interface {
	Hypothesiser
	HypothesiseScan(track *state.Track, scan *Scan, t time.Time) ([]state.Hypothesis, error)
}

// ScanWeightedHypothesiser is the WeightedHypothesiser counterpart of
// ScanHypothesiser.
type ScanWeightedHypothesiser interface {
	WeightedHypothesiser
	HypothesiseWeightedScan(track *state.Track, scan *Scan, t time.Time) ([]Weighted, error)
}

// hypothesiseAll gets every track's hypotheses, from a prepared Scan when the
// hypothesiser can use one and the scan is large enough to pay for it.
func hypothesiseAll(h Hypothesiser, tracks []*state.Track, dets []state.Detection, t time.Time, workers int) ([][]state.Hypothesis, error) {
	if sh, ok := h.(ScanHypothesiser); ok && len(dets) >= scanIndexMin && len(tracks) > 1 {
		scan := NewScan(dets)
		return perTrack(tracks, workers, func(tr *state.Track) ([]state.Hypothesis, error) {
			return sh.HypothesiseScan(tr, scan, t)
		})
	}
	return perTrack(tracks, workers, func(tr *state.Track) ([]state.Hypothesis, error) {
		return h.Hypothesise(tr, dets, t)
	})
}

// hypothesiseAllWeighted is hypothesiseAll for weighted hypotheses; it also
// checks, track by track, that each list starts with the missed detection.
func hypothesiseAllWeighted(h WeightedHypothesiser, tracks []*state.Track, dets []state.Detection, t time.Time, workers int) ([][]Weighted, error) {
	get := func(tr *state.Track) ([]Weighted, error) { return h.HypothesiseWeighted(tr, dets, t) }
	if sh, ok := h.(ScanWeightedHypothesiser); ok && len(dets) >= scanIndexMin && len(tracks) > 1 {
		scan := NewScan(dets)
		get = func(tr *state.Track) ([]Weighted, error) { return sh.HypothesiseWeightedScan(tr, scan, t) }
	}
	return perTrack(tracks, workers, func(tr *state.Track) ([]Weighted, error) {
		hs, err := get(tr)
		if err != nil {
			return nil, err
		}
		if err := checkWeighted(hs); err != nil {
			return nil, err
		}
		return hs, nil
	})
}
