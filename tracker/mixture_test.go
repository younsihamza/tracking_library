package tracker_test

import (
	"errors"
	"math"
	"testing"
	"time"

	"gonum.org/v1/gonum/mat"

	"github.com/younsihamza/tracking_library/association"
	"github.com/younsihamza/tracking_library/lifecycle"
	"github.com/younsihamza/tracking_library/state"
	"github.com/younsihamza/tracking_library/tracker"
)

// fixedMixture is a MixtureAssociator that answers with prescribed weights:
// weights[0] for the missed detection and weights[1:] for dets[0:], for every
// track.
type fixedMixture struct {
	weights []float64
}

func (f fixedMixture) AssociateMixture(tracks []*state.Track, dets []state.Detection, t time.Time) ([]association.MixtureAssociation, error) {
	out := make([]association.MixtureAssociation, len(tracks))
	for i, tr := range tracks {
		pred := tr.Last()
		pred.Time = t // a stationary prediction, which is enough here
		hs := []association.Weighted{{Hypothesis: state.Hypothesis{Prediction: pred}, Weight: f.weights[0]}}
		for d := range dets {
			hs = append(hs, association.Weighted{Hypothesis: state.Hypothesis{Prediction: pred, Detection: &dets[d]}, Weight: f.weights[1+d]})
		}
		out[i] = association.MixtureAssociation{Track: tr, Hypotheses: hs}
	}
	return out, nil
}

// recordingInitiator remembers the detections it was offered.
type recordingInitiator struct {
	inner   lifecycle.Initiator
	offered []state.Detection
}

func (r *recordingInitiator) Initiate(dets []state.Detection, now time.Time) ([]*state.Track, error) {
	r.offered = append(r.offered[:0], dets...)
	return r.inner.Initiate(dets, now)
}

func (w world) mixtureConfig(t testing.TB, m association.MixtureAssociator) (tracker.Config, *recordingInitiator) {
	t.Helper()
	cfg := w.singlePoint(t, 5)
	rec := &recordingInitiator{inner: cfg.Initiator}
	cfg.Associator, cfg.Mixture, cfg.Initiator = nil, m, rec
	return cfg, rec
}

func TestMixtureConfigValidation(t *testing.T) {
	w := newWorld(t)
	cfg := w.singlePoint(t, 3)
	both := cfg
	both.Mixture = fixedMixture{weights: []float64{1}}
	if _, err := tracker.NewMultiTarget(both); err == nil {
		t.Error("Associator and Mixture together were accepted")
	}
	neither := cfg
	neither.Associator = nil
	if _, err := tracker.NewMultiTarget(neither); err == nil {
		t.Error("no associator at all was accepted")
	}
	only := cfg
	only.Associator, only.Mixture = nil, fixedMixture{weights: []float64{1}}
	if _, err := tracker.NewMultiTarget(only); err != nil {
		t.Errorf("Mixture alone: %v", err)
	}
}

// A detection less probable than a miss moves the estimate but is not an
// update and is not claimed; one more probable than a miss is both.
func TestMixtureUpdateAndClaimRules(t *testing.T) {
	w := newWorld(t)
	for _, c := range []struct {
		name    string
		weights []float64
		updated bool
	}{
		{"detection less probable than a miss", []float64{0.6, 0.4}, false},
		{"detection more probable than a miss", []float64{0.3, 0.7}, true},
		{"tie goes to the miss", []float64{0.5, 0.5}, false},
	} {
		cfg, rec := w.mixtureConfig(t, fixedMixture{weights: c.weights})
		tr, _ := tracker.NewMultiTarget(cfg)
		mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)}) // birth
		prior := tr.Tracks()[0].Last()

		mustStep(t, tr, secs(1), []state.Detection{w.det(t, 1, 8, 0)})
		trk := tr.Tracks()[0]
		last := trk.Last()
		if got := trk.WasUpdated(trk.Len() - 1); got != c.updated {
			t.Errorf("%s: stored as update = %v, want %v", c.name, got, c.updated)
		}
		if claimed := len(rec.offered) == 0; claimed != c.updated {
			t.Errorf("%s: detection claimed = %v, want %v", c.name, claimed, c.updated)
		}
		// The estimate is the weighted merge in both cases: strictly between the
		// prediction (x = 0) and the plain update, and pulled by the weight.
		upd, _ := w.upd.Update(prior, w.det(t, 1, 8, 0))
		want := c.weights[1] * upd.Mean.AtVec(0)
		if math.Abs(last.Mean.AtVec(0)-want) > 1e-9 {
			t.Errorf("%s: x = %v, want %v (weight %v of the update at %v)", c.name, last.Mean.AtVec(0), want, c.weights[1], upd.Mean.AtVec(0))
		}
		if !(last.Covar.At(0, 0) > c.weights[1]*upd.Covar.At(0, 0)) {
			t.Errorf("%s: merged variance %v lacks the spread of the means", c.name, last.Covar.At(0, 0))
		}
	}
}

// With two gated detections, the default claims both and ClaimBestOnly only the
// more probable one; the other reaches the initiator.
func TestClaimBestOnly(t *testing.T) {
	w := newWorld(t)
	for _, bestOnly := range []bool{false, true} {
		cfg, rec := w.mixtureConfig(t, fixedMixture{weights: []float64{0.1, 0.5, 0.4}})
		cfg.ClaimBestOnly = bestOnly
		tr, _ := tracker.NewMultiTarget(cfg)
		mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
		mustStep(t, tr, secs(1), []state.Detection{w.det(t, 1, 1, 0), w.det(t, 1, -1, 0)})
		want := 0
		if bestOnly {
			want = 1
		}
		if len(rec.offered) != want {
			t.Fatalf("ClaimBestOnly=%v: %d detections reached the initiator, want %d", bestOnly, len(rec.offered), want)
		}
		if bestOnly && rec.offered[0].Z.AtVec(0) != -1 {
			t.Errorf("the less probable detection (x = -1) should be the one left over, got x = %v", rec.offered[0].Z.AtVec(0))
		}
	}
}

// If the filter refuses one of the updates, the track coasts on its prediction
// and the error is reported, as with single-hypothesis association.
func TestMixtureUpdateFailureCoasts(t *testing.T) {
	w := newWorld(t)
	cfg, _ := w.mixtureConfig(t, fixedMixture{weights: []float64{0.2, 0.8}})
	var reported []error
	cfg.OnError = func(_ *state.Track, err error) { reported = append(reported, err) }
	tr, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})

	// A detection of the wrong dimension makes the updater fail.
	bad, _ := state.NewDetection(mat.NewVecDense(3, []float64{1, 2, 3}), secs(1), nil)
	mustStep(t, tr, secs(1), []state.Detection{bad})
	trk := tr.Tracks()[0]
	if trk.WasUpdated(trk.Len() - 1) {
		t.Error("a failed update was stored as an update")
	}
	if len(reported) != 1 {
		t.Fatalf("%d errors reported, want 1", len(reported))
	}
	if trk.Last().Mean.AtVec(0) != 0 {
		t.Errorf("track moved to x = %v; it should coast on the prediction", trk.Last().Mean.AtVec(0))
	}
}

func TestMixtureAssociationErrorSurfaces(t *testing.T) {
	w := newWorld(t)
	cfg, _ := w.mixtureConfig(t, errMixture{})
	tr, _ := tracker.NewMultiTarget(cfg)
	mustStep(t, tr, secs(0), []state.Detection{w.det(t, 0, 0, 0)})
	if _, err := tr.Step(secs(1), nil); !errors.Is(err, association.ErrTooManyHypotheses) {
		t.Errorf("Step error = %v, want it to wrap ErrTooManyHypotheses", err)
	}
}

type errMixture struct{}

func (errMixture) AssociateMixture([]*state.Track, []state.Detection, time.Time) ([]association.MixtureAssociation, error) {
	return nil, association.ErrTooManyHypotheses
}
