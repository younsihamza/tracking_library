package ptrindex

import (
	"testing"
	"unsafe"

	"github.com/younsihamza/tracking_library/state"
)

func TestDetectionFindsElements(t *testing.T) {
	dets := make([]state.Detection, 50)
	for i := range dets {
		if got := Detection(dets, &dets[i]); got != i {
			t.Fatalf("element %d found at %d", i, got)
		}
	}
	// A sub-slice shares elements but not indexes.
	sub := dets[10:20]
	if got := Detection(sub, &dets[13]); got != 3 {
		t.Errorf("element 13 of the parent is element %d of the sub-slice, want 3", got)
	}
	if got := Detection(sub, &dets[5]); got != -1 {
		t.Errorf("an element before the sub-slice was found at %d", got)
	}
	if got := Detection(sub, &dets[20]); got != -1 {
		t.Errorf("an element after the sub-slice was found at %d", got)
	}
}

func TestDetectionRejectsOtherPointers(t *testing.T) {
	dets := make([]state.Detection, 5)
	other := make([]state.Detection, 5)
	copyOf := dets[2]
	cases := map[string]*state.Detection{
		"nil":                      nil,
		"another slice":            &other[2],
		"a copy":                   &copyOf,
		"one past the end":         &other[0],
		"the middle of an element": (*state.Detection)(unsafe.Add(unsafe.Pointer(&dets[0]), 8)),
	}
	for name, p := range cases {
		if got := Detection(dets, p); got != -1 {
			t.Errorf("%s: found at %d", name, got)
		}
	}
	if got := Detection(nil, &dets[0]); got != -1 {
		t.Errorf("empty slice: found at %d", got)
	}
}
