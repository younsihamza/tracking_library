// Package ptrindex finds which element of a slice a pointer refers to, in
// constant time. Hypotheses point at elements of the detection slice they were
// made from, and the associators need the element's position; searching for it
// made every scan quadratic in the number of detections.
package ptrindex

import (
	"unsafe"

	"github.com/younsihamza/tracking_library/state"
)

// Detection returns the index i with p == &dets[i], or −1 if p is nil or is not
// the address of an element of dets (a pointer into another slice, or into the
// middle of an element).
func Detection(dets []state.Detection, p *state.Detection) int {
	if p == nil || len(dets) == 0 {
		return -1
	}
	base := uintptr(unsafe.Pointer(&dets[0]))
	at := uintptr(unsafe.Pointer(p))
	if at < base {
		return -1
	}
	off := at - base
	size := unsafe.Sizeof(dets[0])
	if off%size != 0 {
		return -1
	}
	if i := off / size; i < uintptr(len(dets)) {
		return int(i)
	}
	return -1
}
