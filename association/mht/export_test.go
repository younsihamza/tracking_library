package mht

import "github.com/younsihamza/tracking_library/state"

// RecordPrePrune makes a keep a copy of every track's histories as they stand
// when the global hypothesis is chosen, before N-scan pruning.
func RecordPrePrune(a *Associator) { a.recordPrePrune = true }

// PrePruneLeaves returns that copy for track, from the latest scan.
func PrePruneLeaves(a *Associator, track *state.Track) []Leaf { return a.prePrune[track] }
