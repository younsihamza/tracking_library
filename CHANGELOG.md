# Changelog

The library is at `v0.x`: the API may change between minor versions, and every
change that breaks callers is listed here. `v1.0.0` follows once the library has
been used in a real service and the API has held up.

## v0.9.0 — release candidate for v1.0.0

The API is meant to be frozen from here: only fixes found while integrating it
in a service should change it.

### Added
- `logging` package: a one-method `Logger` interface with adapters for
  `log/slog` (`logging.Slog`), plain functions (`logging.Func`) and silence
  (`logging.Nop`). The library imports no logger and logs nothing by default.
- `tracker.Config.Logger`: Info events when a track starts or is deleted, a Warn
  event when the filter refuses an update (alongside `OnError`), and a Debug
  summary of every scan.
- `mht.Config.Logger`: a Warn event when a cluster's search runs out of
  `MaxSearchNodes`, and a Debug event for each history dropped because the
  filter refused its update.
- `association.Scan` (`NewScan`) with `ScanHypothesiser` and
  `ScanWeightedHypothesiser`: a scan's detections sorted by each coordinate so a
  track finds the detections inside its gate without testing all of them.
  `DistanceHypothesiser` and `PDAHypothesiser` support it; GNN, nearest
  neighbour, PDA, JPDA and MHT use it. At 10,000 vessels a step takes about a
  tenth of the time, with identical results.
- `LICENSE` (MIT). `examples/logging`.

### Changed
- GNN solves each cluster of competing tracks on its own (the same result as one
  solve over all tracks). The 10,000-vessel run peaks at about 420 MB instead of
  about 4 GB.

## Earlier work (not tagged)

- Phase 7: faster gating and allocation cuts, opt-in parallelism
  (`WithWorkers`, `tracker.Config.Workers`), identical results for any number of
  workers.
- Phase 6: RTS smoother, IMM, particle filter, known-turn-rate motion model.
- Phase 5: multi-hypothesis tracking (`association/mht`) and Murty's k-best
  assignment.
- Phase 4: global nearest neighbour, PDA, JPDA, OSPA and GOSPA.
- Phase 3: association, track initiation and deletion, simulators, trackers.
- Phases 1–2: state types, motion and measurement models, Kalman, extended and
  unscented filters, verified against Stone Soup.
