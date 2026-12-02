# tracking-library

A Go library for state estimation and target tracking: **Kalman, extended Kalman and unscented Kalman filters**, data association, track management and tracker loops, with swappable motion models, sensor models and filters. It follows the component design of Python's [Stone Soup](https://github.com/dstl/Stone-Soup) and is checked numerically against it, so your Go backends can track targets natively.

> **Status: `v0.9.0`, a release candidate for `v1.0.0` (Phases 0–8 complete).** Single- and multi-target tracking works end to end (filters, gating, nearest-neighbour and optimal GNN, probabilistic PDA/JPDA and multi-hypothesis (MHT) association, track initiation and deletion, tracker loops, simulators, OSPA/GOSPA metrics), plus an RTS smoother, an IMM and a particle filter, and is verified against Stone Soup (or FilterPy, for the IMM). The IMM and the particle filter are standalone filters, not yet tracker components. A scan of 500 tracks takes tens of milliseconds on one goroutine, and per-track work can optionally run in parallel ([guide, section 9.1](docs/guide.md#91-speed-and-parallelism)). The API is meant to be frozen from here; see the [changelog](CHANGELOG.md). `v1.0.0` follows integration in a real service.

| Implemented | Not yet |
|---|---|
| Kalman, extended and unscented filters; RTS smoother for recorded tracks; IMM for manoeuvring targets; particle filter | IMM and particle filter inside the tracker |
| Constant-velocity / acceleration / random-walk motion, per-axis | 3D bearing/elevation/range, sensor rotation |
| Linear sensors, 2D bearing-range sensor (angle wrapping handled) | Nonlinear motion models |
| Mahalanobis/Euclidean measures, gating, nearest-neighbour and global-nearest-neighbour association | Faster JPDA for dense scenes |
| PDA and JPDA probabilistic association | |
| Multi-hypothesis tracking (decides a few scans late) | |
| Track initiation (incl. confirm-before-release) and deletion | |
| Multi- and single-target trackers; seeded simulators | |
| OSPA and GOSPA metrics | |

## Install

Requires Go 1.26+.

```bash
go get github.com/younsihamza/tracking_library@main
```

## 30-second example

```go
// Motion: constant velocity in x and y. State order is [x, vx, y, vy].
cvx, _ := models.NewConstantVelocity(0.05)
cvy, _ := models.NewConstantVelocity(0.05)
motion, _ := models.NewCombined(cvx, cvy)

// Sensor: reports position (state indices 0 and 2) with 5 m² noise per axis.
sensor, _ := models.NewLinearGaussian(4, []int{0, 2}, mat.NewSymDense(2, []float64{5, 0, 0, 5}))

predictor, _ := filter.NewKalmanPredictor(motion)
updater, _ := filter.NewKalmanUpdater(sensor)

// Where we think the target is, and how unsure we are.
est, _ := state.NewGaussianState(
    mat.NewVecDense(4, []float64{0, 1, 0, 0.5}),
    mat.NewSymDense(4, []float64{10, 0, 0, 0, 0, 1, 0, 0, 0, 0, 10, 0, 0, 0, 0, 1}),
    t0)

// For each detection: predict to its time, then update.
prediction := predictor.Predict(est, now)
detection, _ := state.NewDetection(z, now, nil)
est, err := updater.Update(prediction, detection)
```

(Errors are ignored here for brevity; the runnable programs check them all.)

## Learn more

- **[User guide](docs/guide.md)**: concepts, every model and filter, association and gating, the tracker, simulation and scoring, tuning, error behaviour, how it differs from Stone Soup.
- **Runnable examples** (`go run ./examples/<name>`):
  - [`quickstart`](examples/quickstart/main.go): a linear Kalman filter end to end.
  - [`bearing_range`](examples/bearing_range/main.go): a radar tracked by an EKF and a UKF across the ±π bearing cut.
  - [`stream`](examples/stream/main.go): a service-style wrapper handling two sensors, dropouts, late and malformed data.
  - [`gating`](examples/gating/main.go): starting a track from one measurement, then gating candidate detections and picking one.
  - [`tracker`](examples/tracker/main.go): the full pipeline: two simulated targets and clutter through the multi-target tracker.
  - [`scoring`](examples/scoring/main.go): nearest-neighbour against global-nearest-neighbour association on the same scene, scored with GOSPA.
  - [`jpda`](examples/jpda/main.go): PDA against JPDA on an ambiguous detection, then a JPDA tracker against GNN on a close pair.
  - [`mht`](examples/mht/main.go): multi-hypothesis tracking on targets in close parallel, with associations committed a few scans late.
  - [`smoother`](examples/smoother/main.go): filtering a recorded track with missed detections, then smoothing it with the RTS smoother.
  - [`imm`](examples/imm/main.go): an IMM following a target through a turn, with the mode probabilities, against a constant-velocity filter.
  - [`logging`](examples/logging/main.go): plugging a `log/slog` logger into the tracker to see tracks start, miss and end.
  - [`particle`](examples/particle/main.go): a particle filter on a curved (range-only) posterior, against the exact posterior, the UKF and the EKF.

## Development

```bash
go test ./...            # no Python needed
go test -race ./...
golangci-lint run ./...
go test ./tracker -run '^$' -bench TrackerStep -benchmem   # speed of a whole scan
```

Tests compare against JSON recorded from Stone Soup 1.9.1 (`testdata/`), including randomised association, assignment, metrics, lifecycle, full-tracker and crossing-target scenarios; the guide's last section explains how to regenerate it.

## Licence and attribution

This library is released under the [MIT licence](LICENSE). Test fixtures are generated by Stone Soup (MIT); its licence text is in [`NOTICE`](NOTICE).
