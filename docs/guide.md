# User guide

How to use `navi-tracking-library`, a Go library for state estimation and target tracking (Kalman, extended Kalman and unscented Kalman filters) that follows the component design of Python's [Stone Soup](https://github.com/dstl/Stone-Soup).

**Contents**

1. [What it does, and what it does not (yet)](#1-what-it-does-and-what-it-does-not-yet)
2. [Install](#2-install)
3. [Core ideas in five minutes](#3-core-ideas-in-five-minutes)
4. [Quickstart: track a moving target](#4-quickstart-track-a-moving-target)
5. [Models](#5-models)
6. [Filters](#6-filters)
7. [Using the library in a service](#7-using-the-library-in-a-service)
8. [Starting a track and gating detections](#8-starting-a-track-and-gating-detections)
9. [Tuning and diagnosing a filter](#9-tuning-and-diagnosing-a-filter)
10. [Errors, panics and silent traps](#10-errors-panics-and-silent-traps)
11. [How it compares with Stone Soup](#11-how-it-compares-with-stone-soup)
12. [Developing the library](#12-developing-the-library)

---

## 1. What it does, and what it does not (yet)

You give the library a motion model (how the target moves), a measurement model (what the sensor reports) and a stream of detections. It maintains a **Gaussian estimate**: a best guess of the target's state and a covariance matrix saying how unsure that guess is.

| Available now | Not implemented yet |
|---|---|
| Linear Kalman filter | Data association (nearest neighbour, GNN, JPDA) |
| Extended Kalman filter (EKF) | Track initiation and deletion |
| Unscented Kalman filter (UKF) | The multi-target tracker loop |
| Constant-velocity, constant-acceleration and random-walk motion, combinable per axis | Simulators and metrics (OSPA/GOSPA) |
| Linear position/velocity sensors; 2D bearing-range sensor | Smoothers, IMM, particle filter |
| Measurement prediction (ẑ, S, cross-covariance) for gating | 3D elevation/bearing/range, sensor rotation |

The library is at `v0.x`: the API may still change. A `state.Track` type exists but nothing builds tracks for you yet; the building blocks in sections 7 and 8 are what you use today.

Everything below is **single-target filtering**: one filter instance's worth of state per target, which you manage.

## 2. Install

Requires Go 1.26 or newer. The only runtime dependency is [gonum](https://gonum.org).

```bash
go get github.com/younsihamza/tracking_library@main
```

The module path is `github.com/younsihamza/tracking_library`. Until a version is tagged, `@main` fetches the latest commit; after that, use the version tag.

Packages you will import:

| Package | Contains |
|---|---|
| `models` | Motion models and sensor models |
| `state` | `GaussianState`, `Detection`, `MeasurementPrediction`, `Track` |
| `filter` | Kalman, extended and unscented predictors and updaters |

## 3. Core ideas in five minutes

**Predict, then update.** Every filter step has two halves. *Predict* moves the estimate forward in time using the motion model, and the uncertainty grows. *Update* folds in a detection, and the uncertainty shrinks. You call them separately:

```go
prediction := predictor.Predict(estimate, detectionTime)
posterior, err := updater.Update(prediction, detection)
```

If no detection arrives, just predict (this is called coasting).

**The state is a vector you define.** The library does not hard-code "position and velocity"; the layout comes from the motion model you build. All models use Stone Soup's *interleaved* order, so for 2D constant velocity the state is `[x, vx, y, vy]`, never `[x, y, vx, vy]`. Measurement models refer to state entries by index (`{0, 2}` means "x and y").

**Units are yours, but be consistent.** Positions in metres, time in seconds, angles in radians is the natural choice. Time is `time.Time` and intervals are `time.Duration`; the models convert to seconds internally.

**States are values, never mutated.** `Predict` and `Update` return new states and never touch their inputs. You can keep a history of states safely, and a state can be shared across goroutines for reading.

**Matrices are gonum.** Means are `*mat.VecDense`, covariances are `*mat.SymDense` (symmetry is part of the type).

**Errors where input can be wrong, panics where it is a programming mistake.** Details in [section 10](#10-errors-panics-and-silent-traps).

## 4. Quickstart: track a moving target

A target moves in 2D; a sensor reports its position with noise. Runnable: [`examples/quickstart`](../examples/quickstart/main.go).

```go
// 1. Motion model. Two one-axis constant-velocity models combined give the
//    interleaved state [x, vx, y, vy]. q is the process-noise intensity.
cvx, err := models.NewConstantVelocity(0.05)
cvy, err := models.NewConstantVelocity(0.05)
motion, err := models.NewCombined(cvx, cvy)

// 2. Measurement model: the sensor reports position (state indices 0 and 2)
//    with 5 m² of noise variance per axis.
sensor, err := models.NewLinearGaussian(4, []int{0, 2},
    mat.NewSymDense(2, []float64{5, 0, 0, 5}))

// 3. The filter: a predictor for the motion model, an updater for the sensor.
predictor, err := filter.NewKalmanPredictor(motion)
updater, err := filter.NewKalmanUpdater(sensor)

// 4. Initial belief: where we think the target is and how unsure we are.
est, err := state.NewGaussianState(
    mat.NewVecDense(4, []float64{0, 1, 0, 0.5}), // x, vx, y, vy
    mat.NewSymDense(4, []float64{
        10, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 10, 0,
        0, 0, 0, 1}),
    t0)

// 5. Feed detections one by one: predict to the detection's time, then update.
prediction := predictor.Predict(est, now)
detection, err := state.NewDetection(z, now, nil) // nil: use the updater's model
est, err = updater.Update(prediction, detection)
```

Output (`go run ./examples/quickstart`):

```
t=1s  measured ( 1.83,  0.66)  estimate ( 1.57,  0.61)  velocity ( 1.05,  0.51)  ±1.85 m
t=2s  measured ( 2.44, -1.48)  estimate ( 2.53, -0.19)  velocity ( 1.03,  0.17)  ±1.59 m
...
t=8s  measured ( 9.94,  0.69)  estimate ( 7.69,  3.23)  velocity ( 0.85,  0.53)  ±1.43 m
```

Note how the estimate is smoother than the measurements, and the `±` (the filter's own uncertainty) shrinks as evidence accumulates. Error handling is omitted above for brevity; the example checks every one.

## 5. Models

### 5.1 Motion models

Each is a **one-axis** model. Build one per axis and join them with `models.NewCombined`; the argument order is the state order.

| Constructor | State per axis | `q` means |
|---|---|---|
| `models.NewConstantVelocity(q)` | `[position, velocity]` | Intensity of random acceleration |
| `models.NewConstantAcceleration(q)` | `[position, velocity, acceleration]` | Intensity of random jerk |
| `models.NewRandomWalk(q)` | `[position]` | Intensity of random position drift |

`q` is the *continuous white-noise diffusion coefficient* (Stone Soup's `noise_diff_coeff`), not a variance of one step. The noise added over an interval `dt` is built from `q` and `dt` together, so the same `q` works for any update rate, including irregular ones.

**Choosing `q` for constant velocity.** The velocity's variance grows by `q·dt`. If the target's speed can plausibly change by about `Δv` over `T` seconds, then `q ≈ Δv² / T`. For example, a vehicle whose speed may change by 3 m/s within 10 s gives `q ≈ 0.9`. Too small and the filter becomes overconfident and lags behind manoeuvres; too large and it trusts the sensor too much and is noisy. [Section 9](#9-tuning-and-diagnosing-a-filter) shows how to check.

**Combined state layouts**

| Combination | State | Position indices |
|---|---|---|
| `cv, cv` | `[x, vx, y, vy]` | `{0, 2}` |
| `ca, ca` | `[x, vx, ax, y, vy, ay]` | `{0, 3}` |
| `cv, cv, rw` | `[x, vx, y, vy, z]` | `{0, 2, 4}` |

Axes may use different models and different `q` (for example a fast-manoeuvring `x` and a steady `y`).

A model works for any interval, including zero (two reports at the same instant) and long gaps.

### 5.2 Measurement models

A measurement model says how a state turns into what the sensor reports, and how noisy that is. The noise covariance `R` must be symmetric positive definite; the constructors check it.

**`models.NewLinearGaussian(ndimState, mapping, noise)`**: the sensor reports a subset of the state entries, directly, plus noise.

```go
// Position only, from [x, vx, y, vy]:
models.NewLinearGaussian(4, []int{0, 2}, noise2x2)
// Position and velocity, in the order x, y, vx, vy:
models.NewLinearGaussian(4, []int{0, 2, 1, 3}, noise4x4)
```

`mapping[i]` is the state index that measurement component `i` observes; `noise` is `len(mapping)` square.

**`models.NewBearingRange(ndimState, mapping, sensorPosition, noise)`**: a 2D radar or sonar reporting **bearing then range**, in that order.

```go
sensor, err := models.NewBearingRange(4,
    [2]int{0, 2},     // state indices of x and y
    [2]float64{0, 0}, // sensor position in the same frame as the state
    mat.NewSymDense(2, []float64{bearingVar, 0, 0, rangeVar}))
```

Conventions: bearing is in **radians, counter-clockwise from the +x axis, in [−π, π)**; range is in the state's length unit. `noise` is the covariance of `[bearing (rad²), range (m²)]`. Sensor rotation is not supported. Bearing differences are always wrapped, so a target crossing the negative x-axis (bearing jumping from +π to −π) is handled correctly. If you receive bearings in degrees or clockwise from north, convert before building a detection.

### 5.3 Several sensors on one target

Every `state.Detection` can carry the model that produced it, and the updater uses that model in preference to its default:

```go
det, err := state.NewDetection(z, t, radarModel)  // this detection uses the radar model
det, err  = state.NewDetection(z, t, nil)         // this one uses the updater's default
```

So one filter instance can fuse GPS fixes, radar plots and anything else: build one measurement model per sensor and tag each detection. See [`examples/stream`](../examples/stream/main.go).

## 6. Filters

Each filter is a predictor and an updater built from your models.

| Filter | Constructors | Use when |
|---|---|---|
| Kalman | `NewKalmanPredictor`, `NewKalmanUpdater` | Motion and sensor are linear. Exact. |
| Extended (EKF) | `NewExtendedKalmanPredictor`, `NewExtendedKalmanUpdater` | The sensor is nonlinear (bearing-range) and uncertainty is small compared to the geometry. Cheapest nonlinear choice. |
| Unscented (UKF) | `NewUnscentedKalmanPredictor`, `NewUnscentedKalmanUpdater` | Stronger nonlinearity, or no Jacobian available. Typically 2–5× the cost of the EKF. |

All three satisfy the same two interfaces, so code written against `filter.Predictor` and `filter.Updater` can switch filters without other changes:

```go
type Predictor interface {
    Predict(prior state.GaussianState, t time.Time) state.GaussianState
}
type Updater interface {
    PredictMeasurement(pred state.GaussianState, m models.MeasurementModel) state.MeasurementPrediction
    Update(pred state.GaussianState, det state.Detection) (state.GaussianState, error)
}
```

The Kalman filter also accepts nonlinear models (it linearises at the predicted mean), and the extended filter accepts linear ones; the extended names are there so your code says what it means.

### 6.1 Bearing-range with the EKF and the UKF

Runnable: [`examples/bearing_range`](../examples/bearing_range/main.go). The target passes through the negative x-axis where the bearing flips sign:

```
t=10s  bearing +3.125 rad   truth ( -60.0,    0.0)   EKF ( -60.7,    0.7)   UKF ( -60.7,    0.7)
t=12s  bearing -3.073 rad   truth ( -60.0,   -4.0)   EKF ( -60.8,   -4.3)   UKF ( -60.8,   -4.3)
```

The UKF takes explicit parameters; there is **no default**:

```go
params := filter.UKFParams{Alpha: 0.5, Beta: 2, Kappa: 0}
ukfP, err := filter.NewUnscentedKalmanPredictor(motion, params)
ukfU, err := filter.NewUnscentedKalmanUpdater(sensor, params)
```

- `Alpha` (in `(0, 1]`) sets how far the sigma points spread; `Beta = 2` is optimal for Gaussian uncertainty; `Kappa` is a secondary scale.
- Stone Soup's defaults are `Alpha 0.5, Beta 2, Kappa 3−n` where `n` is the state dimension. They depend on `n`, which is why this library makes you write them down. Pass the same numbers to get the same results as Stone Soup.
- The constructor rejects values for which `Alpha²·(n+Kappa)` is not positive.
- Small `Alpha` (for example 0.3) gives negative sigma-point weights. That is legitimate, but after a long gap with large uncertainty it can produce an innovation covariance that is not positive definite, and `Update` then returns an error (see [section 10](#10-errors-panics-and-silent-traps)).

### 6.2 What the posterior's time is

`Update` returns a state stamped with the **prediction's** time, which is the detection's time if you predicted to it, as you should. Always predict to the detection's timestamp before updating.

### 6.3 Predicting the measurement

`updater.PredictMeasurement(prediction, model)` returns what the sensor *should* report if the filter is right: the expected measurement `Mean`, the innovation covariance `Covar` (S) and the state-measurement `CrossCovar`. Pass `nil` as the model to use the updater's own. This is what gating and association are built on ([section 8](#8-starting-a-track-and-gating-detections)).

## 7. Using the library in a service

The library does predict and update. **Everything around them is your policy**: ordering, gaps, failures. Runnable: [`examples/stream`](../examples/stream/main.go), which wraps one target in a small `Tracker` type and feeds it a scripted stream from two sensors:

```
  start                                          → x=   0.0 y=  0.0 vx=10.00   ±5.00 m
  GPS    t=1.0                                   → x=  11.1 y= -0.7 vx=10.15   ±1.87 m
  radar  t=2.0                                   → x=  20.6 y=  0.4 vx= 9.85   ±2.06 m
  GPS    t=2.0 (same instant as the radar)       → x=  19.8 y=  0.5 vx= 9.46   ±1.44 m
  GPS    t=1.5 (arrives late)                    → detection is older than the current estimate (...)
  GPS    malformed (3 numbers for a 2-D sensor)  → rejected before filtering: state: measurement has length 3, model expects 2
  radar  t=8.0 (after a 5 s gap)                 → x=  79.2 y= -1.0 vx= 9.87   ±2.83 m
  coast to t=10.0 (no detection)                 → x=  99.0 y= -1.4 vx= 9.87   ±3.80 m
```

The core of that wrapper is a method like this:

```go
func (t *Tracker) Process(det state.Detection) error {
    if det.Time.Before(t.est.Time) {
        return ErrStale // filters only move forward; here late data is dropped
    }
    pred := t.predictor.Predict(t.est, det.Time)
    post, err := t.updater.Update(pred, det)
    if err != nil {
        t.est = pred // time still passed: keep the prediction
        return fmt.Errorf("update refused, coasting on prediction: %w", err)
    }
    t.est = post
    return nil
}
```

**Policies you need to decide**

| Situation | What the library does | What to do |
|---|---|---|
| **Detection older than the estimate** | `Predict` with an earlier time **silently produces a covariance with negative variances**. It is not an error. | Check `det.Time.Before(est.Time)` yourself, and drop or buffer the detection. |
| **Two detections at the same time** (two sensors) | Fine: zero-length interval, no change before the update. | Update with each in turn. |
| **No detection for a while** | Predict-only is valid at any gap. Uncertainty grows. | Call `Predict(est, now)` (coast). Decide yourself when a track is too uncertain to keep. |
| **Detection fails validation** | `state.NewDetection` returns an error for empty, non-finite, or wrong-length measurements. | Log and skip. |
| **`Update` returns an error** | The estimate is not modified. | Keep the prediction (as above), log, count. |
| **Different sensors** | Per-detection models, see 5.3. | Tag each detection with its sensor's model. |

**Concurrency.** A predictor or updater holds only immutable configuration, so one instance can be **shared across goroutines** (the test suite checks this under the race detector). The *estimate* is data that you update, so give each target one owner, or guard it with a mutex.

**Zero timestamps.** A `GaussianState` with an unset `time.Time` is not rejected, and predicting from it to a real time computes an interval of about 292 years. Always set times; `NewGaussianState` takes one.

**Cost.** Measured on a laptop-class CPU, one 4-state step takes about 1.5 µs to predict and 3.3 µs to update for the Kalman and extended filters, and about 7 µs each for the unscented filter. The UKF allocates more (about 130–180 allocations per call). Nothing has been optimised yet.

## 8. Starting a track and gating detections

Association is not implemented yet, but its two building blocks work today. Runnable: [`examples/gating`](../examples/gating/main.go).

### Starting from one measurement

A single bearing-range measurement gives a position but no velocity. Convert it to Cartesian, propagate its noise through the conversion's Jacobian, and give velocity a wide prior based on the fastest target you expect:

```go
est := initFromBearingRange(first, sensorPos, sigmaB, sigmaR, 15 /* max speed m/s */, t0)
// initial estimate: x=40.0 y=30.0, position ±(1.6, 1.2) m, velocity ±7.5 m/s
```

(`initFromBearingRange` is in the example; it is about twenty lines.) A prior that is too confident makes a new track slow to correct its first mistakes; when in doubt, make it wider.

### Gating

A detection is plausible for a track when its **squared** Mahalanobis distance is below a chi-square threshold. Compare `d²`, never `d`, with the threshold:

```go
mp := updater.PredictMeasurement(pred, nil)
gate := distuv.ChiSquared{K: 2}.Quantile(0.99) // K = measurement dimension

var chol mat.Cholesky
chol.Factorize(mp.Covar)
nu := radar.Residual(mat.NewVecDense(2, z), mp.Mean) // wraps the bearing difference
var sol mat.VecDense
chol.SolveVecTo(&sol, nu)
d2 := mat.Dot(nu, &sol) // νᵀ S⁻¹ ν;  accept if d2 <= gate
```

Always use the **model's `Residual`**, not a plain subtraction, so bearing differences wrap correctly:

```
  target (small error)                         d²=    0.02  (gate 9.21)  accept
  clutter 20 m away                            d²=   12.40  (gate 9.21)  REJECT
  far side of the sensor (bearing -3.1 rad)    d²=  285.04  (gate 9.21)  REJECT
```

| Gate probability | 2 dof | 3 dof | 4 dof |
|---|---|---|---|
| 95% | 5.99 | 7.81 | 9.49 |
| 99% | 9.21 | 11.34 | 13.28 |

## 9. Tuning and diagnosing a filter

The filter's covariance is a *claim* about how wrong it is. Two statistics check that claim:

- **NIS** (normalised innovation squared): `νᵀ S⁻¹ ν` for each update. On average it should equal the **measurement dimension**. It needs no ground truth, so you can monitor it on live data.
- **NEES** (normalised estimation error squared): `eᵀ P⁻¹ e` where `e = estimate − truth`. On average it should equal the **state dimension**. It needs truth, so use it in simulation.

Measured on a 2D constant-velocity target with a true `q` of 0.5, while giving the filter different assumed values (100 runs of 60 steps):

| Assumed `q` | NEES (ideal 4) | NIS (ideal 2) | Reading |
|---|---|---|---|
| 0.005 | 202 | 15.7 | Badly overconfident: lags every manoeuvre, rejects good detections |
| 0.05 | 20.6 | 4.0 | Overconfident |
| **0.5 (true)** | **3.93** | **1.98** | **Consistent** |
| 5 | 2.45 | 1.32 | Conservative: safe, but noisier than necessary |
| 50 | 2.23 | 0.74 | Very conservative |

Rules of thumb:

- **NIS well above the measurement dimension** → raise `q` (the filter is surprised by its own data), or your measurement noise `R` is too small.
- **NIS well below** → `q` or `R` is larger than needed.
- Gating with an overconfident filter drops real detections, so tune before gating.
- Error in a *wrong* model (for example constant velocity for a turning target) can look like too-small `q`. Raise `q`, or choose a richer model such as constant acceleration.

The test suite uses the same statistics (`filter/kalman_consistency_test.go`) and can serve as a template.

## 10. Errors, panics and silent traps

**Returned as `error`** (check them):

- Constructors: invalid noise (negative, NaN, not positive definite), bad mappings, wrong dimensions, nil models, invalid UKF parameters.
- `state.NewGaussianState`: dimension mismatch, non-finite entries.
- `state.NewDetection`: empty, wrong length for its model, **non-finite** measurement.
- `Update`: detection or state length does not match the model; non-finite measurement; **innovation covariance not positive definite**; model singular at the predicted state (a bearing-range target exactly on the sensor).

When `Update` returns an error, nothing was modified. For the EKF this is the only safe outcome at zero range, where bearing is undefined. The UKF has no Jacobian and returns a finite (though weak) answer there.

**Panics** (these indicate a bug in the calling code; they are not data errors):

- Passing a state whose length does not match the model to `Predict`.
- Gonum dimension mismatches in hand-built matrices.
- Calling `Track.Last()` on an empty track.
- `PredictMeasurement` on a UKF whose parameters are invalid for the model's state size (`Update` reports the same condition as an error).

**Silent traps** (no error, wrong result, so guard against them):

- **Predicting backwards in time** (see section 7).
- **Zero `time.Time`** on a state (see section 7).
- **Wrong angle units or conventions** in bearing measurements.
- **Inconsistent units** between state, `q` and `R`.
- **State order.** `[x, vx, y, vy]` is not `[x, y, vx, vy]`; mappings that assume the wrong one measure the wrong thing without complaint.

## 11. How it compares with Stone Soup

The Go filters were checked against Stone Soup 1.9.1 with hand-picked scenarios and with a randomised sweep: 165 random scenarios (random models, noise, priors, time steps, sensors and UKF parameters, a quarter of the steps being missed detections) replayed in 8 filter configurations, about 4,200 steps in all. At every update the posterior *and* the measurement prediction were compared.

| Comparison | Largest difference |
|---|---|
| Kalman / extended, with Stone Soup also using the Joseph form | below 1e-12 |
| Extended, with Stone Soup given an exact Jacobian | 4e-12 |
| Unscented, bearing-range | 3e-10 |

**Deliberate differences** you may notice:

1. **Covariance update form.** Go always uses the Joseph form. Stone Soup's default is the short form `P − K S Kᵀ`, which loses precision on ill-conditioned problems: on the randomised sweep its error against an exact 60-digit reference reached 9e-7, while Go's stayed below 2e-13 for the Kalman filter.
2. **Jacobian for bearing-range.** Go's is analytic and exact. Stone Soup differentiates numerically (forward differences whose step is clamped to 1e-8 for negative coordinates), so it carries error that grows with range. Bearing-range EKF results can therefore differ from Stone Soup by up to about 1e-2 at ranges of hundreds of metres. Go is the more accurate one.
3. **Refusing bad input.** Go returns an error for an indefinite innovation covariance, a non-finite measurement, or a zero-range EKF update. Stone Soup performs no such checks: for an indefinite innovation covariance, for instance, it inverts the matrix regardless and carries on with a meaningless update (this happened in 1 of the 40 randomised UKF scenarios).
4. **Angles** wrap to **[−π, π)**, as Stone Soup's `Bearing`.

To reproduce Stone Soup results, copy its model parameters, use the same state order, give the UKF the same `Alpha`, `Beta`, `Kappa`, and remember that Stone Soup's default `kappa=None` means `3−n`.

## 12. Developing the library

```bash
go test ./...                 # all tests; none need Python
go test -race ./...
golangci-lint run ./...
go test ./filter -bench . -benchmem -run '^$'
```

**Layout**

```
models/       motion and sensor models (no dependency on state)
state/        GaussianState, Detection, MeasurementPrediction, Track
filter/       Kalman, extended and unscented predictors/updaters
examples/     runnable programs used throughout this guide
internal/     shared helpers (angles, matrices, fixture loading, test helpers)
scripts/      Stone Soup fixture and sweep generators
testdata/     fixtures/ (hand-picked scenarios) and sweep/ (randomised)
```

**Tests that compare against Stone Soup.** The Go tests never call Python: they replay JSON recorded from Stone Soup (committed under `testdata/`). Regenerate only on purpose:

```bash
python3 -m venv venv
venv/bin/pip install -r scripts/requirements.txt
venv/bin/python scripts/gen_fixtures.py --out testdata/fixtures
venv/bin/python scripts/gen_sweep.py --out testdata/sweep
```

Output is deterministic for a given Stone Soup version, which each file records. A failure message names the scenario, step, field and index with both values, so you can see exactly where Go and Stone Soup part ways.

**Adding a component** (a new model or filter): read Stone Soup's implementation first, write the maths down, implement it behind the existing interface with a validating constructor, add a scenario to `scripts/gen_fixtures.py` (and to the sweep if it fits), then write the replay test plus invariant tests (covariance stays symmetric positive definite, a zero-length predict is a no-op, inputs are never mutated).

**Licence and attribution.** The test fixtures are generated by Stone Soup (MIT, © Dstl and others); its licence text is in [`NOTICE`](../NOTICE). The repository has no licence file of its own yet.
