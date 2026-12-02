# User guide

How to use `tracking-library`, a Go library for state estimation and target tracking (Kalman, extended Kalman and unscented Kalman filters, data association, track management and a tracker loop) that follows the component design of Python's [Stone Soup](https://github.com/dstl/Stone-Soup).

**Contents**

1. [What it does, and what it does not (yet)](#1-what-it-does-and-what-it-does-not-yet)
2. [Install](#2-install)
3. [Core ideas in five minutes](#3-core-ideas-in-five-minutes)
4. [Quickstart: track a moving target](#4-quickstart-track-a-moving-target)
5. [Models](#5-models)
6. [Filters](#6-filters)
7. [Using a single filter in a service](#7-using-a-single-filter-in-a-service)
8. [Association, gating and track initiation](#8-association-gating-and-track-initiation)
9. [The tracker](#9-the-tracker)
10. [Simulating data and scoring a tracker](#10-simulating-data-and-scoring-a-tracker)
11. [Tuning and diagnosing a filter](#11-tuning-and-diagnosing-a-filter)
12. [Errors, panics and silent traps](#12-errors-panics-and-silent-traps)
13. [How it compares with Stone Soup](#13-how-it-compares-with-stone-soup)
14. [Developing the library](#14-developing-the-library)

---

## 1. What it does, and what it does not (yet)

You give the library a motion model (how targets move), a measurement model (what the sensor reports) and a stream of detections. It maintains **Gaussian estimates**: a best guess of each target's state and a covariance matrix saying how unsure that guess is. With a tracker on top it also decides which detection belongs to which target, starts tracks and drops stale ones.

| Available now | Not implemented yet |
|---|---|
| Linear Kalman, extended (EKF) and unscented (UKF) filters; RTS smoother for recorded tracks; IMM for manoeuvring targets; particle filter for non-Gaussian problems | IMM and particle filter inside the tracker (they are standalone filters) |
| Constant-velocity, constant-acceleration and random-walk motion, combinable per axis | 3D elevation/bearing/range, sensor rotation |
| Linear sensors; 2D bearing-range sensor | |
| Measures (Mahalanobis, Euclidean), gating, hypotheses | Nonlinear motion models (beyond known turn rate) |
| Nearest-neighbour and global nearest-neighbour (optimal assignment) association | Faster JPDA for dense scenes (EHM, belief propagation) |
| PDA and JPDA probabilistic association, with a Gaussian-mixture tracker | Faster MHT for large clusters (better bounds, Lagrangian relaxation) |
| Multi-hypothesis tracking (MHT): association decided a few scans late | |
| Track initiation (single-point, measurement-inversion, confirm-before-release) and deletion | |
| Single- and multi-target tracker loops | |
| Seeded simulators; OSPA and GOSPA tracking metrics | |
| Logging through one small interface (`logging.Logger`), with a `log/slog` adapter | |
| Opt-in parallel per-track work (`WithWorkers`, `Config.Workers`), identical results for any worker count | |

The library is at `v0.9.0`, a release candidate for `v1.0.0`: the API is meant to be frozen from here, and only fixes found while integrating it in a service should change it (see the [changelog](../CHANGELOG.md)).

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
| `state` | `GaussianState`, `Detection`, `MeasurementPrediction`, `Hypothesis`, `Track` |
| `filter` | Kalman, extended and unscented predictors and updaters; Gaussian-mixture reduction |
| `association` | Measures, gates, hypothesisers; nearest-neighbour, GNN, PDA and JPDA associators |
| `association/mht` | Multi-hypothesis tracking |
| `lifecycle` | Track initiators and deleters |
| `tracker` | The multi- and single-target tracking loops |
| `simulate` | Ground truth, detections and clutter for tests and demos |
| `metrics` | OSPA and GOSPA, to score a tracker against ground truth |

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

**Errors where input can be wrong, panics where it is a programming mistake.** Details in [section 12](#12-errors-panics-and-silent-traps).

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

**Choosing `q` for constant velocity.** The velocity's variance grows by `q·dt`. If the target's speed can plausibly change by about `Δv` over `T` seconds, then `q ≈ Δv² / T`. For example, a vehicle whose speed may change by 3 m/s within 10 s gives `q ≈ 0.9`. Too small and the filter becomes overconfident and lags behind manoeuvres; too large and it trusts the sensor too much and is noisy. [Section 11](#11-tuning-and-diagnosing-a-filter) shows how to check.

**Combined state layouts**

| Combination | State | Position indices |
|---|---|---|
| `cv, cv` | `[x, vx, y, vy]` | `{0, 2}` |
| `ca, ca` | `[x, vx, ax, y, vy, ay]` | `{0, 3}` |
| `cv, cv, rw` | `[x, vx, y, vy, z]` | `{0, 2, 4}` |

Axes may use different models and different `q` (for example a fast-manoeuvring `x` and a steady `y`).

**A turning target.** `models.NewKnownTurnRate(qx, qy, omega)` is a different kind of model: a 2D coordinated turn at a *known* rate `omega` (radians per second; positive is counter-clockwise, zero is constant velocity), with the state `[x, vx, y, vy]` and the process noise of two constant-velocity axes. It is exactly Stone Soup's `KnownTurnRate`. A fixed turn rate is rarely true for long, so its use is as one mode of an IMM (section 6.5), which switches between it and constant velocity.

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
- Small `Alpha` (for example 0.3) gives negative sigma-point weights. That is legitimate, but after a long gap with large uncertainty it can produce an innovation covariance that is not positive definite, and `Update` then returns an error (see [section 12](#12-errors-panics-and-silent-traps)).

### 6.2 What the posterior's time is

`Update` returns a state stamped with the **prediction's** time, which is the detection's time if you predicted to it, as you should. Always predict to the detection's timestamp before updating.

### 6.3 Predicting the measurement

`updater.PredictMeasurement(prediction, model)` returns what the sensor *should* report if the filter is right: the expected measurement `Mean`, the innovation covariance `Covar` (S) and the state-measurement `CrossCovar`. Pass `nil` as the model to use the updater's own. This is what gating and association are built on ([section 8](#8-association-gating-and-track-initiation)).

### 6.4 Smoothing a finished track

A filter's estimate at time k uses the measurements up to k. When a whole track has been recorded, the measurements after k tell you something about k as well, and the **RTS smoother** folds them in by running backwards over the track. The smoothed estimate is closer to the truth and its covariance is smaller. It is for reprocessing recorded data, not for live tracking. Runnable: [`examples/smoother`](../examples/smoother/main.go).

```go
smoother, err := filter.NewRTSSmoother(motion) // the transition model the track was filtered with
smoothed, err := smoother.SmoothTrack(track)   // or smoother.Smooth(states) for a plain slice
// smoothed[k] is the estimate at the time of track.States[k]
```

In simulation with 30% missed detections, the RMS position error fell from 3.43 m (filter) to 1.87 m (smoother), averaged over 200 runs. The smoothed covariances are honest: their mean NEES is 4.02 for a 4-dimensional state (`TestRTSSmootherImprovesAccuracyAndIsConsistent`).

What to know:

- **Use the filter's own model.** The smoother recomputes each step's prediction from the transition model, so it must be the one the track was filtered with. If it is not, the predicted covariance may fail to be positive definite and `Smooth` returns an error saying so.
- **Missed detections are fine**: a prediction-only estimate is smoothed like any other, and information from after a gap reaches the estimates before it. Several estimates at one timestamp (one scan processed once per sensor) are fine too.
- **It needs the whole contiguous history.** A track trimmed by `Track.MaxHistory` is smoothed only over what it still holds.
- **It is exact only for tracks from a plain Kalman filter.** Tracks whose estimates were merged (PDA, JPDA) or revised (MHT) were not produced by one Kalman recursion, so smoothing them is an approximation.
- The last estimate is returned unchanged, and smoothing never increases uncertainty.

### 6.5 Following a manoeuvring target: the IMM

A target that flies straight, then turns, is badly served by one motion model: a constant-velocity filter tuned for the straight legs loses the target in the turn, and one with enough noise to follow the turn is noisy the rest of the time. The **Interacting Multiple Model** filter runs one filter per hypothesis about the motion in parallel, weighs them by how well each explains the measurements, and lets the weights shift as the target manoeuvres. Runnable: [`examples/imm`](../examples/imm/main.go).

```go
mode := func(tm models.TransitionModel) filter.Mode {
    p, _ := filter.NewKalmanPredictor(tm)
    return filter.Mode{Predictor: p, Updater: updater} // an EKF or UKF pair works too
}
left, _ := models.NewKnownTurnRate(0.05, 0.05, +0.15)
right, _ := models.NewKnownTurnRate(0.05, 0.05, -0.15)
imm, err := filter.NewIMM([]filter.Mode{mode(straight), mode(left), mode(right)}, [][]float64{
    {0.94, 0.03, 0.03}, // π[i][j]: probability of going from mode i to mode j in one step
    {0.06, 0.94, 0.00},
    {0.06, 0.00, 0.94},
})

cur, err := filter.NewIMMState([]state.GaussianState{prior, prior, prior}, []float64{0.8, 0.1, 0.1})
for each scan {
    pred := imm.Predict(cur, scanTime)       // mixes the modes' estimates, then predicts each
    cur, err = imm.Update(pred, detection)   // updates each mode and re-weighs them; skip it on a missed detection (cur = pred)
    est := cur.Combined()                    // the overall estimate; cur.Probs are the mode probabilities
}
```

**What the numbers mean.** `switching[i][j]` is the chance of going from mode *i* to mode *j* between two steps. A large diagonal says "targets keep doing what they are doing", and the off-diagonal entries are how readily the filter lets go of a mode. After `Predict` the probabilities are the predicted ones (what a target that is not measured this step would have); after `Update` they are the posterior ones. A missed detection is just a `Predict` with no `Update`: the probabilities keep moving through the chain, and after a long gap they settle at the chain's stationary distribution.

**Measured.** A target flies straight for 20 s, turns at 0.15 rad/s for 20 s, and flies straight again (3 m sensor, one report a second, 200 runs). RMS position error in metres, first straight leg / turn / second straight leg / whole run:

| Filter | Straight | Turn | Straight | Whole run |
|---|---|---|---|---|
| IMM (constant velocity, left turn, right turn) | 2.64 | 2.70 | 2.78 | **2.71** |
| Constant velocity | 2.44 | 24.28 | 15.06 | 16.67 |
| Constant velocity with 16× the noise | 2.84 | 6.69 | 3.73 | 4.73 |
| Turn assumed throughout | 23.74 | 16.30 | 26.86 | 22.79 |

A filter tuned for straight flight is a little better on the first leg (2.44 m against 2.64 m: switching between modes has a price), then loses the target in the turn and needs the rest of the run to recover. Raising its noise follows the turn but costs accuracy everywhere. The IMM's mean probability on the turn mode is 0.90 well inside the turn, and on constant velocity 0.88 well inside the first straight leg (`TestIMMFollowsAManoeuvringTarget`).

Limits to know about:

- **All modes share one state space and dimension.** To mix models of different size (constant velocity and constant acceleration), write them in the larger state.
- **The turn rates are yours to choose.** `KnownTurnRate` modes cover turns near their `omega`; a target turning much faster or slower than every mode is followed by whichever is closest. Use several rates if turns vary.
- **It is a standalone filter, not yet a tracker component.** An `IMMState` is not a `GaussianState`, so `tracker` and `Track` do not carry it; you keep the `IMMState` per target yourself, as in the example, and append `Combined()` to a track if you want one.
- **A mode's probability can get very small but is never forced up.** There is no probability floor; a mode recovers through the switching matrix.

### 6.6 Problems no Gaussian can describe: the particle filter

The filters so far summarise what they know as a mean and a covariance. That fails when the posterior is curved, or has two lumps, or the measurement noise has heavy tails. A **particle filter** keeps instead a cloud of thousands of possible states, each with a weight; moving the cloud through the motion model is the prediction, and re-weighting each particle by how well it explains a measurement is the update. It can represent any posterior, at the cost of sampling error and computing time. Runnable: [`examples/particle`](../examples/particle/main.go).

```go
rng := rand.New(rand.NewPCG(1, 2)) // yours to seed: it makes runs reproducible

cloud, err := filter.SampleGaussian(prior, 5000, rng)        // N particles from a Gaussian prior, equal weights
predictor, err := filter.NewParticlePredictor(motion, rng)   // x' = f(x) + noise drawn from Q
updater, err := filter.NewParticleUpdater(filter.ParticleUpdaterConfig{
    Model:       sensor,                         // Gaussian measurement noise from the model's covariance
    Resampler:   filter.SystematicResampler{},   // or MultinomialResampler{}
    ESSFraction: 0.5,                            // resample when the effective sample size falls below half the particles
    Rng:         rng,
})

for each scan {
    cloud = predictor.Predict(cloud, scanTime)
    cloud, err = updater.Update(cloud, detection)   // skip on a missed detection
    est := cloud.Estimate()                          // weighted mean and covariance; cloud.Particles and cloud.LogWeights are the whole posterior
}
```

**Weights degenerate, so particles are resampled.** After a few updates most weights are tiny and a handful of particles carry the posterior. `cloud.ESS()` is the effective sample size, 1/Σwᵢ²: N for equal weights, 1 for one particle carrying everything. When it falls below `ESSFraction·N` the updater resamples: it draws N survivors in proportion to the weights, so good particles are copied and bad ones vanish, and gives them equal weights. `SystematicResampler` (one random offset, then N equally spaced points) is the usual choice and has the least variance; `MultinomialResampler` draws each independently. There is no default policy: you choose the resampler and the threshold.

**Non-Gaussian measurement noise.** Set `ParticleUpdaterConfig.LogLikelihood` to replace the Gaussian measurement noise with any `ln p(z | x)`, up to a constant common to all particles. A Student-t likelihood, for example, treats an outlier as unlikely, not as decisive.

**Measured.** Three tests, all in `filter`:

- *A curved posterior* (`TestParticleFilterCapturesANonGaussianPosterior`). A range-only sensor at the origin reads 60 m for a target believed to be near (50, 0) ± 25 m. The exact posterior, integrated on a grid, is an arc with mean (53.28, 0.00) and variances 95.6 and 666.0:

  | Filter | Mean error | Covariance error |
  |---|---|---|
  | Particle filter, 200,000 particles | 0.29 m | 1.6% |
  | Unscented Kalman filter | 0.67 m | 6.6% |
  | Extended Kalman filter | 6.66 m | 14.9% (it reports a variance of 4.0 for x, against the true 95.6) |

- *Outliers* (`TestParticleFilterWithHeavyTailedNoise`). A tracked target with every tenth position measurement off by up to 80 m: RMS position error 10.66 m for the Kalman filter and 2.33 m for a particle filter with a Student-t likelihood (40 runs).
- *Agreement with the Kalman filter* (`TestParticleFilterApproachesTheKalmanFilter`). On a linear-Gaussian problem the Kalman filter is exact, and 5,000 particles stay within a mean squared Mahalanobis distance of 0.013 of it (a random draw from the posterior would score 4).

What to know:

- **It samples, so results vary with the seed**, and the error shrinks only as 1/√N. Use the exact filters when the problem is Gaussian: they are exact and much cheaper.
- **Particle impoverishment.** Repeated resampling can leave many copies of few distinct particles, especially with very accurate measurements and little process noise. Add process noise, use more particles, or resample less often (a lower `ESSFraction`). Stone Soup's regularisers, which jitter the survivors, are not implemented.
- **`Update` returns an error if no particle can explain the detection** (every weight zero), for example a gross outlier under a Gaussian likelihood. Use a heavy-tailed `LogLikelihood`, or gate the detection first.
- **It is a standalone filter, not a tracker component**, like the IMM: a `ParticleState` is not a `GaussianState`. Keep one per target and append `Estimate()` to a track if you want one.
- **A `ParticlePredictor` and a `ParticleUpdater` own their random generators** and are not safe for concurrent use.
- **Angles.** `Estimate` averages the state vector linearly, which is wrong for angular state components; use the particles themselves for those. Measurement residuals are wrapped through the model as usual.

## 7. Using a single filter in a service

This section is about driving one filter by hand. If you track several targets, or have clutter, use the tracker ([section 9](#9-the-tracker)) instead.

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

**Cost.** Measured on a laptop-class CPU (median of five runs, one 4-state step): the Kalman and extended filters take about 1.0 µs to predict (17 allocations) and 3.4 µs to update (51); the unscented filter takes about 3.7 µs to predict (67 allocations) and 6.4 µs to update (107). Predicting is about 1.6 times faster, and the unscented prediction about 2 times faster, than before Phase 7 (the allocations are less than half); updating is barely changed. What a whole scan costs is dominated by something else, comparing every track with every detection; section 9.1 has those numbers.

## 8. Association, gating and track initiation

With several targets and clutter in a scan, something must decide which detection belongs to which track, and when a detection starts a new one. The `association` and `lifecycle` packages do that, built from the pieces below. Runnable: [`examples/gating`](../examples/gating/main.go).

### 8.1 Starting a track from one measurement

An *initiator* turns a detection into a track. `lifecycle.NewSimpleMeasurementInitiator` inverts the sensor model: position comes from the measurement, and everything the sensor does not observe (velocity) comes from a prior you supply.

```go
// Velocity is unknown: centre it on zero with a wide spread (here ±7.5 m/s).
// The prior's entries for the observed components (position) are ignored.
prior, err := state.NewGaussianState(mat.NewVecDense(4, nil),
    mat.NewSymDense(4, []float64{0, 0, 0, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 56}), t0)
initiator, err := lifecycle.NewSimpleMeasurementInitiator(prior, radar, false, 0)

tracks, err := initiator.Initiate([]state.Detection{first}, t0)
// initial estimate: x=40.0 y=30.0, position ±(1.6, 1.2) m, velocity ±7.5 m/s
```

The position uncertainty is the measurement noise mapped into x–y space, so a bearing-range detection gives an elongated uncertainty ellipse, as it should. A prior that is too confident makes a new track slow to correct its first mistakes; when in doubt, make velocity uncertainty wider.

| Initiator | What it does | Use it |
|---|---|---|
| `SimpleMeasurementInitiator` | One track per detection, built by inverting the sensor model. Works for any model that implements `models.Invertible` (`LinearGaussian` and `BearingRange` do). | To start tracks from any sensor. |
| `SinglePointInitiator` | One track per detection, by running a normal filter update on a fixed prior. | When you already have a sensible prior mean and covariance. With a bearing-range sensor the prior mean must not be at the sensor. |
| `MultiMeasurementInitiator` | Wraps one of the above. New tracks are *tentative*; one is released only after it has gathered a minimum number of detections. Tentative tracks that stop matching are dropped. | **In a real tracker.** The first two start a track from every detection, clutter included; this is the one that keeps clutter from becoming tracks. |

### 8.2 Gating and hypotheses

A *hypothesiser* lists, for one track, which detections could plausibly be its next measurement, best first, plus the option that the target was missed.

```go
gate := association.MahalanobisGate(2, 0.99) // 2 = measurement dimension
hyp, err := association.NewDistanceHypothesiser(predictor, updater,
    association.Mahalanobis{}, gate, false)

hyps, err := hyp.Hypothesise(track, dets, now) // best (smallest distance) first
```

For each detection it predicts the track to the detection's time, predicts the measurement, and scores the detection with a **measure**. A detection is a candidate only if its distance is strictly below the gate. The missed-detection hypothesis is always present and sits at the gate distance, so it ranks after every gated detection. Output of the example (`includeAll` was set so the rejected detections are shown):

```
gate: Mahalanobis distance below 3.03 (99%)
  target (small error)       distance  0.15  accept
  target (larger error)      distance  0.47  accept
  missed detection           distance  3.03  <- the gate; a track with no better candidate coasts
  clutter 20 m away          distance  3.53  REJECT
  far side of the sensor     distance 16.92  REJECT
```

| Measure | Value | Notes |
|---|---|---|
| `Mahalanobis` | `sqrt(νᵀ S⁻¹ ν)` | The standard choice; accounts for the track's uncertainty and for the sensor's noise. Gate with `MahalanobisGate`. |
| `SquaredMahalanobis` | `νᵀ S⁻¹ ν` | Compare directly with chi-square quantiles; gate with `SquaredMahalanobisGate`. |
| `Euclidean` | `‖ν‖` | Ignores uncertainty and mixes units (radians and metres for a bearing-range sensor), so use it only when every component has the same unit. |

Here `ν` is the innovation, computed with the model's `Residual`, so bearing differences wrap across ±π.

**Gate units are the classic trap.** The chi-square quantile applies to the *squared* distance. `MahalanobisGate` already takes the square root, so it pairs with `Mahalanobis`; `SquaredMahalanobisGate` pairs with `SquaredMahalanobis`. Mixing them gates at the wrong probability: for 2 dimensions and 99% the quantile is 9.21 but the matching distance is 3.03.

| Gate probability | 2 dof | 3 dof | 4 dof |
|---|---|---|---|
| 95%: squared / distance | 5.99 / 2.45 | 7.81 / 2.80 | 9.49 / 3.08 |
| 99%: squared / distance | 9.21 / 3.03 | 11.34 / 3.37 | 13.28 / 3.64 |

A gate of `math.Inf(1)` disables gating. The hypotheses reference the elements of the `dets` slice you pass, so keep that slice unchanged while you use them.

### 8.3 Choosing: nearest neighbour or global nearest neighbour

An associator picks one hypothesis per track. There are two, and both take the hypothesiser above.

```go
nn, err := association.NewNearestNeighbour(hyp) // greedy
gnn, err := association.NewGNN(hyp)             // optimal

chosen, err := gnn.Associate(tracks, dets, now) // one entry per track, in the same order
```

**`NearestNeighbour` is greedy and global.** It repeatedly takes the single best (track, detection) pair across all tracks, removes that detection from consideration, and continues until every track has a hypothesis. A track whose candidates were all taken falls back to its missed-detection hypothesis. Ties go to the earlier track, so results are reproducible.

**`GNN` minimises the total distance over all tracks at once**, with the Hungarian algorithm. Greedy is not optimal: when two tracks compete for the same detection it can take the single best pair and leave the other track with a much worse one. GNN considers the whole assignment. Each track also has a missed-detection option costing the gate distance, so a track is left unassigned when no detection is worth more than the gate.

|  | `NearestNeighbour` | `GNN` |
|---|---|---|
| Result | Greedy, sub-optimal when tracks compete | Minimum total distance |
| Cost | Cheap | Hungarian algorithm, O(n²m) |
| Infinite gate (`math.Inf(1)`) | Works | **Errors if there are more tracks than detections**, as in Stone Soup: with no finite missed-detection cost, every track must take a detection. Use a finite gate. |

GNN solves each **cluster** of competing tracks on its own: tracks that share no candidate detection cannot affect each other, so the best total over all tracks is the sum of the best total of each cluster. The answer is as optimal as one solve over everything (and was checked to be the same as one on thousands of random problems, ties included), but the work is the sum of cubes of the cluster sizes, not the cube of the total, and the memory is the sum of the clusters' matrices. With the tracks so crowded that they form one cluster it is the whole problem again. With `WithWorkers` the clusters are solved on several goroutines. Measured on the assignment alone (`BenchmarkGNNAssignment`: 1,000 tracks, each with its own detection and now and then a neighbour's), one matrix took 16.6 ms and 33 MB per scan, clusters 0.45–0.52 ms and 0.8 MB; at 100 tracks 0.19 ms against 0.09 ms. When two different assignments have exactly the same total cost, GNN may return either; both are optimal.

**What GNN buys.** On 250 randomly generated dense problems (tracks packed together, competing for detections) the optimal assignment differed from the greedy one in 94, and GNN matched Stone Soup's optimum in every one. In simulation of two targets travelling side by side with missed detections, GNN scored a lower GOSPA than nearest neighbour at 3, 5 and 8 m separation, and at 8 m it kept target identities markedly better (0.72 identity switches per run against 1.38). The effect is real but modest, and it nearly vanishes when targets are closer together than the sensor noise can resolve: on crossing targets passing within a couple of metres, nearest neighbour made 42 identity switches over 40 scenarios and GNN 41. If you need more than this, the probabilistic methods of the next section are the alternative.

### 8.4 Probabilistic association: PDA and JPDA

Nearest neighbour and GNN commit to one detection per track, so a wrong choice in an ambiguous scene corrupts the track. **PDA** and **JPDA** do not choose. Every detection that passes the gate stays a candidate, with the probability that it is the target's measurement, and the track's new estimate is the probability-weighted mixture of the updates, reduced to one Gaussian (`filter.ReduceMixture`). Runnable: [`examples/jpda`](../examples/jpda/main.go).

```go
pdaHyp, err := association.NewPDAHypothesiser(predictor, updater, association.PDAConfig{
    PDetect:        0.9,              // probability the sensor detects a target that is there
    PGate:          0.99,             // probability a true detection falls inside the gate
    ClutterDensity: 0.3 / (160 * 60), // false detections per unit of measurement space; 0 = estimate it
})
jpda, err := association.NewJPDA(pdaHyp, 0) // or association.NewPDA(pdaHyp)

trk, err := tracker.NewMultiTarget(tracker.Config{
    Mixture:   jpda, // instead of Associator
    Updater:   updater,
    Initiator: initiator, // still built on nearest neighbour or GNN, which it needs
    Deleter:   deleter,
})
```

**The weights.** With likelihood ratio ℓᵢ = N(zᵢ; ẑ, S)·P_D / λ for detection *i*, where λ is the clutter density, the probabilities are proportional to ℓᵢ for a detection and to 1 − P_D·P_G for a missed detection, normalised to sum to 1. The gate is the chi-square quantile of the measurement dimension at `PGate`, applied to the squared Mahalanobis distance (section 8.2). The parameters have no defaults, because they describe your sensor and scene:

| Parameter | Meaning |
|---|---|
| `PDetect` ∈ (0, 1] | Probability that the sensor detects a target that is present. |
| `PGate` ∈ (0, 1) | Probability that a true detection falls in the gate. |
| `ClutterDensity` ≥ 0 | Expected false detections **per unit of measurement space** per scan: per m² for a 2D position sensor, per radian·metre for bearing-range. Zero means "estimate it" from the validated detections (all but one are assumed clutter), which is Bar-Shalom's parametric PDA. |
| `IncludeAll` | Also return detections outside the gate, with their (tiny) weights. Needs a `ClutterDensity`. |

**PDA or JPDA.** PDA handles each track alone. That is right for one target in clutter, and wrong for several: two tracks near one detection each take it almost whole (in the example, two tracks 4 m apart with a detection between them both give it probability 1.000). **JPDA** weighs *joint* events in which no detection belongs to two tracks, so the two share it (0.5 each, the rest "missed"). It enumerates the joint events exactly, but only among tracks that share a candidate detection; the cost grows exponentially with the size of such a cluster. `NewJPDA`'s second argument caps the events per cluster (default 1,048,576) and `AssociateMixture` returns `association.ErrTooManyHypotheses` instead of running away; tighten the gate or `PGate` if you hit it.

**In the tracker.** A track counts as *updated* on a scan only if some detection is more probable for it than a miss; otherwise the merged estimate is stored as a prediction. That is Stone Soup's rule, and it is also how detections are *claimed*: those more probable than a miss are withheld from the initiator. When targets are close this has a cost. The first target's track claims the second target's detections too, so the initiator never sees them and the second target is slow to be picked up. `Config.ClaimBestOnly` claims only each track's single most probable detection and leaves the rest to the initiator; the track's own estimate is unchanged. It is not a free improvement: see the crowd results below.

**What it buys, measured.** Two targets side by side, detection probability 0.95, 0.3 clutter detections per scan, 60 paired runs, mean GOSPA per scan (lower is better):

| Separation | NN | GNN | PDA | JPDA | JPDA, `ClaimBestOnly` |
|---|---|---|---|---|---|
| 3 m | 3.000 | 2.890 | 7.003 | 3.536 | **2.730** |
| 5 m | 3.089 | 2.991 | 7.169 | 3.375 | **2.774** |
| 8 m | 3.010 | 2.810 | 5.958 | 2.988 | **2.744** |
| 15 m | 2.680 | 2.671 | 3.196 | 2.679 | 2.679 |

Read it as a measurement of one scene, not a ranking. PDA is a single-target method and falls apart with two targets. JPDA with the default claiming rule is behind GNN because of the slow pick-up described above: it leaves roughly twice as much target uncovered (GOSPA's missed component), mostly in the first ten scans, while its position error on the targets it does track is no worse than GNN's. With `ClaimBestOnly` the early pick-up matches GNN's and JPDA is ahead of it at 3–8 m (by 2–7%), and level beyond that. These are what `TestProbabilisticTrackersOnCloselySpacedTargets` measures and guards.

**Many targets, several sensors.** `TestJPDAHundredTargetsThreeSensors` tracks 100 targets for 40 scans through three sensors (a 3 m and a 5 m position sensor, and a bearing-range radar off to one side, each with its own detection probability and 10 clutter detections per scan, about 280 detections per time step in all). Means over 5 seeds:

| Scene | Method | Final tracks (truth: 100) | GOSPA | Identity switches | Largest cluster of competing tracks |
|---|---|---|---|---|---|
| Sparse, 1000 m field | JPDA | 102 | 41.1 | 17 | 3 |
| | JPDA, `ClaimBestOnly` | 103 | 43.6 | 24 | 4 |
| | GNN | 102 | 43.2 | 21 | – |
| Crowded, 300 m field | JPDA | 131 | 81.2 | 125 | 30 |
| | JPDA, `ClaimBestOnly` | **417** | 200.4 | 628 | 112 |
| | GNN | 119 | 84.5 | 130 | – |

- In the sparse scene every method tracks every target and the clusters stay at 3 or 4 tracks, so JPDA's exact enumeration costs little: about 19 ms per sensor step against 12–15 ms for GNN. There is nothing for JPDA to gain over GNN here.
- In the crowded scene JPDA with Stone Soup's rule matches GNN (GOSPA 81 against 85, not a meaningful difference). Clusters reach 30 tracks, and on average 7 of the 120 sensor steps per run exceeded the 200,000-event limit.
- **`ClaimBestOnly` fails here**: with several sensors and a crowd, the detections no track claims feed the initiator, which starts duplicates of targets that are already tracked, and JPDA keeps the duplicates alive. The clusters then grow to 100+ tracks and more than half the steps overflow. Use it only after trying it on your scene.
- **An overflowing cluster loses the scan.** `tracker.Step` returns the `ErrTooManyHypotheses` error and changes nothing. The test therefore wraps JPDA so that it falls back to PDA when a cluster is too large; do the same in a service, or you will drop whole scans in dense moments.

**Several sensors.** Detection probability and clutter density belong to the sensor, and a `PDAHypothesiser` has just one of each. The pattern that works is one `JPDA` (hence one hypothesiser) per sensor, behind a small `MixtureAssociator` that you point at the right one before each `Step`, and one `Step` per sensor at the same timestamp. A track can then be updated by every sensor in one time step. (A single `Step` that carries all the sensors' detections also runs, but then one detection probability and one clutter density must serve all three.) The test's `perSensor` type is a worked example.

### 8.5 Multi-hypothesis tracking (MHT)

Every associator so far settles a scan's association on that scan. When targets stay close for several scans, the scan that would have told them apart has not happened yet, and the decision, once made, is never revisited. **MHT keeps, for every track, several association histories alive**: which detection, or none, it took at each of the last few scans, each with its own estimate and score. Every scan it chooses the best set of histories that do not share a detection, and an association becomes **final only `Window − 1` scans later** (N-scan pruning). Runnable: [`examples/mht`](../examples/mht/main.go).

```go
hyp, err := association.NewPDAHypothesiser(predictor, updater, association.PDAConfig{
    PDetect: 0.9, PGate: 0.99,
    ClutterDensity: 0.3 / (160 * 60), // must be given: scores are likelihood ratios against clutter
})
assoc, err := mht.New(mht.Config{
    Hypothesiser: hyp,
    Updater:      updater, // the tracker's own updater
    Window:       3,       // decide 2 scans late
    OnCommit: func(c mht.Commit) {
        // c.Track took c.Detection (nil: missed) at c.Time, final; c.State is the estimate then.
    },
})

trk, err := tracker.NewMultiTarget(tracker.Config{Associator: assoc, /* updater, initiator, deleter as usual */})
// ... at the end of the stream:
assoc.Flush() // commit the associations still pending
```

**What you get, and when.** `mht.Associator` is an ordinary `DataAssociator`, so it plugs into the tracker unchanged. Each scan it hands the tracker the current best guess, which is what `Track.States` records. That guess can be revised: a later scan can change which history is best. The answer MHT finally settles on arrives through `OnCommit`, `Window − 1` scans late, so `Track.States` and the committed histories can differ. A track that the tracker deletes has its pending associations committed at the next scan; call `Flush` at the end of a stream for the rest.

**Scores.** A history's score is the sum of Blackman's log-likelihood ratios along it: ln(P_D/λ) + ln N(z; ẑ, S) for a detection and ln(1 − P_D·P_G) for a miss (`PDAHypothesiser.HypothesiseLog`). The best set of histories is found **exactly**, separately for each cluster of tracks that share a detection: a cluster that only involves the current scan is a 2D assignment; otherwise branch and bound searches it.

| `mht.Config` field | Meaning |
|---|---|
| `Window` | N: how many scans of differing history are kept, and how late (N − 1 scans) an association becomes final. 1 decides at once, which is GNN with likelihood costs. |
| `MaxLeavesPerTrack` | Keep at most this many histories per track (the best, always including the chosen one). 0: no cap. |
| `ScoreRatio` | Drop histories more than this many nats below the track's best. 0: off. |
| `MaxSearchNodes` | Search budget per cluster per scan (default 1,000,000). When it runs out the best solution found so far is used, which is always valid, and `Stats().BudgetExhausted` counts it. |

**What it buys, measured.** The full tracker on two targets in close parallel and on two crossing at a shallow angle (detection probability 0.95, 0.3 clutter detections per scan), 60 paired runs, mean GOSPA and identity switches per run. MHT is scored on its live estimates and on what it committed; GNN and JPDA never revise, so for them the two are the same.

| Scene | GNN | JPDA | MHT window 3, live | committed | MHT window 5, live | committed |
|---|---|---|---|---|---|---|
| parallel 3 m | 2.890 / 1.57 | 3.536 / 1.55 | 2.669 / 1.33 | 2.654 / 1.07 | 2.625 / 1.85 | 2.591 / **1.02** |
| parallel 5 m | 2.991 / 1.52 | 3.375 / 1.30 | 2.704 / 1.25 | 2.694 / **0.78** | 2.671 / 1.53 | 2.650 / 1.15 |
| parallel 8 m | 2.810 / 0.72 | 2.988 / 0.90 | 2.712 / 0.57 | 2.704 / **0.47** | 2.678 / 0.60 | 2.658 / 0.53 |
| crossing 6° | 2.915 / 1.60 | 3.528 / 1.72 | 2.753 / 1.73 | 2.734 / 1.13 | 2.685 / 2.13 | 2.650 / **0.90** |
| crossing 10° | 2.873 / 1.08 | 3.188 / 0.98 | 2.769 / 1.12 | 2.759 / 0.70 | 2.688 / 1.33 | 2.669 / **0.62** |
| crossing 20° | 2.685 / 0.67 | 2.669 / 0.55 | 2.663 / 0.75 | 2.655 / 0.62 | 2.624 / 0.80 | 2.608 / **0.43** |

(GOSPA / identity switches per run; lower is better.)

- **GOSPA:** MHT's is the lowest in every scene, live and committed.
- **Committed histories switch identities less than GNN or JPDA:** with window 5 in all six scenes, with window 3 in five (not at 20°).
- **Live estimates can switch more.** MHT's best guess flips while the evidence is still coming in, so its live identities are less stable than GNN's in the crossing scenes, and more so with a longer window (at 6°: 1.73 with window 3, 2.13 with window 5, against GNN's 1.60). If what you act on is the live estimate, a longer window is not better; if you can wait for the commits, it is.
- With the tracks fixed and the true origin of every detection known, a window of 4 instead of 1 reduced committed jumps from one target to another by 8–20% (`TestLateDecisionsJumpLess`). The gain is modest because much of the ambiguity is beyond what any window can resolve when the targets are closer than a few noise widths.

`TestMHTOnCloseAndCrossingTargets` measures this table and guards the committed results.

**Cost.** The number of histories grows roughly as (1 + gated detections)^(Window − 1) per track, and the exact search grows exponentially with the size of a cluster of competing tracks. Per scan, for tracks in close parallel that all compete (`BenchmarkMHT`):

| Competing tracks | Window 2 | Window 3 | Window 4 | Window 4, `MaxLeavesPerTrack: 10` |
|---|---|---|---|---|
| 2 | 0.15 ms | 0.26 ms | 0.6 ms | 0.26 ms |
| 5 | 0.5 ms | 2.5 ms | 10 ms | 1.3 ms |
| 10 | 1.7 ms | 11 ms | 95 ms | 52 ms |

Use windows of 2–4, cap the histories, and keep MHT for scenes where tracks genuinely compete; clusters of non-interacting tracks cost almost nothing. Large dense clusters need better bounds (Lagrangian relaxation, as Stone Soup uses), which is not implemented yet.

### 8.6 Deleting tracks

A *deleter* decides when a track is no longer worth keeping.

| Deleter | Deletes a track when | Notes |
|---|---|---|
| `NewStepsSinceUpdateDeleter(n)` | it has gone `n` time steps without a detection | A step is a distinct timestamp. |
| `NewTimeSinceUpdateDeleter(d)` | its last update is more than `d` ago | Strictly greater; exactly `d` keeps it. A track never updated is deleted. |
| `NewCovarianceDeleter(threshold, mapping)` | the sum of the chosen diagonal entries of its covariance exceeds `threshold` | Pass `{0, 2}` to sum only the position variances of `[x, vx, y, vy]`. |

## 9. The tracker

`tracker.NewMultiTarget` ties everything into the loop you would otherwise write yourself. Runnable: [`examples/tracker`](../examples/tracker/main.go).

```go
trk, err := tracker.NewMultiTarget(tracker.Config{
    Associator: gnn, // pairs tracks with detections (or nearest neighbour)
    Updater:    updater,
    Initiator:  multiMeasurementInitiator, // confirms tracks before releasing them
    Deleter:    deleter,
    MaxHistory: 100, // bound memory per track in a long-running service
    OnDelete:   func(tr *state.Track) { /* a track was dropped */ },
    OnError:    func(tr *state.Track, err error) { /* an update was refused */ },
})

tracks, err := trk.Step(scanTime, detections) // once per scan
```

`Step` does what Stone Soup's tracker does, in the same order:

1. **Associate** the detections with the existing tracks.
2. **Update** each track that got a detection, or **coast** it (a prediction-only estimate) if not.
3. **Delete** tracks the deleter rejects. A track is updated before the deleter looks at it, so a detection arriving on the scan where a track would otherwise be deleted saves it.
4. **Initiate** new tracks from the detections no track used.

New tracks get IDs `T1`, `T2`, …, never reused (or supply `NewID`). Output of the example, with two simulated targets, clutter and a 90% detection rate; the second target leaves coverage at scan 30:

```
scan 30: 4 detections -> 2 tracks
    T1  at ( -14.8,    0.6)  26 updates  nearest truth A, 0.6 m away
    T2  at ( -13.7,   -6.1)  26 updates  nearest truth B, 2.1 m away
scan 35: 3 detections -> 2 tracks
    T1  at (  -7.2,    6.3)  30 updates  nearest truth A, 1.7 m away
    T2  at ( -23.4,  -15.3)  26 updates  nearest truth B, 4.3 m away
    ↳ T2 deleted after 26 updates
scan 40: 3 detections -> 1 tracks
    T1  at (  -1.1,   15.6)  34 updates  nearest truth A, 4.4 m away
```

**The contract of `Step`**

- Every detection must be stamped with the scan time, and the scan time must not be earlier than the previous scan's. Otherwise it returns an error (`tracker.ErrOutOfOrder` for time going backwards) and changes nothing. Scans at the same time are allowed; an empty scan is valid and makes every track coast.
- It returns the tracks that exist afterwards. The slice is a copy; the tracks themselves are live and are updated by later scans.
- A track whose update the filter refuses coasts on its prediction for that scan. That is not an error, so set `OnError` or a `Logger` (section 9.2) to see it; without one of them these are silent.
- The tracker is **not safe for concurrent use**: call `Step` from one goroutine at a time, or guard it with a mutex.

With `Config.Mixture` set (section 8.4) instead of `Associator`, the tracker applies a probabilistic association the way Stone Soup's mixture trackers do, and `NewSingleTarget` works the same way.

`tracker.NewSingleTarget` follows at most one target. While it has a track it only updates it and ignores unclaimed detections; when it has none it asks the initiator, with the whole scan, and adopts the best candidate: most updates, then smallest covariance trace, then first. (Stone Soup takes an arbitrary one.)

**How well it works.** In simulation (one target, 60 scans, 2 clutter detections per scan over a 200 m × 200 m area, 90% detection probability), averaged over 30 runs, the tracker follows the target on about 100% of steps, with 0.12 false tracks per scan and 1.03 track IDs on the target (so almost no track splitting). With a bearing-range sensor and a target crossing the ±π bearing cut, both the extended and the unscented filter followed it on 100% of steps over 22 crossing runs. These figures come from `TestEndToEndThroughClutter` and `TestEndToEndBearingRangeAcrossPi`, which also guard them.

It has limits you should know about. With heavy clutter (about 5 detections per scan over the same area) and confirmation after 3 detections, roughly one false track stayed alive per scan in simulation: raise the number of confirming detections or tighten the gate. And closely spaced targets can swap identities: global nearest neighbour (section 8.3) and JPDA (section 8.4) reduce this compared with greedy nearest neighbour but cannot remove it when the targets are closer together than the sensor noise can resolve.

### 9.1 Speed and parallelism

**What a scan costs.** For each track, the gate predicts the track and scores every detection of the scan against it, so a scan costs about tracks × detections comparisons. In the benchmark scene below (one 5 m position sensor, targets about 300 m apart, one clutter detection per target per scan, so a scan with 500 tracks has about 950 detections) that was almost all of the time. Phase 7 made it cheaper without changing a single result:

- The prediction, the predicted measurement and the Cholesky factor of its innovation covariance are computed once per track (and per measurement model and time), not once per detection.
- With a Mahalanobis measure and a gate, a detection that is already too far along a single coordinate is rejected without the full test. For any coordinate, `ν²/S_jj ≤ νᵀS⁻¹ν`, so such a detection cannot pass the full gate either. Angular components (found by asking the model's `Residual`, not by trusting an interface) are skipped, and the test is widened by 0.1% so rounding cannot make it stricter than the exact one.
- A scan's detections are sorted by each coordinate once (`association.Scan`), so a track finds by binary search the few detections that are within the gate along its most selective coordinate, and only those are tested. The associators do this for you when a scan has at least 64 detections and the hypothesiser supports it (`DistanceHypothesiser` and `PDAHypothesiser` do; a wrapper of your own can pass the scan on by implementing `ScanHypothesiser` or `ScanWeightedHypothesiser`). A detection with a missing, malformed or non-finite measurement is never skipped, so the errors are the same. MHT uses it for every scan. This is what takes the cost of a scan from tracks × detections to about tracks × the detections near each track; see the 10,000-vessel run below.
- Fewer allocations in the motion models, the UKF, the assignment solver and GNN (which also leaves out the detections no track can take, and solves each cluster of competing tracks separately), and a heap instead of a rescan in nearest neighbour.

Every one of these is held to the plain algorithm it replaced by a test that compares them to the last bit on randomised scenes (`TestDistanceHypothesiserEqualsThePlainAlgorithm`, `TestGNNAndNearestNeighbourEqualTheirPlainVersions`, `TestUKFEqualsThePlainConstruction` and others), and every Stone Soup comparison passes unchanged.

**Measured.** Milliseconds per `Step`, one goroutine, Go 1.26 on a 12-thread laptop CPU (Intel i7-1365U, 2 performance and 8 efficiency cores) that was also running other things. "Before" is the code at the end of Phase 6. For 10 and 100 tracks, before and after are the median of five alternating runs; for 500 and 1,000 tracks, before is the median of two (one at 1,000) runs made earlier the same day on the same machine, and after is the median of five. Run-to-run spread was 15% to 80% (it is a laptop), so read the ratios to within a factor of about 1.5.

| Filter, association | Tracks | Before | After | Faster |
|---|---|---|---|---|
| Kalman, GNN | 10 | 1.3 | 0.41 | 3× |
| Kalman, GNN | 100 | 89 | 4.9 | 18× |
| Kalman, GNN | 500 | 1,970 | 28 | 70× |
| Kalman, GNN | 1,000 | 5,760 | 91 | 63× |
| UKF, GNN | 10 | 1.9 | 0.96 | 2× |
| UKF, GNN | 100 | 97 | 11.8 | 8× |
| UKF, GNN | 500 | 1,995 | 48 | 42× |
| UKF, GNN | 1,000 | 6,410 | 139 | 46× |

Nearest neighbour and JPDA are within about 30% of GNN's time in this scene, before and after (the full table is what `go test ./tracker -bench TrackerStep -run '^$'` prints). The target set for this phase was, on one goroutine: 100 tracks in 5 ms, 500 in 50 ms and 1,000 in 150 ms. With the Kalman filter all three are met (4.7 to 5.4 ms at 100 tracks, so only just); with the UKF 500 and 1,000 tracks are met and 100 tracks (about 11 ms) is not, which parallelism brings to about 6 ms.

The scene is easy in one respect: targets are far apart, so few detections fall in any gate. A dense scene (many tracks sharing detections) costs more in the assignment and, for JPDA, in the joint probabilities, which this phase did not touch.

**Parallelism.** The per-track part of a scan (predicting each track and scoring the detections against it) is independent between tracks, and so is folding the chosen detection into each track. These can run on several goroutines. It is off by default and you turn it on:

```go
gnn, _ := association.NewGNN(hyp, association.WithWorkers(8)) // also NewNearestNeighbour, NewPDA, NewJPDA
trk, _ := tracker.NewMultiTarget(tracker.Config{
    Associator: gnn, Updater: updater, Initiator: init, Deleter: del,
    Workers: 8, // the filter updates of a scan
})
```

- **Nothing else changes.** The assignment, the joint probabilities, track identifiers, `OnDelete` and `OnError` all still run on the calling goroutine, and the tracks come out bit-for-bit the same for every number of workers (`TestWorkersDoNotChangeTheResult` compares the full output of 30 scans for 1, 2, 3, 8 and 64 workers, with refused updates and deletions in the mix). If several tracks fail, the error returned is the first track's, as with one goroutine.
- **Callback timing.** With one worker `OnError` is called as an update fails. With several, all of a scan's updates are computed first and `OnError` is then called for each failure, in track order.
- **Requirements.** The hypothesiser, predictor, updater and measure are called from several goroutines. The ones in this library are safe for that; one of your own that keeps state between calls is not.
- **It does not always pay.** Median milliseconds per `Step` with 1, 2, 4, 8 and 12 workers, Kalman filter and GNN:

| Tracks | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| 10 | 0.40 | 0.60 | 0.71 | 0.84 | 0.73 |
| 100 | 4.0 | 3.0 | 2.8 | 2.9 | 2.9 |
| 500 | 31 | 21 | 18 | 17 | 16 |
| 1,000 | 99 | 64 | 54 | 47 | 44 |

With the UKF the same sizes give 8.0 → 5.6 ms (100 tracks), 49 → 24 ms (500) and 135 → 56 ms (1,000). A scan of ten tracks is slower with workers, the gain is about 1.4 times at 100 tracks, and at 500 to 1,000 tracks it is about 2 to 2.4 times with all twelve threads, not 12 times: the parts that stay serial do not shrink (Amdahl's law), and this CPU has only two fast cores. Leave it off below about 50 tracks, and measure on your own hardware.

**10,000 targets, a radar and AIS.** `TestSeaTenThousandVessels` tracks 10,000 vessels (a kilometre apart on average, 1–12 m/s) reported by two sources that reach one tracker as separate, out-of-step scans: a radar every 4 s (bearing and range, 0.05° and 15 m, 90% detected, 1,000 false plots a scan) and AIS every 6 s (10 m, 90% received, 20 erroneous reports a scan), so a scan holds about 9,600 detections. It runs GNN, JPDA and MHT (window 3) for 60 s with 8 workers, and scores from 24 s on with a 100 m nearest-first matching (not GOSPA, whose optimal assignment would take about 10¹² operations at this size). One seed, one 12-thread laptop; the scores repeat exactly, the times varied by about 30% between runs:

| Method | `Step` mean, every detection tested | `Step` mean, with the scan index | Vessels tracked | Duplicate / false tracks per scan | Position error | Identity switches |
|---|---|---|---|---|---|---|
| GNN | 571 ms | 57 ms | 100.0% | 15 / 11 | 12.0 m | 139 |
| JPDA | 777 ms | 68 ms | 99.9% | 10 / 8 | 12.0 m | 122 |
| MHT | 3.45 s | 268 ms | 100.0% | 10 / 10 | 12.0 m | 121 |

The two timing columns are one run each, back to back on the same machine while it was otherwise idle, switching the index off for the first (the associators then test every detection, as before). The scores, the tracks and the number of MHT clusters are the same in both, so the index changes the time and nothing else. Earlier runs of the same test took longer (GNN 1.2–1.6 s, JPDA 0.6–1.05 s, MHT 2.7–2.8 s a step); the machine was busier then, which shows how much these timings move, so read the ratio (about 10 to 13 times) and not the milliseconds.

The differences between the methods are within what another seed could change; the scene is sparse, so JPDA's clusters have at most 4 tracks and MHT's at most 5, and nothing here says how they compare when 10,000 vessels are packed tightly. Before GNN solved its clusters separately, the run peaked at about 4 GB, because GNN built one matrix of about 9,000 × 18,000 entries (1.3 GB) per scan; it now peaks at about 420 MB with identical results. Splitting the clusters did not change GNN's speed, because the assignment was not where the time went: a profile of GNN showed about two thirds of its CPU time in the gate's quick-reject loop, which looks at every track–detection pair (about 10⁸ a scan). The scan index removes that loop. A track narrows the search by its single most selective coordinate: for AIS a thin strip of the field in one position coordinate; for the radar the range alone, since its bearing wraps and cannot be used, which leaves a ring. How many detections each track still tests was not measured, and neither was whether narrowing by two coordinates at once would help further. A 1,000-vessel version of the same scene runs in seconds, gives the same scores with 1 and with 8 workers, and shows that fusing the sources is better than either alone (position error 10.8 m against 12.2 m for AIS only and 17.9 m for the radar only). **MHT cannot be told that the two sources differ**: its hypothesiser has one detection probability and one clutter density for the whole stream, so the test gives it the combined rate of false reports; JPDA, with one hypothesiser per source, uses each source's own.

**Which types are safe to share between goroutines**

| Safe to share | One owner at a time |
|---|---|
| Predictors and updaters (Kalman, extended, unscented), motion and sensor models, `DistanceHypothesiser`, `PDAHypothesiser`, the measures, and the `GNN`, `NearestNeighbour`, `PDA` and `JPDA` associators | `MultiTarget`, `SingleTarget`, `MultiMeasurementInitiator`, `mht.Associator`, a `Track`, the particle filter's predictor and updater (they own a random generator) |

**Measuring on your own data.** Benchmarks print time, bytes and allocations per operation:

```bash
go test ./tracker -run '^$' -bench 'TrackerStep/kf/gnn' -benchtime 10x -benchmem
go test ./tracker -run '^$' -bench 'TrackerStep/kf/gnn/500tracks' -benchtime 30x -cpuprofile cpu.prof
go tool pprof -top -cum tracker.test cpu.prof
```

### 9.2 Logging

The library imports no logger and prints nothing. To see what the tracker is doing, give `tracker.Config` a `Logger`, a one-method interface from the `logging` package that you implement with the logger your service already uses:

```go
cfg.Logger = logging.Slog(slog.Default()) // log/slog; nil means silent
```

| Level | Event | Fields |
|---|---|---|
| Info | `track started` | `track`, `time` |
| Info | `track deleted` | `track`, `time`, `estimates` |
| Warn | `update refused` (the filter refused a detection and the track coasts; also reported to `OnError`) | `track`, `error` |
| Debug | `scan` (one summary per `Step`) | `time`, `detections`, `unclaimed`, `tracks` (after deletions, before births), `deleted`, `started` |

`mht.Config.Logger` adds a Warn when a cluster's search runs out of `MaxSearchNodes` (`scan`, `cluster`, `nodes`, `budget`) and a Debug for each history dropped because a filter refused its update. Logging never changes what the tracker computes: a test runs the same scenes with and without a logger and compares every track. The logger is called from the goroutine that called `Step` or `Associate`, also when `Workers` is above 1. For another logger, implement `Log(level logging.Level, msg string, kv ...any)`; the package comment shows a zap adapter. Runnable: [`examples/logging`](../examples/logging/main.go).

## 10. Simulating data and scoring a tracker

### 10.1 Simulating

The `simulate` package generates ground truth and detections for tests, demos and tuning; the examples above use it.

```go
rng := rand.New(rand.NewPCG(2026, 11)) // an explicit generator: the same seed reproduces a run

path, err := simulate.Path("A", motion, startState, t0, time.Second, 40, rng)

radar, err := simulate.NewDetector(sensor,
    0.9,                              // detection probability
    2,                                // mean clutter detections per scan
    [][2]float64{{-100, 100}, {-100, 100}}, // where clutter falls, per measurement component
    rng)
scan := radar.Detect(now, []mat.Vector{path[k].State}) // scan.Detections, scan.Source
```

`Path` applies the motion model with process noise drawn from its covariance. `Detect` detects each target with the given probability, adds measurement noise from the model's covariance (wrapping bearings), and adds a Poisson-distributed number of clutter detections uniform over the ranges. Detections are shuffled, and `scan.Source[i]` says which target produced detection `i` (−1 for clutter). Everything is seeded, so results are reproducible; the generator is not NumPy's, so simulations can be compared with Stone Soup's only statistically, never number for number.

### 10.2 Scoring a tracker: OSPA and GOSPA

Given the true positions and a tracker's estimated positions at one scan, `metrics.OSPA` and `metrics.GOSPA` reduce the comparison to one number that penalises position error and cardinality error (missed targets and false tracks) together. Compute them every scan and average.

```go
dist := metrics.Euclidean(nil) // or Euclidean([]int{0, 2}) to compare chosen components of longer vectors
ospa, err := metrics.OSPA(estimates, truths, 15 /* cutoff c */, 1 /* order p */, dist)
g, err := metrics.GOSPA(estimates, truths, 15, 2, dist) // g.Distance, g.Localisation, g.Missed, g.False
```

Both take a **cutoff `c`**: a pair further apart than `c` counts as one miss plus one false track, and an unmatched point costs `c`. Choose it as the largest error you would still call "the same target". `p` weights large errors more as it grows; 1 and 2 are the usual choices.

| | OSPA | GOSPA |
|---|---|---|
| Returns | One number, between 0 and `c` | The distance and its breakdown: `Localisation`, `Missed`, `False`, and which estimate each target was matched to (`Assignment`) |
| Use it for | A single comparable score | Seeing *why* a tracker scores badly: poor accuracy, missed targets or false tracks |
| Units | The distance unit | `Distance` is in the distance unit; the three components are in p-th-power units and sum to `Distance^p` |

Runnable: [`examples/scoring`](../examples/scoring/main.go) tracks the same simulated scene (two targets 6 m apart, missed detections, clutter) with both associators and scores each with GOSPA, averaged over 40 runs:

```
nearest neighbour        mean GOSPA 3.170   (missed 10.74, false 4.44, in p² units)   identity switches per run 1.62
global nearest neighbour mean GOSPA 2.845   (missed 10.35, false 1.97, in p² units)   identity switches per run 1.05
```

Two limits to remember. **Neither can see identity swaps**: exchanging which track follows which of two nearby targets leaves the sets of positions unchanged, so count identity switches separately if they matter (the tracker tests do). And **neither is defined here for p = ∞**, nor does GOSPA include Stone Soup's optional switching penalty (whose default of zero gives the same result).

## 11. Tuning and diagnosing a filter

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

## 12. Errors, panics and silent traps

**Returned as `error`** (check them):

- Constructors: invalid noise (negative, NaN, not positive definite), bad mappings, wrong dimensions, nil models, invalid UKF parameters.
- `state.NewGaussianState`: dimension mismatch, non-finite entries.
- `state.NewDetection`: empty, wrong length for its model, **non-finite** measurement.
- `Update`: detection or state length does not match the model; non-finite measurement; **innovation covariance not positive definite**; model singular at the predicted state (a bearing-range target exactly on the sensor).
- `association`: a hypothesiser reports the offending detection by index when a detection does not match its model or the innovation covariance is not positive definite.
- `lifecycle`: an initiator reports a detection with no measurement model, a model that cannot be inverted, or a model/prior dimension mismatch. A detection that cannot start a track for a numerical reason (the update is refused) is **skipped, not reported**: with clutter that is normal.
- `association.GNN`: an infeasible assignment (see section 8.3). `association.NewPDAHypothesiser`: `PDetect` outside (0, 1], `PGate` outside (0, 1), a negative or non-finite clutter density, or `IncludeAll` without a density. `association.JPDA`: `ErrTooManyHypotheses` when a cluster of competing tracks has more joint events than the limit. `mht.New`: a hypothesiser without a fixed clutter density, a window below 1, negative caps or budget. `filter.NewIMM` / `NewIMMState`: no modes, a nil filter, a switching matrix that is not square, not in [0, 1] or whose rows do not sum to 1; mode estimates of different dimension or time; invalid probabilities. `IMM.Update`: a mode refusing the update (innovation covariance not positive definite, detection not matching the model) or a detection impossible under every mode. `models.NewKnownTurnRate`: negative noise or a non-finite rate. Particle filter: `NewParticleState` (no particles, mismatched dimensions or weight count, non-finite values, all weights zero), `NewParticleUpdater` (no model or likelihood, no resampler, `ESSFraction` outside (0, 1], no generator), and `Update` for a detection of the wrong length or impossible for every particle. `filter.RTSSmoother.Smooth`: an empty track, a state of the wrong dimension, times going backwards, or a predicted covariance that is not positive definite (the track was filtered with another model). `metrics`: a non-finite or non-positive cutoff, an order below 1, a nil distance, or a distance function that returns NaN or a negative number.
- `tracker.Step`: a scan earlier than the previous one (`tracker.ErrOutOfOrder`), a detection not stamped with the scan time, a detection with no measurement, and failures from the associator or initiator. When it fails, nothing has changed.

When `Update` returns an error, nothing was modified. Inside the tracker a refused update is not fatal: the track coasts on its prediction for that scan and `Config.OnError` is called and a Warn is logged, if you set either. For the EKF this is the only safe outcome at zero range, where bearing is undefined. The UKF has no Jacobian and returns a finite (though weak) answer there.

**Panics** (these indicate a bug in the calling code; they are not data errors):

- Passing a state whose length does not match the model to `Predict`, or an `IMMState` with the wrong number of modes to `IMM.Predict` or `Update`.
- Gonum dimension mismatches in hand-built matrices.
- Calling `Track.Last()` on an empty track.
- A `CovarianceDeleter` whose mapping reaches beyond the track's state dimension.
- `PredictMeasurement` on a UKF whose parameters are invalid for the model's state size (`Update` reports the same condition as an error).

**Silent traps** (no error, wrong result, so guard against them):

- **Predicting backwards in time** (see section 7).
- **Zero `time.Time`** on a state (see section 7).
- **Wrong angle units or conventions** in bearing measurements.
- **Inconsistent units** between state, `q` and `R`.
- **State order.** `[x, vx, y, vy]` is not `[x, y, vx, vy]`; mappings that assume the wrong one measure the wrong thing without complaint.
- **Gate units** (see section 8.2): a chi-square quantile compared with an unsquared distance.
- **Reusing the `dets` slice** while hypotheses from it are live: they point into it.
- **Sharing a tracker between goroutines.** It is not safe for concurrent use.
- **PDA with several targets.** It treats tracks independently, so neighbours feed on the same detections. Use JPDA.
- **JPDA's claiming rule** (section 8.4): with a few close targets, `ClaimBestOnly` gets the second target picked up promptly; in a crowd with several sensors it makes the initiator start duplicate tracks.
- **JPDA clusters.** A cluster of competing tracks that is too large returns `ErrTooManyHypotheses`, and `Step` then drops the whole scan unless you fall back to PDA yourself.
- **Clutter density units.** It is per unit of *measurement* space, so a bearing-range sensor's value is per radian·metre, not per m².
- **A particle filter with too few particles, or a detection no particle explains**: see section 6.6. Weights collapse (check `ESS()`), or `Update` returns an error.
- **An IMM's probabilities after `Predict` are predicted, not posterior.** Read mode probabilities from the result of `Update` when you have a detection; from `Predict` they are what a missed detection leaves. An `IMMState` is not carried by `Track` or the trackers (section 6.5).
- **Smoothing a track filtered with a different model.** Use the same transition model for the smoother and the filter (section 6.4).
- **MHT's live estimates are not its answer.** `Track.States` holds MHT's best guess at each scan, which it may later revise; the settled associations come through `OnCommit`, `Window − 1` scans late. Call `Flush` at the end of a stream.
- **MHT cost** grows exponentially with the window and with the size of a cluster of competing tracks (section 8.5): cap histories with `MaxLeavesPerTrack`.
- **`Workers` with a hypothesiser or updater of your own** that keeps state between calls: with more than one worker it is called from several goroutines (section 9.1). With `Workers` above one, `OnError` calls for a scan also come after all of that scan's updates, not as each one fails.
- **Identity swaps** between closely spaced targets. Global nearest neighbour reduces them; OSPA and GOSPA cannot detect them.

## 13. How it compares with Stone Soup

The Go code was checked against Stone Soup 1.9.1 with hand-picked scenarios and with a randomised sweep: 165 random scenarios (random models, noise, priors, time steps, sensors and UKF parameters, a quarter of the steps being missed detections) replayed in 8 filter configurations, about 4,200 steps in all. At every update the posterior *and* the measurement prediction were compared.

| Comparison | Largest difference |
|---|---|
| Kalman / extended, with Stone Soup also using the Joseph form | below 1e-12 |
| Extended, with Stone Soup given an exact Jacobian | 4e-12 |
| Unscented, bearing-range | 3e-10 |

(Those are for the filters, from a randomised sweep; the Phase 3 results are below.)

**Deliberate differences** you may notice:

1. **Covariance update form.** Go always uses the Joseph form. Stone Soup's default is the short form `P − K S Kᵀ`, which loses precision on ill-conditioned problems: on the randomised sweep its error against an exact 60-digit reference reached 9e-7, while Go's stayed below 2e-13 for the Kalman filter.
2. **Jacobian for bearing-range.** Go's is analytic and exact. Stone Soup differentiates numerically (forward differences whose step is clamped to 1e-8 for negative coordinates), so it carries error that grows with range. Bearing-range EKF results can therefore differ from Stone Soup by up to about 1e-2 at ranges of hundreds of metres. Go is the more accurate one.
3. **Refusing bad input.** Go returns an error for an indefinite innovation covariance, a non-finite measurement, or a zero-range EKF update. Stone Soup performs no such checks: for an indefinite innovation covariance, for instance, it inverts the matrix regardless and carries on with a meaningless update (this happened in 1 of the 40 randomised UKF scenarios).
4. **Angles** wrap to **[−π, π)**, as Stone Soup's `Bearing`.

5. **Mahalanobis distance** is computed through a Cholesky factorisation and returns an error if the innovation covariance is not positive definite; Stone Soup uses a pseudo-inverse and always returns a number.
6. **Euclidean distance** wraps angular differences; Stone Soup's does not, so it can jump by 2π across the ±π cut.
7. **Ties** in association resolve by track order, so results are reproducible. Stone Soup iterates over a set, so its ties are arbitrary.
8. **Single-target tracker.** When several tracks are confirmed at once, Go adopts the one with most updates, then smallest covariance trace; Stone Soup pops an arbitrary one from a set.
9. **Scan checking.** The Go tracker rejects out-of-order scans and detections not stamped with the scan time. Stone Soup does not check.

**Phase 3 (association, lifecycle, tracker)** was checked the same way, with Stone Soup generating random scenarios and the Go code replaying them:

| Component | Compared | Result |
|---|---|---|
| Hypothesiser and nearest neighbour (Kalman, EKF, UKF; three measures; finite and infinite gates; mixed detection times; several sensors) | 120 scenarios, 1,338 hypotheses | Same detections chosen, same order, distances within 1.3e-13 |
| Deleters (all three) | 7,600 verdicts on scripted tracks | All agree |
| Single-point and measurement-inversion initiators | 282 detections | Within 1e-9 |
| Confirm-before-release initiator | 792 scans, 505 confirmed tracks | Same tracks, same histories, same tentative counts |
| The complete tracker loops | 60 streams (45 multi-target, 15 single-target), 1,502 scans, 2,282 track-scans, with clutter, missed detections and late births | Same set of tracks after every scan, same estimates |

The simulators cannot be compared number for number, because Go's random numbers are not NumPy's. They are tested statistically instead (detection rate, clutter count and distribution, noise covariance), and the tracker is tested end to end on simulated data (section 9).

**Phase 4 (assignment, GNN, metrics)** was checked in the same way:

| Component | Compared | Result |
|---|---|---|
| Hungarian solver vs SciPy's `linear_sum_assignment` | 600 random rectangular matrices, some with forbidden entries | Same totals; same assignments wherever the optimum is unique (446 cases); the same 8 infeasible matrices reported |
| GNN association vs Stone Soup's `GNNWith2DAssignment` | 370 random scenarios, including 250 dense ones built so greedy and global differ | Same optimal total cost in all; identical assignment in all but one tie; the same 13 infeasible problems reported |
| The complete tracker loop with GNN | 60 recorded streams, 1,502 scans | Same set of tracks and estimates after every scan |
| GOSPA vs Stone Soup | 500 random point sets, random mappings, c and p | Agrees in all four components on every one |
| OSPA vs Stone Soup | the same 500 | Agrees on 496 (all with p = 1 do) |
| **Crossing targets**, nearest neighbour and GNN | 40 recorded scenarios of 2–3 crossing targets with clutter and missed detections, 1,280 scans, each scored by Stone Soup | Same number of tracks, same OSPA and GOSPA (and its missed/false/localisation parts), scan by scan, for both associators |

On those crossing scenarios Stone Soup's own scores show GNN modestly ahead of nearest neighbour (mean OSPA 3.40 against 3.45, mean GOSPA 5.32 against 5.40), and Go reproduces both to the digit.

**PDA and JPDA** were checked against Stone Soup's `PDAHypothesiser`, `PDA`, `JPDA` and mixture trackers:

| Component | Compared | Result |
|---|---|---|
| PDA hypothesis weights, PDA and JPDA weights (Kalman with 1-, 2- and 3-dimensional measurements, EKF and UKF with bearing-range; given and estimated clutter density; with and without `include_all`; tracks packed so their gates overlap) | 240 scenarios, 837 tracks, 8,556 weights | Within 5e-14. JPDA's weights differ from PDA's by more than 0.001 on 587 of the 837 tracks, so the joint events are really exercised |
| The multi-target and single-target tracker loops with PDA | 60 recorded streams, 1,502 scans, 2,245 track-scans | Same set of tracks and estimates after every scan |
| The same with JPDA | 60 streams, 1,502 scans, 2,220 track-scans | Same |

**Phase 5 (MHT)** was checked against Stone Soup's multi-frame assignment (`MFADataAssociator` with `MFAHypothesiser` over an unnormalised `PDAHypothesiser`), on 46 scenarios of fixed tracks: 3 with targets in close parallel, 3 crossing at a shallow angle, and 40 random ones (Kalman and EKF, windows 2–4, varied detection probability, gate and clutter), 760 scans in all.

| Reference | Result |
|---|---|
| Stone Soup's formulation with the global problem solved **exactly** (its own SCIP solver given the whole problem) | Every scan of all 46 scenarios agrees: the chosen histories and their estimates, all 14,604 surviving histories and their weights (within 3e-13), and all 1,681 committed associations |
| `MFADataAssociator` as shipped | 35 scenarios agree on every scan. In the other 11 its Lagrangian relaxation stopped short of the optimum (it is capped at 10 iterations): Go's choice costs less, by 0.97 nats on average, and in each case the test confirms by brute force that Go's choice is optimal and that Stone Soup's is a valid choice among the same histories costing exactly what Stone Soup reported. |
| Murty's k-best assignment | No k-best solver in SciPy; checked against brute-force enumeration on 3,000 random problems (rectangular, with forbidden pairs, more solutions asked for than exist) |

**Phase 6 (smoothing)** was checked against Stone Soup's `KalmanSmoother` and `ExtendedKalmanSmoother` on 150 filtered tracks (random cv/ca/rw models, steps of 0 to 2.5 s including zero-length ones, 30% missed detections, 1,953 states). Besides Stone Soup, the Go smoother is checked against an independent exact solution: the whole trajectory as one joint Gaussian conditioned on all the measurements at once, which it matches to 2.5e-11 (mean) and 7e-12 (covariance) on 200 random runs.

| Comparison | Result |
|---|---|
| Stone Soup's smoothers on the same tracks, with missed detections stored so that Stone Soup handles them (see below) | 3,784 smoothed estimates agree: mean within 4e-13, covariance within 4e-10 (Stone Soup inverts the predicted covariance explicitly) |
| Stone Soup's smoother as shipped, on tracks without missed detections | Agrees |

**Stone Soup's smoother does not smooth across missed detections.** On a track as a filter produces it (a missed detection is a prediction-only state), `KalmanSmoother` (1.9.1) returns every state that is followed by a missed detection exactly as it went in: 538 of 538 in the fixtures, against 0 of 1,204 states followed by an update. The cause is that its loop replaces a prediction-only state by its smoothed copy and then reads that copy as "the prediction" in the next step, so the correction is zero and information from after the gap never reaches the states before it. Go smooths these states (all 480 that have a measurement after them, matching the exact solution). The reference data therefore comes in two forms: Stone Soup's natural output (which shows the quirk) and the same numbers with each missed detection stored as an update that carries a `MissedDetection` hypothesis, which Stone Soup handles correctly and Go matches. `TestStoneSoupSmootherQuirkAcrossMissedDetections` fails if a future Stone Soup version fixes this.

**Phase 6 (IMM)**. Stone Soup 1.9.1 has no IMM, so the reference is FilterPy's `IMMEstimator` (2.0.0), run with the per-mode F and Q matrices taken from Stone Soup's constant-velocity and `KnownTurnRate` models.

| Comparison | Result |
|---|---|
| `KnownTurnRate` F and Q against Stone Soup | 400 cases (both turn directions, rates from 1e-4 to 2 rad/s, steps of 0 to 7 s): F within 8e-13, Q exact |
| IMM against FilterPy: 60 manoeuvring-target runs with 2–4 modes (constant velocity, left and right turns, a noisier constant velocity), random sticky Markov chains, steps of 0.5/1/2 s | 1,460 steps, 196,192 quantities (each mode's predicted and posterior estimate, predicted and posterior mode probabilities, combined estimate) agree within 2.5e-14. The leading mode changes in 57 of the 60 runs, so the mode switching is really exercised |

Also checked without FilterPy: an IMM of one mode, or of identical modes, is the Kalman filter; with no switching it is a bank of independent filters whose mode probabilities equal the prior times the product of likelihoods, computed separately; the interaction step is worked by hand; and a coast carries the probabilities through the chain (μπᵏ).

**Phase 6 (particle filter)**. A particle filter is random, so the two libraries cannot be compared sample for sample. What is deterministic given the particles is compared exactly; the rest is tested statistically against exact answers.

| Comparison | Result |
|---|---|
| Weight update (`ParticleUpdater`, no resampling) on recorded clouds of 20–200 particles, linear and bearing-range sensors, weights spanning many orders of magnitude | 120 updates, 12,020 particles: normalised log weights, mean, covariance and effective sample size agree within 2e-14 |
| `SystematicResampler` with its one random offset pinned, over random weights, exact ties, equal weights and impossible particles | 300 resamplings, 26,013 indices identical |
| Prediction (sampled) against the exact Kalman prediction | 200,000 particles: mean and every covariance entry within 5 standard errors, for constant velocity and for a turn |
| Against the exact posterior of a nonlinear problem, integrated on a grid, and of a linear-Gaussian one (the Kalman filter) | Section 6.6 |

**Mixture reduction** (`filter.ReduceMixture`, the reduction PDA and JPDA use to merge their updates into one Gaussian) is compared with Stone Soup's `gm_reduce_single`, in `testdata/parity/`.

| Comparison | Result |
|---|---|
| 210 random mixtures of 1–8 components in 1–6 dimensions: general, a single component, near-identical components, one dominant weight, weights from 1e-14 to 1e-2, means 500 apart, covariance scales from 1e-3 to 1e3, weights not summing to 1 | mean and covariance agree to a relative 1.9e-14 at worst |

**More deliberate differences**:

10. **OSPA with p > 1.** Stone Soup chooses the assignment that minimises the sum of distances and then reports the p-th power mean, which is not the minimum of that quantity. Go minimises the sum of p-th powers, which is the definition, and is checked against an independent brute force. For p = 1 they are identical. On 4 of the 500 random cases with p > 1, Stone Soup's value was higher than the true OSPA, by up to 0.2%.
11. **GNN ties.** When several assignments are equally optimal Go and Stone Soup (or SciPy) can return different ones; the total cost is the same.
12. **PDA density and bearings.** Stone Soup's PDA density takes the plain difference of the measurement and its prediction, so a target near the ±π cut is treated as far from its own detection. Go wraps the residual, as everywhere else. The recorded scenarios keep their bearings away from the cut for that reason, and a Go test checks the weights are the same at bearing 0.5 and at π − 0.001.
13. **JPDA enumeration.** Stone Soup enumerates the product of every track's hypotheses, whatever the tracks. Go enumerates only within clusters of tracks that share a candidate detection, which gives the same marginals, and caps the work (`ErrTooManyHypotheses`). The results agree to rounding.
14. **PDA parameters.** Stone Soup defaults `prob_detect` to 0.85 and `prob_gate` to 0.95; Go makes you choose. A gate probability of 1 (infinite gate) is rejected. A non-positive-definite innovation covariance is an error in Go, where Stone Soup substitutes the nearest positive-definite matrix.
15. **Claiming.** Go adds `ClaimBestOnly`; the default is Stone Soup's rule.
16. **MHT optimisation.** Go solves each cluster's global hypothesis exactly; Stone Soup's MFA solves the whole problem approximately. Where they differ Go's answer is the better one (see above), so later scans can differ too.
17. **MHT structure.** Stone Soup keeps a track's histories as tagged components of a Gaussian mixture and returns them all; Go keeps them inside the associator and gives the tracker one hypothesis per track, the current best, with final decisions through `OnCommit`. The histories, weights and pruning are the same.
18. **Smoothing the first state.** Stone Soup leaves a track's first state unsmoothed when it is a bare prior and not an update; Go smooths it.
19. **Smoother inputs.** Stone Soup reads each step's prediction from the hypothesis stored in the track; Go recomputes it from the transition model, which for a track filtered with that model is the same thing.
20. **IMM likelihoods.** Go computes them in log space and does not floor them; FilterPy floors a likelihood at the smallest float (about 2e-308), which matters only when a likelihood is that small; then FilterPy treats the modes as equally unlikely, where Go still ranks them.
21. **IMM predicted estimate.** FilterPy forms its combined *prior* estimate with the previous posterior mode probabilities; Go uses the predicted ones (μπ), as the algorithm has it. The per-mode estimates, which feed the next step, are identical, and it is only that combined prior that differs, so it was left out of the comparison.
22. **IMM missed detections.** FilterPy does not propagate mode probabilities through the chain when `predict` is called without `update`; Go does.
23. **Particle resampling policy.** Stone Soup's `ESSResampler` defaults its threshold to N/2; Go makes you choose `ESSFraction` and the resampler. Go's `SystematicResampler` sorts the particles by weight first, as Stone Soup's does, which is what makes the indices identical for a given offset.
24. **Particle filter extras not implemented.** Stone Soup's regularisers, constraint functions, proposal distributions, Rao-Blackwellised and multi-model particle filters, and flow filters.
25. **Speed.** Go's gate shares one factorisation of the innovation covariance between a track's detections and rejects clearly distant ones with a one-coordinate test, and finds the candidates of a track in a large scan by binary search instead of testing every detection; Stone Soup scores every pair in full. The results are identical to the plain algorithm to the last bit (see section 9.1), so they agree with Stone Soup as before. Speed is not compared with Stone Soup, which is Python.
26. **Parallelism.** Go can run the per-track work of a scan on several goroutines (`WithWorkers`, `Config.Workers`) with identical results; Stone Soup is single-threaded.
27. **Mixture weights.** `ReduceMixture` returns a descriptive error for a negative or non-finite weight, an empty mixture or weights summing to zero. `gm_reduce_single` does not check; with such weights it fails with whatever exception its arithmetic raises (a `ZeroDivisionError`, a `ValueError`, an `UnboundLocalError`, in the cases tried). The recorded mixtures contain only valid ones.

To reproduce Stone Soup results, copy its model parameters, use the same state order, give the UKF the same `Alpha`, `Beta`, `Kappa`, and remember that Stone Soup's default `kappa=None` means `3−n`.

## 14. Developing the library

```bash
go test ./...                 # all tests; none need Python
go test -race ./...
golangci-lint run ./...
go test ./filter -bench . -benchmem -run '^$'
go test ./tracker -bench TrackerStep -benchmem -run '^$' -benchtime 10x   # a whole scan, 10 to 1,000 tracks
```

**Layout**

```
models/       motion and sensor models (no dependency on state)
state/        GaussianState, Detection, MeasurementPrediction, Track
filter/       Kalman, extended and unscented predictors/updaters; mixture reduction; RTS smoother; IMM; particle filter
association/  measures, gates, hypothesisers; nearest-neighbour, GNN, PDA and JPDA associators
  mht/        multi-hypothesis tracking
lifecycle/    initiators and deleters
tracker/      multi- and single-target tracking loops
metrics/      OSPA and GOSPA
simulate/     ground-truth and detection simulators
examples/     runnable programs used throughout this guide
internal/     shared helpers (angles, matrices, the Hungarian and Murty solvers, fixture loading, test helpers,
              par: running per-track work on several goroutines, ptrindex: the index of a detection from its pointer)
.claude/agents/  stone-soup-parity-tester: a Claude Code subagent that writes Stone Soup parity tests (see below)
scripts/      Stone Soup fixture and sweep generators
testdata/     fixtures/ (hand-picked), sweep/ (randomised filters), phase3/ (randomised
              association, lifecycle and tracker scenarios), phase4/ (assignment, GNN,
              PDA/JPDA, metrics, crossing targets), phase5/ (multi-frame assignment),
              phase6/ (smoothing, turn model, IMM, particle filter), parity/ (tests added since,
              from scripts/gen_parity.py: mixture reduction)
```

**Tests that compare against Stone Soup.** The Go tests never call Python: they replay JSON recorded from Stone Soup (committed under `testdata/`). Regenerate only on purpose:

```bash
python3 -m venv venv
venv/bin/pip install -r scripts/requirements.txt
venv/bin/python scripts/gen_fixtures.py --out testdata/fixtures
venv/bin/python scripts/gen_sweep.py --out testdata/sweep
venv/bin/python scripts/gen_phase3.py --out testdata/phase3
(cd scripts && ../venv/bin/python gen_phase4.py --out ../testdata/phase4)
(cd scripts && ../venv/bin/python gen_phase5.py --out ../testdata/phase5)   # needs ortools
(cd scripts && ../venv/bin/python gen_phase6.py --out ../testdata/phase6)   # needs filterpy
(cd scripts && ../venv/bin/python gen_parity.py --out ../testdata/parity)
```

Output is deterministic for a given Stone Soup version, which each file records. A failure message names the scenario, step, field and index with both values, so you can see exactly where Go and Stone Soup part ways.

**Writing the next parity test.** The repository has a Claude Code subagent, `stone-soup-parity-tester` (`.claude/agents/stone-soup-parity-tester.md`), for exactly this: give it a component and it finds the Stone Soup counterpart, writes the generator section and the Go replay test in the conventions above, checks the output is deterministic, plants bugs to confirm the test can fail, and reports what it could not compare. It starts from `scripts/gen_parity.py`. It needs a session started after the file was added, so that the agent is listed.

**Adding a component** (a new model or filter): read Stone Soup's implementation first, write the maths down, implement it behind the existing interface with a validating constructor, add a scenario to `scripts/gen_fixtures.py` (and to the sweep if it fits), then write the replay test plus invariant tests (covariance stays symmetric positive definite, a zero-length predict is a no-op, inputs are never mutated).

**Licence and attribution.** The test fixtures are generated by Stone Soup (MIT, © Dstl and others); its licence text is in [`NOTICE`](../NOTICE). The library itself is MIT-licensed (see [`LICENSE`](../LICENSE)).
