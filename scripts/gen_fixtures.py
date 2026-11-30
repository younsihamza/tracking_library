#!/usr/bin/env python3
"""Generate reference fixtures from Stone Soup for the Go tracker's tests.

Each fixture is a JSON file holding a scenario's models, prior, detections,
and Stone Soup's prediction and posterior at every step. Go tests replay the
same detections through the Go filters and compare against these numbers.

Usage:
    pip install stonesoup numpy
    python gen_fixtures.py --out testdata/fixtures             # all scenarios
    python gen_fixtures.py --out testdata/fixtures --only kf_cv_2d

Scenarios are seeded, so output is deterministic for a given Stone Soup
version. To add a scenario, write a function returning a fixture dict (use
run_filter) and register it in SCENARIOS.
"""
import argparse
import json
import os
from datetime import datetime, timedelta

import numpy as np
import stonesoup
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.measurement.nonlinear import CartesianToBearingRange
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantAcceleration,
    ConstantVelocity,
)
from stonesoup.predictor.kalman import (
    ExtendedKalmanPredictor,
    KalmanPredictor,
    UnscentedKalmanPredictor,
)
from stonesoup.types.detection import Detection
from stonesoup.types.groundtruth import GroundTruthState
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.state import GaussianState
from stonesoup.updater.kalman import (
    ExtendedKalmanUpdater,
    KalmanUpdater,
    UnscentedKalmanUpdater,
)

START = datetime(2026, 1, 1)
# Stone Soup state ordering for 2D constant velocity: [x, vx, y, vy]
PRIOR_COVAR = np.diag([1.5, 0.5, 1.5, 0.5])
# UKF parameters are always set explicitly so the Go side never depends on
# Stone Soup defaults (its kappa=None means 3 - ndim internally).
UKF_PARAMS = {"alpha": 0.5, "beta": 2.0, "kappa": 0.0}


def vec(a):
    return np.asarray(a, dtype=float).ravel().tolist()


def mat(a):
    return np.asarray(a, dtype=float).tolist()


def cv_model(q):
    return CombinedLinearGaussianTransitionModel([ConstantVelocity(q), ConstantVelocity(q)])


def simulate(transition, measurement, start_state, n_steps, dt, seed):
    """Simulate a noisy ground-truth path with one detection per step."""
    np.random.seed(seed)
    state = GroundTruthState(np.array([start_state], dtype=float).T, timestamp=START)
    truths, detections = [], []
    for k in range(1, n_steps + 1):
        t = START + timedelta(seconds=k * dt)
        state = GroundTruthState(
            transition.function(state, noise=True, time_interval=timedelta(seconds=dt)),
            timestamp=t,
        )
        truths.append(state)
        detections.append(Detection(measurement.function(state, noise=True),
                                    timestamp=t, measurement_model=measurement))
    return truths, detections


def run_filter(name, transition, measurement, predictor, updater, *, start_state,
               n_steps, dt, seed, model_desc, filter_desc):
    """Run one filter over a simulated scenario and record every step."""
    truths, detections = simulate(transition, measurement, start_state, n_steps, dt, seed)
    prior = GaussianState(np.array([start_state], dtype=float).T, PRIOR_COVAR,
                          timestamp=START)
    steps = []
    for truth, det in zip(truths, detections):
        pred = predictor.predict(prior, timestamp=det.timestamp)
        post = updater.update(SingleHypothesis(pred, det))
        steps.append({
            "t": (det.timestamp - START).total_seconds(),
            "truth": vec(truth.state_vector),
            "detection": vec(det.state_vector),
            "prediction": {"mean": vec(pred.state_vector), "covar": mat(pred.covar)},
            "posterior": {"mean": vec(post.state_vector), "covar": mat(post.covar)},
        })
        prior = post
    return {
        "name": name,
        "stonesoup_version": stonesoup.__version__,
        "state_order": ["x", "vx", "y", "vy"],
        "models": model_desc,
        "filter": filter_desc,
        "prior": {"t": 0.0, "mean": list(map(float, start_state)),
                  "covar": mat(PRIOR_COVAR)},
        "steps": steps,
    }


def kf_cv_2d():
    q, r = 0.05, 5.0
    transition = cv_model(q)
    measurement = LinearGaussian(ndim_state=4, mapping=(0, 2), noise_covar=np.eye(2) * r)
    return run_filter(
        "kf_cv_2d", transition, measurement,
        KalmanPredictor(transition), KalmanUpdater(measurement),
        start_state=[0.0, 1.0, 0.0, 1.0], n_steps=30, dt=1.0, seed=1991,
        model_desc={
            "transition": {"type": "constant_velocity_2d", "q": q},
            "measurement": {"type": "linear_gaussian", "mapping": [0, 2],
                            "noise_covar": mat(np.eye(2) * r)},
        },
        filter_desc={"type": "kalman"},
    )


class ExactJacobianBearingRange(CartesianToBearingRange):
    """CartesianToBearingRange with the exact analytic Jacobian.

    Stone Soup differentiates numerically with forward differences. Its step is
    1e8*np.spacing(x), which is negative for negative state components and is
    then clamped up to 1e-8, so round-off dominates and the Jacobian is only
    good to about 1e-7 (more for negative coordinates). That noise limits how
    closely any exact implementation can match the stock model. This subclass
    removes it, so the *_exact fixtures test the filter algorithm itself.
    """

    def jacobian(self, state, **kwargs):
        sv = np.asarray(state.state_vector, dtype=float).ravel()
        dx = sv[self.mapping[0]] - self.translation_offset[0, 0]
        dy = sv[self.mapping[1]] - self.translation_offset[1, 0]
        r2 = dx * dx + dy * dy
        r = np.sqrt(r2)
        jac = np.zeros((2, self.ndim_state))
        jac[0, self.mapping[0]], jac[0, self.mapping[1]] = -dy / r2, dx / r2
        jac[1, self.mapping[0]], jac[1, self.mapping[1]] = dx / r, dy / r
        return jac


def bearing_range_setup(exact_jacobian=False):
    q = 0.05
    noise = np.diag([np.radians(0.5) ** 2, 1.0])  # [bearing rad^2, range m^2]
    transition = cv_model(q)
    model_cls = ExactJacobianBearingRange if exact_jacobian else CartesianToBearingRange
    measurement = model_cls(
        ndim_state=4, mapping=(0, 2), noise_covar=noise,
        translation_offset=np.array([[0.0], [0.0]]),
    )
    desc = {
        "transition": {"type": "constant_velocity_2d", "q": q},
        "measurement": {"type": "cartesian_to_bearing_range", "mapping": [0, 2],
                        "noise_covar": mat(noise), "translation_offset": [0.0, 0.0],
                        "output_order": ["bearing", "range"],
                        "jacobian": "analytic" if exact_jacobian else "stonesoup_finite_difference"},
    }
    return transition, measurement, desc


def ekf_bearing_range(exact=False):
    transition, measurement, desc = bearing_range_setup(exact)
    return run_filter(
        "ekf_bearing_range_exact" if exact else "ekf_bearing_range", transition, measurement,
        ExtendedKalmanPredictor(transition), ExtendedKalmanUpdater(measurement),
        start_state=[50.0, 1.0, 50.0, 1.0], n_steps=30, dt=1.0, seed=2024,
        model_desc=desc, filter_desc={"type": "extended_kalman"},
    )


def ekf_bearing_wrap(exact=False):
    """Target passes the negative x-axis, so the bearing crosses +/- pi."""
    transition, measurement, desc = bearing_range_setup(exact)
    data = run_filter(
        "ekf_bearing_wrap_exact" if exact else "ekf_bearing_wrap", transition, measurement,
        ExtendedKalmanPredictor(transition), ExtendedKalmanUpdater(measurement),
        start_state=[-40.0, 0.0, 10.0, -2.0], n_steps=15, dt=1.0, seed=7,
        model_desc=desc, filter_desc={"type": "extended_kalman"},
    )
    bearings = [s["detection"][0] for s in data["steps"]]
    if not (any(b > 2.5 for b in bearings) and any(b < -2.5 for b in bearings)):
        raise RuntimeError("ekf_bearing_wrap no longer crosses +/-pi; adjust seed or start")
    return data


def ukf_bearing_range():
    transition, measurement, desc = bearing_range_setup()
    return run_filter(
        "ukf_bearing_range", transition, measurement,
        UnscentedKalmanPredictor(transition, **UKF_PARAMS),
        UnscentedKalmanUpdater(measurement, **UKF_PARAMS),
        start_state=[50.0, 1.0, 50.0, 1.0], n_steps=30, dt=1.0, seed=2024,
        model_desc=desc, filter_desc={"type": "unscented_kalman", **UKF_PARAMS},
    )


def kf_ca_multisensor():
    """6D constant acceleration, irregular steps, dropouts, two sensors.

    Exercises what kf_cv_2d does not: per-axis noise levels, a correlated prior,
    zero-length and long (30 s) intervals, steps with no detection (the Go side
    must predict only), and two sensors whose measurement models differ in
    mapping, dimension and a non-diagonal R. Interval lengths are dyadic so the
    float timestamps are exact in both languages.
    """
    q = (0.1, 0.02)
    transition = CombinedLinearGaussianTransitionModel(
        [ConstantAcceleration(q[0]), ConstantAcceleration(q[1])])
    # State order: [x, vx, ax, y, vy, ay]
    sensors = {
        "A": LinearGaussian(ndim_state=6, mapping=(0, 3), noise_covar=np.eye(2) * 4.0),
        "B": LinearGaussian(
            ndim_state=6, mapping=(0, 3, 1, 4),
            noise_covar=np.array([[2.0, 0.5, 0.2, 0.0],
                                  [0.5, 2.0, 0.0, 0.2],
                                  [0.2, 0.0, 0.5, 0.1],
                                  [0.0, 0.2, 0.1, 0.5]])),
    }
    # (interval seconds, sensor or None for a missed detection)
    pattern = [(1, "A"), (0.5, "B"), (0, "A"), (2.5, None), (1, "B"), (1, "A"),
               (30, "A"), (0.125, "B"), (1, None), (1, None), (1, "A"), (0.25, "B")]
    schedule = (pattern * 4)[:40]

    start = [0.0, 1.0, 0.1, 0.0, -1.0, 0.2]
    prior_covar = np.diag([2.0, 1.0, 0.5, 2.0, 1.0, 0.5])
    for i, j in ((0, 1), (3, 4)):  # correlated position/velocity
        prior_covar[i, j] = prior_covar[j, i] = 0.3

    np.random.seed(77)
    truth = GroundTruthState(np.array([start]).T, timestamp=START)
    prior = GaussianState(np.array([start]).T, prior_covar, timestamp=START)
    predictor, updater = KalmanPredictor(transition), KalmanUpdater(sensors["A"])
    steps, t = [], 0.0
    for dt, sensor in schedule:
        t += dt
        ts = START + timedelta(seconds=t)
        truth = GroundTruthState(
            transition.function(truth, noise=True, time_interval=timedelta(seconds=dt)),
            timestamp=ts)
        pred = predictor.predict(prior, timestamp=ts)
        step = {"t": t, "truth": vec(truth.state_vector), "sensor": sensor,
                "detection": None,
                "prediction": {"mean": vec(pred.state_vector), "covar": mat(pred.covar)}}
        if sensor is None:
            post = pred
        else:
            m = sensors[sensor]
            det = Detection(m.function(truth, noise=True), timestamp=ts, measurement_model=m)
            post = updater.update(SingleHypothesis(pred, det))
            step["detection"] = vec(det.state_vector)
        step["posterior"] = {"mean": vec(post.state_vector), "covar": mat(post.covar)}
        steps.append(step)
        prior = post
    return {
        "name": "kf_ca_multisensor",
        "stonesoup_version": stonesoup.__version__,
        "state_order": ["x", "vx", "ax", "y", "vy", "ay"],
        "models": {
            "transition": {"type": "constant_acceleration_2d", "q": list(q)},
            "measurements": {
                k: {"type": "linear_gaussian", "mapping": list(m.mapping),
                    "noise_covar": mat(m.noise_covar)}
                for k, m in sensors.items()},
        },
        "filter": {"type": "kalman"},
        "prior": {"t": 0.0, "mean": start, "covar": mat(prior_covar)},
        "steps": steps,
    }


def straddling_steps(data):
    """Steps where the measured and the predicted bearing lie on opposite sides
    of the +/-pi cut, i.e. where an unwrapped residual would be off by 2*pi.

    A scenario can have detections on both sides of the cut and still never
    produce such a step (ekf_bearing_wrap does not), in which case the filter's
    residual wrapping is untested.
    """
    count = 0
    for step in data["steps"]:
        px, py = step["prediction"]["mean"][0], step["prediction"]["mean"][2]
        if abs(step["detection"][0] - np.arctan2(py, px)) > np.pi:
            count += 1
    return count


def bearing_cut_setup(name, exact, predictor_cls, updater_cls, filter_desc, **filter_kw):
    """Target creeping along the negative x-axis, bearing pinned near +/-pi."""
    transition, measurement, desc = bearing_range_setup(exact)
    data = run_filter(
        name, transition, measurement,
        predictor_cls(transition, **filter_kw), updater_cls(measurement, **filter_kw),
        start_state=[-40.0, 0.3, 0.0, 0.0], n_steps=40, dt=1.0, seed=3,
        model_desc=desc, filter_desc=filter_desc,
    )
    n = straddling_steps(data)
    if n < 6:
        raise RuntimeError(f"{name}: only {n} steps straddle the +/-pi cut; adjust seed or start")
    data["straddling_steps"] = n
    return data


def ekf_bearing_cut_exact():
    """EKF on a track that repeatedly straddles +/-pi (residual must wrap)."""
    return bearing_cut_setup(
        "ekf_bearing_cut_exact", True, ExtendedKalmanPredictor, ExtendedKalmanUpdater,
        {"type": "extended_kalman"})


def ukf_bearing_cut():
    """UKF on a track that repeatedly straddles +/-pi (circular mean and
    residual must wrap; sigma points land on both sides of the cut)."""
    return bearing_cut_setup(
        "ukf_bearing_cut", False, UnscentedKalmanPredictor, UnscentedKalmanUpdater,
        {"type": "unscented_kalman", **UKF_PARAMS}, **UKF_PARAMS)


SCENARIOS = {
    "kf_cv_2d": kf_cv_2d,
    "kf_ca_multisensor": kf_ca_multisensor,
    "ekf_bearing_range": ekf_bearing_range,
    "ekf_bearing_wrap": ekf_bearing_wrap,
    "ekf_bearing_range_exact": lambda: ekf_bearing_range(exact=True),
    "ekf_bearing_wrap_exact": lambda: ekf_bearing_wrap(exact=True),
    "ukf_bearing_range": ukf_bearing_range,
    "ekf_bearing_cut_exact": ekf_bearing_cut_exact,
    "ukf_bearing_cut": ukf_bearing_cut,
}


def main():
    ap = argparse.ArgumentParser(description="Generate Stone Soup reference fixtures.")
    ap.add_argument("--out", default="testdata/fixtures")
    ap.add_argument("--only", choices=sorted(SCENARIOS), action="append")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only or sorted(SCENARIOS):
        data = SCENARIOS[name]()
        path = os.path.join(args.out, f"{name}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        print(f"wrote {path} ({len(data['steps'])} steps)")


if __name__ == "__main__":
    main()
