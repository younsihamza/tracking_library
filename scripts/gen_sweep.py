#!/usr/bin/env python3
"""Randomised differential sweep: Stone Soup vs the Go filters.

gen_fixtures.py records a handful of hand-picked scenarios. This script
generates many random ones, so that agreement does not hinge on a few lucky
configurations. Every scenario draws random transition models (constant
velocity / constant acceleration / random walk per axis, random noise levels),
a random correlated prior, random measurement models (random state subsets,
random correlated R, or a bearing-range sensor at a random position), a random
time-step pattern (including zero-length steps and long gaps), missed
detections, and several sensors per scenario. Filters under test: Kalman,
extended Kalman (exact Jacobian, and Stone Soup's stock numerical one), and
unscented Kalman with random alpha/beta/kappa.

For every step it records the posterior and, on update steps, Stone Soup's
measurement prediction (z_hat, innovation covariance S, cross covariance Pxz),
because gating and association later depend on S.

Two further things make the comparison meaningful rather than merely close:

* Stone Soup's default covariance update is the short form P - K S K^T, which
  loses precision on ill-conditioned problems (errors up to ~1e-6 were seen).
  The Go library uses the Joseph form. The "*_joseph" kinds run Stone Soup with
  use_joseph_cov=True, i.e. the same algorithm, so any difference there is
  rounding only; the default-form kinds are kept as well.
* For the linear scenarios a 60-digit mpmath reference of the exact answer is
  stored ("ref_*"), so the Go filters can be held to the truth as well as to
  Stone Soup. (An unscented filter is exact on linear models, so the same
  reference serves ukf_linear.)

Usage:
    python scripts/gen_sweep.py --out testdata/sweep
Output is deterministic for a given Stone Soup version.
"""
import argparse
import json
import os
from datetime import datetime, timedelta

import numpy as np
import mpmath as mp
import stonesoup
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.measurement.nonlinear import CartesianToBearingRange
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantAcceleration,
    ConstantVelocity,
    RandomWalk,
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

from gen_fixtures import ExactJacobianBearingRange

START = datetime(2026, 1, 1)
# Dyadic intervals keep float timestamps exact in both languages.
DTS = [0.0, 0.125, 0.25, 0.5, 1.0, 1.0, 1.0, 2.5, 10.0, 30.0]
AXIS = {"cv": (ConstantVelocity, 2), "ca": (ConstantAcceleration, 3), "rw": (RandomWalk, 1)}
# kind -> scenario family, count, filter, Jacobian (EKF), Joseph form, exact reference.
# Kinds of one family share their random scenarios and differ only in the filter
# configuration.
KINDS = {
    "kf":                {"family": "kf", "n": 40, "filter": "kalman", "joseph": False, "ref": True},
    "kf_joseph":         {"family": "kf", "n": 40, "filter": "kalman", "joseph": True, "ref": False},
    "ekf_linear":        {"family": "ekf_linear", "n": 15, "filter": "extended_kalman", "joseph": False, "ref": True},
    "ekf_linear_joseph": {"family": "ekf_linear", "n": 15, "filter": "extended_kalman", "joseph": True, "ref": False},
    "ukf_linear":        {"family": "ukf_linear", "n": 30, "filter": "unscented_kalman", "joseph": False, "ref": True},
    "ekf_bearing_exact": {"family": "ekf_bearing", "n": 40, "filter": "extended_kalman", "joseph": True, "ref": False,
                          "jacobian": "analytic"},
    "ekf_bearing_stock": {"family": "ekf_bearing", "n": 40, "filter": "extended_kalman", "joseph": False, "ref": False,
                          "jacobian": "stonesoup_finite_difference"},
    "ukf_bearing":       {"family": "ukf_bearing", "n": 40, "filter": "unscented_kalman", "joseph": False, "ref": False},
}
FAMILIES = ["kf", "ekf_linear", "ukf_linear", "ekf_bearing", "ukf_bearing"]


def blocks_mp(comps, dt):
    """Exact (60-digit) F and Q of the combined transition model."""
    dt = mp.mpf(dt)
    n = sum(AXIS[c["type"]][1] for c in comps)
    F, Q, o = mp.eye(n), mp.zeros(n, n), 0
    for c in comps:
        q = mp.mpf(c["q"])
        if c["type"] == "cv":
            F[o, o + 1] = dt
            Qb = [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]
        elif c["type"] == "ca":
            F[o, o + 1], F[o, o + 2], F[o + 1, o + 2] = dt, dt**2 / 2, dt
            Qb = [[dt**5 / 20, dt**4 / 8, dt**3 / 6], [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                  [dt**3 / 6, dt**2 / 2, dt]]
        else:
            Qb = [[dt]]
        for i, row in enumerate(Qb):
            for j, v in enumerate(row):
                Q[o + i, o + j] = q * v
        o += len(Qb)
    return F, Q


def exact_reference(tdesc, sdesc, ndim, prior_mean, prior_covar, schedule_and_dets):
    """The exact Kalman posterior chain, computed with 60 digits."""
    mp.mp.dps = 60
    x, P, t = mp.matrix(list(prior_mean)), mp.matrix(np.asarray(prior_covar).tolist()), mp.mpf(0)
    out = []
    for step_t, sensor, det in schedule_and_dets:
        F, Q = blocks_mp(tdesc, mp.mpf(step_t) - t)
        t = mp.mpf(step_t)
        x, P = F * x, F * P * F.T + Q
        if det is not None:
            sd = sdesc[sensor]
            H = mp.zeros(len(sd["mapping"]), ndim)
            for i, idx in enumerate(sd["mapping"]):
                H[i, idx] = 1
            S = H * P * H.T + mp.matrix(sd["noise_covar"])
            K = P * H.T * mp.inverse(S)
            x = x + K * (mp.matrix(det) - H * x)
            P = P - K * S * K.T
        P = (P + P.T) / 2
        out.append(([float(v) for v in x],
                    [float(P[i, j]) for i in range(ndim) for j in range(i, ndim)]))
    return out


def flat(a):
    return np.asarray(a, dtype=float).ravel().tolist()


def upper(m):
    m = np.asarray(m, dtype=float)
    return [float(m[i, j]) for i in range(m.shape[0]) for j in range(i, m.shape[1])]


def rand_pd(rs, n, scale):
    a = rs.randn(n, n)
    return scale * (a @ a.T + 0.5 * np.eye(n))


def random_transition(rs, axes):
    comps, desc, dim = [], [], 0
    for kind in axes:
        cls, d = AXIS[kind]
        q = float(10 ** rs.uniform(-3, 0))
        comps.append(cls(q))
        desc.append({"type": kind, "q": q})
        dim += d
    return CombinedLinearGaussianTransitionModel(comps), desc, dim


def random_linear_sensor(rs, ndim):
    m = int(rs.randint(1, min(ndim, 4) + 1))
    mapping = tuple(int(i) for i in rs.permutation(ndim)[:m])
    noise = rand_pd(rs, m, float(10 ** rs.uniform(-1, 0.7)))
    model = LinearGaussian(ndim_state=ndim, mapping=mapping, noise_covar=noise)
    return model, {"type": "linear_gaussian", "mapping": list(mapping), "noise_covar": noise.tolist()}


def random_schedule(rs, n_steps, sensors):
    sched, t = [], 0.0
    names = sorted(sensors)
    for _ in range(n_steps):
        t += float(DTS[rs.randint(len(DTS))])
        missed = rs.rand() < 0.25
        sched.append((t, None if missed else names[rs.randint(len(names))]))
    return sched


def build_scenario(kind, idx):
    """Return a scenario dict, retrying until it is well-posed."""
    spec = KINDS[kind]
    for attempt in range(20):
        rs = np.random.RandomState(100_000 * (FAMILIES.index(spec["family"]) + 1) + 100 * idx + attempt)
        try:
            data = _build(kind, spec, idx, rs, seed=int(rs.randint(1, 2**31 - 1)))
        except _Retry:
            continue
        return data
    raise RuntimeError(f"could not build {kind} #{idx}")


class _Retry(Exception):
    pass


def _build(kind, spec, idx, rs, seed):
    bearing = spec["family"].endswith("bearing")
    if bearing:
        axes = [["cv", "ca", "rw"][rs.randint(3)] for _ in range(2)]
        if rs.rand() < 0.2:
            axes.append("rw")  # an extra, unmeasured state component
    else:
        axes = [["cv", "ca", "rw"][rs.randint(3)] for _ in range(int(rs.randint(1, 4)))]
    transition, tdesc, ndim = random_transition(rs, axes)

    if bearing:
        # Positions: axis 0 at index 0, axis 1 right after axis 0's block.
        ix, iy = 0, AXIS[axes[0]][1]
        sensor_pos = rs.uniform(-50, 50, 2)
        sd = np.radians(rs.uniform(0.2, 2.0))
        noise = np.diag([sd**2, rs.uniform(0.5, 5.0) ** 2])
        cls = ExactJacobianBearingRange if spec.get("jacobian") == "analytic" else CartesianToBearingRange
        model = cls(ndim_state=ndim, mapping=(ix, iy), noise_covar=noise,
                    translation_offset=sensor_pos.reshape(2, 1))
        sensors = {"A": model}
        sdesc = {"A": {"type": "bearing_range", "mapping": [ix, iy],
                       "translation_offset": sensor_pos.tolist(), "noise_covar": noise.tolist()}}
        r0 = rs.uniform(80, 400)
        th = np.pi - rs.uniform(-0.03, 0.03) if rs.rand() < 0.4 else rs.uniform(-np.pi, np.pi)
        start = np.zeros(ndim)
        start[ix], start[iy] = sensor_pos[0] + r0 * np.cos(th), sensor_pos[1] + r0 * np.sin(th)
        off = 0
        for kind_ax in axes:
            if kind_ax in ("cv", "ca"):
                start[off + 1] = rs.uniform(-2, 2)
            off += AXIS[kind_ax][1]
        # Keep every transition noise level modest so the target stays away
        # from the sensor (the bearing-range Jacobian is singular there).
        for c in tdesc:
            c["q"] = min(c["q"], 0.05)
        transition = CombinedLinearGaussianTransitionModel(
            [AXIS[a][0](c["q"]) for a, c in zip(axes, tdesc)])
        prior_covar = np.diag(rs.uniform(0.3, 3.0, ndim))
    else:
        sensors, sdesc = {}, {}
        for name in ("A", "B")[: int(rs.randint(1, 3))]:
            sensors[name], sdesc[name] = random_linear_sensor(rs, ndim)
        start = rs.uniform(-5, 5, ndim)
        prior_covar = rand_pd(rs, ndim, float(10 ** rs.uniform(-1, 0.7)))

    filt = {"type": spec["filter"], "joseph": spec["joseph"]}
    if spec.get("jacobian"):
        filt["jacobian"] = spec["jacobian"]
    if spec["filter"] == "unscented_kalman":
        alpha = float(rs.choice([0.3, 0.5, 1.0]))
        use_default_kappa = bool(rs.rand() < 0.3)
        kappa = float(3 - ndim) if use_default_kappa else float(rs.choice([0.0, 1.0, 3 - ndim, 0.5]))
        if alpha * alpha * (ndim + kappa) <= 0:
            raise _Retry()
        filt.update(alpha=alpha, beta=2.0, kappa=kappa, stonesoup_kappa_default=use_default_kappa)
        kw = {"alpha": alpha, "beta": 2.0, "kappa": None if use_default_kappa else kappa}
        predictor = UnscentedKalmanPredictor(transition, **kw)
        updater = UnscentedKalmanUpdater(sensors["A"], **kw)
    elif spec["filter"] == "extended_kalman":
        predictor = ExtendedKalmanPredictor(transition)
        updater = ExtendedKalmanUpdater(sensors["A"], use_joseph_cov=spec["joseph"])
    else:
        predictor = KalmanPredictor(transition)
        updater = KalmanUpdater(sensors["A"], use_joseph_cov=spec["joseph"])

    sched = random_schedule(rs, int(rs.randint(12, 21)), sensors)
    np.random.seed(seed)
    truth = GroundTruthState(start.reshape(-1, 1), timestamp=START)
    prior = GaussianState(start.reshape(-1, 1), prior_covar, timestamp=START)
    steps, t_prev = [], 0.0
    for t, name in sched:
        ts = START + timedelta(seconds=t)
        truth = GroundTruthState(
            transition.function(truth, noise=True, time_interval=timedelta(seconds=t - t_prev)),
            timestamp=ts)
        t_prev = t
        pred = predictor.predict(prior, timestamp=ts)
        step = {"t": t, "sensor": name, "detection": None}
        if name is None:
            post = pred
        else:
            m = sensors[name]
            det = Detection(m.function(truth, noise=True), timestamp=ts, measurement_model=m)
            hyp = SingleHypothesis(pred, det)
            post = updater.update(hyp)
            mp = hyp.measurement_prediction
            step["detection"] = flat(det.state_vector)
            step["zpred"] = flat(mp.state_vector)
            step["S"] = upper(mp.covar)
            step["Pxz"] = np.asarray(mp.cross_covar, dtype=float).tolist()
            if bearing and np.hypot(*(np.asarray(truth.state_vector, dtype=float).ravel()[[ix, iy]]
                                      - sensor_pos)) < 30:
                raise _Retry()  # target wandered onto the sensor
        mean, cov = flat(post.state_vector), np.asarray(post.covar, dtype=float)
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))):
            raise _Retry()
        step["mean"], step["covar"] = mean, upper(cov)
        steps.append(step)
        prior = post
    if spec["ref"]:
        ref = exact_reference(tdesc, sdesc, ndim, start, prior_covar,
                              [(st["t"], st["sensor"], st["detection"]) for st in steps])
        for st, (rm, rc) in zip(steps, ref):
            st["ref_mean"], st["ref_covar"] = rm, rc
    return {
        "name": f"{kind}_{idx:03d}", "kind": kind, "filter": filt,
        "transition": tdesc, "sensors": sdesc, "ndim": ndim,
        "prior": {"mean": flat(start), "covar": np.asarray(prior_covar).tolist()},
        "steps": steps,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="testdata/sweep")
    ap.add_argument("--only", choices=sorted(KINDS), action="append")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for kind in args.only or sorted(KINDS):
        scenarios = [build_scenario(kind, i) for i in range(KINDS[kind]["n"])]
        n_missed = sum(s["detection"] is None for sc in scenarios for s in sc["steps"])
        n_steps = sum(len(sc["steps"]) for sc in scenarios)
        with open(os.path.join(args.out, f"{kind}.json"), "w") as f:
            json.dump({"stonesoup_version": stonesoup.__version__, "kind": kind,
                       "scenarios": scenarios}, f, separators=(",", ":"))
        print(f"wrote {args.out}/{kind}.json: {len(scenarios)} scenarios, {n_steps} steps "
              f"({n_missed} missed detections)")


if __name__ == "__main__":
    main()
