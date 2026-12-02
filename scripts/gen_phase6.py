#!/usr/bin/env python3
"""Stone Soup reference data for Phase 6 (smoothing, IMM, particle filter).

Sections, each writing one JSON file under --out:

    smoother.json   Stone Soup's KalmanSmoother (and ExtendedKalmanSmoother) on
                    filtered tracks: random linear models, missed detections,
                    steps of different lengths including zero.
    turn.json       Stone Soup's KnownTurnRate: F and Q for random turn rates,
                    noise coefficients and step lengths.
    particle.json   Stone Soup's ParticleUpdater (weights, mean, covariance) on
                    recorded particle clouds, and its SystematicResampler with
                    the random offset pinned.
    imm.json        FilterPy's IMMEstimator (Stone Soup 1.9.1 has no IMM) run on
                    manoeuvring targets, with F and Q from Stone Soup's
                    constant-velocity and known-turn-rate models.

Usage:
    (cd scripts && ../venv/bin/python gen_phase6.py --out ../testdata/phase6)

Output is deterministic for a given Stone Soup version.
"""
import argparse
import json
import os
from datetime import timedelta

import numpy as np
import stonesoup
from filterpy.kalman import IMMEstimator, KalmanFilter
import stonesoup.resampler.particle as ss_resampler
from stonesoup.resampler.particle import SystematicResampler
from stonesoup.types.array import StateVectors
from stonesoup.types.prediction import ParticleStatePrediction
from stonesoup.types.state import ParticleState
from stonesoup.updater.particle import ParticleUpdater
from stonesoup.models.transition.linear import (
    CombinedLinearGaussianTransitionModel,
    ConstantVelocity,
    KnownTurnRate,
)
from stonesoup.smoother.kalman import ExtendedKalmanSmoother, KalmanSmoother
from stonesoup.types.detection import MissedDetection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.prediction import GaussianStatePrediction
from stonesoup.types.update import GaussianStateUpdate

import gen_phase3 as p3  # noqa: E402

SECTIONS = {}


def section(fn):
    SECTIONS[fn.__name__] = fn
    return fn


def _write(out, name, payload):
    payload = {"stonesoup_version": stonesoup.__version__, **payload}
    with open(os.path.join(out, name), "w") as f:
        json.dump(payload, f, separators=(",", ":"))


def _smoother_scenario(idx, rs):
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    axes = [["cv", "ca", "rw"][rs.randint(3)] for _ in range(int(rs.randint(1, 4)))]
    transition, tdesc, ndim = p3.random_transition(rs, axes)
    sensor, sdesc = p3.random_linear_sensor(rs, ndim)
    predictor, updater = p3.KalmanPredictor(transition), p3.KalmanUpdater(sensor)

    # The track starts either with an update from a first detection, as an
    # initiator makes it (Stone Soup then smooths every state), or with the bare
    # prior (Stone Soup leaves the first state alone).
    first_update = bool(rs.rand() < 0.6)
    prior_mean = rs.randn(ndim)
    prior_cov = p3.rand_pd(rs, ndim, float(10 ** rs.uniform(-0.5, 0.8)))
    prior = p3.GaussianState(prior_mean.reshape(-1, 1), prior_cov, timestamp=p3.START)

    truth = prior_mean + rs.randn(ndim) * 0.5
    steps = [(float(rs.choice([0.0, 0.5, 1.0, 1.5, 2.5])) if rs.rand() < 0.85 else 0.0) for _ in range(int(rs.randint(4, 22)))]
    steps[0] = max(steps[0], 0.5) if not first_update else steps[0]

    def measure(state_vec, t):
        z = np.asarray(sensor.function(p3.GaussianState(state_vec.reshape(-1, 1), np.eye(ndim), timestamp=t), noise=True), dtype=float)
        return p3.Detection(z.reshape(-1, 1), timestamp=t, measurement_model=sensor)

    states = []
    if first_update:
        pred0 = GaussianStatePrediction(prior.state_vector, prior.covar, timestamp=p3.START, transition_model=transition)
        h0 = SingleHypothesis(pred0, measure(truth, p3.START))
        states.append(updater.update(h0))
    else:
        states.append(prior)

    t = 0.0
    for dt in steps:
        t += dt
        stamp = p3.stamp(t)
        truth = np.asarray(transition.function(p3.GaussianState(truth.reshape(-1, 1), np.eye(ndim), timestamp=p3.START),
                                               noise=True, time_interval=timedelta(seconds=dt)), dtype=float).ravel()
        pred = predictor.predict(states[-1], timestamp=stamp)
        if rs.rand() < 0.3:
            states.append(pred)                       # missed detection: coast
        else:
            states.append(updater.update(SingleHypothesis(pred, measure(truth, stamp))))

    # Stone Soup's smoother mishandles missed detections when they are stored,
    # as usual, as prediction-only states: for a state followed by one it keeps
    # the *smoothed prediction* as the "prediction" of the next iteration, so the
    # correction is zero and the state before the gap is left unsmoothed. The
    # same track with each missed detection stored as an update that carries a
    # MissedDetection hypothesis has the same numbers and is smoothed correctly,
    # so that is recorded too, as the reference for full agreement.
    coasts = [i for i, s in enumerate(states) if i > 0 and not isinstance(s, GaussianStateUpdate)]
    patched = list(states)
    for i in coasts:
        s = states[i]
        patched[i] = GaussianStateUpdate(s.state_vector, s.covar, timestamp=s.timestamp,
                                         hypothesis=SingleHypothesis(s, MissedDetection(timestamp=s.timestamp)))

    def run(cls, sts):
        smoothed = cls(transition).smooth(p3.Track(sts))
        return [{"mean": p3.flat(s.state_vector), "covar": np.asarray(s.covar, dtype=float).tolist()}
                for s in smoothed.states]

    out = {"kalman": run(KalmanSmoother, states), "kalman_missed_as_update": run(KalmanSmoother, patched),
           "extended_missed_as_update": run(ExtendedKalmanSmoother, patched)}
    return {
        "name": f"smoother_{idx:03d}", "ndim": ndim, "transition": tdesc, "sensor": sdesc,
        "first_is_prior": not first_update, "has_coast": bool(coasts),
        "filtered": [{"t": (s.timestamp - p3.START).total_seconds(), "mean": p3.flat(s.state_vector),
                      "covar": np.asarray(s.covar, dtype=float).tolist(),
                      "update": isinstance(s, GaussianStateUpdate)} for s in states],
        "smoothed": out["kalman"], "smoothed_missed_as_update": out["kalman_missed_as_update"],
        "smoothed_extended_missed_as_update": out["extended_missed_as_update"],
    }


@section
def smoother(out, n=150):
    scenarios = [_smoother_scenario(i, np.random.RandomState(29_000_000 + i)) for i in range(n)]
    steps = sum(len(s["filtered"]) for s in scenarios)
    _write(out, "smoother.json", {"scenarios": scenarios})
    print(f"smoother.json: {n} scenarios, {steps} states")


@section
def turn(out, n=400):
    rs = np.random.RandomState(31_000_000)
    cases = []
    for _ in range(n):
        mag = float(10 ** rs.uniform(-4, 0.3))          # |omega| from 1e-4 to 2 rad/s
        omega = float(mag * rs.choice([-1, 1]))
        qx, qy = float(10 ** rs.uniform(-3, 0)), float(10 ** rs.uniform(-3, 0))
        dt = float(rs.choice([0.0, 0.1, 0.5, 1.0, 2.5, 7.0]))
        m = KnownTurnRate((qx, qy), omega)
        td = timedelta(seconds=dt)
        cases.append({"omega": omega, "qx": qx, "qy": qy, "dt": dt,
                      "f": np.asarray(m.matrix(time_interval=td), dtype=float).tolist(),
                      "q": np.asarray(m.covar(time_interval=td), dtype=float).tolist()})
    _write(out, "turn.json", {"cases": cases})
    print(f"turn.json: {n} cases")


def _imm_model(spec):
    if spec["type"] == "cv":
        return CombinedLinearGaussianTransitionModel([ConstantVelocity(spec["qx"]), ConstantVelocity(spec["qy"])])
    return KnownTurnRate((spec["qx"], spec["qy"]), spec["omega"])


def _imm_scenario(idx, rs):
    # Stone Soup draws process noise from numpy's global generator, so it must be
    # seeded too or the output differs from run to run.
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    # Mode set: constant velocity plus one or two turns (and sometimes a second,
    # noisier constant-velocity mode).
    specs = [{"type": "cv", "qx": float(10 ** rs.uniform(-3, -1)), "qy": float(10 ** rs.uniform(-3, -1))}]
    w = float(rs.uniform(0.05, 0.4))
    kinds = [("turn", w), ("turn", -w)]
    if rs.rand() < 0.5:
        kinds = kinds[:1]
    for _, om in kinds:
        specs.append({"type": "turn", "qx": float(10 ** rs.uniform(-2, -0.5)), "qy": float(10 ** rs.uniform(-2, -0.5)), "omega": om})
    if rs.rand() < 0.3:
        specs.append({"type": "cv", "qx": float(10 ** rs.uniform(-0.5, 0.5)), "qy": float(10 ** rs.uniform(-0.5, 0.5))})
    m = len(specs)
    models = [_imm_model(sp) for sp in specs]

    # Markov chain: sticky, with the rest spread at random.
    switching = np.zeros((m, m))
    for i in range(m):
        stay = float(rs.uniform(0.85, 0.98))
        rest = rs.dirichlet(np.ones(m - 1)) * (1 - stay) if m > 1 else np.array([])
        switching[i] = np.insert(rest, i, stay) if m > 1 else np.array([1.0])
    mu0 = rs.dirichlet(np.ones(m) * 2)

    # Truth: segments of straight flight and turns, observed through a position sensor.
    noise_sd = float(rs.uniform(0.8, 3.0))
    r = np.eye(2) * noise_sd ** 2
    h = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    x = np.array([0.0, rs.uniform(1, 4), 0.0, rs.uniform(-2, 2)])
    prior_mean = x + rs.randn(4) * np.array([1.0, 0.3, 1.0, 0.3])
    p0 = np.diag([4.0, 1.0, 4.0, 1.0])
    steps = []
    for _ in range(int(rs.randint(2, 5))):
        seg_model = models[int(rs.randint(m))]
        for _ in range(int(rs.randint(5, 12))):
            dt = float(rs.choice([0.5, 1.0, 2.0]))
            x = np.asarray(seg_model.function(p3.GaussianState(x.reshape(-1, 1), np.eye(4), timestamp=p3.START),
                                              noise=True, time_interval=timedelta(seconds=dt)), dtype=float).ravel()
            z = h @ x + rs.randn(2) * noise_sd
            steps.append({"dt": dt, "z": z.tolist()})

    filters = []
    for _ in range(m):
        kf = KalmanFilter(dim_x=4, dim_z=2)
        kf.x, kf.P, kf.H, kf.R = prior_mean.copy(), p0.copy(), h.copy(), r.copy()
        filters.append(kf)
    imm = IMMEstimator(filters, mu0.copy(), switching.copy())

    expected = []
    for st in steps:
        td = timedelta(seconds=st["dt"])
        for kf, mdl in zip(filters, models):
            kf.F = np.asarray(mdl.matrix(time_interval=td), dtype=float)
            kf.Q = np.asarray(mdl.covar(time_interval=td), dtype=float)
        imm.predict()
        prior = [{"mean": kf.x.tolist(), "covar": kf.P.tolist()} for kf in filters]
        cbar = imm.cbar.tolist()
        imm.update(np.array(st["z"]))
        expected.append({
            "predicted": prior, "predicted_probs": cbar,
            "posterior": [{"mean": kf.x.tolist(), "covar": kf.P.tolist()} for kf in filters],
            "likelihood": imm.likelihood.tolist(), "probs": imm.mu.tolist(),
            "combined": {"mean": imm.x.tolist(), "covar": imm.P.tolist()},
        })
    return {"name": f"imm_{idx:03d}", "modes": specs, "switching": switching.tolist(), "mu0": mu0.tolist(),
            "noise_sd": noise_sd, "prior": {"mean": prior_mean.tolist(), "covar": p0.tolist()},
            "steps": steps, "expected": expected}


@section
def imm(out, n=60):
    scenarios = [_imm_scenario(i, np.random.RandomState(33_000_000 + i)) for i in range(n)]
    _write(out, "imm.json", {"filterpy_version": __import__("filterpy").__version__, "scenarios": scenarios})
    print(f"imm.json: {n} scenarios, {sum(len(s['steps']) for s in scenarios)} steps")


def _particle_update_scenario(idx, rs):
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    nonlinear = idx % 2 == 1
    n = int(rs.choice([20, 60, 200]))
    ndim = 4
    if nonlinear:
        sensor, sdesc, pos = p3.bearing_sensor(rs, ndim, (0, 2), exact=False)
        centre = pos + np.array([rs.uniform(80, 200), rs.uniform(-60, 60)])  # east of the sensor: bearings far from ±pi
        spread = np.array([6.0, 1.0, 6.0, 1.0])
    else:
        sensor, sdesc = p3.random_linear_sensor(rs, ndim)
        centre, spread = np.zeros(2), np.array([4.0, 1.0, 4.0, 1.0])
    base = np.array([centre[0], 0.0, centre[1], 0.0])
    particles = base[:, None] + rs.randn(ndim, n) * spread[:, None]
    # Weights from a broad range, including some that are nearly zero.
    log_w = rs.randn(n) * float(rs.choice([0.3, 1.5, 4.0]))
    log_w -= np.log(np.sum(np.exp(log_w)))
    truth = particles[:, int(rs.randint(n))]
    z = np.asarray(sensor.function(ParticleState(StateVectors(truth.reshape(-1, 1)), log_weight=np.zeros(1)), noise=True), dtype=float)
    det = p3.Detection(z.reshape(-1, 1), timestamp=p3.START, measurement_model=sensor)
    pred = ParticleStatePrediction(StateVectors(particles), log_weight=log_w, timestamp=p3.START)
    post = ParticleUpdater(measurement_model=sensor).update(SingleHypothesis(pred, det))
    mean = np.asarray(post.mean, dtype=float).ravel()
    return {"name": f"particle_update_{idx:03d}", "ndim": ndim, "sensor": sdesc, "nonlinear": nonlinear,
            "particles": particles.T.tolist(), "log_weights": log_w.tolist(), "z": z.ravel().tolist(),
            "posterior_log_weights": np.asarray(post.log_weight, dtype=float).tolist(),
            "mean": mean.tolist(), "covar": np.asarray(post.covar, dtype=float).tolist(),
            "ess": float(1 / np.sum(np.exp(2 * np.asarray(post.log_weight, dtype=float))))}


def _systematic_scenario(idx, rs):
    n = int(rs.choice([5, 17, 64, 300]))
    kind = idx % 4
    if kind == 0:
        log_w = rs.randn(n) * 2.0
    elif kind == 1:
        log_w = np.zeros(n)                         # all equal: tie-breaking decides the order
    elif kind == 2:
        log_w = rs.randn(n) * 2.0
        log_w[rs.choice(n, size=max(1, n // 4), replace=False)] = -np.inf   # impossible particles
    else:
        log_w = np.round(rs.randn(n) * 2.0)         # many exact ties
    finite = np.isfinite(log_w)
    log_w[finite] -= np.log(np.sum(np.exp(log_w[finite])))
    u = float(rs.uniform(0, 1.0 / n))
    state = ParticleState(StateVectors(np.vstack([np.arange(n, dtype=float), np.zeros(n)])), log_weight=log_w, timestamp=p3.START)
    real_uniform = np.random.uniform
    np.random.uniform = lambda lo, hi: u
    try:
        out = SystematicResampler().resample(state)
    finally:
        np.random.uniform = real_uniform
    idx_out = [int(v) for v in np.asarray(out.state_vector, dtype=float)[0]]
    return {"name": f"systematic_{idx:03d}", "weights": np.exp(log_w).tolist(), "u": u, "indices": idx_out}


@section
def particle(out, n_update=120, n_resample=300):
    updates = [_particle_update_scenario(i, np.random.RandomState(35_000_000 + i)) for i in range(n_update)]
    resamples = [_systematic_scenario(i, np.random.RandomState(37_000_000 + i)) for i in range(n_resample)]
    _write(out, "particle.json", {"updates": updates, "resamples": resamples})
    print(f"particle.json: {n_update} weight updates, {n_resample} systematic resamplings")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="../testdata/phase6")
    ap.add_argument("--only", choices=sorted(SECTIONS), action="append")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only or sorted(SECTIONS):
        SECTIONS[name](args.out)


if __name__ == "__main__":
    main()
