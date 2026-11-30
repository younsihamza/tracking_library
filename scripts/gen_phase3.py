#!/usr/bin/env python3
"""Stone Soup reference data for Phase 3 (association, lifecycle, tracker).

Like gen_sweep.py this generates many randomised scenarios, so agreement does
not hinge on a few lucky ones. Each section writes one JSON file under --out:

    association.json   hypotheses and nearest-neighbour choices
    deleters.json      deletion decisions for scripted tracks
    initiators.json    tracks created from detections
    tracker.json       a recorded detection stream and the tracks Stone Soup
                       forms from it, step by step

Usage:
    python scripts/gen_phase3.py --out testdata/phase3
    python scripts/gen_phase3.py --out testdata/phase3 --only association

Output is deterministic for a given Stone Soup version.
"""
import argparse
import json
import math
import os
from datetime import datetime, timedelta

import numpy as np
import stonesoup
from stonesoup.dataassociator.neighbour import GNNWith2DAssignment, NearestNeighbour
from stonesoup.dataassociator.probability import JPDA, PDA
from stonesoup.hypothesiser.probability import PDAHypothesiser
from stonesoup.deleter.error import CovarianceBasedDeleter
from stonesoup.deleter.time import UpdateTimeDeleter, UpdateTimeStepsDeleter
from stonesoup.hypothesiser.distance import DistanceHypothesiser
from stonesoup.initiator.simple import (
    MultiMeasurementInitiator,
    SimpleMeasurementInitiator,
    SinglePointInitiator,
)
from stonesoup.measures import Euclidean, Mahalanobis, SquaredMahalanobis
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.models.measurement.nonlinear import CartesianToBearingRange
from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel
from stonesoup.predictor.kalman import (
    ExtendedKalmanPredictor,
    KalmanPredictor,
    UnscentedKalmanPredictor,
)
from stonesoup.types.detection import Detection
from stonesoup.types.hypothesis import SingleHypothesis
from stonesoup.types.prediction import GaussianStatePrediction
from stonesoup.types.state import GaussianState
from stonesoup.types.track import Track
from stonesoup.tracker.simple import (
    MultiTargetMixtureTracker,
    MultiTargetTracker,
    SingleTargetMixtureTracker,
    SingleTargetTracker,
)
from stonesoup.types.update import GaussianStateUpdate
from stonesoup.updater.kalman import (
    ExtendedKalmanUpdater,
    KalmanUpdater,
    UnscentedKalmanUpdater,
)

from gen_fixtures import ExactJacobianBearingRange
from gen_sweep import AXIS, flat, rand_pd, random_linear_sensor, random_transition

START = datetime(2026, 1, 1)
MEASURES = {"mahalanobis": Mahalanobis, "squared_mahalanobis": SquaredMahalanobis, "euclidean": Euclidean}


def stamp(seconds):
    return START + timedelta(seconds=seconds)


def number_or_null(x):
    """JSON has no Infinity; infinity is written as null."""
    return None if (x is None or math.isinf(x)) else float(x)


def bearing_sensor(rs, ndim, mapping, exact=True):
    pos = rs.uniform(-50, 50, 2)
    sd = np.radians(rs.uniform(0.2, 2.0))
    noise = np.diag([sd**2, rs.uniform(0.5, 5.0) ** 2])
    cls = ExactJacobianBearingRange if exact else CartesianToBearingRange
    model = cls(ndim_state=ndim, mapping=tuple(mapping), noise_covar=noise,
                translation_offset=pos.reshape(2, 1))
    desc = {"type": "bearing_range", "mapping": list(mapping), "translation_offset": pos.tolist(),
            "noise_covar": noise.tolist()}
    return model, desc, pos


# --------------------------------------------------------------------------
# association
# --------------------------------------------------------------------------
class _Retry(Exception):
    pass


def association_scenario(idx):
    for attempt in range(30):
        rs = np.random.RandomState(7_000_000 + 100 * idx + attempt)
        try:
            return _association(idx, rs)
        except _Retry:
            continue
    raise RuntimeError(f"association scenario {idx}")


def _association(idx, rs):
    # Stone Soup draws measurement noise from numpy's global generator, so it
    # must be seeded too or the output differs from run to run.
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    family = ["kalman", "extended", "unscented"][idx % 3]
    nonlinear = family != "kalman"
    if nonlinear:
        axes = [["cv", "ca", "rw"][rs.randint(3)] for _ in range(2)]
    else:
        axes = [["cv", "ca", "rw"][rs.randint(3)] for _ in range(int(rs.randint(1, 4)))]
    transition, tdesc, ndim = random_transition(rs, axes)
    if nonlinear:
        for c in tdesc:
            c["q"] = min(c["q"], 0.05)
        transition = CombinedLinearGaussianTransitionModel([AXIS[a][0](c["q"]) for a, c in zip(axes, tdesc)])
        ix, iy = 0, AXIS[axes[0]][1]
        sensors, sdesc, positions = {}, {}, {}
        for name in ("A", "B")[: int(rs.randint(1, 3))]:
            sensors[name], sdesc[name], positions[name] = bearing_sensor(rs, ndim, (ix, iy))
    else:
        sensors, sdesc = {}, {}
        for name in ("A", "B")[: int(rs.randint(1, 3))]:
            sensors[name], sdesc[name] = random_linear_sensor(rs, ndim)

    filt = {"type": family}
    if family == "unscented":
        alpha = float(rs.choice([0.5, 1.0]))
        kappa = float(rs.choice([0.0, 3 - ndim]))
        if alpha * alpha * (ndim + kappa) <= 0:
            raise _Retry()
        filt.update(alpha=alpha, beta=2.0, kappa=kappa)
        predictor = UnscentedKalmanPredictor(transition, alpha=alpha, beta=2.0, kappa=kappa)
        updater = UnscentedKalmanUpdater(sensors["A"], alpha=alpha, beta=2.0, kappa=kappa)
    elif family == "extended":
        predictor, updater = ExtendedKalmanPredictor(transition), ExtendedKalmanUpdater(sensors["A"])
    else:
        predictor, updater = KalmanPredictor(transition), KalmanUpdater(sensors["A"])

    # Tracks: states at t=0.
    n_tracks = int(rs.randint(1, 6))
    tracks, tdescs = [], []
    for _ in range(n_tracks):
        mean = np.zeros(ndim)
        if nonlinear:
            r0, th = rs.uniform(80, 400), rs.uniform(-np.pi, np.pi)
            if rs.rand() < 0.3:
                th = np.pi - rs.uniform(-0.03, 0.03)
            mean[ix], mean[iy] = r0 * np.cos(th), r0 * np.sin(th)
            for kind, off in zip(axes, np.cumsum([0] + [AXIS[a][1] for a in axes])):
                if kind in ("cv", "ca"):
                    mean[off + 1] = rs.uniform(-2, 2)
            covar = np.diag(rs.uniform(0.3, 3.0, ndim))
        else:
            mean = rs.uniform(-20, 20, ndim)
            covar = rand_pd(rs, ndim, float(10 ** rs.uniform(-1, 0.5)))
        tracks.append(Track([GaussianState(mean.reshape(-1, 1), covar, timestamp=START)]))
        tdescs.append({"mean": mean.tolist(), "covar": covar.tolist()})

    scan_t = float(rs.choice([0.0, 0.5, 1.0, 2.5]))
    times = [scan_t] if rs.rand() < 0.7 else [scan_t, scan_t + float(rs.choice([0.25, 1.0]))]

    # Detections: some generated from a track's state (so they gate in), some clutter.
    dets, ddescs = [], []
    names = sorted(sensors)
    for _ in range(int(rs.randint(0, 9))):
        name, t = names[rs.randint(len(names))], float(times[rs.randint(len(times))])
        m = sensors[name]
        if rs.rand() < 0.7:
            tr = tracks[rs.randint(len(tracks))]
            sv = np.asarray(tr.state_vector, dtype=float).ravel() + rs.randn(ndim) * 0.5
            z = np.asarray(m.function(GaussianState(sv.reshape(-1, 1), np.eye(ndim), timestamp=START), noise=True)).ravel()
        elif nonlinear:
            z = np.array([rs.uniform(-np.pi, np.pi), rs.uniform(10, 500)])
        else:
            z = rs.uniform(-30, 30, len(m.mapping))
        dets.append(Detection(np.asarray(z, dtype=float).reshape(-1, 1), timestamp=stamp(t), measurement_model=m))
        ddescs.append({"z": [float(v) for v in z], "t": t, "sensor": name})

    measure_name = ["mahalanobis", "squared_mahalanobis", "euclidean"][rs.randint(3)]
    if measure_name == "euclidean" and nonlinear:
        measure_name = "mahalanobis"  # Stone Soup's Euclidean does not wrap bearings
    missed = float("inf") if rs.rand() < 0.35 else float(rs.choice([1.0, 3.0, 6.0, 12.0, 30.0]))
    include_all = bool(rs.rand() < 0.2)

    hypothesiser = DistanceHypothesiser(predictor, updater, MEASURES[measure_name](),
                                        missed_distance=missed, include_all=include_all)
    scan = stamp(scan_t)
    index_of = {id(d): i for i, d in enumerate(dets)}

    def describe(h):
        return {"det": -1 if not h else index_of[id(h.measurement)], "distance": number_or_null(float(h.distance))}

    hyps = []
    for tr in tracks:
        mh = hypothesiser.hypothesise(tr, list(dets), scan)
        hyps.append([describe(h) for h in mh])
    assoc = NearestNeighbour(hypothesiser).associate(list(tracks), list(dets), scan)
    chosen = [describe(assoc[tr]) for tr in tracks]
    # Global nearest neighbour on the same problem. Stone Soup raises when no
    # assignment avoids the forbidden pairs (an infinite missed distance with
    # more tracks than detections); that is recorded as null.
    try:
        gassoc = GNNWith2DAssignment(hypothesiser).associate(list(tracks), list(dets), scan)
        gnn_chosen = [describe(gassoc[tr]) for tr in tracks]
    except RuntimeError:
        gnn_chosen = None
    for per_track in hyps:
        if any(h["distance"] is None and h["det"] != -1 for h in per_track):
            raise _Retry()

    return {
        "name": f"association_{idx:03d}", "filter": filt, "ndim": ndim, "transition": tdesc,
        "sensors": sdesc, "measure": measure_name, "missed_distance": number_or_null(missed),
        "include_all": include_all, "scan_time": scan_t, "tracks": tdescs, "detections": ddescs,
        "hypotheses": hyps, "association": chosen, "gnn": gnn_chosen,
    }


SECTIONS = {}


def section(fn):
    SECTIONS[fn.__name__] = fn
    return fn


@section
def association(out, n=120):
    scenarios = [association_scenario(i) for i in range(n)]
    n_dets = sum(len(s["detections"]) for s in scenarios)
    n_missed = sum(1 for s in scenarios for a in s["association"] if a["det"] == -1)
    n_gnn_infeasible = sum(s["gnn"] is None for s in scenarios)
    n_gnn_differs = sum(s["gnn"] is not None and [a["det"] for a in s["gnn"]] != [a["det"] for a in s["association"]]
                        for s in scenarios)
    _write(out, "association.json", {"scenarios": scenarios})
    print(f"association.json: {n} scenarios, {n_dets} detections, "
          f"{sum(len(s['tracks']) for s in scenarios)} tracks ({n_missed} left unassociated); "
          f"GNN: {n_gnn_infeasible} infeasible, {n_gnn_differs} differ from nearest neighbour")



# --------------------------------------------------------------------------
# deleters
# --------------------------------------------------------------------------
@section
def deleters(out, n=400):
    """Scripted tracks (updates and predictions, repeated timestamps) and the
    verdict of each of Stone Soup's three deleters."""
    rs = np.random.RandomState(8_000_000)
    dummy_model = LinearGaussian(ndim_state=2, mapping=(0,), noise_covar=np.eye(1))
    cases, n_true = [], 0
    for i in range(n):
        ndim = int(rs.randint(2, 7))
        n_states = int(rs.randint(1, 13))
        t, states, descs = 0.0, [], []
        for k in range(n_states):
            if k > 0:
                t += float(rs.choice([0.0, 0.5, 1.0, 1.0, 2.0]))
            update = bool(rs.rand() < (0.9 if k == 0 else 0.4))
            diag = rs.uniform(0.1, 5.0, ndim)
            sv, cov = rs.randn(ndim, 1), np.diag(diag)
            if update:
                det = Detection(np.zeros((1, 1)), timestamp=stamp(t), measurement_model=dummy_model)
                states.append(GaussianStateUpdate(sv, cov, hypothesis=SingleHypothesis(None, det), timestamp=stamp(t)))
            else:
                states.append(GaussianStatePrediction(sv, cov, timestamp=stamp(t)))
            descs.append({"t": t, "update": update, "covar_diag": diag.tolist()})
        track = Track(states)
        total = float(np.sum(descs[-1]["covar_diag"]))
        checks = []
        for _ in range(2):
            mapping = None if rs.rand() < 0.4 else sorted(int(j) for j in rs.choice(ndim, int(rs.randint(1, ndim + 1)), replace=False))
            diag = np.asarray(descs[-1]["covar_diag"])
            sub = float(np.sum(diag if mapping is None else diag[mapping]))
            thr = float(sub * rs.uniform(0.6, 1.4))
            d = CovarianceBasedDeleter(covar_trace_thresh=thr, mapping=mapping)
            checks.append({"type": "covariance", "threshold": thr, "mapping": mapping,
                           "delete": bool(d.check_for_deletion(track))})
        for steps in (1, 2, 3, 4, 6):
            d = UpdateTimeStepsDeleter(time_steps_since_update=steps)
            checks.append({"type": "steps", "n": steps, "delete": bool(d.check_for_deletion(track))})
        for max_age in (0.5, 1.0, 2.0, 4.0):
            for now in (t, t + 1.0, t + 3.0):
                d = UpdateTimeDeleter(time_since_update=timedelta(seconds=max_age))
                checks.append({"type": "time", "max_age": max_age, "now": now,
                               "delete": bool(d.check_for_deletion(track, timestamp=stamp(now)))})
        n_true += sum(c["delete"] for c in checks)
        cases.append({"name": f"deleter_{i:03d}", "ndim": ndim, "states": descs, "checks": checks})
    total = sum(len(c["checks"]) for c in cases)
    _write(out, "deleters.json", {"cases": cases})
    print(f"deleters.json: {n} tracks, {total} verdicts ({n_true} delete, {total - n_true} keep)")


# --------------------------------------------------------------------------
# initiators
# --------------------------------------------------------------------------
def _initiator_world(rs, idx, nonlinear):
    """Random world: dimensions and one or two sensors."""
    if nonlinear:
        axes = [["cv", "ca", "rw"][rs.randint(3)] for _ in range(2)]
    else:
        axes = [["cv", "ca", "rw"][rs.randint(3)] for _ in range(int(rs.randint(1, 4)))]
    _, tdesc, ndim = random_transition(rs, axes)
    sensors, sdesc = {}, {}
    for name in ("A", "B")[: int(rs.randint(1, 3))]:
        if nonlinear:
            ix, iy = 0, AXIS[axes[0]][1]
            sensors[name], sdesc[name], _ = bearing_sensor(rs, ndim, (ix, iy))
        else:
            sensors[name], sdesc[name] = random_linear_sensor(rs, ndim)
    return ndim, sensors, sdesc, tdesc


def _random_detection(rs, sensors, nonlinear):
    name = sorted(sensors)[rs.randint(len(sensors))]
    m = sensors[name]
    z = (np.array([rs.uniform(-np.pi, np.pi), rs.uniform(20, 400)]) if nonlinear
         else rs.uniform(-30, 30, len(m.mapping)))
    return name, z


@section
def initiators(out, n=90):
    """SinglePointInitiator and SimpleMeasurementInitiator on random priors,
    sensors and detections."""
    scenarios = []
    for idx in range(n):
        rs = np.random.RandomState(9_000_000 + idx)
        kind = ["single_point", "simple_measurement"][idx % 2]
        nonlinear = (idx // 2) % 2 == 1
        ndim, sensors, sdesc, tdesc = _initiator_world(rs, idx, nonlinear)

        # SinglePoint with a bearing-range sensor linearises about the prior
        # mean, which therefore must not sit on the sensor: place it far away.
        if nonlinear and kind == "single_point":
            mean = np.zeros(ndim)
            ix, iy = sdesc["A"]["mapping"]
            mean[ix], mean[iy] = rs.uniform(100, 300), rs.uniform(100, 300)
            covar = np.diag(rs.uniform(1.0, 30.0, ndim))
        else:
            mean = rs.uniform(-5, 5, ndim)
            covar = rand_pd(rs, ndim, float(10 ** rs.uniform(-0.5, 1.0)))
        prior = GaussianState(mean.reshape(-1, 1), covar, timestamp=START)
        diag_load = float(rs.choice([0.0, 0.0, 0.5]))

        np.random.seed(int(rs.randint(1, 2**31 - 1)))
        dets, ddescs = [], []
        for _ in range(int(rs.randint(1, 6))):
            name, z = _random_detection(rs, sensors, nonlinear)
            t = float(rs.choice([0.0, 1.0, 2.5]))
            dets.append(Detection(z.reshape(-1, 1), timestamp=stamp(t), measurement_model=sensors[name]))
            ddescs.append({"z": z.tolist(), "t": t, "sensor": name})

        if kind == "single_point":
            updater = (ExtendedKalmanUpdater(sensors["A"]))
            init = SinglePointInitiator(prior, sensors["A"], updater)
            filt = {"type": "extended"}
        else:
            init = SimpleMeasurementInitiator(prior, sensors["A"], diag_load=diag_load)
            filt = {"type": "none"}
        # Stone Soup returns an unordered set of tracks. Both initiators emit one
        # track per detection, computed from that detection alone, so initiating
        # each detection separately gives a deterministic, ordered result.
        results = []
        for d in dets:
            single = init.initiate({d}, START)
            (tr,) = list(single)
            results.append({"mean": flat(tr.state.state_vector), "covar": np.asarray(tr.state.covar, dtype=float).tolist(),
                            "t": (tr.state.timestamp - START).total_seconds()})
        scenarios.append({
            "name": f"initiator_{idx:03d}", "kind": kind, "filter": filt, "ndim": ndim,
            "sensors": sdesc, "diag_load": diag_load,
            "prior": {"mean": mean.tolist(), "covar": covar.tolist()},
            "detections": ddescs, "tracks": results,
        })
    _write(out, "initiators.json", {"scenarios": scenarios})
    print(f"initiators.json: {n} scenarios, {sum(len(s['detections']) for s in scenarios)} detections")


# --------------------------------------------------------------------------
# multi-measurement initiator
# --------------------------------------------------------------------------
def _target_stream(rs, nonlinear, sensor, sensor_pos, n_scans, dt, pd, clutter_rate):
    """A noisy CV target plus clutter, as a list of per-scan measurement lists."""
    q = 0.02
    cv = CombinedLinearGaussianTransitionModel([AXIS["cv"][0](q), AXIS["cv"][0](q)])
    if nonlinear:
        r0, th = rs.uniform(100, 250), rs.uniform(-np.pi, np.pi)
        start = np.array([sensor_pos[0] + r0 * np.cos(th), rs.uniform(-3, 3),
                          sensor_pos[1] + r0 * np.sin(th), rs.uniform(-3, 3)])
    else:
        start = np.array([rs.uniform(-20, 20), rs.uniform(-2, 2), rs.uniform(-20, 20), rs.uniform(-2, 2)])
    truth = GaussianState(start.reshape(-1, 1), np.eye(4), timestamp=START)
    scans = []
    for k in range(1, n_scans + 1):
        t = k * dt
        truth = GaussianState(cv.function(truth, noise=True, time_interval=timedelta(seconds=dt)),
                              np.eye(4), timestamp=stamp(t))
        zs = []
        if rs.rand() < pd:
            zs.append(np.asarray(sensor.function(truth, noise=True), dtype=float).ravel())
        for _ in range(rs.poisson(clutter_rate)):
            if nonlinear:
                zs.append(np.array([rs.uniform(-np.pi, np.pi), rs.uniform(20, 400)]))
            else:
                zs.append(rs.uniform(-60, 60, 2))
        scans.append((t, zs))
    return cv, q, scans


@section
def multi_measurement(out, n=40):
    """MultiMeasurementInitiator fed a recorded stream: which tracks it confirms
    at each scan and exactly how those tracks evolved."""
    scenarios, n_conf, n_hold = [], 0, 0
    for idx in range(n):
        rs = np.random.RandomState(10_000_000 + idx)
        np.random.seed(int(rs.randint(1, 2**31 - 1)))
        nonlinear = idx % 2 == 1
        if nonlinear:
            sensor, sd, pos = bearing_sensor(rs, 4, (0, 2))
        else:
            noise = np.eye(2) * float(rs.uniform(1.0, 6.0))
            sensor = LinearGaussian(ndim_state=4, mapping=(0, 2), noise_covar=noise)
            sd = {"type": "linear_gaussian", "mapping": [0, 2], "noise_covar": noise.tolist()}
            pos = np.zeros(2)
        n_scans = int(rs.randint(15, 26))
        cv, q, scans = _target_stream(rs, nonlinear, sensor, pos, n_scans, 1.0,
                                      pd=float(rs.choice([0.7, 0.9, 1.0])), clutter_rate=float(rs.choice([0.5, 1.5, 3.0])))
        filt = "extended" if nonlinear else "kalman"
        predictor = ExtendedKalmanPredictor(cv) if nonlinear else KalmanPredictor(cv)
        updater = ExtendedKalmanUpdater(sensor) if nonlinear else KalmanUpdater(sensor)
        gate = float(rs.choice([3.0, 4.0, 6.0]))
        hyp = DistanceHypothesiser(predictor, updater, Mahalanobis(), missed_distance=gate)
        assoc = NearestNeighbour(hyp)

        deleter_kind = ["steps", "time"][rs.randint(2)]
        if deleter_kind == "steps":
            steps = int(rs.randint(1, 4))
            deleter, ddesc = UpdateTimeStepsDeleter(time_steps_since_update=steps), {"type": "steps", "n": steps}
        else:
            age = float(rs.choice([1.0, 2.0, 3.0]))
            deleter, ddesc = UpdateTimeDeleter(time_since_update=timedelta(seconds=age)), {"type": "time", "max_age": age}
        min_points = int(rs.randint(2, 5))
        updates_only = bool(rs.rand() < 0.7)
        vv = float(rs.uniform(4, 25))
        prior = GaussianState(np.zeros((4, 1)), np.diag([0.0, vv, 0.0, vv]), timestamp=START)
        init = MultiMeasurementInitiator(prior, deleter, assoc, updater, measurement_model=sensor,
                                         min_points=min_points, updates_only=updates_only)

        scan_out, expected = [], []
        for t, zs in scans:
            dets = [Detection(z.reshape(-1, 1), timestamp=stamp(t), measurement_model=sensor) for z in zs]
            confirmed = init.initiate(set(dets), stamp(t))
            confirmed_desc = []
            for tr in confirmed:
                confirmed_desc.append([
                    {"t": (s.timestamp - START).total_seconds(), "mean": flat(s.state_vector),
                     "covar": np.asarray(s.covar, dtype=float).tolist(), "update": isinstance(s, GaussianStateUpdate)}
                    for s in tr.states])
            confirmed_desc.sort(key=lambda states: states[0]["mean"])
            scan_out.append({"t": t, "z": [z.tolist() for z in zs]})
            expected.append({"confirmed": confirmed_desc, "holding": len(init.holding_tracks)})
            n_conf += len(confirmed_desc)
            n_hold += len(init.holding_tracks)
        scenarios.append({
            "name": f"multi_measurement_{idx:03d}", "filter": {"type": filt}, "q": q,
            "sensor": sd, "gate": gate, "deleter": ddesc, "min_points": min_points,
            "updates_only": updates_only, "prior_velocity_var": vv, "scans": scan_out, "expected": expected,
        })
    _write(out, "multi_measurement.json", {"scenarios": scenarios})
    print(f"multi_measurement.json: {n} scenarios, {sum(len(s['scans']) for s in scenarios)} scans, "
          f"{n_conf} tracks confirmed (tentative tracks held, summed over scans: {n_hold})")


# --------------------------------------------------------------------------
# tracker loops
# --------------------------------------------------------------------------
def _multi_target_stream(rs, nonlinear, sensor, sensor_pos, n_scans, pd, clutter_rate):
    """Several CV targets born at different scans, plus clutter."""
    q = 0.02
    cv = CombinedLinearGaussianTransitionModel([AXIS["cv"][0](q), AXIS["cv"][0](q)])
    n_targets = int(rs.randint(1, 4))
    targets = []
    for _ in range(n_targets):
        if nonlinear:
            r0, th = rs.uniform(100, 250), rs.uniform(-np.pi, np.pi)
            if rs.rand() < 0.4:
                th = np.pi - rs.uniform(-0.05, 0.05)
            start = np.array([sensor_pos[0] + r0 * np.cos(th), rs.uniform(-3, 3),
                              sensor_pos[1] + r0 * np.sin(th), rs.uniform(-3, 3)])
        else:
            start = np.array([rs.uniform(-25, 25), rs.uniform(-1.5, 1.5), rs.uniform(-25, 25), rs.uniform(-1.5, 1.5)])
        targets.append({"state": GaussianState(start.reshape(-1, 1), np.eye(4), timestamp=START),
                        "birth": int(rs.randint(1, 9))})
    scans = []
    for k in range(1, n_scans + 1):
        t = float(k)
        zs = []
        for tg in targets:
            tg["state"] = GaussianState(cv.function(tg["state"], noise=True, time_interval=timedelta(seconds=1)),
                                        np.eye(4), timestamp=stamp(t))
            if k >= tg["birth"] and rs.rand() < pd:
                zs.append(np.asarray(sensor.function(tg["state"], noise=True), dtype=float).ravel())
        for _ in range(rs.poisson(clutter_rate)):
            zs.append(np.array([rs.uniform(-np.pi, np.pi), rs.uniform(20, 400)]) if nonlinear
                      else rs.uniform(-60, 60, 2))
        order = rs.permutation(len(zs))
        scans.append((t, [zs[i] for i in order]))
    return cv, q, scans


class _BestCandidateInitiator:
    """Wraps an initiator for Stone Soup's SingleTargetTracker.

    That tracker adopts `new_tracks.pop()`: an arbitrary element of a set, so
    which of several simultaneously confirmed tracks it takes is not defined.
    The Go tracker uses an explicit rule (most updates, then smallest covariance
    trace, then first), so here the same rule picks the single track handed to
    Stone Soup; the rest of its tracker logic is unchanged.
    """

    def __init__(self, inner):
        self.inner = inner

    def initiate(self, detections, timestamp, **kwargs):
        tracks = list(self.inner.initiate(detections, timestamp, **kwargs))
        if not tracks:
            return set()

        def key(tr):
            updates = sum(isinstance(st, GaussianStateUpdate) for st in tr.states)
            return (-updates, float(np.trace(np.asarray(tr.states[-1].covar, dtype=float))))

        return {min(tracks, key=key)}

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _canonical(tracks, detections):
    """Tracks and detections in a fixed order. Stone Soup hands its associators
    sets, whose iteration order varies from run to run; it changes nothing but
    the order of floating-point sums, so fixing it makes the output reproducible."""
    tracks = sorted(tracks, key=lambda t: flat(t.states[0].state_vector) + [len(t.states)])
    detections = sorted(detections, key=lambda d: flat(d.state_vector))
    return tracks, detections


class OrderedPDA(PDA):
    def associate(self, tracks, detections, timestamp, **kwargs):
        tracks, detections = _canonical(tracks, detections)
        return super().associate(tracks, detections, timestamp, **kwargs)


class OrderedJPDA(JPDA):
    def associate(self, tracks, detections, timestamp, **kwargs):
        tracks, detections = _canonical(tracks, detections)
        return super().associate(tracks, detections, timestamp, **kwargs)


def _track_summary(tr):
    last = tr.states[-1]
    return {"first_mean": flat(tr.states[0].state_vector), "n_states": len(tr.states),
            "n_updates": sum(isinstance(st, GaussianStateUpdate) for st in tr.states),
            "last": {"t": (last.timestamp - START).total_seconds(), "mean": flat(last.state_vector),
                     "covar": np.asarray(last.covar, dtype=float).tolist(),
                     "update": isinstance(last, GaussianStateUpdate)}}


@section
def trackers(out, n=60):
    """Stone Soup's MultiTargetTracker and SingleTargetTracker on recorded
    streams with clutter and missed detections, scan by scan."""
    trackers_with(out, n, NearestNeighbour, "trackers.json", "nn")


def trackers_with(out, n, associator_cls, filename, associator_name, mixture=None):
    """The tracker scenarios, with the given data-association algorithm used both
    by the tracker and by the initiator's tentative tracks.

    With mixture="pda" or "jpda" the tracker is instead Stone Soup's mixture
    tracker over a PDA/JPDA associator (the initiator still uses
    `associator_cls`, since it needs single hypotheses)."""
    scenarios, n_scans_total, n_track_scans, max_tracks = [], 0, 0, 0
    for idx in range(n):
        rs = np.random.RandomState(11_000_000 + idx)
        np.random.seed(int(rs.randint(1, 2**31 - 1)))
        nonlinear = idx % 2 == 1
        kind = "single" if idx % 4 == 3 else "multi"
        if nonlinear:
            sensor, sd, pos = bearing_sensor(rs, 4, (0, 2))
        else:
            noise = np.eye(2) * float(rs.uniform(1.0, 4.0))
            sensor = LinearGaussian(ndim_state=4, mapping=(0, 2), noise_covar=noise)
            sd = {"type": "linear_gaussian", "mapping": [0, 2], "noise_covar": noise.tolist()}
            pos = np.zeros(2)
        n_scans = int(rs.randint(20, 31))
        stream_pd = float(rs.choice([0.8, 0.9, 1.0]))
        stream_clutter = float(rs.choice([0.5, 1.5]))
        cv, q, scans = _multi_target_stream(rs, nonlinear, sensor, pos, n_scans,
                                            pd=stream_pd, clutter_rate=stream_clutter)
        filt = "extended" if nonlinear else "kalman"
        predictor = ExtendedKalmanPredictor(cv) if nonlinear else KalmanPredictor(cv)
        updater = ExtendedKalmanUpdater(sensor) if nonlinear else KalmanUpdater(sensor)
        gate = float(rs.choice([3.0, 4.0, 6.0]))
        assoc = associator_cls(DistanceHypothesiser(predictor, updater, Mahalanobis(), missed_distance=gate))

        # Initiator: confirm after min_points; tentative tracks pruned by steps.
        hold_steps = int(rs.randint(1, 4))
        min_points = int(rs.randint(2, 4))
        vv = float(rs.uniform(4, 25))
        prior = GaussianState(np.zeros((4, 1)), np.diag([0.0, vv, 0.0, vv]), timestamp=START)
        initiator = MultiMeasurementInitiator(
            prior, UpdateTimeStepsDeleter(time_steps_since_update=hold_steps),
            associator_cls(DistanceHypothesiser(predictor, updater, Mahalanobis(), missed_distance=gate)),
            updater, measurement_model=sensor, min_points=min_points, updates_only=True)

        # Main deleter: steps without update, or covariance growth.
        if rs.rand() < 0.5:
            steps = int(rs.randint(2, 6))
            deleter, ddesc = UpdateTimeStepsDeleter(time_steps_since_update=steps), {"type": "steps", "n": steps}
        else:
            thr = float(rs.choice([30.0, 80.0, 200.0]))
            deleter = CovarianceBasedDeleter(covar_trace_thresh=thr, mapping=[0, 2])
            ddesc = {"type": "covariance", "threshold": thr, "mapping": [0, 2]}

        mix_desc = None
        if mixture:
            # PDA/JPDA parameters come from their own generator so that the
            # draws above (and hence the other tracker files) are unchanged.
            mrs = np.random.RandomState(17_000_000 + idx)
            pg = float(mrs.choice([0.95, 0.99]))
            est_density = bool(mrs.rand() < 0.5)
            # Clutter is uniform over the observed region (lines in _multi_target_stream).
            area = 2 * np.pi * 380.0 if nonlinear else 120.0 * 120.0
            density = None if est_density else float(stream_clutter / area)
            mix_desc = {"kind": mixture, "pd": min(stream_pd, 0.95), "pg": pg, "clutter": density}
            hyp = PDAHypothesiser(predictor, updater, clutter_spatial_density=density,
                                  prob_detect=mix_desc["pd"], prob_gate=pg)
            mixture_assoc = (OrderedJPDA if mixture == "jpda" else OrderedPDA)(hyp)
            cls = SingleTargetMixtureTracker if kind == "single" else MultiTargetMixtureTracker
            tracker = cls(initiator=initiator, deleter=deleter, detector=None,
                          data_associator=mixture_assoc, updater=updater)
        else:
            cls = SingleTargetTracker if kind == "single" else MultiTargetTracker
            tracker = cls(initiator=initiator, deleter=deleter, detector=None, data_associator=assoc, updater=updater)
        if kind == "single":
            tracker.initiator = _BestCandidateInitiator(initiator)

        scan_out, expected = [], []
        for t, zs in scans:
            dets = {Detection(z.reshape(-1, 1), timestamp=stamp(t), measurement_model=sensor) for z in zs}
            _, tracks = tracker.update_tracker(stamp(t), dets)
            summaries = sorted((_track_summary(tr) for tr in tracks), key=lambda d: d["first_mean"])
            scan_out.append({"t": t, "z": [z.tolist() for z in zs]})
            expected.append({"tracks": summaries})
            n_track_scans += len(summaries)
            max_tracks = max(max_tracks, len(summaries))
        n_scans_total += len(scans)
        scenarios.append({
            "name": f"tracker_{idx:03d}", "kind": kind, "associator": associator_name,
            "filter": {"type": filt}, "q": q, "sensor": sd,
            "gate": gate, "deleter": ddesc, "init": {"min_points": min_points, "hold_steps": hold_steps,
                                                       "prior_velocity_var": vv},
            "scans": scan_out, "expected": expected, **({"mixture": mix_desc} if mix_desc else {}),
        })
    _write(out, filename, {"scenarios": scenarios})
    print(f"{filename}: {n} scenarios, {n_scans_total} scans, {n_track_scans} track-scans compared "
          f"(up to {max_tracks} tracks at once)")


def _write(out, name, payload):
    payload = {"stonesoup_version": stonesoup.__version__, **payload}
    with open(os.path.join(out, name), "w") as f:
        json.dump(payload, f, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="testdata/phase3")
    ap.add_argument("--only", choices=sorted(SECTIONS), action="append")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only or sorted(SECTIONS):
        SECTIONS[name](args.out)


if __name__ == "__main__":
    main()
