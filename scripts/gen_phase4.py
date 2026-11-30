#!/usr/bin/env python3
"""Stone Soup / SciPy reference data for Phase 4 (assignment, GNN, metrics).

Sections, each writing one JSON file under --out:

    assign.json        SciPy linear_sum_assignment on random cost matrices
    gnn.json           Stone Soup's GNNWith2DAssignment on random association problems
    metrics.json       Stone Soup's OSPA and GOSPA on random point sets
    trackers_gnn.json  Stone Soup's tracker with GNN association, scan by scan
    prob.json          Stone Soup's PDAHypothesiser, PDA and JPDA on random problems
    trackers_pda.json  Stone Soup's mixture trackers with PDA, scan by scan
    trackers_jpda.json Stone Soup's mixture trackers with JPDA, scan by scan
    crossing.json      crossing-target scenarios: tracks and OSPA for NN and GNN

Usage:
    python scripts/gen_phase4.py --out testdata/phase4
    python scripts/gen_phase4.py --out testdata/phase4 --only assign

Output is deterministic for a given Stone Soup / SciPy version.
"""
import argparse
import json
import math
import os

import numpy as np
import scipy
import stonesoup
from stonesoup.measures import Euclidean
from stonesoup.metricgenerator.ospametric import GOSPAMetric, OSPAMetric
from stonesoup.types.state import State
from scipy.optimize import linear_sum_assignment

import gen_phase3 as p3  # noqa: E402  (shares models, helpers and Stone Soup imports)

SECTIONS = {}


def section(fn):
    SECTIONS[fn.__name__] = fn
    return fn


def _write(out, name, payload):
    payload = {"stonesoup_version": stonesoup.__version__, "scipy_version": scipy.__version__, **payload}
    with open(os.path.join(out, name), "w") as f:
        json.dump(payload, f, separators=(",", ":"))


def num_or_null(x):
    """JSON has no Infinity; +infinity is written as null."""
    return None if math.isinf(x) else float(x)


@section
def assign(out, n=600):
    """Random rectangular cost matrices, some entries forbidden (infinite)."""
    rs = np.random.RandomState(12_000_000)
    cases, n_infeasible = [], 0
    for i in range(n):
        rows, cols = int(rs.randint(1, 16)), int(rs.randint(1, 16))
        integer = i % 4 == 0  # integer costs: many ties, so only totals are comparable
        cost = (rs.randint(0, 8, (rows, cols)).astype(float) if integer
                else rs.uniform(0, 100, (rows, cols)))
        forbid = rs.rand(rows, cols) < float(rs.choice([0.0, 0.0, 0.2, 0.5]))
        cost[forbid] = np.inf
        try:
            r, c = linear_sum_assignment(cost)
        except ValueError:
            cases.append({"cost": [[num_or_null(x) for x in row] for row in cost],
                          "feasible": False, "ties": integer})
            n_infeasible += 1
            continue
        col_of_row = [-1] * rows
        for ri, ci in zip(r, c):
            col_of_row[int(ri)] = int(ci)
        cases.append({"cost": [[num_or_null(x) for x in row] for row in cost], "feasible": True,
                      "ties": integer, "assignment": col_of_row, "total": float(cost[r, c].sum())})
    _write(out, "assign.json", {"cases": cases})
    print(f"assign.json: {n} matrices ({n_infeasible} infeasible, "
          f"{sum(c['ties'] for c in cases)} with integer costs)")


def _dense_association(idx, rs):
    """Many tracks and detections packed close together, so that tracks compete
    for the same detections and the greedy and the global assignment often
    differ. Linear sensor, Kalman filter, finite gate."""
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    axes = ["cv", "cv"]
    transition, tdesc, ndim = p3.random_transition(rs, axes)
    for c in tdesc:
        c["q"] = min(c["q"], 0.1)
    transition = p3.CombinedLinearGaussianTransitionModel([p3.AXIS[a][0](c["q"]) for a, c in zip(axes, tdesc)])
    noise = np.eye(2) * float(rs.uniform(0.5, 3.0))
    sensor = p3.LinearGaussian(ndim_state=ndim, mapping=(0, 2), noise_covar=noise)
    sdesc = {"A": {"type": "linear_gaussian", "mapping": [0, 2], "noise_covar": noise.tolist()}}
    predictor, updater = p3.KalmanPredictor(transition), p3.KalmanUpdater(sensor)

    n_tracks = int(rs.randint(3, 10))
    tracks, tdescs = [], []
    for _ in range(n_tracks):
        mean = np.array([rs.uniform(-8, 8), rs.uniform(-1, 1), rs.uniform(-8, 8), rs.uniform(-1, 1)])
        covar = p3.rand_pd(rs, ndim, float(10 ** rs.uniform(-0.7, 0.2)))
        tracks.append(p3.Track([p3.GaussianState(mean.reshape(-1, 1), covar, timestamp=p3.START)]))
        tdescs.append({"mean": mean.tolist(), "covar": covar.tolist()})

    scan_t = float(rs.choice([0.5, 1.0, 2.0]))
    dets, ddescs = [], []
    for _ in range(int(rs.randint(3, 12))):
        base = tracks[rs.randint(len(tracks))].state_vector
        z = np.array([float(base[0]) + rs.randn() * 3.0 + scan_t * float(base[1]),
                      float(base[2]) + rs.randn() * 3.0 + scan_t * float(base[3])])
        dets.append(p3.Detection(z.reshape(-1, 1), timestamp=p3.stamp(scan_t), measurement_model=sensor))
        ddescs.append({"z": z.tolist(), "t": scan_t, "sensor": "A"})

    measure_name = ["mahalanobis", "squared_mahalanobis", "euclidean"][rs.randint(3)]
    missed = float(rs.choice([2.0, 4.0, 8.0, 15.0])) if measure_name != "squared_mahalanobis" else float(rs.choice([6.0, 12.0, 30.0]))
    hypothesiser = p3.DistanceHypothesiser(predictor, updater, p3.MEASURES[measure_name](),
                                           missed_distance=missed, include_all=False)
    scan = p3.stamp(scan_t)
    index_of = {id(d): i for i, d in enumerate(dets)}

    def describe(h):
        return {"det": -1 if not h else index_of[id(h.measurement)],
                "distance": p3.number_or_null(float(h.distance))}

    hyps = [[describe(h) for h in hypothesiser.hypothesise(tr, list(dets), scan)] for tr in tracks]
    nn_assoc = p3.NearestNeighbour(hypothesiser).associate(list(tracks), list(dets), scan)
    gnn_assoc = p3.GNNWith2DAssignment(hypothesiser).associate(list(tracks), list(dets), scan)
    return {
        "name": f"gnn_{idx:03d}", "filter": {"type": "kalman"}, "ndim": ndim, "transition": tdesc,
        "sensors": sdesc, "measure": measure_name, "missed_distance": missed, "include_all": False,
        "scan_time": scan_t, "tracks": tdescs, "detections": ddescs, "hypotheses": hyps,
        "association": [describe(nn_assoc[tr]) for tr in tracks],
        "gnn": [describe(gnn_assoc[tr]) for tr in tracks],
    }


@section
def gnn(out, n=250):
    """Dense association problems on which greedy and global assignment differ."""
    scenarios = [_dense_association(i, np.random.RandomState(13_000_000 + i)) for i in range(n)]
    differ = sum([a["det"] for a in s["gnn"]] != [a["det"] for a in s["association"]] for s in scenarios)
    _write(out, "gnn.json", {"scenarios": scenarios})
    print(f"gnn.json: {n} dense scenarios, {sum(len(s['tracks']) for s in scenarios)} tracks, "
          f"{differ} where global assignment differs from greedy")


@section
def metrics(out, n=500):
    """Stone Soup's OSPA and GOSPA on random point sets. (Both-empty is skipped:
    Stone Soup itself fails on it. Go returns 0.)"""
    from datetime import datetime
    rs = np.random.RandomState(14_000_000)
    when = datetime(2026, 1, 1)
    cases = []
    while len(cases) < n:
        dim = int(rs.randint(2, 5))
        n_est, n_truth = int(rs.randint(0, 8)), int(rs.randint(0, 8))
        if n_est == 0 and n_truth == 0:
            continue
        est = rs.uniform(0, 10, (n_est, dim))
        truth = est[:min(n_est, n_truth)] + rs.randn(min(n_est, n_truth), dim) * float(rs.choice([0.2, 1.0, 3.0]))
        if n_truth > len(truth):
            truth = np.vstack([truth, rs.uniform(0, 10, (n_truth - len(truth), dim))])
        truth = truth[:n_truth]
        mapping = None if rs.rand() < 0.4 else sorted(int(i) for i in rs.choice(dim, int(rs.randint(1, dim + 1)), replace=False))
        c, pw = float(rs.choice([0.5, 1.0, 2.0, 5.0, 10.0])), float(rs.choice([1, 1, 2, 3]))
        est_states = [State(e.reshape(-1, 1), timestamp=when) for e in est]
        truth_states = [State(t.reshape(-1, 1), timestamp=when) for t in truth]
        measure = Euclidean(mapping=mapping) if mapping is not None else Euclidean()
        ospa = OSPAMetric(c=c, p=pw, measure=measure).compute_OSPA_distance(est_states, truth_states).value
        gm, assignment = GOSPAMetric(c=c, p=pw, measure=measure).compute_gospa_metric(est_states, truth_states)
        v = gm.value
        cases.append({"est": est.tolist(), "truth": truth.tolist(), "mapping": mapping, "c": c, "p": pw,
                      "ospa": float(ospa),
                      "gospa": {k: float(v[k]) for k in ("distance", "localisation", "missed", "false")},
                      "assignment": [int(a) for a in assignment]})
    _write(out, "metrics.json", {"cases": cases})
    print(f"metrics.json: {len(cases)} cases (p=1: {sum(c['p'] == 1 for c in cases)})")


def _prob_scenario(idx, rs):
    """Tracks packed close together with detections drawn around them, so that
    gates overlap and joint association events matter. Kalman, extended and
    unscented filters; the bearing-range tracks stay clear of the ±π boundary,
    where Stone Soup's PDA density does not wrap the bearing residual. The
    Kalman scenarios also cover 1- and 3-dimensional measurements, since the
    validation-region volume depends on the dimension."""
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    family = ["kalman", "extended", "unscented"][idx % 3]
    nonlinear = family != "kalman"
    mdim = 2 if nonlinear else [2, 1, 3][(idx // 3) % 3]
    axes = ["cv"] * (2 if mdim < 3 else 3)
    transition, tdesc, ndim = p3.random_transition(rs, axes)
    for c in tdesc:
        c["q"] = min(c["q"], 0.1)
    transition = p3.CombinedLinearGaussianTransitionModel([p3.AXIS[a][0](c["q"]) for a, c in zip(axes, tdesc)])
    pos_idx = [2 * k for k in range(len(axes))]      # x, y, (z) in the interleaved order
    vel_idx = [2 * k + 1 for k in range(len(axes))]
    mapping = tuple(pos_idx[:mdim])

    if nonlinear:
        sensor, sd, pos = p3.bearing_sensor(rs, ndim, (0, 2))
        sdesc = {"A": sd}
        centre = pos + rs.uniform(150, 350) * np.array([np.cos(a := rs.uniform(-1.8, 1.8)), np.sin(a)])
        spread, det_spread = 12.0, 6.0
    else:
        noise = np.eye(mdim) * float(rs.uniform(0.5, 3.0))
        sensor = p3.LinearGaussian(ndim_state=ndim, mapping=mapping, noise_covar=noise)
        sdesc = {"A": {"type": "linear_gaussian", "mapping": list(mapping), "noise_covar": noise.tolist()}}
        centre, spread, det_spread = np.zeros(len(axes)), 6.0, 3.0

    filt = {"type": family}
    if family == "unscented":
        filt.update(alpha=1.0, beta=2.0, kappa=3.0 - ndim if rs.rand() < 0.5 else 0.0)
        predictor = p3.UnscentedKalmanPredictor(transition, alpha=1.0, beta=2.0, kappa=filt["kappa"])
        updater = p3.UnscentedKalmanUpdater(sensor, alpha=1.0, beta=2.0, kappa=filt["kappa"])
    elif family == "extended":
        predictor, updater = p3.ExtendedKalmanPredictor(transition), p3.ExtendedKalmanUpdater(sensor)
    else:
        predictor, updater = p3.KalmanPredictor(transition), p3.KalmanUpdater(sensor)

    def state_at(xy, v=None):
        sv = np.zeros(ndim)
        for k, pi in enumerate(pos_idx):
            sv[pi] = xy[k]
            if v is not None:
                sv[vel_idx[k]] = v[k]
        return sv

    n_tracks = int(rs.randint(2, 6))
    tracks, tdescs = [], []
    for _ in range(n_tracks):
        mean = state_at(centre + rs.uniform(-spread, spread, len(axes)), rs.uniform(-1, 1, len(axes)))
        covar = np.diag(rs.uniform(0.5, 4.0, ndim)) if nonlinear else p3.rand_pd(rs, ndim, float(10 ** rs.uniform(-0.7, 0.3)))
        tracks.append(p3.Track([p3.GaussianState(mean.reshape(-1, 1), covar, timestamp=p3.START)]))
        tdescs.append({"mean": mean.tolist(), "covar": covar.tolist()})

    scan_t = float(rs.choice([0.5, 1.0, 2.0]))
    dets, ddescs = [], []
    for _ in range(int(rs.randint(2, 9))):
        if rs.rand() < 0.8:
            base = np.asarray(tracks[rs.randint(len(tracks))].state_vector, dtype=float).ravel()
            xy = np.array([base[pi] + scan_t * base[vi] for pi, vi in zip(pos_idx, vel_idx)])
            xy = xy + rs.randn(len(axes)) * det_spread
            noisy = True
        else:
            xy, noisy = centre + rs.uniform(-3 * spread, 3 * spread, len(axes)), False
        z = np.asarray(sensor.function(p3.GaussianState(state_at(xy).reshape(-1, 1), np.eye(ndim), timestamp=p3.START),
                                       noise=noisy)).ravel()
        dets.append(p3.Detection(z.reshape(-1, 1), timestamp=p3.stamp(scan_t), measurement_model=sensor))
        ddescs.append({"z": [float(v) for v in z], "t": scan_t, "sensor": "A"})

    pd = float(rs.choice([0.7, 0.85, 0.95, 1.0]))
    pg = float(rs.choice([0.9, 0.95, 0.99]))
    include_all = bool(rs.rand() < 0.2)
    density = None
    if include_all or rs.rand() < 0.5:
        density = float(10 ** rs.uniform(-4, -1.5)) if nonlinear else float(10 ** rs.uniform(-3, -0.5))
    hyp = p3.PDAHypothesiser(predictor, updater, clutter_spatial_density=density, prob_detect=pd,
                             prob_gate=pg, include_all=include_all)
    scan = p3.stamp(scan_t)
    index_of = {id(d): i for i, d in enumerate(dets)}

    def describe(mh):
        return [{"det": -1 if not h else index_of[id(h.measurement)], "weight": float(h.probability)} for h in mh]

    per_track = [hyp.hypothesise(tr, list(dets), scan) for tr in tracks]
    # Stone Soup enumerates the product of every track's hypotheses; keep it tractable.
    if np.prod([len(m) for m in per_track], dtype=float) > 30000:
        raise p3._Retry()
    jpda = p3.JPDA(hyp).associate(list(tracks), list(dets), scan)
    pda = p3.PDA(hyp).associate(list(tracks), list(dets), scan)
    return {
        "name": f"prob_{idx:03d}", "filter": filt, "ndim": ndim, "transition": tdesc, "sensors": sdesc,
        "meas_dim": mdim, "pd": pd, "pg": pg, "clutter": density, "include_all": include_all, "scan_time": scan_t,
        "tracks": tdescs, "detections": ddescs,
        "hypotheses": [describe(m) for m in per_track],
        "pda": [describe(pda[tr]) for tr in tracks],
        "jpda": [describe(jpda[tr]) for tr in tracks],
    }


@section
def prob(out, n=240):
    """PDA hypothesis weights and the PDA / JPDA associations on dense problems."""
    scenarios = []
    for i in range(n):
        for attempt in range(40):
            try:
                scenarios.append(_prob_scenario(i, np.random.RandomState(19_000_000 + 100 * i + attempt)))
                break
            except p3._Retry:
                continue
        else:
            raise RuntimeError(f"prob scenario {i}")
    shift = [max(abs(a["weight"] - b["weight"]) for a, b in zip(sc["pda"][t], sc["jpda"][t]))
             for sc in scenarios for t in range(len(sc["tracks"]))]
    _write(out, "prob.json", {"scenarios": scenarios})
    print(f"prob.json: {n} scenarios, {sum(len(s['tracks']) for s in scenarios)} tracks; JPDA weights differ "
          f"from PDA by more than 1e-3 on {sum(d > 1e-3 for d in shift)} of {len(shift)} tracks")


@section
def trackers_pda(out, n=60):
    """Stone Soup's mixture trackers with PDA association, scan by scan."""
    p3.trackers_with(out, n, p3.NearestNeighbour, "trackers_pda.json", "nn", mixture="pda")


@section
def trackers_jpda(out, n=60):
    """Stone Soup's mixture trackers with JPDA association, scan by scan."""
    p3.trackers_with(out, n, p3.NearestNeighbour, "trackers_jpda.json", "nn", mixture="jpda")


@section
def trackers_gnn(out, n=60):
    """The Phase 3 tracker scenarios, with global nearest neighbour as the
    association algorithm of both the tracker and the initiator."""
    p3.trackers_with(out, n, p3.GNNWith2DAssignment, "trackers_gnn.json", "gnn")


def _crossing_scenario(idx):
    """Targets whose paths cross within a few metres, seen through a noisy
    position sensor with clutter and missed detections. Stone Soup runs both
    nearest-neighbour and global nearest-neighbour trackers over the same
    recorded detections and scores every scan with its own OSPA and GOSPA."""
    from datetime import datetime, timedelta
    rs = np.random.RandomState(15_000_000 + idx)
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    when0 = p3.START
    q = 0.01
    cv = p3.CombinedLinearGaussianTransitionModel([p3.AXIS["cv"][0](q), p3.AXIS["cv"][0](q)])
    noise_var = float(rs.uniform(1.0, 4.0))
    sensor = p3.LinearGaussian(ndim_state=4, mapping=(0, 2), noise_covar=np.eye(2) * noise_var)
    n_targets = int(rs.choice([2, 2, 3]))
    t_cross, n_scans = int(rs.randint(12, 20)), 32

    # All targets pass near one crossing point at t_cross, at different headings.
    cross = rs.uniform(-10, 10, 2)
    headings = np.sort(rs.uniform(0, np.pi, n_targets)) if n_targets == 2 else np.array([0.2, 1.1, 2.0]) + rs.uniform(-.1, .1, 3)
    if n_targets == 2:  # not nearly parallel, which is not a crossing
        headings[1] = headings[0] + float(rs.uniform(0.5, 1.4))
    truths = []
    for h in headings:
        speed = float(rs.uniform(2.0, 3.5))
        v = speed * np.array([np.cos(h), np.sin(h)])
        miss = rs.uniform(-1.5, 1.5, 2)  # distance of closest approach: a couple of metres
        start = cross + miss - v * t_cross
        truths.append(p3.GaussianState(np.array([[start[0]], [v[0]], [start[1]], [v[1]]]), np.eye(4), timestamp=when0))

    pd, clutter = float(rs.choice([0.85, 0.95])), float(rs.choice([0.0, 1.0, 2.0]))
    scans, truth_pos = [], []
    for k in range(1, n_scans + 1):
        t = float(k)
        zs, pos = [], []
        for i, tr in enumerate(truths):
            truths[i] = p3.GaussianState(cv.function(tr, noise=True, time_interval=timedelta(seconds=1)),
                                         np.eye(4), timestamp=p3.stamp(t))
            pos.append([float(truths[i].state_vector[0]), float(truths[i].state_vector[2])])
            if rs.rand() < pd:
                zs.append(np.asarray(sensor.function(truths[i], noise=True), dtype=float).ravel())
        for _ in range(rs.poisson(clutter)):
            zs.append(rs.uniform(-60, 60, 2))
        zs = [zs[i] for i in rs.permutation(len(zs))]
        scans.append((t, zs))
        truth_pos.append(pos)

    c, gate = 15.0, float(rs.choice([4.0, 6.0]))
    results = {}
    for name, cls in (("nn", p3.NearestNeighbour), ("gnn", p3.GNNWith2DAssignment)):
        predictor, updater = p3.KalmanPredictor(cv), p3.KalmanUpdater(sensor)

        def mk():
            return cls(p3.DistanceHypothesiser(predictor, updater, p3.Mahalanobis(), missed_distance=gate))
        prior = p3.GaussianState(np.zeros((4, 1)), np.diag([0.0, 9.0, 0.0, 9.0]), timestamp=when0)
        init = p3.MultiMeasurementInitiator(prior, p3.UpdateTimeStepsDeleter(time_steps_since_update=3), mk(),
                                            updater, measurement_model=sensor, min_points=3, updates_only=True)
        tracker = p3.MultiTargetTracker(initiator=init, deleter=p3.UpdateTimeStepsDeleter(time_steps_since_update=5),
                                        detector=None, data_associator=mk(), updater=updater)
        measure = Euclidean(mapping=[0, 2])
        ospa_m, gospa_m = OSPAMetric(c=c, p=1, measure=measure), GOSPAMetric(c=c, p=2, measure=measure)
        series = []
        for (t, zs), pos in zip(scans, truth_pos):
            dets = {p3.Detection(z.reshape(-1, 1), timestamp=p3.stamp(t), measurement_model=sensor) for z in zs}
            _, tracks = tracker.update_tracker(p3.stamp(t), dets)
            # Stone Soup returns a set; score the tracks in a canonical order so the
            # floating-point summation order, and hence the last bits, are reproducible.
            est_states = sorted((State(np.asarray(tr.state.state_vector, dtype=float), timestamp=p3.stamp(t)) for tr in tracks),
                                key=lambda st: tuple(float(v) for v in np.asarray(st.state_vector).ravel()))
            truth_states = [State(np.array([[x], [0.0], [y], [0.0]]), timestamp=p3.stamp(t)) for x, y in pos]
            if not est_states and not truth_states:
                continue
            ospa = ospa_m.compute_OSPA_distance(est_states, truth_states).value
            gv = gospa_m.compute_gospa_metric(est_states, truth_states)[0].value
            series.append({"n_tracks": len(tracks), "ospa": float(ospa), "gospa": float(gv["distance"]),
                           "missed": float(gv["missed"]), "false": float(gv["false"]),
                           "localisation": float(gv["localisation"])})
        results[name] = series
    sdesc = {"type": "linear_gaussian", "mapping": [0, 2], "noise_covar": (np.eye(2) * noise_var).tolist()}
    return {"name": f"crossing_{idx:03d}", "q": q, "sensor": sdesc, "gate": gate, "c": c,
            "n_targets": n_targets, "scans": [{"t": t, "z": [z.tolist() for z in zs]} for t, zs in scans],
            "truth": truth_pos, "results": results}


@section
def crossing(out, n=40):
    """Crossing-target scenarios scored with OSPA and GOSPA, nearest neighbour
    against global nearest neighbour, all computed by Stone Soup."""
    scenarios = [_crossing_scenario(i) for i in range(n)]
    def mean(name, key):
        return float(np.mean([np.mean([r[key] for r in s["results"][name]]) for s in scenarios]))
    _write(out, "crossing.json", {"scenarios": scenarios})
    print(f"crossing.json: {n} scenarios; Stone Soup mean OSPA(p=1) NN {mean('nn', 'ospa'):.3f} vs GNN {mean('gnn', 'ospa'):.3f}; "
          f"mean GOSPA(p=2) NN {mean('nn', 'gospa'):.3f} vs GNN {mean('gnn', 'gospa'):.3f}")


def _write_all(out, only):
    os.makedirs(out, exist_ok=True)
    for name in only or sorted(SECTIONS):
        SECTIONS[name](out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="testdata/phase4")
    ap.add_argument("--only", choices=sorted(SECTIONS), action="append")
    args = ap.parse_args()
    _write_all(args.out, args.only)


if __name__ == "__main__":
    main()
