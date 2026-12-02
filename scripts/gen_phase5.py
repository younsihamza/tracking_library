#!/usr/bin/env python3
"""Stone Soup reference data for Phase 5 (multi-hypothesis tracking).

Stone Soup has no tree-based MHT; its multi-frame assignment associator
(MFADataAssociator over MFAHypothesiser) solves the same problem and is the
reference. Each scenario follows Stone Soup's MFA tutorial: a fixed set of
tracks whose states are tagged Gaussian mixtures, one component per surviving
association history, re-weighted and pruned by the associator every scan.

The PDA hypothesiser runs with normalise=False and a given clutter density, so
a component's weight is the product of Blackman's likelihood ratios along its
history (pdf·Pd/λ for a detection, 1 − Pd·Pg for a miss), divided at each scan
by the sum of the track's component weights. MFA's cost is −log(weight).

Sections, each writing one JSON file under --out:

    mfa.json    mfa_parallel, mfa_shallow_cross and random small scenarios:
                per scan and track, the surviving histories with their weights,
                the hypothesis MFA chose (and its cost) and its updated state.

Usage:
    (cd scripts && ../venv/bin/python gen_phase5.py --out ../testdata/phase5)

Output is deterministic for a given Stone Soup / OR-Tools version.
"""
import argparse
import json
import os
from datetime import timedelta

import numpy as np
import ortools
import stonesoup
import stonesoup.dataassociator.mfa as mfa_module
import stonesoup.dataassociator.mfa._step as _step_module
from stonesoup.dataassociator.mfa import MFADataAssociator
from stonesoup.hypothesiser.mfa import MFAHypothesiser
from stonesoup.hypothesiser.probability import PDAHypothesiser
from stonesoup.types.mixture import GaussianMixture
from stonesoup.types.multihypothesis import MultipleHypothesis
from stonesoup.types.numeric import Probability
from stonesoup.types.state import TaggedWeightedGaussianState
from stonesoup.types.update import GaussianMixtureUpdate

import gen_phase3 as p3  # noqa: E402

SECTIONS = {}


def section(fn):
    SECTIONS[fn.__name__] = fn
    return fn


def _write(out, name, payload):
    payload = {"stonesoup_version": stonesoup.__version__, "ortools_version": ortools.__version__, **payload}
    with open(os.path.join(out, name), "w") as f:
        json.dump(payload, f, separators=(",", ":"))


# Capture the hypotheses MFA chose: MFADataAssociator passes them to
# prune_hypotheses, which it imported into its own namespace.
_captured = {}
_real_prune = mfa_module.prune_hypotheses


def _capturing_prune(best_hypotheses, hyps):
    _captured["best"] = {h.trackID: (list(map(int, h.measHistory)), float(h.cost))
                         for h in best_hypotheses if not h.isDummy}
    return _real_prune(best_hypotheses, hyps)


mfa_module.prune_hypotheses = _capturing_prune


class ExactMFADataAssociator(MFADataAssociator):
    """Stone Soup's MFADataAssociator with the global problem solved exactly.

    Identical to MFADataAssociator.associate except that, instead of the
    Lagrangian relaxation (at most MAX_ITERATION_COUNT subgradient steps), the
    whole integer programme is handed to the SCIP solver, which Stone Soup
    itself uses for the residual problem and as its fallback. This gives a
    reference for the formulation that does not depend on how far the
    relaxation got.
    """

    def associate(self, tracks, detections, timestamp, **kwargs):
        if not tracks:
            return {}
        tracks_list, hypotheses, hyps = [], [], []
        detections_tuple = tuple(detections)
        for trackID, (track, multihypothesis) in enumerate(
                self.generate_hypotheses(tracks, detections, timestamp,
                                         detections_tuple=detections_tuple, **kwargs).items()):
            tracks_list.append(track)
            hypotheses.append(multihypothesis)
            hyps.extend([mfa_module.Hyp.create(trackID=trackID, cost=-np.log(h.prediction.weight),
                                               measHistory=h.prediction.tag, slide_window=self.slide_window)
                         for h in multihypothesis])
        hyp_info = mfa_module.init_hyp_info(hyps, self.slide_window)
        selected = _step_module._getPrimal(hyp_info.constraint_matrix, hyp_info.all_costs)
        best_hypotheses = [hyp_info.hyps[i] for i in np.nonzero(selected)[0]]
        pruned = mfa_module.prune_hypotheses(best_hypotheses, hyp_info.hyps)
        new_hypotheses = {track: [] for track in tracks}
        for trackID, kept in pruned.items():
            tags = [h.measHistory for h in kept]
            new_hypotheses[tracks_list[trackID]] = MultipleHypothesis(
                [h for h in hypotheses[trackID] if h.prediction.tag in tags])
        return new_hypotheses


def _log_weight(w):
    w = Probability(w)
    return float(w.log_value)


def _scenario(name, rs, kind):
    """kind: "parallel", "shallow_cross" or "random"."""
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    q = 0.02 if kind != "random" else float(rs.choice([0.01, 0.05]))
    cv = p3.CombinedLinearGaussianTransitionModel([p3.AXIS["cv"][0](q), p3.AXIS["cv"][0](q)])
    tdesc = [{"type": "cv", "q": q}, {"type": "cv", "q": q}]
    family = "kalman" if kind != "random" or rs.rand() < 0.6 else "extended"

    if family == "kalman":
        noise = np.eye(2) * float(rs.uniform(1.5, 3.0))
        sensor = p3.LinearGaussian(ndim_state=4, mapping=(0, 2), noise_covar=noise)
        sdesc = {"type": "linear_gaussian", "mapping": [0, 2], "noise_covar": noise.tolist()}
        origin = np.zeros(2)
        predictor, updater = p3.KalmanPredictor(cv), p3.KalmanUpdater(sensor)
    else:
        sensor, sdesc, pos = p3.bearing_sensor(rs, 4, (0, 2))
        # Keep the scene east of the sensor so bearings stay far from ±π, where
        # Stone Soup's PDA density does not wrap.
        origin = pos + np.array([rs.uniform(150, 250), rs.uniform(-60, 60)])
        predictor, updater = p3.ExtendedKalmanPredictor(cv), p3.ExtendedKalmanUpdater(sensor)

    if kind == "parallel":
        n_targets, sep = 3, float(rs.uniform(3.5, 5.5))
        starts = [np.array([origin[0], 2.0, origin[1] + i * sep, 0.0]) for i in range(n_targets)]
    elif kind == "shallow_cross":
        n_targets, ang = 2, np.radians(rs.uniform(6, 12))
        speed, half = 2.0, 12
        starts = []
        for s in (+1, -1):
            vx, vy = speed * np.cos(ang), -s * speed * np.sin(ang)
            starts.append(np.array([origin[0] - vx * half, vx, origin[1] - vy * half, vy]))
    else:
        n_targets = int(rs.randint(2, 4))
        sep = float(rs.uniform(3, 9))
        heading = rs.uniform(-0.5, 0.5)
        starts = []
        for i in range(n_targets):
            v = rs.uniform(1.0, 2.5)
            h = heading + rs.uniform(-0.15, 0.15)
            starts.append(np.array([origin[0] + rs.randn() * 2, v * np.cos(h),
                                    origin[1] + i * sep + rs.randn() * 1.5, v * np.sin(h)]))

    window = 3 if kind != "random" else int(rs.choice([2, 3, 4]))
    pd = 0.9 if kind != "random" else float(rs.choice([0.8, 0.9, 0.95]))
    pg = 0.99 if kind != "random" else float(rs.choice([0.95, 0.99]))
    clutter_rate = 2.0 if kind != "random" else float(rs.choice([1.0, 3.0]))
    n_scans = 24 if kind != "random" else int(rs.randint(12, 20))

    # Ground truth.
    truths = [[s] for s in starts]
    for _ in range(n_scans):
        for tr in truths:
            st = p3.GaussianState(tr[-1].reshape(-1, 1), np.eye(4), timestamp=p3.START)
            tr.append(np.asarray(cv.function(st, noise=True, time_interval=timedelta(seconds=1)), dtype=float).ravel())

    # Clutter region (in measurement space) around the scene.
    if family == "kalman":
        lo = np.min([[t[0], t[2]] for tr in truths for t in tr], axis=0) - 40
        hi = np.max([[t[0], t[2]] for tr in truths for t in tr], axis=0) + 40
        region = [(float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))]
    else:
        zs = np.array([np.asarray(sensor.function(p3.GaussianState(t.reshape(-1, 1), np.eye(4)), noise=False),
                                  dtype=float).ravel() for tr in truths for t in tr])
        region = [(float(zs[:, 0].min() - 0.15), float(zs[:, 0].max() + 0.15)),
                  (float(zs[:, 1].min() - 40), float(zs[:, 1].max() + 40))]
    volume = (region[0][1] - region[0][0]) * (region[1][1] - region[1][0])
    density = clutter_rate / volume

    # Detections for every scan, drawn before any tracking so that both runs
    # below see the same data.
    scans, all_dets = [], []
    for k in range(1, n_scans + 1):
        t = p3.stamp(float(k))
        zs = []
        for tr in truths:
            if rs.rand() < pd:
                st = p3.GaussianState(tr[k].reshape(-1, 1), np.eye(4), timestamp=t)
                zs.append(np.asarray(sensor.function(st, noise=True), dtype=float).ravel())
        for _ in range(rs.poisson(clutter_rate)):
            zs.append(np.array([rs.uniform(*region[0]), rs.uniform(*region[1])]))
        order = rs.permutation(len(zs))
        zs = [zs[i] for i in order]
        all_dets.append([p3.Detection(z.reshape(-1, 1), timestamp=t, measurement_model=sensor) for z in zs])
        scans.append({"t": float(k), "z": [z.tolist() for z in zs], "truth": [tr[k].tolist() for tr in truths]})

    priors = []
    for s0 in starts:
        mean = s0 + rs.randn(4) * np.array([1.0, 0.3, 1.0, 0.3])
        priors.append({"mean": mean.tolist(), "covar": np.diag([4.0, 0.5, 4.0, 0.5]).tolist()})

    def run(associator_cls):
        hypothesiser = MFAHypothesiser(PDAHypothesiser(predictor, updater, clutter_spatial_density=density,
                                                       prob_detect=pd, prob_gate=pg, normalise=False))
        associator = associator_cls(hypothesiser, slide_window=window)
        tracks = []
        for p in priors:
            comp = TaggedWeightedGaussianState(np.array(p["mean"]).reshape(-1, 1), np.array(p["covar"]),
                                               timestamp=p3.START, weight=Probability(1), tag=[])
            tracks.append(p3.Track([GaussianMixture([comp])]))
        expected = []
        for k, dets in enumerate(all_dets, start=1):
            t = p3.stamp(float(k))
            _captured.clear()
            assoc = associator.associate(list(tracks), list(dets), t)
            best = _captured["best"]
            scan_tracks = []
            for ti, track in enumerate(tracks):
                hyps = assoc[track]
                comps = [h.prediction if not h else updater.update(h) for h in hyps]
                track.append(GaussianMixtureUpdate(components=comps, hypothesis=hyps))
                best_tag, best_cost = best[ti]
                leaves = sorted(({"tag": list(map(int, c.tag)), "log_weight": _log_weight(c.weight)} for c in comps),
                                key=lambda d: d["tag"])
                chosen = next(c for c in comps if list(map(int, c.tag)) == best_tag)
                scan_tracks.append({
                    "leaves": leaves,
                    "best": {"tag": best_tag, "cost": best_cost},
                    "best_state": {"mean": p3.flat(chosen.state_vector),
                                   "covar": np.asarray(chosen.covar, dtype=float).tolist()},
                })
            expected.append({"tracks": scan_tracks})
        return expected

    expected = run(MFADataAssociator)
    expected_exact = run(ExactMFADataAssociator)

    return {"name": name, "kind": kind, "filter": {"type": family}, "transition": tdesc, "sensor": sdesc,
            "pd": pd, "pg": pg, "clutter_density": density, "window": window,
            "priors": priors, "scans": scans, "expected": expected, "expected_exact": expected_exact}


@section
def mfa(out, n_random=40):
    scenarios = []
    for i in range(3):
        scenarios.append(_scenario(f"mfa_parallel_{i}", np.random.RandomState(23_000_000 + i), "parallel"))
        scenarios.append(_scenario(f"mfa_shallow_cross_{i}", np.random.RandomState(23_100_000 + i), "shallow_cross"))
    for i in range(n_random):
        scenarios.append(_scenario(f"mfa_random_{i:03d}", np.random.RandomState(23_200_000 + i), "random"))
    leaves = [len(tr["leaves"]) for s in scenarios for e in s["expected"] for tr in e["tracks"]]
    scans = sum(len(s["scans"]) for s in scenarios)
    _write(out, "mfa.json", {"scenarios": scenarios})
    print(f"mfa.json: {len(scenarios)} scenarios, {scans} scans; histories per track per scan: "
          f"mean {np.mean(leaves):.1f}, max {max(leaves)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="../testdata/phase5")
    ap.add_argument("--only", choices=sorted(SECTIONS), action="append")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only or sorted(SECTIONS):
        SECTIONS[name](args.out)


if __name__ == "__main__":
    main()
