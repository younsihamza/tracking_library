#!/usr/bin/env python3
"""Stone Soup reference data for parity tests written outside the phase scripts.

Sections, each writing one JSON file under --out:

    reduce_mixture.json   Stone Soup's gm_reduce_single (the moment-matching
                          reduction of a Gaussian mixture to one Gaussian that its
                          PDA and JPDA updaters use) on random mixtures.

New sections are written the same way as scripts/gen_phase6.py: seeded per
scenario, deterministic for a given Stone Soup version, with infinity written as
null.

Usage:
    (cd scripts && ../venv/bin/python gen_parity.py --out ../testdata/parity)

Output is deterministic for a given Stone Soup version.
"""
import argparse
import json
import os

import numpy as np
import stonesoup
from stonesoup.functions import gm_reduce_single
from stonesoup.types.array import StateVectors

SECTIONS = {}


def section(fn):
    SECTIONS[fn.__name__] = fn
    return fn


def _write(out, name, payload):
    payload = {"stonesoup_version": stonesoup.__version__, **payload}
    with open(os.path.join(out, name), "w") as f:
        json.dump(payload, f, separators=(",", ":"))


def _rand_pd(rs, n, scale):
    """A random symmetric positive-definite matrix with eigenvalues near scale."""
    a = rs.randn(n, n)
    return scale * (a @ a.T / n + 0.05 * np.eye(n))


# --- reduce_mixture ---------------------------------------------------------

REDUCE_BASE = 41_000_000


def _reduce_scenario(idx):
    rs = np.random.RandomState(REDUCE_BASE + idx)
    np.random.seed(int(rs.randint(1, 2**31 - 1)))
    kind = ["generic", "single", "identical", "dominant", "tiny_weights", "separated", "scales"][idx % 7]
    n = int(rs.choice([1, 2, 3, 4, 4, 6]))
    k = 1 if kind == "single" else int(rs.randint(2, 9))

    centre = rs.randn(n) * 5
    spread = {"identical": 1e-9, "separated": 500.0}.get(kind, 3.0)
    means = np.stack([centre + rs.randn(n) * spread for _ in range(k)])      # k × n
    if kind == "scales":
        covars = [_rand_pd(rs, n, 10 ** rs.uniform(-3, 3)) for _ in range(k)]
    else:
        covars = [_rand_pd(rs, n, 10 ** rs.uniform(-1, 1)) for _ in range(k)]
    if kind == "identical":
        covars = [covars[0] + 1e-12 * rs.randn(n, n) for _ in range(k)]
        covars = [(c + c.T) / 2 for c in covars]

    if kind == "dominant":
        w = rs.rand(k) * 1e-3
        w[int(rs.randint(k))] = 1.0
    elif kind == "tiny_weights":
        w = 10 ** rs.uniform(-14, -2, k)         # span many orders of magnitude; they do not sum to 1
    else:
        w = rs.rand(k) + 0.01
    w = w * float(10 ** rs.uniform(-3, 3))        # weights need not be normalised

    means_sv = StateVectors(means.T)              # n × k, as Stone Soup expects
    covar_stack = np.stack(covars, axis=2)        # n × n × k
    mean, covar = gm_reduce_single(means_sv, covar_stack, np.array(w))
    mean = np.asarray(mean, dtype=float).ravel()
    covar = np.asarray(covar, dtype=float)
    return {
        "name": f"{kind}_{idx}",
        "kind": kind,
        "dim": n,
        "means": means.tolist(),
        "covars": [c.tolist() for c in covars],
        "weights": [float(x) for x in w],
        "mean": mean.tolist(),
        "covar": covar.tolist(),
    }


@section
def reduce_mixture(out, n=210):
    scenarios = [_reduce_scenario(i) for i in range(n)]
    _write(out, "reduce_mixture.json", {"scenarios": scenarios})
    kinds = sorted({s["kind"] for s in scenarios})
    print(f"reduce_mixture: {len(scenarios)} mixtures ({', '.join(kinds)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="../testdata/parity")
    ap.add_argument("--only", choices=sorted(SECTIONS), action="append")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.only or sorted(SECTIONS):
        SECTIONS[name](args.out)


if __name__ == "__main__":
    main()
