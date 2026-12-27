"""Deterministic 12-Branch Noisy-Sensor Inverse Parameter Identification Dataset Generator for BW-PLE-INVERSE-ID-PRISM.

Per branch (all 12 major physical-engineering branches):
  - Offline forward training set: N_train_fwd = 80 HF solves (strictly disjoint)
  - Noisy-sensor direct-inverse training tasks: N_train_inv = 80 tasks x M=4 probes (320 HF solves)
  - Disjoint Mondrian conformal calibration tasks: N_cal = 40 tasks x M=4 probes (160 HF solves)
  - Strictly unseen test tasks: N_test = 20 tasks x M=4 probes (80 HF solves)
  - Dual sensor noise regimes generated independently from true HF readings:
      * Regime A: 2% nominal multiplicative Gaussian sensor noise (sigma = 0.02)
      * Regime B: 5% harsh multiplicative Gaussian sensor noise (sigma = 0.05)
  - Total: 12 branches x 640 HF solves = 7,680 exact < 1e-8 conservation/variational solves!
  - Total unseen inverse-ID evaluations: 12 branches x 20 tasks x 2 noise regimes = 480 tasks/model x 8 models = 3,840!
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
from scipy.stats import qmc

from ple_inverse_id_physics import BRANCHES, HIDDEN_PARAM_SPEC

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

N_FWD_TRAIN = 80
N_INV_TRAIN = 80
N_CAL = 40
N_TEST = 20
M_PROBES = 4
NOISE_LEVELS = (0.02, 0.05)


def _sample_lhs(bounds, n: int, seed: int) -> np.ndarray:
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    u = qmc.LatinHypercube(d=len(bounds), seed=seed).random(n=n)
    return lo + u * (hi - lo)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _generate_sensor_tasks(
    bounds,
    theta_idx: int,
    n_tasks: int,
    hf_fn,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Generate n_tasks independent hidden-theta instances, each probed at M=4 distinct operating controls."""
    rng = np.random.default_rng(seed)
    d = len(bounds)
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)

    # Interior [0.06, 0.94] hidden parameter sampling avoids degenerate hard box-wall boundary pileup
    u_th = qmc.LatinHypercube(d=1, seed=seed + 11).random(n=n_tasks).ravel()
    th_lo, th_hi = lo[theta_idx], hi[theta_idx]
    theta_true = th_lo + (0.06 + 0.88 * u_th) * (th_hi - th_lo)

    U_tasks = np.empty((n_tasks, M_PROBES, d), dtype=float)
    Y_clean = np.empty((n_tasks, M_PROBES), dtype=float)
    cons_errs = np.empty(n_tasks * M_PROBES, dtype=float)

    idx_c = 0
    for i in range(n_tasks):
        # Sample M=4 distinct operating points spanning the observable controls for each specimen
        u_ctrl = qmc.LatinHypercube(d=d, seed=seed + 1000 + i).random(n=M_PROBES)
        X_m = lo + u_ctrl * (hi - lo)
        X_m[:, theta_idx] = theta_true[i]
        for m in range(M_PROBES):
            yi, cerr, _ = hf_fn(X_m[m])
            if not (np.isfinite(yi) and yi > 0.0):
                raise RuntimeError(f"Non-finite HF sensor reading: {yi}")
            if cerr >= 1e-8:
                raise RuntimeError(f"Conservation failure in sensor task: cons_err={cerr:.3e}")
            Y_clean[i, m] = yi
            cons_errs[idx_c] = cerr
            idx_c += 1
        # Store observable operating matrix with neutral midpoint placeholder in hidden slot (zero leakage!)
        U_vis = X_m.copy()
        U_vis[:, theta_idx] = 0.5 * (th_lo + th_hi)
        U_tasks[i] = U_vis

    Y_obs_2 = Y_clean * np.maximum(1.0 + rng.normal(0.0, 0.02, size=Y_clean.shape), 0.2)
    Y_obs_5 = Y_clean * np.maximum(1.0 + rng.normal(0.0, 0.05, size=Y_clean.shape), 0.2)
    return {
        "theta_true": theta_true,
        "U_tasks": U_tasks,
        "Y_clean": Y_clean,
        "Y_obs_02": Y_obs_2,
        "Y_obs_05": Y_obs_5,
        "cons_errs": cons_errs,
    }


def generate_all(master_seed: int = 20261250) -> Dict[str, object]:
    t0_all = time.perf_counter()
    npz_payload: Dict[str, np.ndarray] = {}
    manifest: Dict[str, object] = {
        "schema_version": "bw-ple-inverse-id-prism-v1",
        "master_seed": master_seed,
        "n_branches": len(BRANCHES),
        "n_fwd_train": N_FWD_TRAIN,
        "n_inv_train": N_INV_TRAIN,
        "n_cal": N_CAL,
        "n_test": N_TEST,
        "m_probes": M_PROBES,
        "noise_levels": list(NOISE_LEVELS),
        "total_unseen_id_evals_per_model": len(BRANCHES) * N_TEST * len(NOISE_LEVELS),
        "branches": {},
    }

    total_hf = 0
    for b_idx, (bname, spec) in enumerate(BRANCHES.items()):
        t0 = time.perf_counter()
        bounds = spec["bounds"]
        hf_fn = spec["hf"]
        coarse_fn = spec["coarse"]
        th_spec = HIDDEN_PARAM_SPEC[bname]
        th_idx = int(th_spec["idx"])

        # Offline forward training solves (N=80)
        X_fwd = _sample_lhs(bounds, N_FWD_TRAIN, seed=master_seed + 100 * b_idx + 1)
        y_fwd = np.empty(N_FWD_TRAIN, dtype=float)
        yc_fwd = np.empty(N_FWD_TRAIN, dtype=float)
        ce_fwd = np.empty(N_FWD_TRAIN, dtype=float)
        inv_list = []
        for i in range(N_FWD_TRAIN):
            yi, cerr, _ = hf_fn(X_fwd[i])
            yci, invi = coarse_fn(X_fwd[i])
            if cerr >= 1e-8 or not (np.isfinite(yi) and yi > 0.0):
                raise RuntimeError(f"Forward solve failed in {bname} idx={i}: err={cerr}")
            y_fwd[i] = yi
            yc_fwd[i] = yci
            ce_fwd[i] = cerr
            inv_list.append(invi)
        inv_fwd = np.vstack(inv_list)

        # Strictly disjoint inverse-ID train / cal / test sensor tasks
        tr_t = _generate_sensor_tasks(bounds, th_idx, N_INV_TRAIN, hf_fn, seed=master_seed + 100 * b_idx + 20)
        ca_t = _generate_sensor_tasks(bounds, th_idx, N_CAL, hf_fn, seed=master_seed + 100 * b_idx + 40)
        te_t = _generate_sensor_tasks(bounds, th_idx, N_TEST, hf_fn, seed=master_seed + 100 * b_idx + 60)

        # Verify strict zero overlap of hidden parameter instances across splits
        def _th_set(arr: np.ndarray) -> set:
            return {round(float(v), 10) for v in arr}
        assert len(_th_set(tr_t["theta_true"]) & _th_set(ca_t["theta_true"])) == 0
        assert len(_th_set(tr_t["theta_true"]) & _th_set(te_t["theta_true"])) == 0
        assert len(_th_set(ca_t["theta_true"]) & _th_set(te_t["theta_true"])) == 0

        all_ce = np.concatenate([ce_fwd, tr_t["cons_errs"], ca_t["cons_errs"], te_t["cons_errs"]])
        max_ce = float(np.max(all_ce))
        total_hf += len(all_ce)

        npz_payload[f"{bname}__X_fwd"] = X_fwd
        npz_payload[f"{bname}__y_fwd"] = y_fwd
        npz_payload[f"{bname}__yc_fwd"] = yc_fwd
        npz_payload[f"{bname}__inv_fwd"] = inv_fwd
        npz_payload[f"{bname}__cons_errs"] = all_ce

        for split_nm, td in (("tr", tr_t), ("ca", ca_t), ("te", te_t)):
            npz_payload[f"{bname}__{split_nm}_theta"] = td["theta_true"]
            npz_payload[f"{bname}__{split_nm}_U"] = td["U_tasks"]
            npz_payload[f"{bname}__{split_nm}_Y_clean"] = td["Y_clean"]
            npz_payload[f"{bname}__{split_nm}_Y_02"] = td["Y_obs_02"]
            npz_payload[f"{bname}__{split_nm}_Y_05"] = td["Y_obs_05"]

        elapsed = time.perf_counter() - t0
        manifest["branches"][bname] = {
            "branch": spec["branch"],
            "hidden_param": th_spec["name"],
            "hidden_label": th_spec["label"],
            "hidden_bounds": list(bounds[th_idx]),
            "n_hf_solves": int(len(all_ce)),
            "max_conservation_err": max_ce,
            "gen_seconds": float(elapsed),
        }
        print(
            f"  [{b_idx + 1:2d}/12] {spec['branch']:16s} | {th_spec['name']:10s} | N_hf={len(all_ce)} "
            f"| max_cons={max_ce:.2e} | {elapsed:5.2f}s"
        )

    npz_path = DATA_DIR / "ple_inverse_id_12branch_datasets.npz"
    np.savez_compressed(npz_path, **npz_payload)
    manifest["dataset_file"] = "data/ple_inverse_id_12branch_datasets.npz"
    manifest["dataset_sha256"] = _sha256(npz_path)
    manifest["dataset_bytes"] = int(npz_path.stat().st_size)
    manifest["total_dataset_hf_solves"] = int(total_hf)
    manifest["total_gen_seconds"] = float(time.perf_counter() - t0_all)

    man_path = DATA_DIR / "manifest_ple_inverse_id_sha256.json"
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Saved {npz_path.name} ({manifest['dataset_bytes']} B, sha256={manifest['dataset_sha256'][:16]}..., "
        f"{total_hf} HF solves) in {manifest['total_gen_seconds']:.2f}s"
    )
    return manifest


if __name__ == "__main__":
    generate_all()
