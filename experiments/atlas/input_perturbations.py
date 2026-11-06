#!/usr/bin/env python
"""Input-perturbation response test for the named read-outs (Sec. 3.3).

Perturb events at the pulse level, re-encode through the frozen backbone and the reference
dictionary (expansion 4, k=16, seed 1), and read out the change in named-latent activations
against a paired no-op re-encode control. The test checks the labels of the read-outs from the
input side and demonstrates their use for monitoring.

Perturbations (all at pulse level, then full re-encode):
  P1 inject synthetic auxiliary pulses (+10%, +30% of n_pulses; aux flag=1;
     charge sampled from the event's aux-pulse charge distribution; times
     uniform in the event window; positions copied from a random active pulse);
  P2 random pulse dropout (10%, 30%; compact valid pulses, reduce length);
  P3 global charge scaling (x0.7, x1.3; charge feature += log10(s)/3; flags kept).

Read-out per perturbation: mean change in activation of the named latents
[640 (z_bc), 1006 (z'_bc), 195 (z_aux), 973 (z_bs), 946] and of the 30 highest-|ams| latents,
against a paired no-op re-encode (same events, no perturbation; guards against nondeterminism).

Expected directions: P1 -> 195 up, 640 down; P2 -> 973 down, 640 down; P3 -> 973 tracks the
scale monotonically, 195 flat. A prediction counts as met if the sign is correct and
|Delta| > 3x the no-op spread.

Sanity check: the no-op re-encode must reproduce the cached activations (max abs diff < tol)
before any perturbation runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.atlas.step_runner import Manifest, run_step, _safe_savez, load_backbone_head

WATCHLIST = [640, 1006, 195, 973, 946]


def _cls_l8(backbone, x, l, layer, device, bs):
    """Block-l CLS (token 0) for a batch of pulse inputs, via a capture hook."""
    block = backbone.transformer_blocks[layer - 1]
    outs = []
    cap = {}
    def hook(m, i, o):
        cap["cls"] = o[:, 0, :].detach()
        return o
    for s in range(0, x.shape[0], bs):
        xb = x[s:s + bs].to(device); lb = l[s:s + bs].to(device)
        h = block.register_forward_hook(hook)
        try:
            with torch.no_grad():
                backbone((xb, lb))
        finally:
            h.remove()
        outs.append(cap["cls"].cpu())
    return torch.cat(outs, 0)


def _encode(sae, cls, mu, sigma, device, bs):
    zs = []
    with torch.no_grad():
        for s in range(0, cls.shape[0], bs):
            c = cls[s:s + bs].to(device)
            zs.append(sae.encode((c - mu) / sigma).cpu())
    return torch.cat(zs, 0).numpy()


# ---- pulse perturbations (operate on numpy x (n,seq,feat), l (n,)) ----

def perturb_charge(x, l, scale):
    xp = x.copy()
    seq = x.shape[1]; pos = np.arange(seq)[None, :]
    valid = pos < l[:, None]
    xp[:, :, 1] = np.where(valid, xp[:, :, 1] + np.log10(scale) / 3.0, xp[:, :, 1])
    return xp, l.copy()


def perturb_dropout(x, l, frac, rng):
    xp = np.zeros_like(x); lp = np.zeros_like(l)
    for i in range(x.shape[0]):
        n = int(l[i]); keep = max(1, int(round(n * (1.0 - frac))))
        idx = np.sort(rng.choice(n, size=keep, replace=False)) if n > 0 else np.array([], int)
        xp[i, :len(idx)] = x[i, idx]; lp[i] = len(idx)
    return xp, lp


def perturb_inject_aux(x, l, frac, rng):
    xp = x.copy(); lp = l.copy(); seq = x.shape[1]
    for i in range(x.shape[0]):
        n = int(l[i]); n_add = int(round(n * frac))
        free = seq - n
        n_add = min(n_add, free)
        if n_add <= 0 or n <= 0:
            continue
        aux_mask = x[i, :n, 2] > 0.0
        aux_charges = x[i, :n, 1][aux_mask]
        pool = aux_charges if aux_charges.size > 0 else x[i, :n, 1]  # fall back to any charge
        times = x[i, :n, 0]
        for j in range(n_add):
            src = int(rng.integers(0, n))          # copy DOM/position channels from a real pulse
            row = x[i, src].copy()
            row[0] = rng.uniform(times.min(), times.max()) if times.size > 1 else times[0]  # time in window
            row[1] = pool[int(rng.integers(0, pool.size))]                                   # aux charge
            row[2] = 1.0                                                                      # aux flag on
            xp[i, n + j] = row
        lp[i] = n + n_add
    return xp, lp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from nu_foundation_model_sae.io import load_config
    from nu_foundation_model_sae.fidelity import collect_fidelity_set, angular_error_deg
    from nu_foundation_model_sae.data import batch_auxiliary_metrics
    from nu_foundation_model_sae.splits import resolve_split
    from experiments.atlas.validate_readouts import load_sae, resolve_device

    cfg = load_config(args.config)
    device = resolve_device(args.device or cfg.get("device", "auto"))
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(out_dir / "manifest.json")
    seed = int(cfg.get("random_seed", 123)); rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    layer = int(cfg.get("layer", 8)); bs = int(cfg.get("batch_size", 256))
    n_events = 256 if args.smoke else int(cfg.get("n_events", 3000))
    tol = float(cfg.get("noop_tol", 1e-4))

    backbone, head = load_backbone_head(cfg, device)
    sae, mu, sigma, _ = load_sae(Path(cfg["paths"]["sae_checkpoint"]), device)
    mu, sigma = mu.to(device), sigma.to(device)

    start, end = resolve_split("concept_dev")
    x_t, l_t, truth, base = collect_fidelity_set(head, Path(cfg["paths"]["data_dir"]),
                                                 n_events=n_events * 3, batch_size=bs, device=device,
                                                 start=start, end=end)
    x = x_t.numpy(); l = l_t.numpy().astype(np.int64)
    # stratify over 4 quality-brightness classes: low/high f_aux x dim/bright (median splits)
    m = batch_auxiliary_metrics(x, l, None)
    faux = m["f_aux"]; tq = m["total_charge"]
    aux_hi = faux > np.median(faux); bright = tq > np.median(tq)
    classes = (aux_hi.astype(int) * 2 + bright.astype(int))
    per = max(1, n_events // 4); sel = []
    for c in range(4):
        idxc = np.where(classes == c)[0]
        if idxc.size:
            sel.append(rng.choice(idxc, size=min(per, idxc.size), replace=False))
    sel = np.sort(np.concatenate(sel))[:n_events]
    x, l = x[sel], l[sel]
    # top-30 |ams| latents from the reference-dictionary response scores
    ams = _load_ams(Path(cfg["paths"]["response_scores"]))
    top_ams = [int(k) for k, _ in sorted(ams.items(), key=lambda kv: -abs(kv[1]))[:30]] if ams else []
    report_latents = sorted(set(WATCHLIST + top_ams))

    # baseline encode
    cls0 = _cls_l8(backbone, torch.tensor(x), torch.tensor(l), layer, device, bs)
    z0 = _encode(sae, cls0, mu, sigma, device, bs)

    # --- sanity check: no-op re-encode reproduces baseline ---
    def _criterion(sdir):
        cls_noop = _cls_l8(backbone, torch.tensor(x), torch.tensor(l), layer, device, bs)
        z_noop = _encode(sae, cls_noop, mu, sigma, device, bs)
        d = float(np.max(np.abs(z_noop - z0)))
        noop_spread = np.std(z_noop - z0, axis=0)  # per-latent no-op spread (for the 3x criterion)
        _safe_savez(sdir / "noop.npz", noop_spread=noop_spread)
        res = {"noop_max_abs_diff": d, "tol": tol, "passed": d < tol}
        (sdir / "criterion.json").write_text(json.dumps(res, indent=2))
        manifest.data["criterion"] = res; manifest._flush(); print(json.dumps(res, indent=2), flush=True)
        if not res["passed"]:
            raise RuntimeError(f"no-op re-encode not reproducible: max|dz|={d} >= {tol}")
        return {"noop_spread": noop_spread}
    criterion = run_step("criterion_noop_reencode", _criterion, manifest, out_dir)
    if criterion is None:
        (out_dir / "CRITERION_NOT_MET.txt").write_text("no-op re-encode sanity check failed; input-perturbation analysis skipped.")
        manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); manifest._flush()
        print("SANITY CHECK FAILED -> input-perturbation analysis skipped", flush=True); return
    noop_spread = criterion["noop_spread"]

    perts = {
        "P1_inject_aux_10": lambda: perturb_inject_aux(x, l, 0.10, rng),
        "P1_inject_aux_30": lambda: perturb_inject_aux(x, l, 0.30, rng),
        "P2_dropout_10": lambda: perturb_dropout(x, l, 0.10, rng),
        "P2_dropout_30": lambda: perturb_dropout(x, l, 0.30, rng),
        "P3_charge_0.7": lambda: perturb_charge(x, l, 0.7),
        "P3_charge_1.3": lambda: perturb_charge(x, l, 1.3),
    }

    def _readout(sdir):
        rows = {}
        dpsi = {}
        for name, fn in perts.items():
            xp, lp = fn()
            clsp = _cls_l8(backbone, torch.tensor(xp).float(), torch.tensor(lp), layer, device, bs)
            zp = _encode(sae, clsp, mu, sigma, device, bs)
            dz = zp - z0                               # (n, hidden)
            mean_dz = dz.mean(axis=0)
            with torch.no_grad():
                predp = head((torch.tensor(xp).float().to(device), torch.tensor(lp).to(device)))
            dpsi[name] = float(angular_error_deg(predp, base[sel][:len(lp)].to(device)).mean())
            rows[name] = {lat: {"mean_delta": float(mean_dz[lat]),
                                "noop_spread": float(noop_spread[lat]),
                                "exceeds_3x": bool(abs(mean_dz[lat]) > 3 * noop_spread[lat])}
                          for lat in report_latents}
        out = {"n_events": int(x.shape[0]), "watchlist": WATCHLIST, "top_ams": top_ams,
               "delta_psi_shift_deg": dpsi, "readout": rows}
        (sdir / "readout.json").write_text(json.dumps(out, indent=2))
        manifest.data["readout"] = {"delta_psi_shift_deg": dpsi,
                                    "watchlist_summary": {name: {str(l): rows[name][l]["mean_delta"] for l in WATCHLIST}
                                                          for name in perts}}
        manifest._flush()
        print(json.dumps(manifest.data["readout"], indent=2), flush=True)
    run_step("perturbation_readout", _readout, manifest, out_dir)

    manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); manifest._flush()
    print(json.dumps({"done": [k for k, v in manifest.data["steps"].items() if v.get("status") == "done"],
                      "failed": [k for k, v in manifest.data["steps"].items() if v.get("status") == "failed"]}, indent=2), flush=True)


def _load_ams(path: Path):
    if not path.exists():
        return {}
    out = {}
    for r in csv.DictReader(path.open()):
        lat = r.get("latent") or r.get("feature")
        v = r.get("aux_monotonic_score") or r.get("ams")
        try:
            out[int(float(lat))] = float(v)
        except (TypeError, ValueError):
            continue
    return out


if __name__ == "__main__":
    main()
