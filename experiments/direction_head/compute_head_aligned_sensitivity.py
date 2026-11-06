#!/usr/bin/env python
"""Head-aligned sensitivity basis of the frozen direction head at the layer-8 CLS site (Appendix A.3).

The direction head's computation is not organized around any of the nine human-named
concepts tested. This analysis characterizes the head-aligned directions functionally
(dictionary-independently, via the head's Jacobian) and compares them with named probes,
PCA axes and SAE decoder directions.

Exploratory by design: it proposes candidate structure and does not validate new
concepts.

Runtime: every step is wrapped so that a crash logs the error, writes a partial marker and
continues; all caches are computed once up front and checkpointed to disk; a top-level
manifest.json records done/failed/skipped per step; no step depends on a threshold from
another step's output. Failures are logged and never block later steps.

Object of study: the head's local sensitivity J_i = d(unit output)/d(h_i) at the layer-8
CLS activation, in the 256-d normalized frame (mu/sigma of the reference dictionary, the
frame in which the named probes, PCA axes and SAE decoders all live). Everything is
compared to this Jacobian.

Inputs: a YAML config (configs/head_aligned_sensitivity.yaml). Outputs: per-step
directories with JSON/NPZ results, cached arrays and manifest.json in --output-dir.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------------------
# Fault-tolerant step harness + manifest
# ---------------------------------------------------------------------------

class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, Any] = {"steps": {}, "sanity": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._flush()

    def _flush(self) -> None:
        self.data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, default=str))
        tmp.replace(self.path)

    def set_step(self, name: str, status: str, **info: Any) -> None:
        self.data["steps"][name] = {"status": status, **info}
        self._flush()

    def set_sanity(self, name: str, **info: Any) -> None:
        self.data["sanity"][name] = info
        self._flush()


def run_step(name: str, fn: Callable[[], Any], manifest: Manifest, out_dir: Path) -> Any:
    """Run one step guarded: log start, catch any exception, write a partial
    marker, update the manifest, and return None on failure so the run continues."""
    sdir = out_dir / name
    sdir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}\n[step] {name} START\n{'='*70}", flush=True)
    t0 = time.time()
    try:
        result = fn(sdir)
        dt = time.time() - t0
        manifest.set_step(name, "done", seconds=round(dt, 1))
        print(f"[step] {name} DONE in {dt:.1f}s", flush=True)
        return result
    except Exception as exc:  # noqa: BLE001 -- a failing step must not abort the run
        dt = time.time() - t0
        tb = traceback.format_exc()
        (sdir / "FAILED.txt").write_text(tb)
        manifest.set_step(name, "failed", seconds=round(dt, 1), error=str(exc))
        print(f"[step] {name} FAILED in {dt:.1f}s: {exc}\n{tb}", flush=True)
        return None


def _safe_savez(path: Path, **arrays: Any) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Caches (computed once, checkpointed)
# ---------------------------------------------------------------------------

def build_caches(cfg: dict[str, Any], out_dir: Path, manifest: Manifest) -> dict[str, Any]:
    """Compute and checkpoint every expensive input once. Each sub-block is guarded
    so a partial cache still lets later steps run on whatever is available."""
    import torch
    from torch.func import jacrev, vmap

    from nu_foundation_model_sae.cache import collect_or_load_split
    from nu_foundation_model_sae.concept_validation.geometry import DetectorGeometry
    from nu_foundation_model_sae.fidelity import angular_error_deg, build_directional_head
    from nu_foundation_model_sae.io import load_config as _lc, load_polarbert_model
    from experiments.functionally_trained_dictionaries.train_dictionary import head_from_cls
    from experiments.atlas.validate_readouts import encode_sae, load_sae, resolve_device

    device = resolve_device(cfg.get("device", "auto"))
    layer = int(cfg["layer"])
    data_dir = Path(cfg["paths"]["data_dir"])
    cache_root = Path(cfg["paths"]["cache_root"])
    seed = int(cfg.get("random_seed", 123))
    np.random.seed(seed); torch.manual_seed(seed)
    cdir = out_dir / "caches"; cdir.mkdir(parents=True, exist_ok=True)
    C: dict[str, Any] = {"device": device, "layer": layer, "cdir": cdir}

    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found.")
    for p in backbone.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = False
    C["head"] = head
    C["backbone"] = backbone  # lets the held-out step build concept_test if uncached

    # The reference dictionary's normalization frame (mu/sigma) is a hard prerequisite
    # (every step works in this frame) and may abort the run. The two functionally
    # trained dictionaries are optional (guarded).
    act_sae, mu, sigma, _ = load_sae(Path(cfg["paths"]["activation_sae"]), device)
    C["mu"], C["sigma"] = mu, sigma
    mu_d, sigma_d = mu.to(device), sigma.to(device)
    dicts: dict[str, Any] = {"activation": (act_sae, mu, sigma)}
    for name, key in (("functionally_trained_oneshot", "functionally_preserving_sae"), ("reconstruction_anchored", "reconstruction_anchored_sae")):
        try:
            s, m, sg, _ = load_sae(Path(cfg["paths"][key]), device)
            dicts[name] = (s, m, sg)
        except Exception as exc:  # noqa: BLE001
            print(f"[cache] could not load {name}: {exc}", flush=True)
    C["dicts"] = dicts

    def collect(split: str) -> dict[str, Any]:
        acts, directions, charges, lengths, aux, meta = collect_or_load_split(
            model=backbone, data_dir=data_dir, split_name=split, layers=[layer],
            batch_size=int(cfg["data_batch_size"]), device=device, output_root=cache_root,
            use_cache=True, random_seed=seed)
        return {"h_raw": acts[layer].float(), "directions": directions, "lengths": lengths, "aux": aux}

    def head_pred(h_raw_t) -> np.ndarray:
        outs, bs = [], int(cfg["data_batch_size"])
        for s in range(0, h_raw_t.shape[0], bs):
            outs.append(head_from_cls(head, h_raw_t[s:s + bs].to(device)).detach().cpu().numpy())
        return np.concatenate(outs)

    def unit_head_norm(hn):
        # Use the head_from_cls path and force a flat (3,) output: the DirectionalHead
        # keeps a leading singleton dim, which would give jacrev/vmap outputs of shape
        # (b,1,3,256). reshape(-1) guarantees jacrev -> (3,256).
        out = head_from_cls(head, (hn * sigma_d + mu_d).unsqueeze(0))
        return out.reshape(-1)

    # --- defaults, so that a failed sub-cache leaves a well-defined (empty) value and
    #     the steps that need it fail safely instead of aborting the run ---
    C.update({"dev": None, "h_norm_dev": None, "truth_dev": None, "cos_zenith_dev": None,
              "azimuth_dev": None, "delta_psi_dev": None, "J_dev": None, "jac_idx": None,
              "codes_dev": {}, "dev_bank": None, "bank_names": [],
              "named": {"C": np.zeros((256, 0), dtype=np.float32), "names": []}})
    h_raw = None

    def _guard(label: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            print(f"[cache] {label} FAILED (continuing): {exc}\n{traceback.format_exc()}", flush=True)
            manifest.data.setdefault("cache_failures", {})[label] = str(exc)
            manifest._flush()

    def _labels():
        nonlocal h_raw
        dev = collect("concept_dev"); C["dev"] = dev
        h_raw = dev["h_raw"].to(device)
        h_norm = ((h_raw - mu) / sigma).cpu().numpy().astype(np.float32); C["h_norm_dev"] = h_norm
        directions = dev["directions"].cpu().numpy() if hasattr(dev["directions"], "cpu") else np.asarray(dev["directions"])
        az, zen = directions[:, 0].astype(np.float64), directions[:, 1].astype(np.float64)
        C["truth_dev"] = np.stack([np.sin(zen) * np.cos(az), np.sin(zen) * np.sin(az), np.cos(zen)], axis=1).astype(np.float32)
        C["cos_zenith_dev"] = np.cos(zen).astype(np.float32); C["azimuth_dev"] = az.astype(np.float32)
        with torch.no_grad():
            pred = head_pred(h_raw)
            C["delta_psi_dev"] = angular_error_deg(torch.tensor(pred), torch.tensor(C["truth_dev"])).cpu().numpy().astype(np.float32)
        _safe_savez(cdir / "labels_dev.npz", h_norm=h_norm, truth=C["truth_dev"],
                    cos_zenith=C["cos_zenith_dev"], azimuth=C["azimuth_dev"], delta_psi=C["delta_psi_dev"])
    _guard("labels_dev", _labels)

    def _jacobian():
        if C["h_norm_dev"] is None:
            raise RuntimeError("h_norm_dev missing (labels_dev failed)")
        h_norm = C["h_norm_dev"]
        n_jac = min(int(cfg["training"]["n_jacobian"]), h_norm.shape[0])
        jac_idx = np.sort(np.random.default_rng(seed).choice(h_norm.shape[0], size=n_jac, replace=False))
        C["jac_idx"] = jac_idx
        jac_fn = vmap(jacrev(unit_head_norm))
        hn_t = torch.tensor(h_norm, device=device); bs = int(cfg["training"].get("jac_batch", 512)); Js = []
        with torch.no_grad():
            for s in range(0, n_jac, bs):
                Js.append(jac_fn(hn_t[jac_idx[s:s + bs]]).detach().cpu().numpy().astype(np.float32))
        J = np.concatenate(Js, axis=0)
        # Guarantee shape (n, out=3, in=256): drop stray singleton axes, then orient
        # by the unambiguous 3-vs-256 sizes.
        J = np.squeeze(J)
        if J.ndim == 3 and J.shape[1] != 3 and J.shape[2] == 3:
            J = np.transpose(J, (0, 2, 1))
        if not (J.ndim == 3 and J.shape[1] == 3 and J.shape[2] == C["h_norm_dev"].shape[1]):
            raise RuntimeError(f"unexpected Jacobian shape {J.shape}; want (n,3,{C['h_norm_dev'].shape[1]})")
        C["J_dev"] = J.astype(np.float32)
        _safe_savez(cdir / "jacobian_dev.npz", J=C["J_dev"], idx=jac_idx)
    _guard("jacobian_dev", _jacobian)

    def _codes():
        if h_raw is None:
            raise RuntimeError("h_raw missing (labels_dev failed)")
        codes = {}
        for name, (s, m, sg) in dicts.items():
            try:
                codes[name] = encode_sae(s, h_raw.cpu(), m, sg, device, int(cfg["data_batch_size"]))
            except Exception as exc:  # noqa: BLE001
                print(f"[cache] encode {name} failed: {exc}", flush=True)
        C["codes_dev"] = codes
    _guard("codes_dev", _codes)

    geo_holder: dict[str, Any] = {}

    def _bank():
        geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))
        geo_holder["geo"] = geo
        bank, names = _pulse_feature_bank(data_dir, "concept_dev", geo, int(cfg["data_batch_size"]), cfg)
        # The bank (a fresh IceCubeDataset pass) must row-align with h_norm_dev
        if C["h_norm_dev"] is not None and bank.shape[0] != C["h_norm_dev"].shape[0]:
            manifest.data.setdefault("cache_failures", {})["pulse_bank_align"] = \
                f"bank {bank.shape[0]} != h_norm {C['h_norm_dev'].shape[0]}"
            manifest._flush()
            raise RuntimeError(f"pulse bank length {bank.shape[0]} != h_norm_dev {C['h_norm_dev'].shape[0]} -- refusing to mis-align")
        C["dev_bank"], C["bank_names"] = bank, names
        _safe_savez(cdir / "pulse_bank_dev.npz", bank=bank, names=np.array(names, dtype=object))
    _guard("pulse_bank_dev", _bank)

    def _named():
        C["named"] = _named_directions(cfg, C, dicts)
        _safe_savez(cdir / "named_directions.npz", C=C["named"]["C"], names=np.array(C["named"]["names"], dtype=object))
    _guard("named_directions", _named)

    manifest.data["n_events_dev"] = int(C["h_norm_dev"].shape[0]) if C["h_norm_dev"] is not None else 0
    manifest.data["n_jacobian"] = int(C["J_dev"].shape[0]) if C["J_dev"] is not None else 0
    manifest.data["dicts_loaded"] = list(dicts)
    manifest.data["bank_features"] = C["bank_names"]
    manifest.data["named_directions"] = C["named"]["names"]
    manifest.data["pulse_bank_note"] = ("open-vocabulary regressions (steps 5/6) run only over events with all "
                                        "features finite, i.e. morphology-precut-passing (higher-activity) events; "
                                        "GBM would tolerate NaN but the isfinite mask is applied uniformly.")
    manifest._flush()
    return C


def _pulse_feature_bank(data_dir: Path, split: str, geo, batch_size: int, cfg: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """~35 per-event physical features from raw pulses (no backbone), combining the
    geometry, morphology and auxiliary banks with a few timing features. Any feature
    that errors is dropped, so the bank is best-effort."""
    from polarbert.icecube_dataset import IceCubeDataset
    from nu_foundation_model_sae.concept_validation.geometry import batch_geometry_metrics
    from nu_foundation_model_sae.concept_validation.morphology import batch_morphology_metrics
    from nu_foundation_model_sae.data import batch_auxiliary_metrics, raw_charge_from_feature
    from nu_foundation_model_sae.splits import resolve_split

    start, end = resolve_split(split)
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    parts: dict[str, list[np.ndarray]] = {}
    key_batches: dict[str, int] = {}   # how many batches produced each key
    n_batches = 0
    for (x, lengths), (y, _c) in iter(dataset):
        bsz = int(np.asarray(lengths).shape[0])
        feats: dict[str, np.ndarray] = {}
        for extractor in (
            lambda: batch_auxiliary_metrics(x, lengths, y),
            lambda: batch_geometry_metrics(x, lengths, geo),
            lambda: batch_morphology_metrics(x, lengths, geo),
            lambda: _timing_features(x, lengths, raw_charge_from_feature),
        ):
            try:
                feats.update(extractor())
            except Exception:  # noqa: BLE001
                pass
        for k, v in feats.items():
            arr = np.asarray(v, dtype=np.float32)
            if arr.shape[0] != bsz:   # never let a wrong-length column into the bank
                continue
            parts.setdefault(k, []).append(arr)
            key_batches[k] = key_batches.get(k, 0) + 1
        n_batches += 1
    # Keep only keys that appeared in every batch (else np.stack would fail on ragged
    # columns). Drop boolean/auxiliary-flag helpers and label-derived columns.
    drop = {"precut_pass", "n_hit_doms", "n_hit_strings", "cos_zenith", "abs_cos_zenith",
            "zenith", "azimuth", "angular_error", "padding_fraction", "original_n_pulses"}
    names = [k for k in sorted(parts) if k not in drop and key_batches.get(k, 0) == n_batches]
    dropped = [k for k in sorted(parts) if k not in names and k not in drop]
    if dropped:
        print(f"[pulse_bank] dropped ragged/partial features (not in all {n_batches} batches): {dropped}", flush=True)
    cols, kept = [], []
    ref_len = None
    for k in names:
        col = np.concatenate(parts[k]).astype(np.float32)
        col = np.where(np.isfinite(col), col, np.nan)
        if ref_len is None:
            ref_len = col.shape[0]
        if col.shape[0] != ref_len:   # skip any residual length mismatch
            print(f"[pulse_bank] skip {k}: len {col.shape[0]} != {ref_len}", flush=True)
            continue
        cols.append(col); kept.append(k)
        if k == "total_charge":
            cols.append(np.log1p(np.clip(col, 0, None)).astype(np.float32)); kept.append("log_total_charge")
    bank = np.stack(cols, axis=1) if cols else np.zeros((0, 0), dtype=np.float32)
    return bank, kept


def _timing_features(x: np.ndarray, lengths: np.ndarray, raw_charge_from_feature) -> dict[str, np.ndarray]:
    """Charge-weighted timing features that the named vocabulary omits."""
    TIME_SCALE_NS = 3.0e4
    bsz, seq, _ = x.shape
    pos = np.arange(seq)[None, :]
    valid = pos < lengths[:, None]
    non_aux = valid & (x[:, :, 2] <= 0.0)
    q = (raw_charge_from_feature(x[:, :, 1]) * non_aux).astype(np.float64)
    t = x[:, :, 0].astype(np.float64) * TIME_SCALE_NS
    qsum = q.sum(axis=1)
    safe = np.maximum(qsum, 1e-12)
    tbar = (q * t).sum(axis=1) / safe
    # early-vs-late charge asymmetry (before/after charge-weighted mean time)
    early = (q * (t <= tbar[:, None])).sum(axis=1)
    late = (q * (t > tbar[:, None])).sum(axis=1)
    asym = (early - late) / safe
    # charge Gini (concentration)
    def gini(qrow):
        s = np.sort(qrow[qrow > 0])
        n = s.size
        if n == 0:
            return np.nan
        return float((2 * np.arange(1, n + 1) - n - 1).dot(s) / (n * s.sum() + 1e-12))
    gini_arr = np.array([gini(q[i]) for i in range(bsz)], dtype=np.float64)
    return {
        "charge_time_mean": tbar.astype(np.float32),
        "early_late_asym": asym.astype(np.float32),
        "charge_gini": gini_arr.astype(np.float32),
    }


def _named_directions(cfg: dict[str, Any], C: dict[str, Any], dicts: dict[str, Any]) -> dict[str, Any]:
    """Assemble the named-direction matrix C (columns = unit vectors in the
    normalized 256-d frame): linear probes for named concepts, PCA axes 1-20,
    and decoder directions of validated read-outs."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from nu_foundation_model_sae.concept_validation.pca_baseline import load_pca_model

    Hn = C["h_norm_dev"]  # (N,256) normalized
    aux = C["dev"]["aux"]
    bank_names = C["bank_names"]
    bank = C["dev_bank"]

    def bankcol(name: str) -> np.ndarray | None:
        return bank[:, bank_names.index(name)] if name in bank_names else None

    targets: dict[str, np.ndarray] = {}
    targets["zenith_cos"] = C["cos_zenith_dev"]
    targets["azimuth_sin"] = np.sin(C["azimuth_dev"])
    targets["azimuth_cos"] = np.cos(C["azimuth_dev"])
    targets["error_deltapsi"] = C["delta_psi_dev"]
    for nm in ("total_charge", "log_total_charge", "n_pulses", "f_aux", "q_aux", "z_c",
               "linefit_speed", "linearity"):
        col = bankcol(nm)
        if col is not None:
            targets[nm] = col
    names, vecs = [], []
    scaler = StandardScaler().fit(Hn)
    Hs = scaler.transform(Hn)
    for nm, yv in targets.items():
        m = np.isfinite(yv)
        if m.sum() < 1000:
            continue
        try:
            w = Ridge(alpha=1.0).fit(Hs[m], (yv[m] - yv[m].mean())).coef_
            w = w / scaler.scale_  # back to normalized-frame direction
            n = np.linalg.norm(w)
            if n > 1e-9:
                names.append(f"probe_{nm}"); vecs.append(w / n)
        except Exception:  # noqa: BLE001
            pass
    # PCA axes 1..20, only if the PCA model shares the reference dictionary's mu/sigma
    # frame; otherwise the columns live in a different scaling and would bias the
    # subspace-overlap number, so they are skipped (and logged).
    try:
        pca = load_pca_model(Path(cfg["paths"]["pca_model"]))
        act_mu = np.asarray(C["mu"].detach().cpu().numpy() if hasattr(C["mu"], "detach") else C["mu"]).reshape(-1)
        act_sig = np.asarray(C["sigma"].detach().cpu().numpy() if hasattr(C["sigma"], "detach") else C["sigma"]).reshape(-1)
        same_frame = (np.allclose(np.asarray(pca.mu).reshape(-1), act_mu, atol=1e-3, rtol=1e-3)
                      and np.allclose(np.asarray(pca.sigma).reshape(-1), act_sig, atol=1e-3, rtol=1e-3))
        if not same_frame:
            print("[named] PCA model mu/sigma differ from the reference-dictionary frame; skipping PCA columns "
                  "(would bias the overlap).", flush=True)
        else:
            for j in range(min(20, pca.components.shape[0])):
                v = np.asarray(pca.components[j], dtype=np.float64)
                v = v / (np.linalg.norm(v) + 1e-12)
                names.append(f"pca_{j+1}"); vecs.append(v)
    except Exception as exc:  # noqa: BLE001
        print(f"[named] PCA load failed: {exc}", flush=True)
    # decoder directions of validated read-outs (reference dictionary), in the normalized frame
    try:
        act_sae = dicts["activation"][0]
        W = act_sae.decoder.weight.detach().cpu().numpy()  # (256, hidden)
        for lat in [int(x) for x in cfg.get("named_sae_latents", [640, 973, 195, 1006])]:
            if lat < W.shape[1]:
                v = W[:, lat].astype(np.float64)
                v = v / (np.linalg.norm(v) + 1e-12)
                names.append(f"sae_dec_{lat}"); vecs.append(v)
    except Exception as exc:  # noqa: BLE001
        print(f"[named] SAE decoder dirs failed: {exc}", flush=True)
    Cmat = np.stack(vecs, axis=1) if vecs else np.zeros((Hn.shape[1], 0))
    return {"C": Cmat.astype(np.float32), "names": names}


# ---------------------------------------------------------------------------
# Consistency checks (logged, non-fatal)
# ---------------------------------------------------------------------------

def sanity_checks(cfg: dict[str, Any], C: dict[str, Any], manifest: Manifest) -> None:
    import torch
    from torch.func import jacrev
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
    from experiments.atlas.validate_readouts import auroc_from_scores
    from experiments.functionally_trained_dictionaries.train_dictionary import head_from_cls

    head = C["head"]; mu_d = C["mu"].to(C["device"]); sigma_d = C["sigma"].to(C["device"])

    # 1. Jacobian correctness: autograd vs finite difference on 100 events
    try:
        def unit_head_norm(hn):
            return head_from_cls(head, (hn * sigma_d + mu_d).unsqueeze(0)).reshape(-1)
        hn = torch.tensor(C["h_norm_dev"][:100], device=C["device"])
        eps = 1e-3
        maxdisc = 0.0
        for i in range(hn.shape[0]):
            Ja = jacrev(unit_head_norm)(hn[i]).detach().cpu().numpy()
            for d in np.random.default_rng(0).choice(256, size=8, replace=False):
                e = torch.zeros(256, device=C["device"]); e[d] = eps
                fd = ((unit_head_norm(hn[i] + e) - unit_head_norm(hn[i] - e)) / (2 * eps)).detach().cpu().numpy()
                maxdisc = max(maxdisc, float(np.abs(Ja[:, d] - fd).max()))
        manifest.set_sanity("jacobian_fd", max_discrepancy=maxdisc, ok=bool(maxdisc < 1e-3))
    except Exception as exc:  # noqa: BLE001
        manifest.set_sanity("jacobian_fd", error=str(exc))

    # 2. frozen-parameter review
    try:
        n_req = sum(int(p.requires_grad) for p in head.parameters())
        manifest.set_sanity("frozen_review", head_params_requiring_grad=n_req, ok=bool(n_req == 0))
    except Exception as exc:  # noqa: BLE001
        manifest.set_sanity("frozen_review", error=str(exc))

    # 3. reproduce the z_bc (latent 640) clean-vs-auxiliary AUROC on concept_dev (~0.913)
    try:
        z = C["codes_dev"]["activation"]
        aux = C["dev"]["aux"]
        clean = mask_from_cuts(aux, {"f_aux_max": 0.05, "q_aux_max": 0.05})
        strong = mask_from_cuts(aux, {"f_aux_min": 0.80, "q_aux_min": 0.80})
        b = clean | strong
        a = auroc_from_scores(clean[b], z[b, 640])
        manifest.set_sanity("sae640_auroc", auroc=float(a), ok=bool(abs(a - 0.913) < 0.02))
    except Exception as exc:  # noqa: BLE001
        manifest.set_sanity("sae640_auroc", error=str(exc))

    # 4. zenith probe recovers cos(zenith)
    try:
        names = C["named"]["names"]
        if "probe_zenith_cos" in names:
            v = C["named"]["C"][:, names.index("probe_zenith_cos")]
            proj = C["h_norm_dev"] @ v
            r = float(np.corrcoef(proj, C["cos_zenith_dev"])[0, 1])
            manifest.set_sanity("zenith_probe", corr=r, ok=bool(abs(r) > 0.5))
        else:
            manifest.set_sanity("zenith_probe", note="probe_zenith_cos absent")
    except Exception as exc:  # noqa: BLE001
        manifest.set_sanity("zenith_probe", error=str(exc))


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def training_geometry(C: dict[str, Any], cfg: dict[str, Any]):
    def run(sdir: Path):
        J = C["J_dev"]  # (n,3,256)
        n = J.shape[0]
        stacked = J.reshape(n * 3, J.shape[2])  # rows of all per-event Jacobians
        U, S, Vt = np.linalg.svd(stacked, full_matrices=False)
        spectrum = (S ** 2) / (S ** 2).sum()
        # per-event effective rank (participation ratio of singular values of each 3x256)
        eff = []
        for i in range(n):
            s = np.linalg.svd(J[i], compute_uv=False)
            p = s ** 2
            eff.append(float((p.sum() ** 2) / (p ** 2).sum() + 1e-12))
        top = Vt[:int(cfg["training"]["top_k"])]  # (k,256) head-aligned input directions
        _safe_savez(sdir / "jacobian_geometry.npz", singular_values=S, spectrum=spectrum,
                    top_directions=top, per_event_eff_rank=np.array(eff))
        summary = {"n_jacobian": n, "spectrum_top10": spectrum[:10].tolist(),
                   "cum_var_top4": float(spectrum[:4].sum()), "cum_var_top8": float(spectrum[:8].sum()),
                   "cum_var_top16": float(spectrum[:16].sum()),
                   "mean_eff_rank": float(np.nanmean(eff)), "median_eff_rank": float(np.nanmedian(eff)),
                   "n_events_eff_rank_nan": int(np.isnan(eff).sum())}
        (sdir / "summary.json").write_text(json.dumps(summary, indent=2))
        _fig_spectrum(sdir / "F1_sensitivity_spectrum.png", spectrum, eff)
        C["top_dirs"] = top
        print(json.dumps(summary, indent=2), flush=True)
        return summary
    return run


def _ortho_basis(M: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Rank-tolerant orthonormal basis of the column space of M (256 x m), via
    SVD, so that a rank-deficient named matrix cannot pad the span and inflate the
    subspace-overlap R2 (as reduced QR would)."""
    if M.size == 0 or M.shape[1] == 0:
        return np.zeros((M.shape[0], 0))
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    r = int(np.sum(S > (tol * (S[0] if S.size else 1.0))))
    return U[:, :max(r, 0)]


def readout_span(C: dict[str, Any], cfg: dict[str, Any]):
    def run(sdir: Path):
        top = C.get("top_dirs")
        if top is None:
            J = C["J_dev"]; _, _, Vt = np.linalg.svd(J.reshape(-1, J.shape[2]), full_matrices=False)
            top = Vt[:16]
        Cn = C["named"]["C"]  # (256, m)
        results = {}
        # subspace overlap: R2 of projecting head-aligned directions onto span(C_named)
        if Cn.shape[1] > 0:
            Q = _ortho_basis(Cn)  # rank-tolerant orthonormal basis of named span
            for k in (4, 8, 16):
                V = top[:k].T  # (256,k)
                proj = Q @ (Q.T @ V)
                r2 = float((proj ** 2).sum() / max((V ** 2).sum(), 1e-12))
                results[f"named_overlap_R2_k{k}"] = r2
            # principal angles between the top-8 head-aligned subspace and the named span
            try:
                s = np.linalg.svd(Q.T @ top[:8].T, compute_uv=False)
                results["principal_angles_deg_k8"] = np.degrees(np.arccos(np.clip(s, 0, 1))).tolist()
            except Exception:  # noqa: BLE001
                pass
            # per-named-direction: |cos| with the top head-aligned direction
            per = {}
            for j, nm in enumerate(C["named"]["names"]):
                per[nm] = float(np.abs(top[0] @ Cn[:, j]))
            results["per_named_abscos_with_v1"] = dict(sorted(per.items(), key=lambda kv: -kv[1]))
        # per-dictionary: overlap of each dictionary's causal-latent decoder directions with the head-aligned subspace
        results["per_dictionary"] = _dict_overlap(C, cfg, top[:8])
        (sdir / "readout_span.json").write_text(json.dumps(results, indent=2))
        _fig_overlap(sdir / "F2_causal_vs_named_overlap.png", results)
        print(json.dumps({k: v for k, v in results.items() if "R2" in k}, indent=2), flush=True)
        return results
    return run


def _dict_overlap(C: dict[str, Any], cfg: dict[str, Any], causal_sub: np.ndarray) -> dict[str, Any]:
    out = {}
    causal_latents = cfg.get("dictionary_causal_latents", {})
    Q = _ortho_basis(causal_sub.T)  # (256,<=8) rank-tolerant orthonormal basis of the head-aligned subspace
    for name, (sae, m, sg) in C["dicts"].items():
        try:
            W = sae.decoder.weight.detach().cpu().numpy()
            lats = [int(x) for x in causal_latents.get(name, [])]
            vals = []
            for lat in lats:
                if lat < W.shape[1]:
                    v = W[:, lat]; v = v / (np.linalg.norm(v) + 1e-12)
                    vals.append(float(np.linalg.norm(Q.T @ v)))  # cos of angle to subspace
            out[name] = {"latents": lats, "subspace_cos": vals,
                         "mean_subspace_cos": float(np.mean(vals)) if vals else float("nan")}
        except Exception as exc:  # noqa: BLE001
            out[name] = {"error": str(exc)}
    return out


def intervention_perturbation(C: dict[str, Any], cfg: dict[str, Any]):
    def run(sdir: Path):
        import torch
        head = C["head"]; mu_d = C["mu"].to(C["device"]); sigma_d = C["sigma"].to(C["device"])
        top = C.get("top_dirs")
        if top is None:
            J = C["J_dev"]; _, _, Vt = np.linalg.svd(J.reshape(-1, J.shape[2]), full_matrices=False); top = Vt[:16]
        idx = C["jac_idx"]
        hn = torch.tensor(C["h_norm_dev"][idx], device=C["device"])
        truth = C["truth_dev"][idx]
        step = float(cfg["intervention"]["step"])

        def unit(hn_batch):
            raw = hn_batch * sigma_d + mu_d
            x = head.fc2(head.relu(head.fc1(raw)))
            return (x / (torch.sqrt((x ** 2).sum(1, keepdim=True)) + 1e-8))

        with torch.no_grad():
            base = unit(hn).cpu().numpy()
        rot_axes_per_dir = {}
        results = {}
        # global reference axes against which to test coherence
        z_axis = np.array([0, 0, 1.0])
        mean_axis = base.mean(0); mean_axis /= (np.linalg.norm(mean_axis) + 1e-12)
        for j in range(min(int(cfg["intervention"]["n_dirs"]), top.shape[0])):
            v = torch.tensor(top[j], device=C["device"], dtype=hn.dtype)
            with torch.no_grad():
                plus = unit(hn + step * v).cpu().numpy()
                minus = unit(hn - step * v).cpu().numpy()
            # induced rotation axis per event = base x plus (normalized)
            ax = np.cross(base, plus)
            nrm = np.linalg.norm(ax, axis=1, keepdims=True)
            ax = ax / np.maximum(nrm, 1e-12)
            mean_ax = ax.mean(0); conc = float(np.linalg.norm(mean_ax))  # concentration in [0,1]
            # alignment of induced displacement with candidate mechanisms
            disp = plus - minus
            disp_n = disp / (np.linalg.norm(disp, axis=1, keepdims=True) + 1e-12)
            toward_z = float(np.mean(np.abs(disp_n @ z_axis)))
            toward_mean = float(np.mean(np.abs(disp_n @ mean_axis)))
            toward_truth = float(np.mean((disp_n * (truth - base)).sum(1)))  # signed toward truth
            results[f"dir_{j}"] = {"axis_concentration": conc, "align_z": toward_z,
                                   "align_mean_axis": toward_mean, "toward_truth": toward_truth,
                                   "mean_abs_rotation_deg": float(np.degrees(np.arcsin(np.clip(nrm, 0, 1))).mean())}
            rot_axes_per_dir[f"dir_{j}"] = mean_ax
        _safe_savez(sdir / "perturbation.npz", **{k: v for k, v in rot_axes_per_dir.items()})
        (sdir / "perturbation.json").write_text(json.dumps(results, indent=2))
        _fig_rotation(sdir / "F3_rotation_concentration.png", results)
        print(json.dumps({k: {"conc": v["axis_concentration"], "toward_truth": v["toward_truth"]}
                          for k, v in results.items()}, indent=2), flush=True)
        return results
    return run


def step4_layer_origin(C: dict[str, Any], cfg: dict[str, Any]):
    def run(sdir: Path):
        # Optional and cheap: only runs if a multi-layer cache is available.
        from nu_foundation_model_sae.cache import find_compatible_cache
        want = [int(l) for l in cfg["step4"].get("layers", [2, 3, 4, 7, 8])]
        hit = find_compatible_cache(Path(cfg["paths"]["cache_root"]), Path(cfg["paths"]["data_dir"]),
                                    "concept_dev", want, int(cfg["data_batch_size"]))
        if hit is None:
            (sdir / "SKIPPED.txt").write_text(f"No multi-layer concept_dev cache covering {want}; skipped gracefully.")
            print(f"[step4] no multi-layer cache for {want}; SKIP", flush=True)
            return {"skipped": True}
        # Report which layers are cached.
        (sdir / "layer_cache.json").write_text(json.dumps({"cache": str(hit), "layers_requested": want}, indent=2))
        return {"cache": str(hit)}
    return run


def step5_open_vocab(C: dict[str, Any], cfg: dict[str, Any]):
    def run(sdir: Path):
        from sklearn.linear_model import LassoLarsIC, LinearRegression
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.preprocessing import StandardScaler
        bank = C.get("dev_bank"); names = C.get("bank_names")
        if bank is None or not names:
            (sdir / "SKIPPED.txt").write_text("dev pulse bank unavailable; open-vocabulary regression skipped.")
            return {"skipped": True}
        m = np.all(np.isfinite(bank), axis=1)
        Xb = bank[m]; sc = StandardScaler().fit(Xb); Xs = sc.transform(Xb)
        idx = C["jac_idx"]
        top = C.get("top_dirs")
        if top is None:
            J = C["J_dev"]; _, _, Vt = np.linalg.svd(J.reshape(-1, J.shape[2]), full_matrices=False); top = Vt[:16]
        # head-aligned coordinates = projections of h_norm onto the top Jacobian directions
        coords = {f"causal_dir_{j}": C["h_norm_dev"] @ top[j] for j in range(min(int(cfg["step5"]["n_dirs"]), top.shape[0]))}
        summary = {}
        for cname, cvec in coords.items():
            yv = cvec[m]
            try:
                lin = LinearRegression().fit(Xs, yv)
                lin_r2 = float(lin.score(Xs, yv))
                lasso = LassoLarsIC(criterion="bic").fit(Xs, yv)
                nz = [names[i] for i in np.argsort(-np.abs(lasso.coef_)) if lasso.coef_[i] != 0][:8]
                gbm = HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05,
                                                    random_state=0).fit(Xs, yv)
                gbm_r2 = float(gbm.score(Xs, yv))
                summary[cname] = {"linear_r2": lin_r2, "gbm_r2": gbm_r2, "nonlinear_gap": gbm_r2 - lin_r2,
                                  "top_features": nz}
            except Exception as exc:  # noqa: BLE001
                summary[cname] = {"error": str(exc)}
        (sdir / "open_vocab.json").write_text(json.dumps(summary, indent=2))
        _fig_openvocab(sdir / "F4_open_vocab_r2.png", summary)
        C["step5_summary"] = summary
        print(json.dumps({k: {kk: v[kk] for kk in ("linear_r2", "gbm_r2", "top_features") if kk in v}
                          for k, v in summary.items()}, indent=2), flush=True)
        return summary
    return run


def step6_heldout(C: dict[str, Any], cfg: dict[str, Any]):
    def run(sdir: Path):
        import torch
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.preprocessing import StandardScaler
        from nu_foundation_model_sae.cache import collect_or_load_split
        from nu_foundation_model_sae.concept_validation.geometry import DetectorGeometry
        s5 = C.get("step5_summary")
        if not s5:
            (sdir / "SKIPPED.txt").write_text("the open-vocabulary step produced no summary; nothing to confirm.")
            return {"skipped": True}
        ranked = sorted(((k, v) for k, v in s5.items() if "gbm_r2" in v), key=lambda kv: -kv[1]["gbm_r2"])[:3]
        top = C.get("top_dirs")
        if top is None:
            if C.get("J_dev") is None:
                (sdir / "SKIPPED.txt").write_text("No Jacobian (J_dev) available; cannot confirm.")
                return {"skipped": True}
            J = C["J_dev"]; _, _, Vt = np.linalg.svd(J.reshape(-1, J.shape[2]), full_matrices=False); top = Vt[:16]
        # collect concept_test h_norm and the pulse bank (backbone is kept so an uncached split can be built)
        device = C["device"]; layer = C["layer"]
        acts, *_ = collect_or_load_split(model=C.get("backbone"), data_dir=Path(cfg["paths"]["data_dir"]),
                                         split_name="concept_test", layers=[layer],
                                         batch_size=int(cfg["data_batch_size"]), device=device,
                                         output_root=Path(cfg["paths"]["cache_root"]), use_cache=True)
        h_raw_te = acts[layer].float().to(device)
        h_norm_te = ((h_raw_te - C["mu"].to(device)) / C["sigma"].to(device)).cpu().numpy().astype(np.float32)
        geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))
        bank_te, names_te = _pulse_feature_bank(Path(cfg["paths"]["data_dir"]), "concept_test", geo,
                                                int(cfg["data_batch_size"]), cfg)
        if C.get("dev_bank") is None or not C.get("bank_names"):
            (sdir / "SKIPPED.txt").write_text("dev pulse bank unavailable; cannot confirm on held-out.")
            return {"skipped": True}
        # align bank columns dev<->test
        common = [n for n in C["bank_names"] if n in names_te]
        dev_bank = C["dev_bank"][:, [C["bank_names"].index(n) for n in common]]
        te_bank = bank_te[:, [names_te.index(n) for n in common]]
        md = np.all(np.isfinite(dev_bank), axis=1); mte = np.all(np.isfinite(te_bank), axis=1)
        sc = StandardScaler().fit(dev_bank[md])
        out = {}
        for cname, _v in ranked:
            j = int(cname.split("_")[-1])
            yv_dev = (C["h_norm_dev"] @ top[j])[md]
            yv_te = (h_norm_te @ top[j])[mte]
            gbm = HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=0.05,
                                                random_state=0).fit(sc.transform(dev_bank[md]), yv_dev)
            r2_dev = float(gbm.score(sc.transform(dev_bank[md]), yv_dev))
            r2_te = float(gbm.score(sc.transform(te_bank[mte]), yv_te))
            out[cname] = {"dev_r2": r2_dev, "test_r2": r2_te, "top_features": s5[cname].get("top_features", [])}
        (sdir / "heldout.json").write_text(json.dumps(out, indent=2))
        _fig_heldout(sdir / "F5_dev_vs_test_r2.png", out)
        print(json.dumps(out, indent=2), flush=True)
        return out
    return run


# ---------------------------------------------------------------------------
# Figures (all guarded by the step harness)
# ---------------------------------------------------------------------------

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _fig_spectrum(path, spectrum, eff):
    return None

def _fig_overlap(path, results):
    return None

def _fig_rotation(path, results):
    return None

def _fig_openvocab(path, summary):
    return None

def _fig_heldout(path, out):
    return None

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from nu_foundation_model_sae.io import load_config
    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(out_dir / "manifest.json")
    print(f"Output: {out_dir}", flush=True)

    # Caches are the one hard dependency: if they fail entirely, each step also
    # fails safely (and is recorded) instead of aborting.
    C = run_step("caches", lambda sdir: build_caches(cfg, out_dir, manifest), manifest, out_dir)
    if C is None:
        manifest.set_step("ALL", "aborted", reason="cache build failed; see caches/FAILED.txt")
        print("Cache build failed; steps cannot run. Manifest recorded.", flush=True)
        return

    run_step("sanity", lambda sdir: sanity_checks(cfg, C, manifest), manifest, out_dir)
    run_step("training_geometry", training_geometry(C, cfg), manifest, out_dir)
    run_step("readout_span", readout_span(C, cfg), manifest, out_dir)
    run_step("intervention_perturbation", intervention_perturbation(C, cfg), manifest, out_dir)
    run_step("step4_layer_origin", step4_layer_origin(C, cfg), manifest, out_dir)
    run_step("step5_open_vocab", step5_open_vocab(C, cfg), manifest, out_dir)
    run_step("step6_heldout", step6_heldout(C, cfg), manifest, out_dir)

    manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest._flush()
    done = [k for k, v in manifest.data["steps"].items() if v.get("status") == "done"]
    failed = [k for k, v in manifest.data["steps"].items() if v.get("status") == "failed"]
    print(json.dumps({"done": done, "failed": failed, "out_dir": str(out_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
