"""Score the 9-variant x 3-seed matched-steps Nino3.4 fine-tuning control (L=2..23).

Validates 27 matched-v1 runs, 27 horizon-v1 runs, 12 anchored-v1 runs, and grid.npz;
enforces strict cross-campaign xro vs anchored/labels parity (<= 2e-5); merges the
27 variant-stage methods with 8 non-duplicate anchored methods (+ old/ham on GODAS);
averages 3 seeds before per-cell scoring; runs synchronized 3-year circular block
bootstrap per dataset with per-(dataset, family) simultaneous 95% RMSE intervals.
Python 3.9 compatible; stdlib-only top-level imports (lazy numpy import).
"""
import argparse, hashlib, json, math, os, shutil, sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path: sys.path.insert(0, _SCRIPTS_DIR)
import score_anchored as sa  # noqa: E402
import score_horizon as sh  # noqa: E402

SCRIPT_VERSION, SCHEMA_VERSION, REPO_ROOT = "matched_score_v1", "matched_v1", Path(__file__).resolve().parents[1]
VARIANTS: Tuple[str, ...] = ("blind", "shared", "local", "state", "both", "shrink", "ro", "linear", "xro")
SEEDS: Tuple[int, ...] = (42, 43, 44)
STAGES, TEACHER_BASES = ("pre", "early", "final"), ("both", "shrink", "ro", "linear")
VARIANT_METHODS: Tuple[str, ...] = tuple(f"{v}_{st}" for v in VARIANTS for st in STAGES)
ANCHORED_SOURCE_MAP: Tuple[Tuple[str, str], ...] = (
    ("anc_full_early", "full_early"), ("anc_full_final", "full_final"), ("anc_readout_early", "readout_early"),
    ("anc_readout_final", "readout_final"), ("anc_adapter_early", "adapter_early"), ("anc_adapter_final", "adapter_final"),
    ("anc_full_mid", "full_mid"), ("anc_out_mid", "out_mid"),
)
ANCHORED_METHODS: Tuple[str, ...] = tuple(dst for dst, _ in ANCHORED_SOURCE_MAP)
MULTI_SEED_METHODS: Tuple[str, ...] = VARIANT_METHODS + ANCHORED_METHODS
SODA_METHODS, GODAS_METHODS = MULTI_SEED_METHODS, MULTI_SEED_METHODS + ("old", "ham")
BENCHMARK_PAIRS: Tuple[Tuple[str, str], ...] = tuple((m, b) for m in MULTI_SEED_METHODS for b in ("old", "ham"))
TEACHER_PAIRS: Tuple[Tuple[str, str], ...] = tuple((f"xro_{st}", f"{b}_{st}") for st in STAGES for b in TEACHER_BASES)
UPDATE_PAIRS: Tuple[Tuple[str, str], ...] = tuple((f"{v}_early", f"{v}_final") for v in VARIANTS)
PAIRED_FAMILIES: Dict[str, Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...]] = {
    "godas": (("benchmark", BENCHMARK_PAIRS), ("teacher", TEACHER_PAIRS), ("updates", UPDATE_PAIRS)),
    "soda": (("teacher", TEACHER_PAIRS), ("updates", UPDATE_PAIRS)),
}
NPZ_KEYS, PARITY_TOL, BLOCK_YEARS = ("truth", "early", "final"), sa.FULL_PARITY_TOL, sa.BLOCK_YEARS
BOOTSTRAP_SEED, DEFAULT_DRAWS, DEFAULT_CHUNK = sh.BOOTSTRAP_SEED, sh.DEFAULT_DRAWS, sh.DEFAULT_CHUNK
BANDS_HEADER, LEADS_HEADER, MEMBER_BANDS_HEADER = sa.BANDS_HEADER, sa.LEADS_HEADER, sa.MEMBER_BANDS_HEADER
PAIRED_HEADER = tuple("dataset family a b cells n_years draws block_years delta_rmse rmse_low rmse_high sim_low sim_high delta_r r_low r_high".split())

def _check_branch_step(val: Any, exp_e: int, exp_f: int, allow_list: bool = True) -> None:
    if allow_list and isinstance(val, list):
        if len(val) == 2 and sa._is_int(val[0]) and sa._is_int(val[1]) and val == [exp_e, exp_f]: return
        raise ValueError(f"step list mismatch: {val!r}")
    if isinstance(val, dict):
        ev, fv = (val["early_step"] if "early_step" in val else val.get("early")), next((val[k] for k in ("total_steps", "final", "final_step") if k in val), None)
        if (not (sa._is_int(ev) and sa._is_int(fv) and ev == exp_e and fv == exp_f)
                or ("early_epoch" in val and not (sa._is_int(val["early_epoch"]) and val["early_epoch"] == 1))
                or ("steps_per_epoch" in val and not (sa._is_int(val["steps_per_epoch"]) and val["steps_per_epoch"] * sa.FT_EPOCHS == fv))):
            raise ValueError(f"nested step mismatch: {val!r}")
        return
    raise ValueError("invalid step entry type")

def _validate_steps(info: Mapping[str, Any], hp: Mapping[str, Any]) -> None:
    for es in (box["early_steps"] for box in (hp, info) if "early_steps" in box):
        if not (isinstance(es, dict) and set(es) == {"dev", "post"} and sa._is_int(es["dev"]) and es["dev"] == sa.EXP_STEPS["dev_early"]
                and sa._is_int(es["post"]) and es["post"] == sa.EXP_STEPS["post_early"]): raise ValueError("early_steps mismatch")
    boxes = [(box["steps"], True) for box in (info, hp) if "steps" in box]
    if not boxes: raise ValueError("missing steps metadata")
    if "step_details" in info: boxes.append((info["step_details"], False))
    for steps, allow_list in boxes:
        if not isinstance(steps, dict) or set(steps) != {"dev", "post"}: raise ValueError("steps must have exact keys dev and post")
        for b, ek, fk in (("dev", "dev_early", "dev_final"), ("post", "post_early", "post_final")):
            _check_branch_step(steps[b], sa.EXP_STEPS[ek], sa.EXP_STEPS[fk], allow_list=allow_list)

def validate_matched_run_json(
    info: Any, variant: str, seed: int, rdir: Path,
    expected_source: Mapping[str, str], expected_params: Optional[int] = None,
) -> Dict[str, str]:
    """Strictly validate one matched-v1 run.json and its on-disk weight/output hashes."""
    if not isinstance(info, dict): raise ValueError("run.json must be a JSON object")
    sa.check_json_clean(info, max_list=None, check_paths=False)
    if (info.get("schema_version") != SCHEMA_VERSION or info.get("status") != "completed"
            or info.get("smoke", False) is not False or info.get("synthetic", False) is not False
            or info.get("error") is not None or info.get("variant") != variant
            or not sa._is_int(info.get("seed")) or info["seed"] != seed):
        raise ValueError("invalid schema_version/status/smoke/synthetic/error/variant/seed")

    hp = info["hyperparams"] if "hyperparams" in info else info.get("config")
    if not isinstance(hp, dict): raise ValueError("hyperparams/config must be a dict")
    ep, lr, bs = (hp["ft_epochs"] if "ft_epochs" in hp else hp.get("epochs"),
                  hp["ft_lr"] if "ft_lr" in hp else hp.get("lr"),
                  hp["ft_batch_size"] if "ft_batch_size" in hp else hp.get("batch_size"))
    if not (sa._is_int(ep) and ep == sa.FT_EPOCHS and sa._close(lr, sa.FT_LR) and sa._close(hp.get("weight_decay"), sa.WEIGHT_DECAY)
            and sa._close(hp.get("grad_clip"), sa.GRAD_CLIP) and sa._is_int(bs) and bs == sa.FT_BATCH_SIZE):
        raise ValueError("hyperparams scalar mismatch")
    for k, chk in (("order_seed", lambda v: sa._is_int(v) and v == seed + 1),
                   ("deterministic", lambda v: v is True), ("threads", lambda v: sa._is_int(v) and v == 1)):
        vals = [box[k] for box in (hp, info) if k in box]
        if not vals or not all(chk(v) for v in vals): raise ValueError(f"missing or invalid {k}")
    sp_boxes = [box["splits"] for box in (hp, info) if "splits" in box]
    if not sp_boxes or any(not (isinstance(sp, dict) and set(sp) == set(sa.EXP_SPLITS)
                                and all(isinstance(sp[k], list) and len(sp[k]) == 2 and all(sa._is_int(x) for x in sp[k]) and sp[k] == w
                                        for k, w in sa.EXP_SPLITS.items())) for sp in sp_boxes):
        raise ValueError("splits missing or mismatch")

    ok_z = lambda s: isinstance(s, list) and len(s) == sa.FT_EPOCHS and all(sa._close(x, 0.0) for x in s)
    ls_boxes = [box["lambda_schedule"] for box in (hp, info) if "lambda_schedule" in box]
    if not ls_boxes or any(not (isinstance(ls, dict) and set(ls) == {"dev", "post"} and ok_z(ls["dev"]) and ok_z(ls["post"])) for ls in ls_boxes):
        raise ValueError("lambda_schedule missing or must be dev/post all-zero length 10")
    if "model_flags" in info and not (isinstance(info["model_flags"], dict) and info["model_flags"] == sh.VARIANT_FLAGS[variant]
                                      and all(type(v) is bool for v in info["model_flags"].values())):
        raise ValueError("model_flags mismatch")
    if "parameters" in info:
        p = info["parameters"]
        if sa._is_int(p) and p > 0: p_cnt = int(p)
        elif (isinstance(p, dict) and sa._is_int(p.get("total")) and p["total"] > 0 and sa._is_int(p.get("trainable"))
              and p["trainable"] == p["total"] and ("frozen" not in p or (sa._is_int(p["frozen"]) and p["frozen"] == 0))):
            p_cnt = int(p["total"])
        else: raise ValueError("parameters invalid")
        if expected_params is not None and p_cnt != expected_params: raise ValueError(f"parameters {p_cnt} != {expected_params}")

    _validate_steps(info, hp)
    sha = info.get("sha256")
    if not isinstance(sha, dict): raise ValueError("sha256 must be a dict")
    sources = [box["source"] for box in (info, sha) if "source" in box]
    if (not sources or (len(sources) == 2 and sources[0] != sources[1])
            or any(not isinstance(s, dict) or not all(sa._is_clean_name(k) and sa._is_hex64(v) for k, v in s.items())
                   or s.get("run.json") != expected_source["run.json"] or s.get("pre.pt") != expected_source["pre.pt"] for s in sources)):
        raise ValueError("source run.json/pre.pt sha256 missing or mismatch")
    if not isinstance(sha.get("weights"), dict) or set(sha["weights"]) != set(sa.REQ_WEIGHTS):
        raise ValueError("sha256.weights must have exact required keys")
    if not isinstance(sha.get("outputs"), dict) or set(sha["outputs"]) != set(sa.REQ_OUTPUTS):
        raise ValueError("sha256.outputs must have exact required keys")
    w_ver = sa._verify_sha_map(rdir, sha["weights"], "sha256.weights", sa.REQ_WEIGHTS)
    sa._verify_sha_map(rdir, sha["outputs"], "sha256.outputs", sa.REQ_OUTPUTS)
    rc = sha.get("code")
    if not isinstance(rc, dict) or not rc or not all(sa._is_clean_name(k) and sa._is_hex64(v) for k, v in rc.items()):
        raise ValueError("sha256.code missing or invalid")

    proof = next((info[k] for k in ("save_before_eval_proof", "save_proof", "freeze_proof") if k in info), None)
    t0, t1, t2 = ((proof.get("weights_saved_at_monotonic"), proof.get("dev_eval_started_at_monotonic"),
                   proof.get("godas_opened_at_monotonic")) if isinstance(proof, dict) else (None, None, None))
    if (info.get("weights_saved_before_eval") is not True or not isinstance(proof, dict)
            or ("weights_saved_before_eval" in proof and proof["weights_saved_before_eval"] is not True)
            or proof.get("godas_opened") is not True or proof.get("weights_unchanged_after_eval") is not True
            or not (sa._is_num(t0) and sa._is_num(t1) and sa._is_num(t2) and float(t0) <= float(t1) <= float(t2))
            or proof.get("pre_eval_weight_sha256") != w_ver or proof.get("post_eval_weight_sha256") != w_ver):
        raise ValueError("weights_saved_before_eval or save proof invalid")

    if "output_keys" in info:
        ok_m = info["output_keys"]
        if not (isinstance(ok_m, dict) and set(ok_m) == set(sa.REQ_OUTPUTS) and all(isinstance(ok_m[fn], list)
                and len(ok_m[fn]) == len(NPZ_KEYS) and all(isinstance(x, str) for x in ok_m[fn]) and set(ok_m[fn]) == set(NPZ_KEYS) for fn in sa.REQ_OUTPUTS)):
            raise ValueError("output_keys mismatch")
    losses = next((info[k] for k in ("epoch_losses", "train_curves", "losses") if k in info), None)
    if not isinstance(losses, dict) or set(losses) != {"dev", "post"}: raise ValueError("training curves missing or invalid")
    for st in ("dev", "post"):
        seq = losses[st]
        if not isinstance(seq, list) or len(seq) != sa.FT_EPOCHS or any(
            not (isinstance(it, dict) and sa._is_int(it.get("epoch")) and it["epoch"] == idx + 1
                 and "lambda" in it and sa._close(it["lambda"], 0.0)
                 and "distill_mse" in it and it["distill_mse"] is None
                 and sa._is_num(it.get("loss")) and float(it["loss"]) >= 0.0
                 and sa._is_num(it.get("obs_mse")) and float(it["obs_mse"]) >= 0.0
                 and math.isclose(float(it["loss"]), float(it["obs_mse"]), rel_tol=1e-9, abs_tol=1e-12))
            for idx, it in enumerate(seq)
        ):
            raise ValueError(f"invalid training curves for {st}")
    if "elapsed_seconds" in info or "elapsed" in info:
        elap = info["elapsed_seconds"] if "elapsed_seconds" in info else info["elapsed"]
        if not isinstance(elap, dict) or not elap or not all(sa._is_num(v) and float(v) >= 0.0 for v in elap.values()):
            raise ValueError("elapsed_seconds invalid")
    return dict(rc)

def _check_xro_labels_parity(s_seeds: Mapping[str, Any], g_seeds: Mapping[str, Any], a_datasets: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify strict matched-v1 xro vs anchored-v1 labels parity (<= 2e-5) per seed and ensemble."""
    np = sh._np()
    parity: Dict[str, Any] = {"tol": PARITY_TOL, "all_within_tol": True, "soda": {"early": {}, "final": {}}, "godas": {"early": {}, "final": {}}}
    for ds, a_ds, src_seeds in (("soda", "soda", s_seeds), ("godas", "godas_full", g_seeds)):
        for st in ("early", "final"):
            x_arr, l_arr = src_seeds[f"xro_{st}"], a_datasets[a_ds]["seeds"][f"labels_{st}"]
            for lbl, ax, bx in (*((f"S{sd}", x_arr[i], l_arr[i]) for i, sd in enumerate(SEEDS)), ("ensemble", x_arr.mean(axis=0), l_arr.mean(axis=0))):
                d = ax - bx; mx = float(np.abs(d).max()); ok = bool(mx <= PARITY_TOL)
                parity[ds][st][lbl] = {"max_abs_diff": mx, "mean_abs_diff": float(np.abs(d).mean()), "rmse_diff": float(np.sqrt((d * d).mean())), "within_tol": ok}
                if not ok:
                    parity["all_within_tol"] = False
                    if lbl != "ensemble": raise ValueError(f"xro vs anchored/labels parity exceeded {PARITY_TOL:.0e} on {ds} {st} {lbl} ({mx:.3e})")
    return parity

def load_all(runs_root: Path, horizon_root: Path, anchored_root: Path, grid_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate matched-v1, horizon-v1, anchored-v1, and grid.npz; merge all methods."""
    np = sh._np()
    runs_root, horizon_root, anchored_root, grid_path = Path(runs_root), Path(horizon_root), Path(anchored_root), Path(grid_path)
    h_godas, h_soda, h_meta = sh.load_all(horizon_root, grid_path)
    a_datasets, a_meta = sa.load_all(anchored_root, horizon_root, grid_path)
    sh.check_runs_listing(runs_root)
    ref_soda, ref_godas = h_soda["truth"].copy(), h_godas["truth"].copy()
    sa._check_truths(a_datasets["soda"]["truth"], a_datasets["godas_full"]["truth"], ref_soda, ref_godas)
    s_seeds = {f"{v}_pre": h_soda["seeds"][(v, "pre")].copy() for v in VARIANTS}
    g_seeds = {f"{v}_pre": h_godas["seeds"][(v, "pre")].copy() for v in VARIANTS}
    code_hashes, fp_items, max_s_dev, max_g_dev = {}, [], 0.0, 0.0
    for v in VARIANTS:
        se_l, sf_l, ge_l, gf_l, exp_p = [], [], [], [], int(h_meta["parameters_by_variant"][v])
        for seed in SEEDS:
            tag, rdir, hdir = f"{v}/S{seed}", runs_root / v / f"S{seed}", horizon_root / v / f"S{seed}"
            rj = rdir / "run.json"
            if (rdir / "failed.json").exists() or not rj.is_file(): raise ValueError(f"{tag}: failed.json present or run.json missing")
            exp_src = {"run.json": sh._sha256_file(hdir / "run.json"), "pre.pt": sh._sha256_file(hdir / "pre.pt")}
            try:
                cmap = validate_matched_run_json(sa._load_json_strict(rj), v, seed, rdir, exp_src, expected_params=exp_p)
                dev_a = sh.load_npz_strict(rdir / "dev.npz", NPZ_KEYS, (sh.N_LEADS, sh.N_SEASONS, sh.N_SODA_YEARS), exact_keys=True)
                god_a = sh.load_npz_strict(rdir / "godas.npz", NPZ_KEYS, (sh.N_LEADS, sh.N_SEASONS, sh.N_GODAS_YEARS), exact_keys=True)
                _, ds_d, dg_d = sa._check_truths(dev_a["truth"], god_a["truth"], ref_soda, ref_godas)
            except (ValueError, OSError) as exc:
                raise ValueError(f"{tag}: {exc}") from exc
            max_s_dev, max_g_dev = max(max_s_dev, ds_d), max(max_g_dev, dg_d)
            code_hashes[json.dumps(cmap, sort_keys=True)] = cmap
            se_l.append(dev_a["early"]); sf_l.append(dev_a["final"]); ge_l.append(god_a["early"]); gf_l.append(god_a["final"])
            fp_items.append((v, f"S{seed}", sh._sha256_file(rj), sh._sha256_file(rdir / "dev.npz"), sh._sha256_file(rdir / "godas.npz")))
        s_seeds[f"{v}_early"], s_seeds[f"{v}_final"] = np.stack(se_l), np.stack(sf_l)
        g_seeds[f"{v}_early"], g_seeds[f"{v}_final"] = np.stack(ge_l), np.stack(gf_l)
    if len(code_hashes) != 1: raise ValueError(f"sha256.code differs across matched-v1 runs ({len(code_hashes)} sets)")
    parity = _check_xro_labels_parity(s_seeds, g_seeds, a_datasets)
    for dst_m, anc_m in ANCHORED_SOURCE_MAP:
        s_seeds[dst_m], g_seeds[dst_m] = a_datasets["soda"]["seeds"][anc_m].copy(), a_datasets["godas_full"]["seeds"][anc_m].copy()
    s_ens, g_ens = {m: s_seeds[m].mean(axis=0) for m in MULTI_SEED_METHODS}, {m: g_seeds[m].mean(axis=0) for m in MULTI_SEED_METHODS}
    g_ens["old"], g_ens["ham"] = h_godas["ens"][("old", "post")].copy(), h_godas["ens"][("ham", "ref")].copy()
    fp = hashlib.sha256()
    for item in sorted(fp_items): fp.update(("\0".join(item) + "\n").encode("utf-8"))
    datasets = {"soda": {"truth": ref_soda, "ens": s_ens, "seeds": s_seeds, "n_years": sh.N_SODA_YEARS, "methods": SODA_METHODS},
                "godas": {"truth": ref_godas, "ens": g_ens, "seeds": g_seeds, "n_years": sh.N_GODAS_YEARS, "methods": GODAS_METHODS}}
    meta = {
        "n_variants": len(VARIANTS), "n_seeds": len(SEEDS), "n_matched_runs": len(VARIANTS) * len(SEEDS),
        "n_horizon_runs": h_meta["n_runs"], "n_anchored_runs": a_meta["n_runs"], "n_soda_methods": len(SODA_METHODS), "n_godas_methods": len(GODAS_METHODS),
        "variants": list(VARIANTS), "seeds": list(SEEDS), "stages": list(STAGES), "anchored_methods": list(ANCHORED_METHODS),
        "parameters_by_variant": dict(h_meta["parameters_by_variant"]), "parameters_by_anchored_mode": dict(a_meta["parameters_by_mode"]),
        "code_sha256": {"matched": next(iter(code_hashes.values())), "horizon": h_meta["code_sha256"], "anchored": a_meta["code_sha256"]},
        "grid_sha256": h_meta["grid_sha256"], "xro_vs_labels_parity": parity, "anchored_full_parity": a_meta["full_parity"],
        "input_fingerprints": {"matched": fp.hexdigest(), "horizon": h_meta["input_fingerprint"], "anchored": a_meta["input_fingerprint"]},
        "tolerances": {"truth": sh.TRUTH_TOL, "parity": PARITY_TOL},
        "max_deviations": {"matched_soda_truth_vs_ref": max_s_dev, "matched_godas_truth_vs_grid": max_g_dev,
                           "horizon_soda_truth_vs_ref": h_meta["max_soda_truth_dev"], "horizon_godas_truth_vs_grid": h_meta["max_godas_vs_grid_dev"],
                           "anchored_soda_truth_vs_ref": a_meta["max_deviations"]["soda_truth_vs_ref"],
                           "anchored_godas_truth_vs_grid": a_meta["max_deviations"]["godas_truth_vs_grid"]},
    }
    return datasets, meta

def _build_tables(
    datasets: Mapping[str, Any], emet: Mapping[str, Dict[str, Any]], smet: Mapping[str, Dict[str, Any]],
    draws: int, seed: int, chunk: int,
) -> Tuple[Dict[str, List[List[Any]]], Dict[str, Dict[str, Dict[str, Any]]]]:
    np, main_sl, nan_f = sh._np(), dict(sh.BANDS)[sh.MAIN_BAND], float("nan")
    main_cells, bands_r, leads_r, mbands_r, paired_r = (main_sl.stop - main_sl.start) * sh.N_SEASONS, [], [], [], []
    for ds in ("soda", "godas"):
        n_yr, methods, met, sm = datasets[ds]["n_years"], datasets[ds]["methods"], emet[ds], smet[ds]
        bands_r.extend([ds, bn, season, m, (sl.stop - sl.start) * (sh.N_SEASONS if season == "ALL" else 1), n_yr]
                       + sa._mvals(met[m], (sl, slice(None) if season == "ALL" else sh.SEASONS_3.index(season)), f"{ds} {bn} {season} {m}")
                       for bn, sl in sh.BANDS for season in sh.SEASON_LABELS for m in methods)
        leads_r.extend([ds, ld, "ALL", m, sh.N_SEASONS, n_yr] + sa._mvals(met[m], (li, slice(None)), f"{ds} L{ld} {m}")
                       for li, ld in enumerate(sh.LEADS) for m in methods)
        mbands_r.extend([ds, bn, "ALL", m, sd, (sl.stop - sl.start) * sh.N_SEASONS, n_yr]
                        + sa._mvals(sm[m], (si, sl, slice(None)), f"{ds} {bn} {m} S{sd}")
                        for m in MULTI_SEED_METHODS for si, sd in enumerate(SEEDS) for bn, sl in sh.BANDS)
    family_meta: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ds in ("godas", "soda"):
        n_yr = datasets[ds]["n_years"]
        br, bm = sh.boot_band_stats(datasets[ds]["ens"], datasets[ds]["truth"], sh.block_indices(n_yr, BLOCK_YEARS, draws, seed),
                                    [(sh.MAIN_BAND, main_sl)], chunk=chunk, need_r=True)
        family_meta[ds] = {}
        for fam, pairs in PAIRED_FAMILIES[ds]:
            pt = np.array([float(emet[ds][a]["rmse"][main_sl, :].mean() - emet[ds][b]["rmse"][main_sl, :].mean()) for a, b in pairs], dtype=np.float64)
            bt = np.column_stack([bm[a][sh.MAIN_BAND] - bm[b][sh.MAIN_BAND] for a, b in pairs])
            hw = float(np.percentile(np.max(np.abs(bt - pt[None, :]), axis=1), 95.0))
            family_meta[ds][fam] = {"size": len(pairs), "sim_half_width": hw}
            for j, (a, b) in enumerate(pairs):
                ml, mh = (float(x) for x in np.percentile(bt[:, j], [2.5, 97.5]))
                dr, b_dr = float(emet[ds][a]["r"][main_sl, :].mean() - emet[ds][b]["r"][main_sl, :].mean()), br[a][sh.MAIN_BAND] - br[b][sh.MAIN_BAND]
                rl, rh = (nan_f, nan_f) if (math.isnan(dr) or bool(np.isnan(b_dr).any())) else tuple(float(x) for x in np.percentile(b_dr, [2.5, 97.5]))
                paired_r.append([ds, fam, a, b, main_cells, n_yr, draws, BLOCK_YEARS, float(pt[j]), ml, mh, float(pt[j]) - hw, float(pt[j]) + hw, dr, rl, rh])
    return {"bands.csv": bands_r, "leads.csv": leads_r, "member_bands.csv": mbands_r, "paired.csv": paired_r}, family_meta

def run_scoring(
    runs_root: Path = Path("runs/matched-v1"), horizon_root: Path = Path("runs/horizon-v1"),
    anchored_root: Path = Path("runs/anchored-v1"), grid_path: Path = Path("runs/lead-scores-v1/grid.npz"),
    out: Path = Path("runs/matched-scores-v1"), draws: int = DEFAULT_DRAWS,
    seed: int = BOOTSTRAP_SEED, chunk: int = DEFAULT_CHUNK, repo_root: Path = REPO_ROOT,
) -> Path:
    """Validate, score, bootstrap, and atomically publish 4 CSVs + audit.json."""
    np = sh._np()
    if not (sa._is_int(draws) and draws >= 1 and sa._is_int(seed) and 0 <= seed < 2 ** 32 and sa._is_int(chunk) and chunk >= 1):
        raise ValueError("Invalid bootstrap parameters")
    out_p, partial = sa._ensure_safe_out(out, repo_root)
    datasets, meta = load_all(runs_root, horizon_root, anchored_root, grid_path)
    emet = {ds: {m: sa.compute_metrics(d["ens"][m], d["truth"]) for m in d["methods"]} for ds, d in datasets.items()}
    smet = {ds: {m: sa.compute_metrics(a, np.broadcast_to(d["truth"][None, ...], a.shape)) for m, a in d["seeds"].items()} for ds, d in datasets.items()}
    tables, fam_meta = _build_tables(datasets, emet, smet, draws, seed, chunk)
    specs = (("bands.csv", BANDS_HEADER, ("r",)), ("leads.csv", LEADS_HEADER, ("r",)),
             ("member_bands.csv", MEMBER_BANDS_HEADER, ("r",)), ("paired.csv", PAIRED_HEADER, ("delta_r", "r_low", "r_high")))
    out_p.parent.mkdir(parents=True, exist_ok=True); partial.mkdir(parents=False, exist_ok=False)
    try:
        csv_meta: Dict[str, Dict[str, Any]] = {}
        for fn, hdr, n_cols in specs:
            raw = sa._serialize_csv(hdr, tables[fn], n_cols).encode("utf-8")
            with (partial / fn).open("xb") as fh: fh.write(raw)
            csv_meta[fn] = {"rows": len(tables[fn]), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        audit = dict(
            meta, script_version=SCRIPT_VERSION, schema_version=SCHEMA_VERSION, script_sha256=sh._sha256_file(Path(__file__)),
            n_soda_years=sh.N_SODA_YEARS, soda_year_range=[sh.SODA_FIRST_YEAR, sh.SODA_FIRST_YEAR + sh.N_SODA_YEARS - 1],
            n_godas_years=sh.N_GODAS_YEARS, godas_year_range=[sh.GODAS_FIRST_YEAR, sh.GODAS_FIRST_YEAR + sh.N_GODAS_YEARS - 1],
            csv_files=csv_meta,
            undefined_r_cells={ds: {m: int(np.isnan(emet[ds][m]["r"]).sum()) for m in datasets[ds]["methods"]} for ds in ("soda", "godas")},
            undefined_r_seed_cells={ds: {m: int(np.isnan(smet[ds][m]["r"]).sum()) for m in MULTI_SEED_METHODS} for ds in ("soda", "godas")},
            bootstrap={"generator": "numpy.random.RandomState([seed, block_years])", "seed": seed, "draws": draws, "chunk": chunk,
                       "block_years": BLOCK_YEARS, "band": sh.MAIN_BAND, "season": "ALL", "synchronized_per_dataset": True,
                       "ci": "percentile 2.5 and 97.5 (linear)",
                       "simultaneous": "percentile 95 of max_j |boot_j - point_j| per (dataset, family) group", "families": fam_meta},
        )
        sa.check_json_clean(audit, max_list=22)
        with (partial / "audit.json").open("xb") as fh: fh.write((json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        if out_p.exists() or out_p.is_symlink(): raise FileExistsError("Output directory appeared during scoring")
        os.rename(str(partial), str(out_p))
    except BaseException:
        shutil.rmtree(str(partial), ignore_errors=True); raise
    return out_p

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score the 9-variant x 3-seed matched-steps Nino3.4 runs.")
    for f, t, d in (("--runs-root", Path, Path("runs/matched-v1")), ("--horizon", Path, Path("runs/horizon-v1")),
                    ("--anchored", Path, Path("runs/anchored-v1")), ("--grid", Path, Path("runs/lead-scores-v1/grid.npz")),
                    ("--out", Path, Path("runs/matched-scores-v1")), ("--draws", int, DEFAULT_DRAWS), ("--seed", int, BOOTSTRAP_SEED), ("--chunk", int, DEFAULT_CHUNK)):
        p.add_argument(f, type=t, default=d)
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_arg_parser().parse_args(argv)
    out = run_scoring(a.runs_root, a.horizon, a.anchored, a.grid, a.out, a.draws, a.seed, a.chunk)
    print(f"wrote {len(os.listdir(str(out)))} files to {out.name}"); return 0

if __name__ == "__main__": sys.exit(main())
