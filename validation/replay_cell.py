"""Read-only independent checks of single-cell development and historical results."""

import argparse
import hashlib
import io
import itertools
import math
from pathlib import Path
import platform
import re
import sys

from validation import replay_memory as audit


REPO = Path(__file__).resolve().parents[1]
MODELS = ("A", "B", "C")
LEADS = tuple(range(2, 24))
SEASONS = tuple(range(1, 13))
SEEDS = tuple(range(42, 47))
PRE = (1, 2, 4, 8, 12, 16)
FT = (0, 1, 3, 6, 12, 24)
PARAMS = {"A": 32739, "B": 28307, "C": 30635}
SPLITS = {"CMIP5": [2, 141], "fit": [2, 72], "validation": [77, 100], "refit": [2, 100]}
CONFIG = dict(
    pre_epochs=list(PRE),
    ft_epochs=list(FT),
    batch_pre=32,
    batch_ft=32,
    lr_pre=0.001,
    lr_head=0.0003,
    lr_body=0.000075,
    weight_decay=0.01,
    clip=1.0,
)
CORE = {
    "ocean/__init__.py",
    "ocean/data.py",
    "ocean/train.py",
    "ocean_cell/__init__.py",
    "ocean_cell/models.py",
    "ocean_cell/training.py",
    "ocean_cell/contract.py",
    "ocean_cell/PLAN.md",
    "docs/zenodo-4646653.json",
}
ANCHOR = "results/ocean/metadata/audit.json"
EVAL_SOURCE = {
    "ocean/evaluate.py",
    "ocean_cell/select.py",
    "ocean_cell/evaluate.py",
    ANCHOR,
    "results/Ham_scores.json",
    "results/nino34/grid/cells.csv",
}
RAW = {
    "CMIP5": ("CMIP5.input.36mon.1861_2001.nc", "CMIP5.label.12mon.1863_2003.nc"),
    "SODA": ("SODA.input.36mon.1871_1970.nc", "SODA.label.12mon.1873_1972.nc"),
    "GODAS": ("GODAS.input.36mon.1980_2015.nc", "GODAS.label.12mn_3mv.1982_2017.nc"),
}
TASKS = tuple(itertools.product(MODELS, LEADS, SEASONS, SEEDS))
PRE_FILES = {f"pre{e:02d}.pt" for e in PRE}
DEV_SHAPES = dict(pred=(6, 6, 23), truth=(23,), fit_rmse=(6, 6), val_rmse=(6, 6), cmip_mse=(16,))
FINAL_SHAPE = (34, 12, 22)
need, same, signed, regular, json_file = (
    audit.need,
    audit.same,
    audit.signed,
    audit.regular,
    audit.json_file,
)


def identity(task):
    model, lead, season, seed = task
    return f"{model}/L{lead:02d}/S{season:02d}/{seed}"


def digest_ok(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def read_seal(root, label):
    need(root.is_dir() and not root.is_symlink(), "invalid run directory")
    checksum = root / f"{label}.sha256"
    regular(checksum)
    path = root / f"{label}.json"
    sha = signed(path, checksum.read_text(encoding="ascii").strip())
    return json_file(path), sha


def checked_code(mapping, names, repo):
    same(sorted(mapping), sorted(names), "unexpected source list")
    for path in names:
        signed(repo / path, mapping[path])


def array_hash(value):
    """Canonical archive digest, streamed by leading axis when strided."""
    import numpy as np

    value = np.asarray(value)
    digest = hashlib.sha256(f"shape={value.shape};dtype={value.dtype.str};".encode())
    if value.flags.c_contiguous:
        digest.update(memoryview(value).cast("B"))
    else:
        for part in value:
            digest.update(memoryview(np.ascontiguousarray(part)).cast("B"))
    return digest.hexdigest()


def archive_fingerprint(archive, name):
    members, rows = {"CMIP5": (21, 141), "SODA": (1, 100), "GODAS": (1, 36)}[name]
    shapes = ((members, 12 * rows + 24, 2, 24, 72), (members, rows, 12), (members, 2, 24, 72), (24,), (72,))
    lines = [f"archive={name}\n"]
    entries = {}
    same(archive.name, name, "archive identity mismatch")
    for attr, shape, dtype in zip(
        audit.ARRAY_NAMES, shapes, ("float32", "float32", "bool", "float32", "float32")
    ):
        arr = getattr(archive, attr)
        need(arr.shape == shape and str(arr.dtype) == dtype, "archive dimensions or type differ")
        sha = array_hash(arr)
        entries[attr] = dict(shape=list(shape), dtype=dtype, sha256=sha)
        lines.append(f"{attr}:{list(shape)}:{dtype}:{sha}\n")
    return dict(name=name, arrays=entries, sha256=audit.hash_lines(lines))


def verify_sources(data, repo, archive_names):
    """Only the named archives are opened; the checksum index can include others."""
    files = {filename for name in archive_names for filename in RAW[name]}
    manifest = json_file(repo / "docs" / "zenodo-4646653.json")
    official, checksums = {}, {}
    for item in manifest["files"]:
        if item["key"] in files:
            need(item["key"] not in official, "duplicate source manifest entry")
            official[item["key"]] = item
    index = data / "verified.sha256"
    regular(index)
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        digest, target = line.split(None, 1)
        filename = target.strip().lstrip("*").replace("\\", "/").split("/")[-1]
        if filename in files:
            need(digest_ok(digest.lower()), "invalid source SHA-256")
            need(
                filename not in checksums or checksums[filename] == digest.lower(),
                "conflicting source checksum",
            )
            checksums[filename] = digest.lower()
    need(set(official) == set(checksums) == files, "incomplete source checksums")
    result = {}
    for filename in files:
        path = data / filename
        regular(path)
        sha, md5 = hashlib.sha256(), hashlib.md5()
        size = 0
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                sha.update(block)
                md5.update(block)
                size += len(block)
        item = official[filename]
        need(
            sha.hexdigest() == checksums[filename]
            and size == item["size"]
            and "md5:" + md5.hexdigest() == item["checksum"].lower(),
            "raw source checksum mismatch",
        )
        result[filename] = dict(size=size, sha256=sha.hexdigest(), md5=md5.hexdigest())
    return result


def protocol_audit(root, data, repo, loader=None):
    import numpy as np
    import torch

    if loader is None:
        from ocean.data import load_archive

        loader = load_archive
    doc, sha = read_seal(root, "protocol")
    expected = dict(
        version=1,
        models=list(MODELS),
        leads=list(LEADS),
        seasons=list(SEASONS),
        seeds=list(SEEDS),
        months=3,
        threads=1,
        splits=SPLITS,
        config=CONFIG,
        params=PARAMS,
        runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__)),
    )
    need(
        set(doc) == set(expected) | {"archives", "data_files", "code_sha256"}, "unexpected protocol fields"
    )
    for key, expected_value in expected.items():
        same(doc[key], expected_value, "protocol definition mismatch")
    checked_code(doc["code_sha256"], CORE, repo)
    sources = verify_sources(data, repo, ("CMIP5", "SODA"))
    same(
        doc["data_files"],
        {k: dict(v, size_ok=True, sha256_ok=True, md5_ok=True) for k, v in sources.items()},
        "development source receipt mismatch",
    )
    same(sorted(doc["archives"]), ["CMIP5", "SODA"], "unexpected development archive")
    cmip = loader(data, "CMIP5")
    same(archive_fingerprint(cmip, "CMIP5"), doc["archives"]["CMIP5"], "CMIP5 archive digest mismatch")
    del cmip
    soda = loader(data, "SODA")
    same(archive_fingerprint(soda, "SODA"), doc["archives"]["SODA"], "SODA archive digest mismatch")
    return doc, sha, soda


def cell_months(first, stop, season, lead, timeline):
    """Direct calendar arithmetic in a member's local month coordinates."""
    import numpy as np

    need(lead in LEADS and season in SEASONS and 0 <= first < stop, "invalid calendar request")
    targets = [24 + year * 12 + season - 1 for year in range(first, stop)]
    months = np.asarray([(target - lead - 1, target - lead, target - lead + 1) for target in targets])
    need(months.min() >= 0 and months.max() < timeline, "input leaves member timeline")
    need(
        np.array_equal(np.asarray(targets) + 1 - months[:, 2], np.full(stop - first, lead)),
        "incorrect lead relative to center month",
    )
    return months


def development_truth(soda):
    import numpy as np

    all_fit, all_val = [], []
    for lead in LEADS:
        for season in SEASONS:
            fit = cell_months(2, 72, season, lead, soda.fields.shape[1])
            val = cell_months(77, 100, season, lead, soda.fields.shape[1])
            need(fit.shape == (70, 3) and val.shape == (23, 3), "incorrect SODA sample counts")
            all_fit.extend(fit.ravel())
            all_val.extend(val.ravel())
            cell_months(2, 100, season, lead, soda.fields.shape[1])
            cell_months(2, 141, season, lead, 1716)
    need(max(all_fit) < min(all_val), "training and development field months overlap")
    fit_target_last_month = 24 + 12 * 71 + 11 + 2
    need(fit_target_last_month < min(all_val), "training labels overlap validation observation months")
    truth = soda.labels[0, 77:100].astype(np.float64)
    need(truth.shape == (23, 12) and np.isfinite(truth).all(), "invalid SODA development truth")
    return truth


def exact_children(parent, expected, workers=False):
    need(parent.is_dir() and not parent.is_symlink(), "invalid job directory")
    expected = set(expected)
    seen = set()
    for child in parent.iterdir():
        need(not child.is_symlink(), "linked job artifact")
        name = child.name
        if name in expected:
            need(child.is_dir(), "invalid job directory")
            seen.add(name)
        elif workers:
            lock = re.fullmatch(r"\.(\d+)\.lock", name)
            failure = re.fullmatch(r"\.(\d+)(?:\.work)?\.failed\.\d+", name)
            need(
                (lock and lock[1] in expected and child.is_file())
                or (failure and failure[1] in expected and child.is_dir()),
                "unexpected job sidecar",
            )
        else:
            raise ValueError("unexpected job directory")
    same(sorted(seen), sorted(expected), "incomplete jobs")


def check_tree(root, stage):
    top = root / stage
    exact_children(top, MODELS)
    for model in MODELS:
        mdir = top / model
        exact_children(mdir, (f"L{lead:02d}" for lead in LEADS))
        for lead in LEADS:
            ldir = mdir / f"L{lead:02d}"
            exact_children(ldir, (f"S{season:02d}" for season in SEASONS))
            for season in SEASONS:
                exact_children(ldir / f"S{season:02d}", map(str, SEEDS), workers=True)


def receipt(directory, task, stage, protocol_sha, files, done_sha):
    model, lead, season, seed = task
    need(
        {p.name for p in directory.iterdir()} == set(files) | {"done.json"},
        "unexpected completed cell files",
    )
    signed(directory / "done.json", done_sha)
    done = json_file(directory / "done.json")
    expected = dict(
        model=model,
        lead=lead,
        season=season,
        seed=seed,
        stage=stage,
        protocol_sha256=protocol_sha,
        params=PARAMS[model],
        threads=1,
    )
    keys = set(expected) | {"elapsed_sec", "artifacts"}
    if stage == "refit":
        keys |= {"pre_epoch", "ft_epoch", "selection_sha256", "dev_done_sha256", "pre_sha256"}
    same(sorted(done), sorted(keys), "unexpected cell receipt fields")
    for k, v in expected.items():
        same(done[k], v, "cell receipt identity mismatch")
    audit.telemetry(done)
    same(sorted(done["artifacts"]), sorted(files), "cell artifact set mismatch")
    for name, sha in done["artifacts"].items():
        signed(directory / name, sha)
    return done


def development_job(directory, task, protocol_sha, done_sha, truth):
    import numpy as np

    done = receipt(directory, task, "develop", protocol_sha, PRE_FILES | {"dev.npz"}, done_sha)
    arr = audit.arrays(directory / "dev.npz", DEV_SHAPES)
    arr = {name: a.astype(np.float64) for name, a in arr.items()}
    need(np.array_equal(arr["truth"], truth[:, task[2] - 1]), "SODA development truth mismatch")
    need(
        all((arr[name] >= 0).all() for name in ("fit_rmse", "val_rmse", "cmip_mse")),
        "negative development error",
    )
    recomputed = np.sqrt(np.square(arr["pred"] - arr["truth"]).mean(axis=-1))
    need(np.max(np.abs(recomputed - arr["val_rmse"])) <= 1e-7, "development validation RMSE differs")
    arr["val_rmse"] = recomputed
    return done, arr


def schedules(summary):
    """One schedule per architecture, one primary, exact deterministic ties."""
    chosen = {}
    for name in MODELS:
        best = min(
            (k for k in summary if k[0] == name), key=lambda k: (summary[k]["ensemble_rmse"], k[1], k[2])
        )
        chosen[name] = dict(pre_epoch=best[1], ft_epoch=best[2])
    primary = min(
        chosen,
        key=lambda name: (
            summary[(name, chosen[name]["pre_epoch"], chosen[name]["ft_epoch"])]["ensemble_rmse"],
            chosen[name]["pre_epoch"],
            chosen[name]["ft_epoch"],
            name,
        ),
    )
    return chosen, primary


def development_summary(pred, fit, val, truth):
    """Input [pre, update, member, season, lead, year]; output independent rows."""
    import numpy as np

    rows = {}
    for pi, pre in enumerate(PRE):
        for fi, ft in enumerate(FT):
            members = pred[pi, fi].transpose(0, 3, 1, 2)
            ens = members.mean(axis=0)
            stat = audit.skill_cells(ens, truth)
            f, v = fit[pi, fi], val[pi, fi]
            previous, base = max(0, fi - 1), 0
            row = dict(
                n_cells=264,
                n_seeds=5,
                mean_fit_rmse=float(f.mean()),
                mean_seed_val_rmse=float(v.mean()),
                ensemble_rmse=float(stat["rmse"].mean()),
                ensemble_bias=float(stat["bias"].mean()),
                ensemble_mse=float(stat["mse"].mean()),
                member_mse=float(np.square(members - truth).mean()),
                spread_mse=float(members.var(axis=0).mean()),
                fit_down_val_up=int(np.sum((f < fit[pi, previous]) & (v > val[pi, previous]))),
                fit_down_val_up_from_zero=int(np.sum((f < fit[pi, base]) & (v > val[pi, base]))),
            )
            for column, metric, lead_slice in (
                ("ensemble_r", "r", slice(None)),
                ("ensemble_sd_ratio", "sd_ratio", slice(None)),
                ("rmse_8_19", "rmse", slice(6, 18)),
                ("r_8_19", "r", slice(6, 18)),
                ("rmse_13_23", "rmse", slice(11, 22)),
                ("r_13_23", "r", slice(11, 22)),
            ):
                values = stat[metric][:, lead_slice]
                row[column] = float(values.mean()) if np.isfinite(values).all() else ""
            rows[(pre, ft)] = row
    return rows


def configure_threads():
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def selection_audit(root, data, repo=REPO):
    import numpy as np

    data, root = Path(data), Path(root)
    p, s = root.resolve(), data.resolve()
    need(p != s and p not in s.parents and s not in p.parents, "run and source directories overlap")
    configure_threads()
    protocol, protocol_sha, soda = protocol_audit(root, data, repo)
    truth = development_truth(soda)
    del soda
    selection, selection_sha = read_seal(root, "selection")
    same(
        sorted(selection),
        sorted(
            (
                "version",
                "protocol_sha256",
                "primary",
                "chosen",
                "development",
                "truth_sha256",
                "dev_summary_sha256",
                "dev_pretrain_sha256",
                "selector_sha256",
            )
        ),
        "unexpected selection fields",
    )
    same(selection["version"], 1, "selection version differs")
    same(selection["protocol_sha256"], protocol_sha, "selection protocol differs")
    signed(repo / "ocean_cell" / "select.py", selection["selector_sha256"])
    same(
        selection["truth_sha256"],
        hashlib.sha256(np.asarray(truth, dtype="<f4").tobytes()).hexdigest(),
        "SODA truth digest differs",
    )
    signed(root / "dev_summary.csv", selection["dev_summary_sha256"])
    signed(root / "dev_pretrain.csv", selection["dev_pretrain_sha256"])
    summary_table = audit.rows_by(root / "dev_summary.csv", ("model", "pre_epoch", "ft_epoch"))
    pretrain_table = audit.rows_by(root / "dev_pretrain.csv", ("model", "pre_epoch"))
    index = selection["development"]
    same(sorted(index), sorted(map(identity, TASKS)), "unexpected development identities")
    check_tree(root, "dev")
    summary, pre_sources, used = {}, {}, set()
    for model in MODELS:
        pred = np.empty((6, 6, 5, 12, 22, 23), dtype=np.float64)
        fit = np.empty(pred.shape[:-1], dtype=np.float64)
        val = np.empty_like(fit)
        cmip = np.empty((5, 12, 22, 16), dtype=np.float64)
        for task in (t for t in TASKS if t[0] == model):
            _, lead, season, seed = task
            key = identity(task)
            done, arr = development_job(root / "dev" / key, task, protocol_sha, index[key], truth)
            pre_sources[key] = {name: done["artifacts"][name] for name in PRE_FILES}
            for sha in pre_sources[key].values():
                need(sha not in used, "duplicated development checkpoint")
                used.add(sha)
            position = (seed - 42, season - 1, lead - 2)
            pred[(slice(None), slice(None)) + position] = arr["pred"]
            fit[(slice(None), slice(None)) + position] = arr["fit_rmse"]
            val[(slice(None), slice(None)) + position] = arr["val_rmse"]
            cmip[position] = arr["cmip_mse"]
        for key, row in development_summary(
            pred, fit, val, np.broadcast_to(truth[:, :, None], (23, 12, 22))
        ).items():
            summary[(model,) + key] = row
        for epoch, error in enumerate(cmip.mean(axis=(0, 1, 2)), 1):
            audit.compare_row(pretrain_table[(model, str(epoch))], dict(mean_cmip_mse=float(error)))
    chosen, primary = schedules(summary)
    same(selection["chosen"], chosen, "incorrect architecture schedule")
    same(selection["primary"], primary, "incorrect primary architecture")
    need(
        len(summary_table) == len(summary) == 108 and len(pretrain_table) == 48,
        "unexpected development table rows",
    )
    for (name, pre, ft), row in summary.items():
        selected = chosen[name] == dict(pre_epoch=pre, ft_epoch=ft)
        audit.compare_row(
            summary_table[(name, str(pre), str(ft))],
            dict(row, selected=int(selected), primary=int(selected and name == primary)),
        )
    return protocol, protocol_sha, selection, selection_sha, pre_sources


def baseline_receipt(baseline, repo):
    need(baseline.is_dir() and not baseline.is_symlink(), "invalid legacy run")
    metadata = baseline / "metadata"
    need(metadata.is_dir() and not metadata.is_symlink(), "invalid legacy metadata directory")
    path = metadata / "audit.json"
    old = json_file(path)
    same(old, json_file(repo / ANCHOR), "legacy baseline differs from published audit")
    same(old["schema_version"], 1, "legacy schema mismatch")
    same(old["models"], ["A", "B", "C", "Hu"], "legacy models mismatch")
    same(old["models_scored"], ["A", "B", "C", "Hu", "Ham"], "legacy reference names mismatch")
    same(old["seeds"], list(SEEDS), "legacy seed mismatch")
    need(
        all(
            old["reviews"][key] is True
            for key in ("selection_passed", "final_passed", "scores_pass", "physics_pass")
        ),
        "legacy reviews incomplete",
    )
    same(old["time_ranges"]["godas_eval_rows"], [2, 36], "legacy evaluation rows differ")
    same(old["time_ranges"]["godas_eval_target_years"], "1984-2017", "legacy evaluation years differ")
    same(old["fixed_method"]["input_months"], 3, "legacy input window differs")
    same(old["fixed_method"]["lead_range"], [2, 23], "legacy lead range differs")
    digests = old["artifact_digests"]
    need(
        set(digests)
        == {
            "selection_sha256",
            "freeze_sha256",
            "predictions_sha256",
            "dev_summary_csv_sha256",
            "truth_sha256",
            "data_digest_sha256",
        }
        and all(digest_ok(v) for v in digests.values()),
        "invalid legacy audit signatures",
    )
    return dict(audit_sha256=audit.hash_file(path), artifact_digests=digests, models=old["models"])


def freeze_audit(root, baseline, protocol, protocol_sha, selection, selection_sha, pre_sources, repo):
    a, b = root.resolve(), baseline.resolve()
    need(a != b and a not in b.parents and b not in a.parents, "new and old runs overlap")
    frozen, freeze_sha = read_seal(root, "freeze")
    expected = dict(
        version=1,
        protocol_sha256=protocol_sha,
        selection_sha256=selection_sha,
        dev_summary_sha256=selection["dev_summary_sha256"],
        primary=selection["primary"],
        chosen=selection["chosen"],
        models=list(MODELS),
        leads=list(LEADS),
        seasons=list(SEASONS),
        seeds=list(SEEDS),
        threads=1,
        counts={"refit_models": len(TASKS)},
        baseline=baseline_receipt(baseline, repo),
    )
    same(sorted(frozen), sorted(set(expected) | {"code_sha256", "refit"}), "unexpected freeze fields")
    for name, value in expected.items():
        same(frozen[name], value, "freeze metadata mismatch")
    checked_code(frozen["code_sha256"], CORE | EVAL_SOURCE, repo)
    same(
        {k: frozen["code_sha256"][k] for k in CORE},
        protocol["code_sha256"],
        "frozen core signatures differ",
    )
    same(
        frozen["code_sha256"]["ocean_cell/select.py"],
        selection["selector_sha256"],
        "frozen selector changed",
    )
    check_tree(root, "refit")
    receipts = frozen["refit"]
    same(sorted(receipts), sorted(map(identity, TASKS)), "frozen model identities differ")
    used_weights = set()
    for task in TASKS:
        model = task[0]
        key = identity(task)
        entry = receipts[key]
        need(set(entry) == {"done_sha256", "model_sha256"}, "invalid refit index fields")
        directory = root / "refit" / key
        done = receipt(directory, task, "refit", protocol_sha, {"model.pt"}, entry["done_sha256"])
        chosen = selection["chosen"][model]
        checkpoint = f"pre{chosen['pre_epoch']:02d}.pt"
        provenance = dict(
            chosen,
            selection_sha256=selection_sha,
            dev_done_sha256=selection["development"][key],
            pre_sha256=pre_sources[key][checkpoint],
        )
        for name, value in provenance.items():
            same(done[name], value, "refit provenance differs")
        same(done["artifacts"]["model.pt"], entry["model_sha256"], "frozen model digest differs")
        need(entry["model_sha256"] not in used_weights, "duplicated frozen model bytes")
        used_weights.add(entry["model_sha256"])
    return frozen, freeze_sha


def load_network(path, sha, architecture):
    """Authenticate the bytes actually deserialized; require exact finite CPU tensor state."""
    import torch
    from ocean_cell.models import build

    regular(path)
    payload = path.read_bytes()
    need(digest_ok(sha) and hashlib.sha256(payload).hexdigest() == sha, "weight payload digest differs")
    network = build(architecture).cpu().eval()
    count = sum(t.numel() * (2 if t.is_complex() else 1) for t in network.parameters())
    same(count, PARAMS[architecture], "network parameter count differs")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    template = network.state_dict()
    need(isinstance(state, dict) and set(state) == set(template), "network state fields differ")
    for name, reference in template.items():
        value = state[name]
        need(
            isinstance(value, torch.Tensor)
            and value.device.type == "cpu"
            and value.shape == reference.shape
            and value.dtype == reference.dtype
            and value.layout == reference.layout
            and bool(torch.isfinite(value).all()),
            "network state tensor differs",
        )
    for name, value in network.named_buffers():
        if name in state:
            need(torch.equal(value, state[name]), "network fixed buffer differs")
    network.load_state_dict(state, strict=True)
    return network


def state_hash(network):
    """Compare tensor content independently of the torch serialization wrapper."""
    lines = []
    for name, value in sorted(network.state_dict().items()):
        lines.append(f"{name}:{array_hash(value.detach().cpu().numpy())}\n")
    return audit.hash_lines(lines)


def cell_input(archive, first, stop, season, lead):
    import numpy as np

    need(
        archive.fields.shape[0] == 1 and archive.wet.shape == (1, 2, 24, 72), "invalid GODAS member layout"
    )
    months = cell_months(first, stop, season, lead, archive.fields.shape[1])
    x = np.stack([archive.fields[0, indexes] for indexes in months])
    wet = np.broadcast_to(archive.wet[0], (stop - first, 2, 24, 72)).copy()
    need(
        x.shape == (stop - first, 3, 2, 24, 72) and np.isfinite(x).all() and wet.dtype == np.bool_,
        "invalid cell input fields",
    )
    return x, wet


def predict_network(network, x, wet):
    import numpy as np
    import torch

    result = []
    with torch.no_grad():
        # 34 targets are split into two balanced batches of 17, independently
        # of the production batching implementation.
        for indexes in np.array_split(np.arange(len(x)), math.ceil(len(x) / 32)):
            values = network(torch.from_numpy(x[indexes]), torch.from_numpy(wet[indexes]))
            values = values.detach().cpu().numpy()
            need(values.shape == (len(indexes),) and np.isfinite(values).all(), "invalid replay output")
            result.append(values)
    return np.concatenate(result)


def legacy_predictions(baseline, receipt):
    import numpy as np

    directory = baseline / "eval"
    need(directory.is_dir() and not directory.is_symlink(), "invalid legacy evaluation directory")
    path = directory / "predictions.npz"
    signed(path, receipt["artifact_digests"]["predictions_sha256"])
    with np.load(path, allow_pickle=False) as z:
        # Only the two designated references and truth are materialized.
        need(
            len(z.files) == 6 and set(z.files) == {"A", "B", "C", "Hu", "Ham", "truth"},
            "legacy prediction fields differ",
        )
        result = {k: z[k] for k in ("Hu", "Ham", "truth")}
    for k, x in result.items():
        shape = (5,) + FINAL_SHAPE if k == "Hu" else FINAL_SHAPE
        need(
            x.dtype == np.float32 and x.shape == shape and np.isfinite(x).all(),
            "legacy reference array differs",
        )
    return result


def ham_predictions(ham):
    import numpy as np

    result = np.empty(FINAL_SHAPE, dtype=np.float32)
    for lead in LEADS:
        for season in SEASONS:
            path = ham / "CNN" / "output" / f"nino34_{lead}month_{season}" / "combination.gdat"
            regular(path)
            raw = path.read_bytes()
            need(len(raw) == 36 * 4, "Ham source file size differs")
            values = np.frombuffer(raw, dtype="<f4")[2:]
            need(np.isfinite(values).all(), "non-finite Ham input")
            result[:, season - 1, lead - 2] = values
    return result


def ham_scores(ham, truth, repo, record):
    import numpy as np

    reference = np.asarray(json_file(repo / "results" / "Ham_scores.json")["per_season"], dtype=np.float64)
    need(reference.shape == (23, 12) and np.isfinite(reference).all(), "Ham correlation reference differs")
    rows = audit.rows_by(
        repo / "results" / "nino34" / "grid" / "cells.csv", ("lead", "month", "method", "target_months")
    )
    rmse_ref = np.array(
        [
            [float(rows[(str(lead), str(season), "ham", "3")]["rmse"]) for lead in LEADS]
            for season in SEASONS
        ]
    )
    need(np.isfinite(rmse_ref).all(), "invalid Ham RMSE reference")
    stat = audit.skill_cells(ham.astype(np.float64), truth.astype(np.float64))
    r_err = float(np.abs(stat["r"] - reference[1:].T).max())
    rmse_err = float(np.abs(stat["rmse"] - rmse_ref).max())
    need(r_err <= 2e-6 and rmse_err <= 2e-6, "Ham scores differ from published reference")
    expected = dict(
        tolerance=2e-6, rmse_tolerance=2e-6, passed=True, cells_checked=264, rmse_cells_checked=264
    )
    for k, v in expected.items():
        same(record[k], v, "Ham verification receipt differs")
    audit.close(record["max_abs_diff"], r_err, "Ham correlation difference receipt mismatch")
    audit.close(record["rmse_max_abs_diff"], rmse_err, "Ham RMSE difference receipt mismatch")


def axis_scores(directory, predictions):
    """Supplement the independent score audit with each lead and each season."""
    truth = predictions["truth"].astype("float64")
    lead_rows = audit.rows_by(directory / "leads.csv", ("model", "lead"))
    season_rows = audit.rows_by(directory / "seasons.csv", ("model", "season"))
    for model, values in predictions.items():
        if model == "truth":
            continue
        pred = values.astype("float64")
        if pred.ndim == 4:
            pred = pred.mean(axis=0)
        stat = audit.skill_cells(pred, truth)
        for lead in LEADS:
            ix = (slice(None), lead - 2)
            row = {key: float(stat[key][ix].mean()) for key in audit.SCORE_KEYS}
            row.update(audit.undefined_counts(stat, ix), n_cells=12)
            audit.compare_row(lead_rows[(model, str(lead))], row)
        for season in SEASONS:
            ix = (season - 1, slice(None))
            row = {key: float(stat[key][ix].mean()) for key in audit.SCORE_KEYS}
            row.update(audit.undefined_counts(stat, ix), n_cells=22)
            audit.compare_row(season_rows[(model, str(season))], row)
    n = len(predictions) - 1
    need(
        len(lead_rows) == n * len(LEADS) and len(season_rows) == n * len(SEASONS),
        "axis score table coverage mismatch",
    )
    return len(lead_rows) + len(season_rows)


def final_audit(root, baseline, data, ham, threads=1, repo=REPO):
    import numpy as np
    import torch
    from ocean.data import load_archive

    root, baseline, data, ham = map(Path, (root, baseline, data, ham))
    need(type(threads) is int and threads == 1, "independent audit requires one CPU thread")
    configure_threads()
    protocol, protocol_sha, selection, selection_sha, pre_sources = selection_audit(root, data, repo)
    frozen, freeze_sha = freeze_audit(
        root, baseline, protocol, protocol_sha, selection, selection_sha, pre_sources, repo
    )
    # The entire frozen identity universe and signed refit bytes have been
    # verified before opening any historical prediction or original GODAS data.
    evaluation = root / "eval"
    need(evaluation.is_dir() and not evaluation.is_symlink(), "invalid evaluation directory")
    summary = json_file(evaluation / "summary.json")
    shapes = {name: (5,) + FINAL_SHAPE for name in MODELS + ("Hu",)}
    shapes.update(Ham=FINAL_SHAPE, truth=FINAL_SHAPE)
    expected = dict(
        version=1,
        primary=selection["primary"],
        freeze_sha256=freeze_sha,
        protocol_sha256=protocol_sha,
        selection_sha256=selection_sha,
        baseline_audit_sha256=frozen["baseline"]["audit_sha256"],
        baseline_predictions_sha256=frozen["baseline"]["artifact_digests"]["predictions_sha256"],
        code_sha256=frozen["code_sha256"],
        shapes={k: list(v) for k, v in shapes.items()},
        threads=1,
        batch_size=32,
        counts=dict(refit_models=len(TASKS), unique_windows=429, years=34, forecast_points=len(TASKS) * 34),
    )
    for name, value in expected.items():
        same(summary[name], value, "historical receipt mismatch")
    signed(evaluation / "predictions.npz", summary["predictions_sha256"])
    current = audit.arrays(evaluation / "predictions.npz", shapes)
    need(all(x.dtype == np.float32 for x in current.values()), "historical prediction dtype differs")
    previous = legacy_predictions(baseline, frozen["baseline"])
    for k, value in previous.items():
        need(np.array_equal(current[k], value), "legacy reference or truth differs")
    same(
        summary["godas_source_hashes"],
        verify_sources(data, repo, ("GODAS",)),
        "GODAS source receipt mismatch",
    )
    archive = load_archive(data, "GODAS")
    same(
        summary["godas_data_sha256"],
        archive_fingerprint(archive, "GODAS")["sha256"],
        "GODAS archive digest differs",
    )
    truth = np.broadcast_to(archive.labels[0, 2:36, :, None], FINAL_SHAPE)
    need(np.array_equal(current["truth"], truth), "GODAS raw truth differs pointwise")
    ham_original = ham_predictions(ham)
    need(np.array_equal(ham_original, current["Ham"]), "Ham original forecast differs pointwise")
    same(summary["ham_data_sha256"], array_hash(ham_original), "Ham source digest differs")
    ham_scores(ham_original, truth, repo, summary["ham_check"])
    maximum, origins, states = 0.0, set(), set()
    for lead in LEADS:
        for season in SEASONS:
            x, wet = cell_input(archive, 2, 36, season, lead)
            origins.update(cell_months(2, 36, season, lead, archive.fields.shape[1])[:, -1])
            for model in MODELS:
                for seed in SEEDS:
                    task = model, lead, season, seed
                    key = identity(task)
                    chosen = selection["chosen"][model]
                    network = load_network(
                        root / "refit" / key / "model.pt", frozen["refit"][key]["model_sha256"], model
                    )
                    state = state_hash(network)
                    need(state not in states, "duplicated trained tensor state")
                    states.add(state)
                    if chosen["ft_epoch"] == 0:
                        filename = f"pre{chosen['pre_epoch']:02d}.pt"
                        pre = load_network(root / "dev" / key / filename, pre_sources[key][filename], model)
                        need(
                            all(
                                torch.equal(value, pre.state_dict()[name])
                                for name, value in network.state_dict().items()
                            ),
                            "zero-update refit tensor differs from its own checkpoint",
                        )
                    pred = predict_network(network, x, wet).astype(np.float64)
                    archived = current[model][seed - 42, :, season - 1, lead - 2]
                    error = float(np.max(np.abs(pred - archived)))
                    need(error <= audit.REPLAY_TOL, "independent cell hindcast differs")
                    maximum = max(maximum, error)
    need(
        len(states) == len(TASKS) and origins == set(range(26, 455)),
        "historical model or calendar coverage differs",
    )
    directory = root / "scores"
    need(directory.is_dir() and not directory.is_symlink(), "invalid scores directory")
    rows_checked = audit.score_audit(directory, current, selection["primary"]) + axis_scores(
        directory, current
    )
    return len(states), len(origins), maximum, rows_checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("selection", "final"), required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--ham", type=Path, default=Path("third_party/DL_ENSO"))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads != 1:
        parser.error("one CPU thread required")
    if args.stage == "final" and args.baseline is None:
        parser.error("--baseline required for final audit")
    try:
        if args.stage == "selection":
            selection_audit(args.root, args.data)
            print(f"selection PASS jobs={len(TASKS)} rows=108 pretrain_rows=48")
        else:
            count, origins, error, rows = final_audit(
                args.root, args.baseline, args.data, args.ham, args.threads
            )
            print(
                f"final PASS states={count} unique_inputs={origins} max_abs={error:.9g} score_rows={rows}"
            )
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ImportError,
        IndexError,
        EOFError,
    ) as exc:
        # Type-only failures avoid leaking private paths supplied by libraries.
        print(f"{args.stage} FAIL {type(exc).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
