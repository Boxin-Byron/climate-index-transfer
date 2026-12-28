"""Train one independent Niño3.4 model per target season, lead and seed."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Optional, Sequence

try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None

from ocean.train import (
    archive_digest,
    configure_cpu,
    derive_torch_seed,
    _atomic_save_npz,
    _atomic_save_torch,
    _atomic_write_json,
)
from ocean_cell import contract as c


CMIP5_RANGE = (2, 141)
SODA_FIT_RANGE = (2, 72)
SODA_VAL_RANGE = (77, 100)
SODA_REFIT_RANGE = (2, 100)


@dataclass(frozen=True)
class CellKey:
    model: str
    lead: int
    season: int
    seed: int

    def __post_init__(self):
        if self.model not in ("A", "B", "C"):
            raise ValueError(f"Invalid architecture {self.model!r}")
        if self.lead not in range(2, 24) or self.season not in range(1, 13):
            raise ValueError(f"Invalid cell ({self.lead}, {self.season})")
        if self.seed not in range(42, 47):
            raise ValueError(f"Invalid seed {self.seed}")

    def random_seed(self, *tags: Any) -> int:
        # Architecture is deliberately excluded so that corresponding cells are paired.
        return derive_torch_seed(self.seed, "ocean_cell", self.lead, self.season, *tags)


@dataclass(frozen=True)
class CellData:
    x: Any
    wet: Any
    y: Any
    member: Any
    row: Any
    origin: Any

    def __len__(self) -> int:
        return int(self.y.shape[0])


def extract_cell(archive: Any, bounds: tuple[int, int], key: CellKey) -> CellData:
    """Materialize exactly one seasonal target and its three causal input months."""
    first, stop = bounds
    members, rows, seasons = archive.labels.shape
    if not 0 <= first < stop <= rows or seasons != 12:
        raise ValueError(f"Invalid target bounds {bounds} for {archive.labels.shape}")
    if archive.fields.shape != (members, 12 * rows + 24, 2, 24, 72):
        raise ValueError("Unexpected archive fields shape")
    if archive.wet.shape != (members, 2, 24, 72) or archive.wet.dtype != np.bool_:
        raise ValueError("Unexpected wet mask shape or dtype")
    member = np.repeat(np.arange(members, dtype=np.int64), stop - first)
    row = np.tile(np.arange(first, stop, dtype=np.int64), members)
    origin = 24 + 12 * row + key.season - 1 - (key.lead - 1)
    months = origin[:, None] + np.arange(-2, 1, dtype=np.int64)[None]
    if months.min() < 0 or months.max() >= archive.fields.shape[1]:
        raise ValueError("Cell's input window leaves its member timeline")

    x = np.ascontiguousarray(archive.fields[member[:, None], months], dtype=np.float32)
    wet = np.ascontiguousarray(archive.wet[member])
    y = np.ascontiguousarray(archive.labels[member, row, key.season - 1], dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite cell input or target")
    return CellData(torch.from_numpy(x), torch.from_numpy(wet), torch.from_numpy(y), member, row, origin)


def batch_indices(n: int, maximum: int, seed: Optional[int] = None):
    """Cover every row once, balancing batch sizes within one observation."""
    if n < 1 or maximum < 1:
        raise ValueError("Batch size and sample count must be positive")
    if seed is None:
        order = torch.arange(n)
    else:
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(n, generator=generator)
    return torch.tensor_split(order, (n + maximum - 1) // maximum)


def forward(net: Any, data: CellData, indices: Any):
    x, wet, y = data.x[indices], data.wet[indices], data.y[indices]
    prediction = net(x, wet)
    if prediction.shape != y.shape or prediction.ndim != 1:
        raise ValueError(f"Expected scalar prediction per row {y.shape}, got {prediction.shape}")
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Non-finite model prediction")
    return prediction, y


def train_epoch(
    net: Any,
    optimizer: Any,
    data: CellData,
    key: CellKey,
    stage: str,
    epoch: int,
    batch_size: int,
    clip: float,
) -> float:
    net.train()
    order_seed = key.random_seed(stage, epoch, "order")
    torch.manual_seed(key.random_seed(stage, epoch, "dropout"))
    total = 0.0
    for indices in batch_indices(len(data), batch_size, order_seed):
        optimizer.zero_grad(set_to_none=True)
        prediction, target = forward(net, data, indices)
        loss = torch.nn.functional.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach()) * len(indices)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise FloatingPointError("Non-finite trained parameter")
    return total / len(data)


def predict(net: Any, data: CellData, batch_size: int) -> tuple[Any, float]:
    """Return predictions in canonical member/row order and samplewise MSE."""
    net.eval()
    values = []
    with torch.no_grad():
        for indices in batch_indices(len(data), batch_size):
            prediction, _ = forward(net, data, indices)
            values.append(prediction.detach().cpu())
    predictions = torch.cat(values).numpy()
    mse = float(np.mean((predictions.astype(np.float64) - data.y.numpy()) ** 2))
    if not math.isfinite(mse):
        raise FloatingPointError("Non-finite evaluation loss")
    return predictions, mse


def fresh_model(key: CellKey, builder: Callable, state: Optional[Any] = None):
    torch.manual_seed(key.random_seed("initialization"))
    net = builder(key.model)
    if state is not None:
        net.load_state_dict(state, strict=True)
    return net


def transfer_optimizer(net: Any, readout_parameters: Callable, cfg: Any):
    head = list(readout_parameters(net))
    head_ids = {id(p) for p in head}
    params = list(net.parameters())
    body = [p for p in params if id(p) not in head_ids]
    if not head or not body or len(head_ids) != len(head) or not head_ids.issubset({id(p) for p in params}):
        raise ValueError("Readout parameters must be a distinct, non-empty subset of the model")
    return torch.optim.AdamW(
        [{"params": head, "lr": cfg["lr_head"]}, {"params": body, "lr": cfg["lr_body"]}],
        weight_decay=cfg["weight_decay"],
    )


def load_state(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(state, dict)
        or not state
        or not all(
            isinstance(k, str) and torch.is_tensor(v) and torch.isfinite(v).all() for k, v in state.items()
        )
    ):
        raise ValueError(f"Invalid model state at {path}")
    return state


def save_state(path: Path, net: Any) -> None:
    state = net.state_dict()
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise FloatingPointError("Non-finite checkpoint state")
    _atomic_save_torch(path, state)


def _model_functions(builder, readout_parameters):
    if builder is None or readout_parameters is None:
        from ocean_cell import models

        builder = builder or models.build
        readout_parameters = readout_parameters or models.readout_parameters
    return builder, readout_parameters


def _verify_model(net: Any, doc: dict, key: CellKey) -> int:
    params = c.param_count(net)
    if params != doc["params"][key.model]:
        raise ValueError(
            f"Parameter count for {key.model} is {params}, expected {doc['params'][key.model]}"
        )
    if torch.get_num_threads() != doc["threads"]:
        raise ValueError("Torch thread count differs from protocol")
    return params


def _archive_failed(path: Path) -> None:
    destination = path.with_name(f".{path.name.lstrip('.')}.failed.{time.time_ns()}")
    path.rename(destination)


def _selection_exists(root: Path) -> bool:
    return any((Path(root) / filename).exists() for filename in ("selection.json", "selection.sha256"))


def _guard_writes(root: Path, stage: str) -> None:
    if stage == "develop" and _selection_exists(root):
        raise ValueError("Development is immutable after selection is signed")
    if stage == "refit" and any(
        (Path(root) / filename).exists() for filename in ("freeze.json", "freeze.sha256")
    ):
        raise ValueError("Refit is closed after the forecast freeze")


@contextmanager
def _prepare_cell(target: Path, resume: bool, verify: Callable, root: Path, stage: str):
    """Hold an OS lock across recovery, training, publication and verification."""
    if stage == "refit":
        _guard_writes(root, stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f".{target.name}.lock")
    work = target.with_name(f".{target.name}.work")
    if lock_path.is_symlink() or work.is_symlink():
        raise ValueError("Linked cell work or lock path")
    with lock_path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                if lock.tell() == 0:
                    lock.write(b"\0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another worker holds the cell lock: {target}") from error

        # Closing the descriptor releases its lock, including after exceptions.
        if stage == "refit":
            _guard_writes(root, stage)
        if target.exists():
            if not resume:
                raise FileExistsError(f"Cell already exists: {target}")
            try:
                completed = verify()
            except Exception:
                _guard_writes(root, stage)
                _archive_failed(target)
            else:
                yield None, completed
                return
        _guard_writes(root, stage)
        if work.exists():
            if not resume:
                raise FileExistsError(f"Unfinished cell; use --resume: {work}")
            _archive_failed(work)
        work.mkdir(exist_ok=False)
        try:
            yield work, None
        except BaseException as error:
            if work.exists():
                _record_failure(work, error)
            raise


def _record_failure(work: Path, error: BaseException) -> None:
    _atomic_write_json(
        work / "failure.json",
        {
            "error_type": type(error).__name__,
            "message": str(error),
        },
    )


def _publish_cell(target: Path, work: Path, done: dict, root: Path, protocol_sha: str) -> None:
    if c.read_protocol(root)[1] != protocol_sha:
        raise ValueError("Protocol changed during training")
    _guard_writes(root, done["stage"])
    _atomic_write_json(work / "done.json", done)
    if target.exists():
        raise FileExistsError(f"Cannot overwrite cell: {target}")
    os.rename(work, target)


def _done(
    stage: str,
    key: CellKey,
    protocol_sha: str,
    params: int,
    doc: dict,
    start: float,
    work: Path,
    artifact_names: Sequence[str],
) -> dict:
    return {
        "stage": stage,
        "model": key.model,
        "lead": key.lead,
        "season": key.season,
        "seed": key.seed,
        "protocol_sha256": protocol_sha,
        "params": params,
        "threads": doc["threads"],
        "elapsed_sec": time.perf_counter() - start,
        "artifacts": {name: c.digest(work / name) for name in artifact_names},
    }


def _pretrain(net: Any, data: CellData, key: CellKey, cfg: dict, work: Path):
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr_pre"], weight_decay=cfg["weight_decay"])
    stops = cfg["pre_epochs"]
    losses = np.empty(stops[-1], dtype=np.float64)
    for epoch in range(1, stops[-1] + 1):
        losses[epoch - 1] = train_epoch(
            net, optimizer, data, key, "pretrain", epoch, cfg["batch_pre"], cfg["clip"]
        )
        if epoch in stops:
            save_state(work / f"pre{epoch:02d}.pt", net)
    return losses


def _development_transfer(
    key: CellKey,
    fit: CellData,
    val: CellData,
    cfg: dict,
    work: Path,
    builder: Callable,
    readout_parameters: Callable,
):
    shape = (len(cfg["pre_epochs"]), len(cfg["ft_epochs"]))
    pred = np.empty((*shape, len(val)), dtype=np.float64)
    fit_rmse = np.empty(shape, dtype=np.float64)
    val_rmse = np.empty(shape, dtype=np.float64)
    stops = cfg["ft_epochs"]
    for p, pre_epoch in enumerate(cfg["pre_epochs"]):
        net = fresh_model(key, builder, load_state(work / f"pre{pre_epoch:02d}.pt"))
        optimizer = transfer_optimizer(net, readout_parameters, cfg)
        for epoch in range(stops[-1] + 1):
            if epoch:
                train_epoch(net, optimizer, fit, key, "transfer", epoch, cfg["batch_ft"], cfg["clip"])
            if epoch in stops:
                f = stops.index(epoch)
                _, fit_mse = predict(net, fit, cfg["batch_ft"])
                pred[p, f], val_mse = predict(net, val, cfg["batch_ft"])
                fit_rmse[p, f] = math.sqrt(fit_mse)
                val_rmse[p, f] = math.sqrt(val_mse)
    return pred, fit_rmse, val_rmse


def train_development_cell(
    root: Path,
    doc: dict,
    protocol_sha: str,
    key: CellKey,
    cmip_archive: Any,
    soda_archive: Any,
    *,
    resume: bool = False,
    builder: Optional[Callable] = None,
    readout_parameters: Optional[Callable] = None,
) -> dict:
    """Train one cell and atomically publish all development artifacts."""
    target = c.cell_dir(root, "develop", key.model, key.lead, key.season, key.seed)

    def verify():
        selected_sha = None
        if _selection_exists(root):
            selection, _ = c.read_selection(root, protocol_sha)
            selected_sha = selection["development"][c.key(key.model, key.lead, key.season, key.seed)]
        return c.check_dev(
            root, doc, protocol_sha, key.model, key.lead, key.season, key.seed, expected_sha=selected_sha
        )

    with _prepare_cell(target, resume, verify, root, "develop") as (work, completed):
        if completed is not None:
            return completed
        start = time.perf_counter()
        cfg = doc["config"]
        builder, readout_parameters = _model_functions(builder, readout_parameters)
        net = fresh_model(key, builder)
        params = _verify_model(net, doc, key)
        cmip = extract_cell(cmip_archive, CMIP5_RANGE, key)
        cmip_mse = _pretrain(net, cmip, key, cfg, work)
        del net, cmip
        fit = extract_cell(soda_archive, SODA_FIT_RANGE, key)
        val = extract_cell(soda_archive, SODA_VAL_RANGE, key)
        pred, fit_rmse, val_rmse = _development_transfer(
            key, fit, val, cfg, work, builder, readout_parameters
        )
        _atomic_save_npz(
            work / "dev.npz",
            {
                "pred": pred,
                "truth": val.y.numpy(),
                "fit_rmse": fit_rmse,
                "val_rmse": val_rmse,
                "cmip_mse": cmip_mse,
            },
        )
        names = [f"pre{epoch:02d}.pt" for epoch in cfg["pre_epochs"]] + ["dev.npz"]
        done = _done("develop", key, protocol_sha, params, doc, start, work, names)
        _publish_cell(target, work, done, root, protocol_sha)
        return verify()


def train_refit_cell(
    root: Path,
    doc: dict,
    protocol_sha: str,
    sel: dict,
    sel_sha: str,
    key: CellKey,
    soda_archive: Any,
    *,
    resume: bool = False,
    builder: Optional[Callable] = None,
    readout_parameters: Optional[Callable] = None,
) -> dict:
    """Refit one cell from its own globally selected pretraining checkpoint."""
    target = c.cell_dir(root, "refit", key.model, key.lead, key.season, key.seed)

    def verify():
        return c.check_refit(
            root, doc, protocol_sha, sel, sel_sha, key.model, key.lead, key.season, key.seed
        )

    with _prepare_cell(target, resume, verify, root, "refit") as (work, completed):
        if completed is not None:
            return completed
        start = time.perf_counter()
        cfg = doc["config"]
        builder, readout_parameters = _model_functions(builder, readout_parameters)
        chosen = sel["chosen"][key.model]
        pre_epoch, ft_epoch = chosen["pre_epoch"], chosen["ft_epoch"]
        dev_sha = sel["development"][c.key(key.model, key.lead, key.season, key.seed)]
        dev_done = c.check_dev(
            root, doc, protocol_sha, key.model, key.lead, key.season, key.seed, expected_sha=dev_sha
        )
        checkpoint = f"pre{pre_epoch:02d}.pt"
        pre_path = c.cell_dir(root, "develop", key.model, key.lead, key.season, key.seed) / checkpoint
        pre_sha = dev_done["artifacts"][checkpoint]
        state = load_state(pre_path)
        if c.digest(pre_path) != pre_sha:
            raise ValueError("Selected pretraining checkpoint changed during loading")
        net = fresh_model(key, builder, state)
        params = _verify_model(net, doc, key)
        optimizer = transfer_optimizer(net, readout_parameters, cfg)
        fit = extract_cell(soda_archive, SODA_REFIT_RANGE, key)
        for epoch in range(1, ft_epoch + 1):
            train_epoch(net, optimizer, fit, key, "transfer", epoch, cfg["batch_ft"], cfg["clip"])
        save_state(work / "model.pt", net)
        done = _done("refit", key, protocol_sha, params, doc, start, work, ["model.pt"])
        done.update(
            pre_epoch=pre_epoch,
            ft_epoch=ft_epoch,
            selection_sha256=sel_sha,
            dev_done_sha256=dev_sha,
            pre_sha256=pre_sha,
        )
        if c.read_selection(root, protocol_sha)[1] != sel_sha:
            raise ValueError("Selection changed during refit")
        c.check_dev(
            root, doc, protocol_sha, key.model, key.lead, key.season, key.seed, expected_sha=dev_sha
        )
        _publish_cell(target, work, done, root, protocol_sha)
        return verify()


def load_verified_archive(data: Path, doc: dict, name: str):
    if name not in ("CMIP5", "SODA"):
        raise ValueError(f"Archive not permitted during development: {name}")
    from ocean.data import load_archive

    archive = load_archive(data, name)
    if archive_digest(archive) != doc["archives"][name]:
        raise ValueError(f"{name} archive differs from protocol")
    return archive


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "refit"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=("A", "B", "C"))
    parser.add_argument("--lead", required=True, type=int, choices=range(2, 24))
    parser.add_argument("--seed", required=True, type=int, choices=range(42, 47))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--first-season", type=int, default=1, choices=range(1, 13))
    parser.add_argument("--last-season", type=int, default=12, choices=range(1, 13))
    args = parser.parse_args(argv)
    if args.first_season > args.last_season:
        parser.error("--first-season must not exceed --last-season")
    if torch is None or np is None:
        parser.error("PyTorch and NumPy are required")

    doc, protocol_sha = c.read_protocol(args.root)
    if args.threads != doc["threads"] or args.seed not in doc["seeds"]:
        parser.error("Worker thread count or seed differs from protocol")
    configure_cpu(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.stage == "refit":
        _guard_writes(args.root, args.stage)
    soda = load_verified_archive(args.data, doc, "SODA")
    if args.stage == "develop":
        cmip = load_verified_archive(args.data, doc, "CMIP5")
    else:
        sel, sel_sha = c.read_selection(args.root, protocol_sha)

    for season in range(args.first_season, args.last_season + 1):
        key = CellKey(args.model, args.lead, season, args.seed)
        start = time.perf_counter()
        if args.stage == "develop":
            train_development_cell(args.root, doc, protocol_sha, key, cmip, soda, resume=args.resume)
        else:
            train_refit_cell(args.root, doc, protocol_sha, sel, sel_sha, key, soda, resume=args.resume)
        print(
            f"{args.stage} {c.key(key.model, key.lead, key.season, key.seed)} "
            f"verified {time.perf_counter() - start:.2f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
