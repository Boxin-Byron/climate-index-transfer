"""Run Ham's trusted TensorFlow 1 templates with TensorFlow compatibility mode on CPU."""
import argparse
import os
import re
from pathlib import Path

import numpy as np

from _archive import DATA, DL_ENSO, YEARS, new_directory, unique


def prepare_template(script, inputs, labels, output, case, sst):
    """Substitute complete quoted literals so paths with spaces or quotes remain data."""
    source = script.read_text(encoding="utf-8")
    source = source.replace("import tensorflow as tf", "import tensorflow.compat.v1 as tf")
    source = source.replace("/gpu:number_gpu", "/cpu:0")
    source = source.replace("saver.save(sess,", "saver.save(sess,write_meta_graph=False,save_path=")
    for token, value in (("samfile", inputs), ("labfile", labels)):
        source = re.sub(r"'[^'\n]*/" + token + "'", lambda _: repr(value), source)
    for name, folder in (("nino34_lead_monmonth_target_mon", "base"), ("case", case)):
        prefix = f"home_directory/output/{name}/opfname/ENmember/"
        source = re.sub("'" + re.escape(prefix) + r"([^'\n]+)'",
                        lambda m: repr((output / folder / m.group(1)).as_posix()), source)
    source = source.replace("variables['sst1']", f"variables['{sst}']")
    if any(s in source for s in ("home_directory/output/", "/samfile", "/labfile")):
        raise ValueError(f"Unsupported template layout: {script}")
    return compile(source, str(script), "exec")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for a single training run")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--dl-enso", type=Path, default=DL_ENSO)
    parser.add_argument("--epochs", type=int, default=5, help="Pretraining epochs (use 700 for the full protocol)")
    parser.add_argument("--lead", type=int, default=7, choices=range(2, 24))
    parser.add_argument("--season", type=int, default=12, choices=range(1, 13))
    args = parser.parse_args()
    if not 1 <= args.epochs <= 10000:
        parser.error("Expected 1 to 10000 pretraining epochs")
    templates = args.dl_enso.resolve() / "CNN" / "sample"
    if not templates.is_dir():
        parser.error(f"Initialize the DL_ENSO submodule. Missing {templates}.")
    data = args.data_dir.resolve()
    files = {(name, split): unique(data, f"{name}.{split}.*mon.*.nc").name
             for name in ("CMIP5", "SODA", "GODAS") for split in ("input", "label")}
    from netCDF4 import Dataset
    import tensorflow.compat.v1 as tf

    tf.disable_v2_behavior()
    tf.logging.set_verbosity(tf.logging.ERROR)
    work = new_directory(args.out)

    def run(stage, name, case):
        valid = stage == "valid"
        pretrain = stage == "train_cmip"
        script = templates / f"nino34.{stage}.sample"
        with Dataset(files[name, "input"]) as ds:
            var = "sst1" if "sst1" in ds.variables else "sst"
            n = len(ds.dimensions["time"])
            assert n == dict(CMIP5=2961, SODA=100, GODAS=36)[name]
        code = prepare_template(script, files[name, "input"], files[name, "label"], work, case, var)
        (work / case).mkdir(exist_ok=True)
        tf.reset_default_graph()
        tf.set_random_seed(42)
        env = dict(target_mon=args.season, lead_mon=args.lead, xxx=72, yyy=24, zzz=6,
                   convfilter=30, hiddfilter=30, CDRP=1., HDRP=1., SAMSIZ=0 if valid else n,
                   TOTSIZ=n, TSTSIZ=36, batsiz=400 if pretrain else 20, epoch=args.epochs if pretrain else 20)
        print(stage, case, n, flush=True)
        try:
            exec(code, env)
        finally:
            for key in ("inp1", "inp2"):
                if key in env:
                    env[key].close()

    # Some Windows netCDF4 builds cannot open non-ASCII absolute paths.
    previous = Path.cwd()
    try:
        os.chdir(data)
        run("train_cmip", "CMIP5", "base")
        run("train_transfer", "SODA", "transfer")
        with Dataset(files["GODAS", "label"]) as ds:
            y = np.array(ds.variables["pr"][2:, args.season-1, 0, 0])
        results = [y]
        for case in ("base", "transfer"):
            run("valid", "GODAS", case)
            pred = np.fromfile(work / case / "result.gdat", "<f4")[2:]
            assert pred.shape == y.shape == (34,) and np.isfinite(pred).all() and pred.std() > 0
            print(case, "r", np.corrcoef(pred, y)[0, 1], "RMSE", np.mean((pred-y)**2)**.5)
            results.append(pred)
        np.savetxt(work / "predictions.csv", np.column_stack([YEARS, *results]), delimiter=",",
                   header="year,GODAS,base,transfer", comments="")
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    main()
