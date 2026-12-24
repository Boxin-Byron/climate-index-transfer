"""Exploratory follow-up: lock SODA-only training choices before GODAS evaluation."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from evaluate import ROOT, SEEDS, METRICS, scores, paired, write

sys.path.insert(0, str(ROOT / "models"))
from train import Forecast, predict
from windows import samples

EPOCHS = (0, 1, 5, 10, 20, 40, 80)
RATES = (0.0005, 0.002)
INIT = ("pretrained", "random")


def subset(dataset, start, end):
    x, y, _ = dataset
    yy = y[start:end]
    return x[start:end], yy, yy.isfinite().nonzero()


def train_path(dataset, initial, seed, lr, epochs):
    x, y, valid = dataset
    torch.manual_seed(seed)
    model = Forecast()
    if initial == "pretrained":
        model.load_state_dict(torch.load(ROOT / "runs" / f"archive-lstm-{seed}" / "CMIP5.pt",
                                          weights_only=True, map_location="cpu"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed+1)
    for e in range(max(epochs)+1):
        if e:
            model.train()
            batches = valid[torch.randperm(len(valid), generator=gen)].split(128)
            for batch in batches:
                r, j = batch.unbind(1)
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(model(x[r,j],j), y[r,j])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                opt.step()
        if e in epochs:
            yield e, model


def ensemble(models, data):
    return np.mean([predict(m,data,128) for m in models],0).reshape(-1,12).T


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    soda = samples(ROOT/"data","SODA")
    # 1873..1948. Drop target years 1949..1952, then validate on 1953..1972.
    train, valid = subset(soda,0,76), subset(soda,80,100)
    y = valid[1].numpy().astype(float).T
    candidates, picks, final = [], [], {}
    for init in INIT:
        for lr in RATES:
            buf = {e:[] for e in EPOCHS}
            for seed in SEEDS:
                for e,net in train_path(train,init,seed,lr,EPOCHS):
                    buf[e].append(predict(net,valid,128).reshape(20,12).T)
            for e in EPOCHS:
                metric = scores(np.mean(buf[e],0),y).mean(0)
                candidates.append([init,lr,e,*metric])
        pick = min((v for v in candidates if v[0]==init),key=lambda v:(v[4],v[2],v[1]))
        print("SODA pick",pick,flush=True)
        picks.append(pick)
    columns = ["initialization","lr","epochs",*METRICS]
    write(out,"development",columns,candidates)
    write(out,"selected",columns,picks)
    for init,lr,e,*_ in picks:
        final[init] = []
        for seed in SEEDS:
            _,net = next(train_path(soda,init,seed,lr,[e]))
            net.eval().requires_grad_(False)
            torch.save(net.state_dict(),out/f"{init}-{seed}.pt")
            final[init].append(net)
    # Only this section ever opens GODAS.
    test = samples(ROOT/"data","GODAS")
    truth = test[1].numpy().astype(float).T
    pred = {k:ensemble(v,test) for k,v in final.items()}
    rows = [[k,*scores(p,truth).mean(0)] for k,p in pred.items()]
    print("GODAS",rows)
    write(out,"test",["initialization",*METRICS],rows)
    write(out,"forecast",["year","month","truth",*INIT],
          [[1984+i,j+1,truth[j,i],*[pred[k][j,i] for k in INIT]] for i in range(34) for j in range(12)])
    intervals = []
    for block in (2,3,5):
        bounds = paired(pred["pretrained"],pred["random"],truth,block)
        intervals.append([block,rows[0][1]-rows[1][1],*bounds[0],rows[0][2]-rows[1][2],*bounds[1]])
    write(out,"control_ci",["years_per_block","dr","r_low","r_high","drmse","rmse_low","rmse_high"],intervals)
    print("CONTROL_COMPLETE")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",required=True,type=Path)
    main(ap.parse_args().out)
