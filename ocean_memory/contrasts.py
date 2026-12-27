"""Paired mechanism contrasts; only aggregate results are exported."""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from ocean_memory import metrics as m

PROBES = ('B_base','C_base','B_flatwrite','B_nowrite','B_static','B_smooth',
          'C_smooth','B_reverse','C_reverse','B_repeat','C_repeat')
METRICS = ('r', 'rmse', 'sd_ratio', 'bias', 'mse')


def groups():
    season, lead = np.indices((12, 22))
    lead = lead + 2
    # Target start month is one-based; input month follows metrics._origin_month.
    origin = ((season + 1 - lead) % 12) + 1
    result = [(name, (lead >= lo) & (lead <= hi)) for name, lo, hi in m.BANDS]
    result += [('input_JAS_' + name, (lead >= lo) & (lead <= hi) &
                (origin >= 7) & (origin <= 9))
               for name, lo, hi in m.BANDS if name in ('8-19', '13-18', '19-23')]
    return result


def definitions(primary, mode):
    def pair(a, b): return {a: 1., b: -1.}
    result = [(a+' - '+b, pair(a,b)) for a,b in
              [('B','Ham'),('C','B'),('B0','B'),('BU','B'),('C2','C'),
               ('BH','B'),('CH','C'),('D1','D0'),('D3','D2'),('D2','D0'),('D3','D1')]]
    result += [('D spatial main: 0.5*((D1-D0)+(D3-D2))', {'D1':.5,'D0':-.5,'D3':.5,'D2':-.5}),
               ('D explicit interaction main: 0.5*((D2-D0)+(D3-D1))', {'D2':.5,'D0':-.5,'D3':.5,'D1':-.5}),
               ('D difference-in-differences: D3-D2-D1+D0', {'D3':1.,'D2':-1.,'D1':-1.,'D0':1.}),
               ('transfer head - full', pair(primary, 'Dalt') if mode == 'head' else pair('Dalt', primary))]
    for key in PROBES[2:]:
        base = key[0] + '_base'
        result.append((key+' - '+base, pair(key, base)))
    for op in ('smooth','reverse','repeat'):
        result.append(('(C_'+op+' - C_base) - (B_'+op+' - B_base)',
                       {'C_'+op:1.,'C_base':-1.,'B_'+op:-1.,'B_base':1.}))
    return result


def _aggregate(stats, masks):
    return np.array([[np.mean(stats[k][mask]) for k in METRICS] for _,mask in masks])


def _boot_stats(p, o, counts, w):
    # Matches metrics._run_bootstrap's numerically stable weighted moments.
    mo, vo, _, oc, so = m._weighted_moments(o, counts, w, np)
    mp, vp, _, pc, sp = m._weighted_moments(p, counts, w, np)
    os, ps = np.sqrt(vo), np.sqrt(vp)
    cov = w @ (pc * oc) - mp * mo
    fix = (so | sp) & (os > 0) & (ps > 0)
    for i,j in np.argwhere(fix):
        active = counts[i] > 0
        pp, oo, ww = p[active,j], o[active,j], w[i,active]
        pp, oo = pp - pp[0], oo - oo[0]
        cov[i,j] = np.sum(ww * (pp - np.sum(ww*pp)) * (oo - np.sum(ww*oo)))
    r = np.full_like(cov, np.nan)
    valid = (os > 0) & (ps > 0)
    r[valid] = np.clip(cov[valid] / (ps[valid] * os[valid]), -1, 1)
    ratio = np.full_like(cov, np.nan)
    np.divide(ps, os, out=ratio, where=os > 0)
    diff = p - o
    md, vd, dm, _, suspect = m._weighted_moments(diff, counts, w, np)
    bias = dm + md
    for i,j in np.argwhere(suspect):
        active = counts[i] > 0
        d = diff[active,j]
        bias[i,j] = d[0] + np.sum(w[i,active] * (d-d[0]))
    mse = bias*bias + vd
    return (r, np.sqrt(mse), ratio, bias, mse)


def calculate(pred, truth, primary, mode, n_boot=10000, seed=20261226):
    if primary not in ('D0','D1','D2','D3') or mode not in ('full','head'):
        raise ValueError('invalid primary or mode')
    m._validate_int_param(n_boot, 'n_boot', 1)
    m._validate_int_param(seed, 'seed', 0)
    masks = groups()
    specs = definitions(primary, mode)
    required = {name for _,terms in specs for name in terms}
    if not required.issubset(pred):
        raise ValueError('missing required model or probe')
    point = {name: _aggregate(m._cell_stats(pred[name], truth, np), masks) for name in required}
    o = truth.reshape(34,264)
    flats = {name: pred[name].reshape(34,264) for name in required}
    # Only band means are retained; the same starts are shared by all models and cells.
    draws = {name: np.empty((n_boot, len(masks), len(METRICS))) for name in required}
    starts = np.random.default_rng(seed).integers(0,34,size=(n_boot,12))
    offsets = np.arange(3)
    indices = [(mask.reshape(-1)) for _,mask in masks]
    for begin in range(0,n_boot,100):
        end = min(begin+100,n_boot)
        ix = ((starts[begin:end,:,None]+offsets) % 34).reshape(end-begin,36)[:,:34]
        counts = np.zeros((end-begin,34),dtype=np.int64)
        np.add.at(counts,(np.repeat(np.arange(end-begin),34),ix.ravel()),1)
        w = counts.astype(np.float64)/34
        for name in sorted(required):
            stats = _boot_stats(flats[name],o,counts,w)
            for g,mask in enumerate(indices):
                for k,arr in enumerate(stats):
                    draws[name][begin:end,g,k] = np.mean(arr[:,mask],axis=1)
    rows = []
    for label, terms in specs:
        estimate = sum(coef*point[name] for name,coef in terms.items())
        samples = sum(coef*draws[name] for name,coef in terms.items())
        for g,(group, mask) in enumerate(masks):
            for k,metric in enumerate(METRICS):
                values = samples[:,g,k]
                finite = values[np.isfinite(values)]
                lo, hi = np.percentile(finite,[2.5,97.5]) if len(finite) else (np.nan,np.nan)
                rows.append(dict(contrast=label,group=group,n_cells=int(mask.sum()),metric=metric,
                                 delta=estimate[g,k],ci_low=lo,ci_high=hi,
                                 n_valid=len(finite),n_invalid=n_boot-len(finite)))
    influence = []
    for a,b in [('B','Ham'),('C','B'),(primary,'B'),(primary,'Ham')]:
        base = point[a] - point[b]
        omitted = []
        for start in range(32):
            keep = np.ones(34,dtype=bool); keep[start:start+3] = False
            omitted.append(_aggregate(m._cell_stats(pred[a][keep],truth[keep],np),masks) -
                           _aggregate(m._cell_stats(pred[b][keep],truth[keep],np),masks))
        omitted = np.asarray(omitted)
        for g,(group,mask) in enumerate(masks):
            dr, de = omitted[:,g,0],omitted[:,g,1]
            row = dict(contrast=a+' - '+b,group=group,n_cells=int(mask.sum()))
            for metric,k,vals in [('r',0,dr),('rmse',1,de)]:
                changes = vals - base[g,k]
                valid = np.isfinite(changes) & np.isfinite(base[g,k])
                v = changes[valid]
                row[metric+'_change_min'] = np.min(v) if len(v) else np.nan
                row[metric+'_change_max'] = np.max(v) if len(v) else np.nan
                row[metric+'_reversals'] = int(np.sum((vals[valid]*base[g,k]) < 0))
                row[metric+'_valid'] = int(valid.sum())
                row[metric+'_invalid'] = int(32-valid.sum())
            row['both_better'] = int(np.sum(np.isfinite(dr) & np.isfinite(de) & (dr > 0) & (de < 0)))
            influence.append(row)
    return rows,influence


def run(pred_path, probes_path, primary, mode, out, n_boot=10000, seed=20261226):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError('output already exists')
    raw = m._load_npz_safe(Path(pred_path),np)
    required = {'truth','Ham','B','C','Hu','D0','D1','D2','D3','Dalt','B0','BU','C2','BR','CR','BH','CH'}
    if set(raw) != required:
        raise ValueError('prediction archive keys do not match contract')
    truth = raw.pop('truth')
    probes = m._load_npz_safe(Path(probes_path),np)
    if set(probes) != set(PROBES):
        raise ValueError('probe archive keys do not match contract')
    for name in ('B','C'):
        if np.max(np.abs(probes[name+'_base']-raw[name])) > 1e-4:
            raise ValueError('probe baseline mismatch')
    models = {k: (v if k == 'Ham' else np.mean(v,axis=0)) for k,v in raw.items()}
    models.update({k:np.mean(v,axis=0) for k,v in probes.items()})
    rows, influence = calculate(models,truth,primary,mode,n_boot,seed)
    out.mkdir(parents=False,exist_ok=False)
    created = []
    try:
        for filename,data in [('estimates.csv',rows),('influence.csv',influence)]:
            with (out/filename).open('x',encoding='utf-8',newline='') as f:
                created.append(out/filename)
                writer = csv.DictWriter(f,fieldnames=list(data[0]))
                writer.writeheader(); writer.writerows(data)
    except Exception:
        for path in created:
            try: path.unlink()
            except FileNotFoundError: pass
        try: out.rmdir()
        except OSError: pass
        raise


def main(argv=None):
    p = argparse.ArgumentParser()
    for arg in ('pred','probes','primary','mode','out'): p.add_argument('--'+arg,required=True)
    p.add_argument('--n-boot',type=int,default=10000)
    p.add_argument('--seed',type=int,default=20261226)
    args=p.parse_args(argv)
    try:
        run(args.pred,args.probes,args.primary,args.mode,args.out,args.n_boot,args.seed)
    except Exception as exc:
        print('contrasts failed: '+type(exc).__name__,file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    sys.exit(main())
