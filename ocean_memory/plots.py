"""Render aggregate ocean-memory diagnostics without reading prediction fields."""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BANDS = ('2-6', '7-12', '13-18', '19-23')
QUARTERS = ('JFM', 'AMJ', 'JAS', 'OND')
SEASONS = ('JFM', 'FMA', 'MAM', 'AMJ', 'MJJ', 'JJA', 'JAS', 'ASO', 'SON', 'OND', 'NDJ', 'DJF')
STEPS = (0, 24, 72, 144, 240)
COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#555555')
MARKERS = ('o', 's', '^', 'D', 'v')
LINES = ('-', '--', '-.', ':', '-')
plt.rcParams.update({'svg.fonttype': 'none', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white', 'svg.hashsalt': 'ocean-memory-v1'})


def read(path, required):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        return list(reader)


def number(row, key):
    return float(row[key]) if row[key].strip() else np.nan


def lookup(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in result:
            raise ValueError(f'duplicate row {key}')
        result[key] = row
    return result


def selected(rows):
    matches = [r for r in rows if r['primary'].strip().lower() in ('true', '1')]
    if len(matches) != 1 or matches[0]['model'] not in ('D0', 'D1', 'D2', 'D3'):
        raise ValueError('dev_summary.csv must identify exactly one primary D model')
    return matches[0]


def delta(table, keys, a, b, metric):
    return number(table[(a, *keys)], metric) - number(table[(b, *keys)], metric)


def heat(ax, arr, limit, title, rows, xlabels, dots=None):
    # With symmetric limits the linear scale centers zero exactly. A split
    # normalization can turn out-of-range auto ticks into infinite positions
    # and hide the colorbar label in Matplotlib 3.5.
    image = ax.imshow(arr, aspect='auto', origin='upper', cmap='RdBu_r',
                      vmin=-limit, vmax=limit, interpolation='nearest')
    ax.set_title(title, loc='left'); ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(range(len(xlabels)), xlabels)
    if dots is not None:
        y, x = np.where(dots & np.isfinite(arr))
        ax.scatter(x, y, s=5, c='black', linewidths=0)
    return image


def gap(root):
    leads = lookup(read(root/'previous_scores/leads.csv', ('model','lead','r','rmse')), ('model','lead'))
    origins = lookup(read(root/'previous_scores/origins.csv', ('model','band','origin_season','r')), ('model','band','origin_season'))
    fig, ax = plt.subplots(2, 2, figsize=(11.8, 8.2), )
    for j, metric in enumerate(('r','rmse')):
        for i, (a,b) in enumerate((('B','Ham'),('C','B'))):
            vals = [delta(leads, (str(l),), a, b, metric) for l in range(2,24)]
            ax[0,j].plot(range(2,24), vals, color=COLORS[i], marker=MARKERS[i],
                         ls=LINES[i], markersize=3, label=f'{a} − {b}')
        ax[0,j].axhline(0, color='black', lw=.7)
        ax[0,j].set(xlabel='Lead (months)', ylabel='Δr' if metric == 'r' else 'ΔRMSE (°C)',
                    title='(a) Correlation difference' if metric == 'r' else '(b) Error difference')
        ax[0,j].set_xticks((2, 8, 13, 19, 23))
    arrays = [np.array([[delta(origins, (band,q), a,b,'r') for band in BANDS] for q in QUARTERS])
              for a,b in (('B','Ham'),('C','B'))]
    finite = np.concatenate([np.abs(a[np.isfinite(a)]) for a in arrays])
    limit = np.max(finite) if finite.size and np.max(finite) > 0 else 1
    for j,(a,b) in enumerate((('B','Ham'),('C','B'))):
        im = heat(ax[1,j], arrays[j], limit, f"({'c' if j == 0 else 'd'}) {a} − {b}", QUARTERS, BANDS)
        for row in range(4):
            for col in range(4):
                value = arrays[j][row, col]
                if np.isfinite(value):
                    text = '0.000' if abs(value) < 0.0005 else f'{value:+.3f}'
                    ax[1,j].text(col, row, text, ha='center', va='center',
                                 color='white' if abs(value) > .6 * limit else 'black', fontsize=8)
        ax[1,j].set(xlabel='Lead group (months)', ylabel='Last input month quarter')
    fig.subplots_adjust(left=.09, right=.88, bottom=.15, top=.84, hspace=.48, wspace=.36)
    fig.colorbar(im, cax=fig.add_axes([.91, .17, .018, .27]), label='Δr')
    fig.suptitle('Seasonal structure of the B and C forecast gaps', y=.98, fontsize=12)
    fig.legend(*ax[0,0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .94), ncol=2, frameon=False)
    fig.text(.5, .045, '1984–2017   Higher Δr and lower ΔRMSE indicate improvement\nQuarters refer to the last input month', ha='center', fontsize=8)
    return fig


def skill(root, primary):
    leads = lookup(read(root/'scores/leads.csv', ('model','lead','r','rmse')), ('model','lead'))
    cells = lookup(read(root/'scores/cells.csv', ('model','lead','season','r','rmse')), ('model','lead','season'))
    fig, ax = plt.subplots(2,2,figsize=(11.8,8.2),)
    for j,metric in enumerate(('r','rmse')):
        for i,model in enumerate((primary,'Ham','B','C','Hu')):
            y = [number(leads[(model,str(l))],metric) for l in range(2,24)]
            ax[0,j].plot(range(2,24),y,label=model,color=COLORS[i],marker=MARKERS[i],
                         ls=LINES[i],markersize=3,markevery=2)
        ax[0,j].set(xlabel='Lead (months)',ylabel='Correlation r' if metric=='r' else 'RMSE (°C)',
                    title='(a) Correlation' if metric=='r' else '(b) Root mean square error')
        ax[0,j].set_xticks((2, 8, 13, 19, 23))
    arrays, dots = [], []
    for ref in ('Ham','Hu'):
        arrays.append(np.array([[delta(cells,(str(l),str(s)),primary,ref,'r') for l in range(2,24)] for s in range(1,13)]))
        dots.append(np.array([[delta(cells,(str(l),str(s)),primary,ref,'rmse') < 0 for l in range(2,24)] for s in range(1,13)]))
    finite = np.concatenate([np.abs(a[np.isfinite(a)]) for a in arrays])
    limit = np.max(finite) if finite.size and np.max(finite)>0 else 1
    ticks = list(range(0,22,3))
    for j,ref in enumerate(('Ham','Hu')):
        im = heat(ax[1,j], arrays[j],limit,f"({'c' if j == 0 else 'd'}) {primary} − {ref}", SEASONS, range(2,24),dots[j])
        ax[1,j].set_xticks(ticks,[str(t+2) for t in ticks])
        ax[1,j].set(xlabel='Lead (months)',ylabel='Target season')
    fig.subplots_adjust(left=.09, right=.88, bottom=.17, top=.82, hspace=.52, wspace=.4)
    fig.colorbar(im,cax=fig.add_axes([.91,.17,.018,.27]),label='Δr')
    fig.suptitle('Forecast skill by lead and target season', y=.98, fontsize=12)
    fig.legend(*ax[0,0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5,.94), ncol=5, frameon=False)
    fig.text(.5,.06,'1984–2017   Black dots indicate lower RMSE',ha='center',fontsize=8)
    return fig


def transfer(root, rows, chosen):
    table = lookup(rows, ('model','epoch','mode','step'))
    fig, axes = plt.subplots(2,2,figsize=(11.8,8.2),)
    epoch = chosen['epoch']
    for ax,model in zip(axes.flat,('D0','D1','D2','D3')):
        for i,mode in enumerate(('full','head')):
            for j,(field,kind) in enumerate((('mean_fit_rmse','fit'),('mean_seed_val_rmse_all','validation'))):
                y = [number(table[(model,epoch,mode,str(step))],field) for step in STEPS]
                ax.plot(STEPS,y,color=COLORS[i],ls=('-' if j==0 else '--'),marker=MARKERS[i],
                        markersize=4,label=f'{mode} {kind}')
        if model == chosen['model']:
            ax.scatter([int(chosen['step'])],[number(chosen,'mean_seed_val_rmse_all')],
                       s=100,facecolors='none',edgecolors='black',linewidths=1.4,zorder=5,label='Selected')
        ax.set(title=f"({chr(97 + int(model[1]))}) {model}",xlabel='Transfer step',ylabel='RMSE (°C)',xticks=STEPS)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    selected_handle = axes.flat[int(chosen['model'][1])].collections[0]
    fig.subplots_adjust(left=.09, right=.96, bottom=.15, top=.84, hspace=.48, wspace=.35)
    fig.suptitle('Development error across transfer steps', fontsize=12, y=.98)
    fig.legend(handles[:4] + [selected_handle], labels[:4] + ['Selected'], loc='upper center',
               bbox_to_anchor=(.5, .94), ncol=5, frameon=False, fontsize=8)
    fig.text(.5, .055, f'Common pretraining epoch {epoch}   Fit 1875–1944   Validation 1950–1972', ha='center', fontsize=8)
    return fig


def physics(root, primary):
    mem = lookup(read(root/'signals/memory.csv',('model','band','quarter','truth_partial_r','forecast_partial_r')),('model','band','quarter'))
    pairs = lookup(read(root/'signals/pairs.csv',('model','band','all_truth','all_forecast','warm_truth','warm_forecast','cold_truth','cold_forecast')),('model','band'))
    fig, axes = plt.subplots(2,2,figsize=(11.8,8.2),)
    models = (primary,'Dalt','B','C','Observed')
    for panel,ax in enumerate(axes.flat):
        for i,model in enumerate(models):
            source = primary if model=='Observed' else model
            if panel == 0:
                key = 'truth_partial_r' if model=='Observed' else 'forecast_partial_r'
                vals = [number(mem[(source,b,'ALL')],key) for b in BANDS]
            else:
                prefix = ('all','warm','cold')[panel-1]
                key = prefix + ('_truth' if model=='Observed' else '_forecast')
                vals = [number(pairs[(source,b)],key) for b in BANDS]
            ax.plot(range(4),vals,label='D alternative' if model=='Dalt' else model,color=COLORS[i],marker=MARKERS[i],ls=LINES[i],markersize=5)
        ax.axhline(0,color='black',lw=.6,alpha=.6)
        ax.set_xticks(range(4),BANDS)
        ax.set(xlabel='Lead group (months)',ylabel='Partial correlation' if panel==0 else 'High H − low H (°C)',
               title=('(a) H partial correlation controlling S₀','(b) All paired states','(c) Warm paired states','(d) Cold paired states')[panel])
    fig.subplots_adjust(left=.09, right=.96, bottom=.16, top=.82, hspace=.52, wspace=.35)
    fig.suptitle('Heat memory and paired temperature contrasts', y=.98, fontsize=12)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5,.94), ncol=5, frameon=False)
    fig.text(.5,.055,'1984–2017   D alternative uses the other transfer mode\nWarm and cold use cells containing pairs in both states',ha='center',fontsize=8)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f'Output already exists: {args.out}')
    rows = read(args.root/'dev_summary.csv',('model','epoch','mode','step','primary','mean_fit_rmse','mean_seed_val_rmse_all'))
    chosen = selected(rows)
    # Construct all figures before creating the output directory.
    figs = [gap(args.root), skill(args.root,chosen['model']), transfer(args.root,rows,chosen), physics(args.root,chosen['model'])]
    args.out.mkdir(parents=False,exist_ok=False)
    for name,fig in zip(('gap','skill','transfer','physics'),figs):
        for ext in ('png','svg'):
            metadata = {'Date': None} if ext == 'svg' else None
            fig.savefig(args.out/f'{name}.{ext}',dpi=220,facecolor='white',metadata=metadata)
        plt.close(fig)


if __name__ == '__main__':
    main()
