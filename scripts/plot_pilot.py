"""Rebuild the figure from compact public CSVs, without any network or raw data."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

DIR = Path(__file__).resolve().parents[1] / "results" / "pilot"


def read(name):
    with (DIR / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    stats = {(r["target"], r["method"]):r for r in read("metrics.csv")}
    ci = {r["target"]:r for r in read("paired.csv")
          if r["block_years"]=="3" and r["a"]=="lstm_post" and r["b"]=="lstm_pre"}
    targets = ["NINO34","TNA","ATL3","DMI"]
    ink, muted, teal, orange = "#162B40", "#465E72", "#00796D", "#AA4D20"
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":ink,
                         "xtick.color":muted, "ytick.color":ink, "font.size":11})
    fig, (a,b) = plt.subplots(1,2,figsize=(11.6,5.25))
    fig.subplots_adjust(left=.111,right=.964,top=.726,bottom=.244,wspace=.30)
    fig.text(.04,.902,"Seasonal SST indices at seven months’ lead",fontsize=20,weight="bold")
    fig.text(.04,.835,"GODAS 1984–2016     /     Four 5° proxies     /     Three-seed CNN–LSTM ensemble",
             fontsize=11,color=muted)
    a.set_title("RMSE vs. zero anomaly",loc="left",pad=13,weight="bold",fontsize=12)
    b.set_title("Change after fine-tuning (°C)",loc="left",pad=13,weight="bold",fontsize=12)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.set_ylim(3.55,-.55)
        ax.set_yticks(range(4))
        ax.tick_params(length=0,pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e4eaf0")
        ax.axvline(0,color=ink,linewidth=1.1,zorder=1)
    a.set_yticklabels(["Niño3.4","TNA","ATL3","DMI"])
    a.set_xlim(-36,12)
    a.set_xticks([-30,-20,-10,0,10])
    a.xaxis.set_major_formatter(FormatStrFormatter("%d%%"))
    b.set_yticklabels([])
    b.set_xlim(-.087,.047)
    b.set_xticks([-.08,-.04,0,.04])
    for i, t in enumerate(targets):
        pct = (float(stats[t,"lstm_post"]["rmse_C"])/float(stats[t,"zero"]["rmse_C"])-1)*100
        col = teal if pct < 0 else orange
        a.barh(i,pct,height=.42,color=col)
        a.text(pct+(-.8 if pct<0 else .8),i,f"{pct:+.1f}%",va="center",
               ha="right" if pct<0 else "left",color=col,weight="bold",fontsize=10)
        v,lo,hi = [float(ci[t][k]) for k in ["delta_rmse_C","rmse_low","rmse_high"]]
        b.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o",markersize=7,color="#21517C",lw=2,capsize=4)
    fig.text(.04,.095,"Negative values mean lower error. Left compares with zero. Right subtracts pretrained RMSE from fine-tuned RMSE.",
             fontsize=10,color=muted)
    fig.text(.04,.047,"Bars at right show paired 95% intervals from 10,000 circular block resamples of three consecutive years.",
             fontsize=10,color=muted)
    fig.savefig(DIR/"skill.png",dpi=155,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
