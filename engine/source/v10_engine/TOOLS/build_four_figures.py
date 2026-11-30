from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"EMPTY_FIGURE_DATA:{path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def fig1(run: Path, out: Path) -> dict:
    # Final manuscript: B1 levels and paired DIRECT loss differences, not gain interactions.
    levels=[]; direct=[]; fig, axes=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True)
    for market,color,marker,off in (("X5","#1f77b4","o",-.04),("REES46","#d95f02","s",.04)):
        source=f"R15/{market}/REPORT.json"
        r=json.loads((run/source).read_text(encoding="utf-8-sig")); vals=[]
        for window,key in (("cum","B1_HIST_CUM"),("current","B1_HIST_D28"),("lagged","B1_HIST_OLD")):
            value=float(r['metrics'][key]['nll']); vals.append(value);levels.append({'market':market,'window':window,'b1_nll':value,'source':source})
        axes[0].plot(range(3),vals,color=color,marker=marker,label=market)
        for i,suffix in enumerate(('CUM','OLD')):
            key='A_B1_HIST_D28_MINUS_'+suffix; c=r['contrasts'][key]; v=float(c['mean']); lo=float(c['hh']['ci_low']); hi=float(c['hh']['ci_high'])
            direct.append({'figure':'1b','market':market,'contrast':key,'estimate':v,'ci_low':lo,'ci_high':hi,'source':source})
            axes[1].errorbar(i+off,v,yerr=[[v-lo],[hi-v]],color=color,marker=marker,capsize=3,label=market if i==0 else None)
    axes[0].set_xticks(range(3),['Cumulative','Current 28d','Older 28d']); axes[0].set_ylabel('Mean B1 NLL'); axes[0].set_title('A. B1 by market window');axes[0].legend(frameon=False)
    axes[1].axhline(0,color='black',lw=.7); axes[1].set_xticks([0,1],['Current − cumulative','Current − older']);axes[1].set_ylabel('Paired NLL difference');axes[1].set_title('B. Direct differences (95% household/user CI)');axes[1].legend(frameon=False)
    fig.savefig(out/'FIGURE_1_MARKET_WINDOWS.png',dpi=180);plt.close(fig)
    save_rows(out/'FIGURE_1_DATA.csv',levels);save_rows(out/'FIGURE_1_DIRECT_CONTRASTS.csv',direct)
    return {'figure':'Figure 1','file':'FIGURES/FIGURE_1_MARKET_WINDOWS.png','points':len(levels)+len(direct),'data':'FIGURES/FIGURE_1_DATA.csv','direct_contrasts':'FIGURES/FIGURE_1_DIRECT_CONTRASTS.csv'}


def run_cluster_count(run: Path, market: str) -> int:
    pair = pd.read_csv(run / market / "PAIR_LOSSES_PRIVATE.csv.gz", usecols=["cluster_id"])
    return int(pair.cluster_id.nunique())


def fig2(run: Path, out: Path) -> dict:
    table = pd.read_csv(run / "ANALYSIS" / "TABLE2_DEPTH_STRATIFIED.csv")
    boot = pd.read_csv(run / "ANALYSIS" / "DEPTH_GAIN_BOOTSTRAP_2000.csv")
    shares = pd.read_csv(run / "ANALYSIS" / "COMMON_DEPTH_WEIGHTS.csv")
    bands = ["0", "1-2", "3-9", "10+"]
    market_order = ["GROCERY", "HM", "X5", "REES46"]
    common = {str(r.band): float(r.common_weight) for r in shares.itertuples(index=False)}
    rows = []
    for market in market_order:
        for band in bands:
            p = table.loc[table.market.eq(market) & table.depth_band.astype(str).eq(band)].iloc[0]
            b = boot.loc[boot.market.eq(market) & boot.band.astype(str).eq(band), "gain"].to_numpy(float)
            gain = 0.0 if band == "0" else float(p.m0_minus_b1_nll)
            ci_low = 0.0 if band == "0" else float(np.quantile(b, .025))
            ci_high = 0.0 if band == "0" else float(np.quantile(b, .975))
            rows.append({"market": market, "depth_band": band, "events": int(p.events),
                         "market_event_share": float(p.events / table.loc[table.market.eq(market), "events"].sum()),
                         "common_target_share": common[band], "gain_m0_minus_b1": gain,
                         "ci_low": ci_low, "ci_high": ci_high,
                         "bootstrap_reps": len(b), "seed": 2026111002,
                         "cluster_unit": "household" if market in {"GROCERY", "X5"} else "user"})
    x = np.arange(len(bands)); width = .18
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for i, market in enumerate(market_order):
        z = [r for r in rows if r["market"] == market]
        shares_y = [r["market_event_share"] for r in z]
        axes[0].bar(x + (i-1.5)*width, shares_y, width=width, label=market)
        y = np.asarray([r["gain_m0_minus_b1"] for r in z])
        err = np.asarray([[r["gain_m0_minus_b1"]-r["ci_low"] for r in z],
                          [r["ci_high"]-r["gain_m0_minus_b1"] for r in z]])
        axes[1].errorbar(x + (i-1.5)*.06, y, yerr=err, marker="o", capsize=2, linestyle="none", label=market)
    axes[0].plot(x, [common[b] for b in bands], color="black", marker="D", lw=1.4, label="Common target")
    axes[0].set_xticks(x, bands); axes[0].set_xlabel("Pre-event history depth")
    axes[0].set_ylabel("Share of evaluated events"); axes[0].set_title("A. Market shares and common target")
    axes[1].axhline(0, color="black", lw=.7); axes[1].set_xticks(x, bands)
    axes[1].set_xlabel("Pre-event history depth"); axes[1].set_ylabel("NLL(M0) − NLL(B1)")
    axes[1].set_title("B. Within-band gain (95% cluster CI)")
    axes[0].legend(frameon=False, fontsize=8, ncol=2); axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Figure 2. History-depth composition and within-band gains")
    fig.savefig(out / "FIGURE_2_DEPTH_GAINS.png", dpi=180); plt.close(fig)
    save_rows(out / "FIGURE_2_DATA.csv", rows)
    return {"figure": "Figure 2", "file": "FIGURES/FIGURE_2_DEPTH_GAINS.png", "points": len(rows), "data": "FIGURES/FIGURE_2_DATA.csv"}


def fig3(run: Path, m6: Path, r15: Path, out: Path) -> dict:
    cross = json.loads((m6 / "CROSS_COVERAGE.json").read_text(encoding="utf-8-sig"))
    x5_report = json.loads(r15.read_text(encoding="utf-8-sig"))
    rows = []
    for family in ("B1", "LOGIT", "HGB"):
        for definition, label in (("observed", "Observed"), ("original_four", "Common-depth standardised")):
            row = next(x for x in cross if x["family"] == family and x["definition"] == definition)
            ci = row["task"]["difference"]
            rows.append({"panel": "standardisation", "family": family, "variant": label,
                         "estimate": row["hm_minus_x5"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                         "cluster_unit": "product_group", "hm_clusters": 222, "x5_clusters": 200,
                         "valid_draws": ci["valid_draws"], "source": "M6/SAFE/CROSS_COVERAGE.json; task-cluster bootstrap"})
    # Figure 3b is defined by ten direct, within-arm 180d-minus-30d contrasts.
    # A mass-preserving difference-in-differences is a separate estimand and
    # must not be substituted for these direct contrasts.
    direct = [
        ("B1", "Fixed L9", "C_B1_HIST_T180_MINUS_T30"),
        ("B1", "Mass-preserving", "C_B1_HIST_M180_MINUS_M30"),
        ("B1", "Retuned L9", "C_B1_R9_T180_MINUS_T30"),
        ("B1", "Retuned L12", "C_B1_R12_T180_MINUS_T30"),
        ("Logit", "Strong", "C_LOGIT_STRONG_T180_MINUS_T30"),
        ("Logit", "Weak", "C_LOGIT_WEAK_T180_MINUS_T30"),
        ("Logit", "Mass-preserving strong", "C_LOGIT_STRONG_M180_MINUS_M30"),
        ("HGB", "Strong", "C_HGB_STRONG_T180_MINUS_T30"),
        ("HGB", "Weak", "C_HGB_WEAK_T180_MINUS_T30"),
        ("HGB", "Mass-preserving strong", "C_HGB_STRONG_M180_MINUS_M30"),
    ]
    direct_rows = []
    for family, setting, key in direct:
        contrast = x5_report.get("contrasts", {}).get(key)
        if not isinstance(contrast, dict) or not isinstance(contrast.get("task"), dict):
            raise ValueError("FIGURE3B_DIRECT_CONTRAST_MISSING:" + key)
        ci = contrast["task"]
        estimate, low, high = (float(contrast["mean"]), float(ci["ci_low"]), float(ci["ci_high"]))
        if not np.isfinite([estimate, low, high]).all() or low > estimate or estimate > high:
            raise ValueError("FIGURE3B_DIRECT_CONTRAST_INVALID:" + key)
        mass_preserving = "M180_MINUS_M30" in key
        variant = ("NLL(M180) − NLL(M30); mass-preserving" if mass_preserving
                   else "NLL(T180) − NLL(T30); direct half-life, positive favours 30d")
        direct_rows.append({"panel": "decay_regularisation", "family": family, "setting": setting,
                            "variant": variant,
                            "estimand_type": "MASS_PRESERVING_DIRECT" if mass_preserving else "DIRECT_HALF_LIFE",
                            "contrast_id": key, "estimate": estimate, "ci_low": low, "ci_high": high,
                            "events": int(contrast.get("events", 0)), "cluster_unit": "product_group",
                            "clusters": int(ci["clusters"]), "valid_draws": int(ci["valid_draws"]),
                            "bootstrap_reps": 2000, "seed": 2026111002,
                            "source": "R15/X5/REPORT.json:contrasts[" + key + "] mean/task CI"})
    if len(direct_rows) != 10:
        raise ValueError("FIGURE3B_DIRECT_CONTRAST_COUNT")
    rows.extend(direct_rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    colors = {"B1": "#1f77b4", "LOGIT": "#d95f02", "HGB": "#388e3c"}
    z = [r for r in rows if r["panel"] == "standardisation"]
    for i, family in enumerate(("B1", "LOGIT", "HGB")):
        yy = [r for r in z if r["family"] == family]
        yy = [next(r for r in yy if r["variant"] == t) for t in ("Observed", "Common-depth standardised")]
        for j, r in enumerate(yy):
            xpos = i + (j-.5)*.16
            axes[0].errorbar(xpos, r["estimate"], yerr=[[r["estimate"]-r["ci_low"]], [r["ci_high"]-r["estimate"]]],
                             color=colors[family], marker="o" if j == 0 else "s", capsize=3,
                             label=family + (" observed" if j == 0 else " standardised"))
    axes[0].axhline(0, color="black", lw=.7); axes[0].set_xticks(range(3), ["B1", "Conditional logit", "HGB"])
    axes[0].set_title("A. H&M − X5 gain"); axes[0].set_ylabel("NLL gain difference (95% task CI)")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)

    panel = axes[1]
    ys = np.arange(len(direct_rows))
    for y, row in zip(ys, direct_rows):
        fam = row["family"].upper()
        panel.errorbar(row["estimate"], y,
                       xerr=[[row["estimate"]-row["ci_low"]], [row["ci_high"]-row["estimate"]]],
                       color=colors[fam], marker="o", capsize=2, linestyle="none")
    panel.axvline(0, color="black", lw=.7)
    panel.set_yticks(ys, [f"{r['family']} · {r['setting']} ({'M' if r['estimand_type'] == 'MASS_PRESERVING_DIRECT' else 'T'})"
                          for r in direct_rows], fontsize=7)
    panel.invert_yaxis(); panel.set_xlabel("NLL contrast (95% product-group CI)")
    panel.set_title("B. Direct paired X5 decay contrasts\nT = T180−T30; M = M180−M30 (mass-preserving)", fontsize=9)
    fig.suptitle("Figure 3. Cross-model composition reversal and decay–regularisation")
    fig.savefig(out / "FIGURE_3_CROSS_MODEL_AND_DECAY.png", dpi=180); plt.close(fig)
    save_rows(out / "FIGURE_3_DATA.csv", rows)
    return {"figure": "Figure 3", "file": "FIGURES/FIGURE_3_CROSS_MODEL_AND_DECAY.png", "points": len(rows),
            "panel_a_points": 6, "panel_b_direct_contrasts": len(direct_rows),
            "panel_b_keys": [r["contrast_id"] for r in direct_rows], "data": "FIGURES/FIGURE_3_DATA.csv"}


def fig_s1(r15: Path, out: Path) -> dict:
    report = json.loads(r15.read_text(encoding="utf-8-sig"))
    keys = [
        ("Fixed L9", "C_B1_HIST_T180_MINUS_T30"),
        ("Retuned L9", "C_B1_R9_T180_MINUS_T30"),
        ("Retuned L12", "C_B1_R12_T180_MINUS_T30"),
        ("Mass-preserving", "C_B1_HIST_M180_MINUS_M30"),
    ]
    rows = []
    for label, key in keys:
        c = report["contrasts"][key]
        mass_preserving = "M180_MINUS_M30" in key
        for unit in ("hh", "task"):
            rows.append({"arm": label, "contrast_id": key,
                         "estimand_type": "MASS_PRESERVING_DIRECT" if mass_preserving else "DIRECT_HALF_LIFE",
                         "variant": "NLL(M180) − NLL(M30)" if mass_preserving else "NLL(T180) − NLL(T30)",
                         "cluster_unit": "household" if unit == "hh" else "product_group",
                         "estimate": c["mean"], "ci_low": c[unit]["ci_low"], "ci_high": c[unit]["ci_high"],
                         "clusters": c[unit]["clusters"], "valid_draws": c[unit]["valid_draws"],
                         "bootstrap_reps": 2000, "seed": 2026111002})
    fig, ax = plt.subplots(figsize=(7.5, 4.4), constrained_layout=True)
    arm_labels = [label for label, _ in keys]
    tick_labels = [f"{label}\n{'M180−M30' if 'M180_MINUS_M30' in key else 'T180−T30'}" for label, key in keys]
    for unit, color, marker, off in (("household", "#1f77b4", "o", -.08), ("product_group", "#d95f02", "s", .08)):
        z = [next(r for r in rows if r["arm"] == label and r["cluster_unit"] == unit) for label in arm_labels]
        y = np.asarray([r["estimate"] for r in z]); err = np.asarray([[r["estimate"]-r["ci_low"] for r in z], [r["ci_high"]-r["estimate"] for r in z]])
        ax.errorbar(np.arange(4)+off, y, yerr=err, marker=marker, color=color, capsize=3, linestyle="none", label=unit)
    ax.axhline(0, color="black", lw=.7); ax.set_xticks(range(4), tick_labels)
    ax.set_ylabel("NLL contrast (positive favours 30d)")
    ax.set_title("Supplementary Figure S1. X5 B1 half-life sensitivity")
    ax.legend(frameon=False)
    fig.savefig(out / "FIGURE_S1_X5_HALF_LIFE.png", dpi=180); plt.close(fig)
    save_rows(out / "FIGURE_S1_DATA.csv", rows)
    return {"figure": "Supplementary Figure S1", "file": "FIGURES/FIGURE_S1_X5_HALF_LIFE.png", "points": len(rows), "data": "FIGURES/FIGURE_S1_DATA.csv"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--m6-safe", required=True, type=Path)
    ap.add_argument("--r15-x5-report", required=True, type=Path)
    a = ap.parse_args()
    run = a.run_root.resolve(); out = run / "FIGURES"; out.mkdir(parents=True, exist_ok=True)
    results = [fig1(run, out), fig2(run, out), fig3(run, a.m6_safe.resolve(), a.r15_x5_report.resolve(), out), fig_s1(a.r15_x5_report.resolve(), out)]
    (out / "FIGURE_RECEIPT.json").write_text(json.dumps({"status":"PASS_FOUR_FRESH_FIGURES", "figures":results},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"PASS_FOUR_FRESH_FIGURES", "figures":results},ensure_ascii=False,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
