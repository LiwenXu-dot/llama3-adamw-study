"""
Unified publication-quality vector PDF plotting and quantitative table summarizer.
Reads raw CSV logs from results/ and exports figures/fig1..fig6.pdf + results/tables_summary.json.
"""
import json
import math
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")

# Global unified low-saturation academic palette (locked per spec)
COLORS = {
    "adamw": "#1F4E79",        # deep navy blue
    "adamw_alt": "#2E86C1",    # steel blue
    "adam_l2": "#C0392B",      # brick red
    "sgdm": "#7F8C8D",         # warm gray
    "muon_adamw": "#1E8449",   # forest green
    "ref": "#555555",          # reference dashed gray
    "amber": "#B7791F",        # muted amber
    "plum": "#6C3483",         # muted plum
}


def setup_style():
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def plot_fig1():
    ab_path = os.path.join(RESULTS_DIR, "exp1_ab.csv")
    if not os.path.exists(ab_path):
        print("[SKIP] fig1: missing", ab_path)
        return
    df = pd.read_csv(ab_path)
    df1a = df[df["exp"] == "1A"]
    df1b = df[df["exp"] == "1B"]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))

    # (a) Exp 1A: Time-averaged l1 gradient norm (log-log) + -1/4 reference slope
    ax = axes[0]
    method_meta = [
        ("AdamW_theory", "AdamW (理论匹配)", COLORS["adamw"], "-"),
        ("AdamW_const_wd", r"AdamW (常数 $\lambda=0.1$)", COLORS["adamw_alt"], "-."),
        ("Adam_L2", r"Adam-$L_2$ ($\lambda=0.1$)", COLORS["adam_l2"], "-"),
        ("SGD_Momentum", "SGD+Momentum", COLORS["sgdm"], ":"),
    ]
    for m, label, col, ls in method_meta:
        sub = df1a[df1a["method"] == m]
        grp = sub.groupby("step")["avg_grad_l1"].agg(["mean", "std"]).reset_index()
        ax.loglog(grp["step"], grp["mean"], color=col, linestyle=ls, label=label)
        ax.fill_between(
            grp["step"],
            np.maximum(grp["mean"] - grp["std"], 1e-3),
            grp["mean"] + grp["std"],
            color=col,
            alpha=0.14,
        )

    # -1/4 reference line anchored at k=500 above AdamW_theory
    k_ref = np.geomspace(200, 20000, 80)
    adamw_500 = df1a[(df1a["method"] == "AdamW_theory") & (df1a["step"] >= 480) & (df1a["step"] <= 520)][
        "avg_grad_l1"
    ].mean()
    y_ref = (adamw_500 * 1.25) * (k_ref / 500.0) ** (-0.25)
    ax.loglog(k_ref, y_ref, color=COLORS["ref"], linestyle="--", linewidth=1.3, label=r"理论斜率 $\mathcal{O}(K^{-1/4})$")
    ax.set_xlabel("迭代步数 $K$")
    ax.set_ylabel(r"$(1/K)\sum_{k=1}^K \|\nabla f(\mathbf{x}_k)\|_1$")
    ax.set_title("(a) 可行域内最优解 $\\ell_1$ 收敛率（5 种子）")
    ax.legend(frameon=True, framealpha=0.88, loc="lower left")

    # (b) Exp 1B: ||x_k||_inf vs 1/lambda = 2.0
    ax = axes[1]
    for m, label, col in [("AdamW", "AdamW", COLORS["adamw"]), ("Adam_L2", r"Adam-$L_2$", COLORS["adam_l2"])]:
        sub = df1b[df1b["method"] == m].sort_values("step")
        ax.plot(sub["step"], sub["x_linf"], color=col, label=label)
    ax.axhline(2.0, color=COLORS["adam_l2"], linestyle="--", linewidth=1.3, alpha=0.85, label=r"盒式边界 $1/\lambda = 2.0$")
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel(r"参数无穷范数 $\|\mathbf{x}_k\|_\infty$")
    ax.set_title("(b) 约束域外最优解的参数 $\\ell_\\infty$ 轨迹")
    ax.legend(frameon=True, framealpha=0.88, loc="center right")

    # (c) Exp 1B: AdamW ||grad||_2 vs KKT residual
    ax = axes[2]
    sub_w = df1b[df1b["method"] == "AdamW"].sort_values("step")
    ax.semilogy(sub_w["step"], sub_w["grad_l2"], color=COLORS["sgdm"], linestyle="-.", label=r"无约束梯度 $\|\nabla f(\mathbf{x}_k)\|_2$")
    ax.semilogy(
        sub_w["step"],
        np.maximum(np.abs(sub_w["kkt_res"]), 1e-4),
        color=COLORS["adamw"],
        label=r"KKT 残差 $|R_{\mathrm{KKT}}(\mathbf{x}_k)|$",
    )
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel("残差 / 范数值（对数刻度）")
    ax.set_title("(c) 边界点 KKT 残差与梯度范数对比")
    ax.legend(frameon=True, framealpha=0.88, loc="center right")

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig1_synthetic_theory.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("[SAVED]", out)


def plot_fig2():
    grid_path = os.path.join(RESULTS_DIR, "exp1_grid.csv")
    if not os.path.exists(grid_path):
        print("[SKIP] fig2: missing", grid_path)
        return
    df = pd.read_csv(grid_path)
    etas = sorted(df["eta"].unique())
    lams = sorted(df["lambda"].unique())

    mats = {}
    for m in ("AdamW", "Adam_L2"):
        p = df[df["method"] == m].pivot(index="eta", columns="lambda", values="val_loss")
        mats[m] = p.loc[etas, lams].values

    # Clip extreme divergence at 15 for rich visual contrast across the informative range [2.6, 15]
    vmin = min(mats["AdamW"].min(), mats["Adam_L2"].min())
    vmax = 15.0

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1), sharey=True)
    eta_labels = [f"{e:g}" for e in etas]
    lam_labels = [f"{l:g}" for l in lams]

    titles = [("(a) AdamW（解耦权重衰减）", "AdamW"), ("(b) Adam-$L_2$（耦合 $L_2$ 正则）", "Adam_L2")]
    im = None
    for ax, (title, m) in zip(axes, titles):
        raw = mats[m]
        clipped = np.clip(raw, vmin, vmax)
        im = ax.imshow(
            clipped,
            origin="lower",
            aspect="auto",
            cmap="YlGnBu_r",
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )
        ax.set_xticks(range(len(lams)))
        ax.set_xticklabels(lam_labels, rotation=30)
        ax.set_yticks(range(len(etas)))
        ax.set_yticklabels(eta_labels)
        ax.set_xlabel(r"权重衰减 / $L_2$ 系数 $\lambda$")
        ax.set_title(title)
        ax.grid(False)

        # Annotate cell values & mark row-wise minimum with star
        for i in range(len(etas)):
            best_j = int(np.argmin(raw[i]))
            for j in range(len(lams)):
                val = raw[i, j]
                txt = ">50" if val > 50 else f"{val:.2f}"
                if j == best_j and val < 50:
                    txt += "★"
                # Contrast text color based on log-normalized brightness
                norm_val = (np.log(clipped[i, j]) - np.log(vmin)) / (np.log(vmax) - np.log(vmin))
                tcol = "white" if norm_val < 0.45 else "#111111"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    fontweight="bold" if (j == best_j and val < 50) else "normal",
                    color=tcol,
                )

    axes[0].set_ylabel(r"学习率 $\eta$")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92, pad=0.03)
    cbar.set_label("验证集均方误差（MSE，越低越好）")
    out = os.path.join(FIGURES_DIR, "fig2_decoupling_heatmap.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("[SAVED]", out)


def load_exp2_runs():
    opts = ["adamw", "adam_l2_tuned", "adam_l2", "sgdm", "muon_adamw"]
    seeds = [42, 123, 2026]
    data = {}
    for opt in opts:
        dfs = []
        for s in seeds:
            p = os.path.join(RESULTS_DIR, f"exp2_main_{opt}_seed{s}.csv")
            if os.path.exists(p):
                d = pd.read_csv(p)
                d["seed"] = s
                dfs.append(d)
        if dfs:
            data[opt] = pd.concat(dfs, ignore_index=True)
    return data


def plot_fig3():
    runs = load_exp2_runs()
    if not runs:
        print("[SKIP] fig3: no exp2_main csvs")
        return

    tuned_label = r"Adam-$L_2$ (调优 $\lambda^*$)"
    scan_path = os.path.join(RESULTS_DIR, "exp2_adaml2_scan_summary.json")
    if os.path.exists(scan_path):
        with open(scan_path, "r", encoding="utf-8") as f:
            sm = json.load(f)
        lam_val = sm.get("best_lambda_l2", None)
        if lam_val is not None:
            exp_int = int(round(math.log10(lam_val)))
            tuned_label = rf"Adam-$L_2$ (调优 $\lambda^*=10^{{{exp_int}}}$)"

    meta = [
        ("adamw", r"AdamW ($\lambda=0.1$)", COLORS["adamw"], "-", 1.7),
        ("adam_l2_tuned", tuned_label, COLORS["adam_l2"], "--", 1.55),
        ("adam_l2", r"Adam-$L_2$ (直接迁移 $\lambda=0.1$)", "#D98880", ":", 1.5),
        ("sgdm", r"SGD+Momentum ($\eta=0.1$)", COLORS["sgdm"], ":", 1.5),
        ("muon_adamw", "Muon+AdamW (混合)", COLORS["muon_adamw"], "-.", 1.65),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # (a) Val PPL (step >= 100 so y-scale isn't crushed by init PPL ~8800)
    ax = axes[0]
    for opt, label, col, ls, lw in meta:
        if opt not in runs:
            continue
        sub = runs[opt][runs[opt]["step"] >= 100]
        grp = sub.groupby("step")["val_ppl"].agg(["mean", "std"]).reset_index()
        ax.plot(grp["step"], grp["mean"], color=col, linestyle=ls, linewidth=lw, label=label)
        ax.fill_between(
            grp["step"],
            grp["mean"] - grp["std"].fillna(0),
            grp["mean"] + grp["std"].fillna(0),
            color=col,
            alpha=0.14,
        )
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel("验证集困惑度（Val PPL）")
    ax.set_title("(a) 验证集困惑度演化（3 种子均值 $\\pm 1$ 标准差）")
    ax.set_yscale("log")
    ax.legend(frameon=True, framealpha=0.92, loc="center right", fontsize=7.8)

    # (b) Train Loss + inset zooming 1200..2000 (AdamW vs Adam-L2 tuned vs Muon+AdamW)
    ax = axes[1]
    for opt, label, col, ls, lw in meta:
        if opt not in runs:
            continue
        sub = runs[opt][runs[opt]["step"] >= 50]
        grp = sub.groupby("step")["train_loss"].agg(["mean", "std"]).reset_index()
        ax.plot(grp["step"], grp["mean"], color=col, linestyle=ls, linewidth=lw, label=label)
        ax.fill_between(
            grp["step"],
            grp["mean"] - grp["std"].fillna(0),
            grp["mean"] + grp["std"].fillna(0),
            color=col,
            alpha=0.14,
        )
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel("训练交叉熵损失（Train Loss）")
    ax.set_title("(b) 训练损失演化（附 1200–2000 步局部放大）")
    ax.set_ylim(1.8, 9.35)
    ax.legend(frameon=True, framealpha=0.94, loc="upper right", ncol=2, fontsize=7.4, borderpad=0.35)

    axins = ax.inset_axes([0.50, 0.35, 0.46, 0.32])
    for opt, _, col, ls, lw in meta:
        if opt not in runs or opt not in ("adamw", "adam_l2_tuned", "muon_adamw"):
            continue
        sub = runs[opt][runs[opt]["step"] >= 1200]
        grp = sub.groupby("step")["train_loss"].mean().reset_index()
        axins.plot(grp["step"], grp["train_loss"], color=col, linestyle=ls, linewidth=1.35)
    axins.set_xlim(1200, 2000)
    axins.set_ylim(2.05, 3.28)
    axins.set_title("1200–2000 步放大", fontsize=7.6, pad=3)
    axins.tick_params(labelsize=7.2)
    axins.grid(True, alpha=0.25)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig3_minillama_main.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("[SAVED]", out)


def plot_fig4():
    diag_path = os.path.join(RESULTS_DIR, "exp2_diag_adamw_seed42.csv")
    if not os.path.exists(diag_path):
        print("[SKIP] fig4: missing", diag_path)
        return
    df = pd.read_csv(diag_path)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # (a) Layer-wise ||W_k||_inf vs theoretical 1/lambda = 10
    ax = axes[0]
    layer_styles = [
        ("linf_L1_wq", r"第 1 层 Attn $W_Q$", COLORS["adamw"], "-"),
        ("linf_L3_wq", r"第 3 层 Attn $W_Q$", COLORS["adamw_alt"], "--"),
        ("linf_L6_wq", r"第 6 层 Attn $W_Q$", COLORS["muon_adamw"], "-."),
        ("linf_L1_wdown", r"第 1 层 FFN $W_{\mathrm{down}}$", COLORS["amber"], "-"),
        ("linf_L6_wdown", r"第 6 层 FFN $W_{\mathrm{down}}$", COLORS["plum"], ":"),
    ]
    for col_name, label, col, ls in layer_styles:
        ax.semilogy(df["step"], df[col_name], color=col, linestyle=ls, label=label)
    ax.axhline(10.0, color=COLORS["adam_l2"], linestyle="--", linewidth=1.4, label=r"理论盒式上界 $1/\lambda = 10$")
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel(r"权重无穷范数 $\|\mathbf{W}_k\|_\infty$（对数刻度）")
    ax.set_title("(a) Mini-Llama 3 典型层权重 $\\ell_\\infty$ 范数演化")
    ax.set_ylim(0.015, 22.0)
    ax.legend(frameon=True, framealpha=0.92, ncol=2, fontsize=7.8, loc="center right")

    # (b) Gradient norm ratio rho_k = ||grad||_1 / (sqrt(d) * ||grad||_2)
    ax = axes[1]
    for opt, label, col, ls in [
        ("adamw", "AdamW", COLORS["adamw"], "-"),
        ("adam_l2", r"Adam-$L_2$", COLORS["adam_l2"], "--"),
        ("muon_adamw", "Muon+AdamW", COLORS["muon_adamw"], "-."),
    ]:
        p = os.path.join(RESULTS_DIR, f"exp2_diag_{opt}_seed42.csv")
        if os.path.exists(p):
            d_opt = pd.read_csv(p)
            d_opt = d_opt[d_opt["step"] >= 50]
            ax.plot(d_opt["step"], d_opt["grad_ratio_l1_sqrtd_l2"], color=col, linestyle=ls, label=label)
    ax.axhline(
        math.sqrt(2.0 / math.pi),
        color=COLORS["ref"],
        linestyle="--",
        linewidth=1.3,
        label=r"高斯理论基准 $\sqrt{2/\pi} \approx 0.798$",
    )
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel(r"梯度范数比 $\rho_k = \|\nabla f(\mathbf{x}_k)\|_1 / (\sqrt{d}\|\nabla f(\mathbf{x}_k)\|_2)$")
    ax.set_title("(b) 真实梯度 $\\ell_1 / (\\sqrt{d}\\ell_2)$ 稠密性检验")
    ax.set_ylim(0.0, 1.0)
    ax.legend(frameon=True, framealpha=0.92, loc="center right", bbox_to_anchor=(0.99, 0.37))

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig4_minillama_diag.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("[SAVED]", out)


def plot_fig5():
    wd_files = [
        ("0.0", os.path.join(RESULTS_DIR, "exp3_wd_0p0_seed42.csv"), r"$\lambda = 0$（无衰减）", COLORS["sgdm"], ":"),
        ("0.01", os.path.join(RESULTS_DIR, "exp3_wd_0p01_seed42.csv"), r"$\lambda = 0.01$", COLORS["adamw_alt"], "-."),
        ("0.1", os.path.join(RESULTS_DIR, "exp2_main_adamw_seed42.csv"), r"$\lambda = 0.1$（Llama 3 标准）", COLORS["adamw"], "-"),
        ("0.5", os.path.join(RESULTS_DIR, "exp3_wd_0p5_seed42.csv"), r"$\lambda = 0.5$（强衰减）", COLORS["adam_l2"], "--"),
    ]
    loaded = [(k, pd.read_csv(p), lbl, c, ls) for k, p, lbl, c, ls in wd_files if os.path.exists(p)]
    if not loaded:
        print("[SKIP] fig5: missing wd csvs")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))

    # (a) Val PPL
    ax = axes[0]
    for _, df, lbl, col, ls in loaded:
        sub = df[df["step"] >= 200]
        ax.plot(sub["step"], sub["val_ppl"], color=col, linestyle=ls, label=lbl)
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel("验证集困惑度（Val PPL）")
    ax.set_title("(a) 不同权重衰减强度 $\\lambda$ 的验证困惑度")
    ax.legend(frameon=True, framealpha=0.9, loc="upper right")

    # (b) Global decay weight l_inf norm
    ax = axes[1]
    for _, df, lbl, col, ls in loaded:
        ax.plot(df["step"], df["linf_global_decay"], color=col, linestyle=ls, label=lbl)
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel(r"全局衰减参数最大范数 $\max_\ell \|\mathbf{W}_\ell\|_\infty$")
    ax.set_title("(b) 权重衰减强度对参数 $\\ell_\\infty$ 尺度的压缩效应")
    ax.legend(frameon=True, framealpha=0.92, loc="lower right")

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig5_wd_scan.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("[SAVED]", out)


def plot_fig6():
    p95 = os.path.join(RESULTS_DIR, "exp3_spike_trace_b2_0p95_seed42.csv")
    p999 = os.path.join(RESULTS_DIR, "exp3_spike_trace_b2_0p999_seed42.csv")
    p_base = os.path.join(RESULTS_DIR, "exp2_main_adamw_seed42.csv")
    p_all = os.path.join(RESULTS_DIR, "exp3_ablation_all_decay_seed42.csv")
    p_const = os.path.join(RESULTS_DIR, "exp3_ablation_const_lr_seed42.csv")
    p_b999 = os.path.join(RESULTS_DIR, "exp3_ablation_beta2_0p999_seed42.csv")

    if not (os.path.exists(p95) and os.path.exists(p999)):
        print("[SKIP] fig6: missing spike trace csvs")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))

    # (a) Controlled 25x gradient spike recovery (steps 550-900)
    ax = axes[0]
    d95 = pd.read_csv(p95)
    d999 = pd.read_csv(p999)
    # Smooth train loss slightly (rolling 7) for legibility while showing exact val_ppl markers
    v95 = d95.dropna(subset=["val_ppl"])
    v999 = d999.dropna(subset=["val_ppl"])
    ax.plot(v95["step"], v95["val_ppl"], color=COLORS["adamw"], marker="o", markersize=3.2, label=r"$\beta_2 = 0.95$（Llama 3 惯例）")
    ax.plot(v999["step"], v999["val_ppl"], color=COLORS["adam_l2"], linestyle="--", marker="s", markersize=3.0, label=r"$\beta_2 = 0.999$（PyTorch 默认）")
    ax.axvline(600, color=COLORS["ref"], linestyle=":", linewidth=1.3, label="第 600 步注入 25 倍梯度尖峰")
    ax.set_xlabel("迭代步数 $k$（局部窗口 550–900）")
    ax.set_ylabel("验证集困惑度（Val PPL）")
    ax.set_title("(a) 可控梯度尖峰冲击与二阶矩恢复对比")
    ax.set_xlim(550, 900)
    ax.legend(frameon=True, framealpha=0.9, loc="upper right", fontsize=8.0)

    # Inset in open middle-right whitespace showing pure adaptive scaling 1/(sqrt(v_hat)+eps)
    # normalized to step 595 (dividing out lr(k) so cosine decay does not confound the spike shock)
    axins = ax.inset_axes([0.46, 0.36, 0.50, 0.34])
    ad95 = d95["mean_eff_step"] / d95["lr"]
    ad999 = d999["mean_eff_step"] / d999["lr"]
    pre95 = float(ad95[d95["step"] == 595].iloc[0])
    pre999 = float(ad999[d999["step"] == 595].iloc[0])
    axins.plot(d95["step"], ad95 / pre95, color=COLORS["adamw"], linewidth=1.4)
    axins.plot(d999["step"], ad999 / pre999, color=COLORS["adam_l2"], linestyle="--", linewidth=1.4)
    axins.axvline(600, color=COLORS["ref"], linestyle=":", linewidth=1.0)
    axins.set_xlim(585, 850)
    axins.set_title("相对自适应缩放 $(1/\\sqrt{\\hat{v}_k})$", fontsize=7.5, pad=2)
    axins.tick_params(labelsize=7.0)
    axins.grid(True, alpha=0.25)

    # (b) Engineering ablations (grouping + LR schedule + beta2)
    ax = axes[1]
    ab_items = [
        (p_base, "标准 AdamW（2D 分组 + 预热/余弦）", COLORS["adamw"], "-"),
        (p_all, "全参数衰减（含 RMSNorm 与 Embedding）", COLORS["adam_l2"], "--"),
        (p_const, "无预热恒定学习率", COLORS["amber"], "-."),
        (p_b999, r"常规 $\beta_2 = 0.999$（无尖峰）", COLORS["plum"], ":"),
    ]
    for path, lbl, col, ls in ab_items:
        if os.path.exists(path):
            d = pd.read_csv(path)
            d = d[d["step"] >= 200]
            ax.plot(d["step"], d["val_ppl"], color=col, linestyle=ls, label=lbl)
    ax.set_xlabel("迭代步数 $k$")
    ax.set_ylabel("验证集困惑度（Val PPL）")
    ax.set_title("(b) Llama 3 工程策略消融实验（验证困惑度）")
    ax.legend(frameon=True, framealpha=0.9, loc="upper right", fontsize=8.0)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig6_ablations.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("[SAVED]", out)


def build_tables_summary():
    summary = {"table3_exp2": {}, "table4_exp3": {}, "diagnostics": {}}
    runs = load_exp2_runs()
    target_ppl = 100.0  # Clean round threshold achieved by Muon+AdamW, AdamW, and SGD+M across all 3 seeds
    summary["table3_target_ppl"] = target_ppl

    for opt, df in runs.items():
        per_seed = []
        for s, g in df.groupby("seed"):
            g = g.sort_values("step")
            best_ppl = float(g["val_ppl"].min())
            best_step = int(g.loc[g["val_ppl"].idxmin(), "step"])
            final_tr = float(g.iloc[-1]["train_loss"])
            final_ppl = float(g.iloc[-1]["val_ppl"])
            peak_mem = float(g["peak_mem_gb"].max())
            mean_ms = float(g[g["step"] > 0]["step_time_ms"].mean())
            reached = g[g["val_ppl"] <= target_ppl]
            steps_to_tgt = int(reached["step"].iloc[0]) if len(reached) > 0 else -1
            per_seed.append(
                dict(
                    seed=int(s),
                    best_val_ppl=best_ppl,
                    best_step=best_step,
                    final_train_loss=final_tr,
                    final_val_ppl=final_ppl,
                    peak_mem_gb=peak_mem,
                    mean_step_ms=mean_ms,
                    steps_to_target=steps_to_tgt,
                )
            )
        ppls = [x["best_val_ppl"] for x in per_seed]
        bsteps = [x["best_step"] for x in per_seed]
        trs = [x["final_train_loss"] for x in per_seed]
        fppls = [x["final_val_ppl"] for x in per_seed]
        mems = [x["peak_mem_gb"] for x in per_seed]
        mss = [x["mean_step_ms"] for x in per_seed]
        tgts = [x["steps_to_target"] for x in per_seed if x["steps_to_target"] > 0]
        summary["table3_exp2"][opt] = {
            "n_seeds": len(per_seed),
            "best_val_ppl_mean": round(float(np.mean(ppls)), 2),
            "best_val_ppl_std": round(float(np.std(ppls, ddof=1)) if len(ppls) > 1 else 0.0, 2),
            "best_step_mean": round(float(np.mean(bsteps)), 1),
            "final_val_ppl_mean": round(float(np.mean(fppls)), 2),
            "final_train_loss_mean": round(float(np.mean(trs)), 4),
            "final_train_loss_std": round(float(np.std(trs, ddof=1)) if len(trs) > 1 else 0.0, 4),
            "steps_to_target_mean": round(float(np.mean(tgts)), 1) if tgts else None,
            "peak_mem_gb": round(float(np.max(mems)), 2),
            "mean_step_ms": round(float(np.mean(mss)), 1),
            "per_seed": per_seed,
        }

    # Exp 3 ablation summary
    ab_map = {
        "standard_adamw_wd0p1": os.path.join(RESULTS_DIR, "exp2_main_adamw_seed42.csv"),
        "wd_0p0": os.path.join(RESULTS_DIR, "exp3_wd_0p0_seed42.csv"),
        "wd_0p01": os.path.join(RESULTS_DIR, "exp3_wd_0p01_seed42.csv"),
        "wd_0p5": os.path.join(RESULTS_DIR, "exp3_wd_0p5_seed42.csv"),
        "beta2_0p999_normal": os.path.join(RESULTS_DIR, "exp3_ablation_beta2_0p999_seed42.csv"),
        "all_param_decay": os.path.join(RESULTS_DIR, "exp3_ablation_all_decay_seed42.csv"),
        "const_lr": os.path.join(RESULTS_DIR, "exp3_ablation_const_lr_seed42.csv"),
    }
    for name, path in ab_map.items():
        if os.path.exists(path):
            d = pd.read_csv(path).sort_values("step")
            summary["table4_exp3"][name] = {
                "best_val_ppl": round(float(d["val_ppl"].min()), 2),
                "final_val_ppl": round(float(d.iloc[-1]["val_ppl"]), 2),
                "final_train_loss": round(float(d.iloc[-1]["train_loss"]), 4),
                "final_rmsnorm_mean": round(float(d.iloc[-1]["rmsnorm_mean"]), 4),
                "max_linf_decay": round(float(d["linf_global_decay"].max()), 4),
                "final_linf_decay": round(float(d.iloc[-1]["linf_global_decay"]), 4),
            }

    # Spike recovery metrics
    for b2_tag in ("0p95", "0p999"):
        sp = os.path.join(RESULTS_DIR, f"exp3_spike_trace_b2_{b2_tag}_seed42.csv")
        if os.path.exists(sp):
            d = pd.read_csv(sp).sort_values("step")
            pre_ppl = float(d[d["step"] <= 590]["val_ppl"].dropna().iloc[-1])
            post = d[d["step"] > 600].dropna(subset=["val_ppl"])
            peak_post_ppl = float(post["val_ppl"].max()) if len(post) else float("nan")
            rec = post[post["val_ppl"] <= pre_ppl]
            rec_steps = int(rec["step"].iloc[0] - 600) if len(rec) else None
            pre_eff = float(d[d["step"] == 595]["mean_eff_step"].iloc[0])
            eff_at_601 = float(d[d["step"] == 601]["mean_eff_step"].iloc[0])
            eff_at_700 = float(d[d["step"] == 700]["mean_eff_step"].iloc[0])
            summary["table4_exp3"][f"spike_b2_{b2_tag}"] = {
                "pre_spike_val_ppl": round(pre_ppl, 2),
                "post_spike_peak_ppl": round(peak_post_ppl, 2),
                "recovery_steps_to_pre_ppl": rec_steps,
                "eff_step_drop_ratio_601": round(eff_at_601 / pre_eff, 4),
                "eff_step_ratio_700": round(eff_at_700 / pre_eff, 4),
            }

    # Diagnostic summary
    diag_p = os.path.join(RESULTS_DIR, "exp2_diag_adamw_seed42.csv")
    if os.path.exists(diag_p):
        dd = pd.read_csv(diag_p)
        dd_tr = dd[dd["step"] >= 100]
        summary["diagnostics"]["adamw_seed42"] = {
            "max_linf_global_decay": round(float(dd["linf_global_decay"].max()), 4),
            "grad_ratio_mean": round(float(dd_tr["grad_ratio_l1_sqrtd_l2"].mean()), 4),
            "grad_ratio_min": round(float(dd_tr["grad_ratio_l1_sqrtd_l2"].min()), 4),
            "grad_ratio_max": round(float(dd_tr["grad_ratio_l1_sqrtd_l2"].max()), 4),
        }

    out = os.path.join(RESULTS_DIR, "tables_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[SAVED]", out)


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    setup_style()
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    build_tables_summary()


if __name__ == "__main__":
    main()
