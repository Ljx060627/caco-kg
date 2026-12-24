"""Generate publication-ready figures and CSV tables from ``results/*.json``.

Run after ``run_experiments.py`` and ``run_offline_rag.py``:
    python scripts/make_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from caco_kg.utils import read_json

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120

METHOD_ZH: dict[str, str] = {
    "bfs": "BFS",
    "mcts": "MCTS",
    "hand_astar": "手工 A*",
    "ga_astar": "GA-A*",
    "ga_astar_pool": "GA-A* 候选池",
    "ga_astar_soft": "GA-A*+软引导",
    "ml_astar_pool": "ML候选池(未校准)",
    "naive_fusion_astar": "朴素软融合",
    "caco_ablation_no_calib": "CaCoKG 去校准",
    "caco_ablation_no_contrastive": "CaCoKG 去对比",
    "caco_ablation_no_factcheck": "CaCoKG 去校验",
    "caco_full": "CaCoKG (本文)",
}

COLORS = {
    "ga_astar": "#64748b",
    "ga_astar_soft": "#f59e0b",
    "naive_fusion_astar": "#ef4444",
    "ml_astar_pool": "#0ea5e9",
    "bfs": "#94a3b8",
    "caco_ablation_no_contrastive": "#a78bfa",
    "caco_ablation_no_calib": "#f97316",
    "caco_full": "#4338ca",
}


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Wrote figure:", path)


def make_kg_figures(res_dir: Path) -> None:
    fig_dir = res_dir / "figures"
    tab_dir = res_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # 1. Main comparison stacked decomposition (Acc + HR + Abstain = 1)
    mc_path = res_dir / "main_comparison.json"
    if mc_path.exists():
        mc = read_json(mc_path)
        main_m = mc["main"]
        ordered = sorted(
            main_m.keys(),
            key=lambda m: (main_m[m]["Acc"], -main_m[m]["AbstainRate"]),
            reverse=True,
        )
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
        y = np.arange(len(ordered))
        acc = np.array([main_m[m]["Acc"] for m in ordered])
        hr = np.array([main_m[m]["HR"] for m in ordered])
        ab = np.array([main_m[m]["AbstainRate"] for m in ordered])
        ax = axes[0]
        ax.barh(y, acc, color="#10b981", label="正确回答 Acc")
        ax.barh(y, hr, left=acc, color="#ef4444", label="幻觉误答 HR")
        ax.barh(y, ab, left=acc + hr, color="#fbbf24", label="拒答 Abstain")
        ax.set_yticks(y, [METHOD_ZH.get(m, m) for m in ordered])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("查询占比")
        ax.set_title("(a) 主压力条件结果分解（Acc / HR / 拒答率之和=1）")
        ax.legend(bbox_to_anchor=(0.5, -0.14), loc="upper center", fontsize=9, ncol=3)
        for i, _m in enumerate(ordered):
            ax.text(
                acc[i] / 2,
                i,
                f"{acc[i] * 100:.1f}%",
                va="center",
                ha="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )

        ax2 = axes[1]
        x = np.arange(len(ordered))
        exts = [main_m[m]["Ext"] for m in ordered]
        ax2.barh(
            y,
            exts,
            color=["#4338ca" if m == "caco_full" else "#94a3b8" for m in ordered],
        )
        ax2.set_yticks(y, [""] * len(ordered))
        ax2.invert_yaxis()
        ax2.set_xlabel("平均扩展/候选评估计数 Ext（两类口径不同，仅作参考）")
        ax2.set_title("(b) 计算开销计数（候选池类含固定池内评估，非纯树扩展）")
        for i, v in enumerate(exts):
            ax2.text(v + max(exts) * 0.01, i, f"{v:.1f}", va="center", fontsize=8.5)
        _save(fig, fig_dir / "fig1_main_stacked.png")

        # CSV main comparison
        with open(
            tab_dir / "main_comparison.csv", "w", newline="", encoding="utf-8-sig"
        ) as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "method",
                    "condition",
                    "Acc",
                    "Acc_std",
                    "HR",
                    "HR_std",
                    "AbstainRate",
                    "SelectiveAcc",
                    "Ext",
                    "Ext_std",
                    "Redundancy",
                    "b_star",
                    "AvgQueryMs",
                ]
            )
            for cond in ("clean", "link_noise", "main"):
                for m in main_m:
                    d = mc[cond][m]
                    w.writerow(
                        [
                            m,
                            cond,
                            d.get("Acc"),
                            d.get("Acc_std"),
                            d.get("HR"),
                            d.get("HR_std"),
                            d.get("AbstainRate"),
                            d.get("SelectiveAcc"),
                            d.get("Ext"),
                            d.get("Ext_std"),
                            d.get("Redundancy"),
                            d.get("b_star"),
                            d.get("AvgQueryMs"),
                        ]
                    )

        # Per-pattern heatmap for main condition (T1..T8 Acc)
        bp = mc.get("by_pattern_main") or {}
        if bp:
            pids = sorted(bp.keys())
            keep_m = [
                "bfs",
                "ga_astar",
                "naive_fusion_astar",
                "ml_astar_pool",
                "caco_ablation_no_contrastive",
                "caco_full",
            ]
            keep_m = [m for m in keep_m if m in bp[pids[0]]]
            mat = np.array([[bp[p][m]["Acc"] for p in pids] for m in keep_m])
            fig, ax = plt.subplots(figsize=(9.5, 4.0))
            im = ax.imshow(mat, cmap="YlGnBu", vmin=0.5, vmax=1.0, aspect="auto")
            ax.set_xticks(range(len(pids)), pids)
            ax.set_yticks(range(len(keep_m)), [METHOD_ZH[m] for m in keep_m])
            for i in range(len(keep_m)):
                for j in range(len(pids)):
                    ax.text(
                        j,
                        i,
                        f"{mat[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if mat[i, j] >= 0.84 else "#0f172a",
                    )
            ax.set_title("主压力条件下各关系模式准确率 Acc 热力图")
            fig.colorbar(im, ax=ax, label="Acc")
            _save(fig, fig_dir / "fig1b_pattern_heatmap.png")

    # 2. Ablation
    ab_path = res_dir / "ablation.json"
    if ab_path.exists():
        ab = read_json(ab_path)["main"]
        keys = [
            k
            for k in (
                "caco_full",
                "caco_ablation_no_calib",
                "caco_ablation_no_contrastive",
                "caco_ablation_no_factcheck",
            )
            if k in ab
        ]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        x = np.arange(len(keys))
        w = 0.35
        x_labels = ["完整方法", "去校准", "去对比编码", "去事实校验"][: len(keys)]
        ax = axes[0]
        accs = [ab[k]["Acc"] for k in keys]
        accs_s = [ab[k].get("Acc_std", 0.0) for k in keys]
        ax.bar(x - w / 2, accs, w, yerr=accs_s, capsize=4, label="Acc", color="#4338ca")
        abs_r = [ab[k]["AbstainRate"] for k in keys]
        ax.bar(x + w / 2, abs_r, w, label="拒答率", color="#f59e0b")
        ax.set_xticks(x, x_labels)
        ax.set_ylim(0, 1.28)
        ax.set_ylabel("比例")
        ax.set_title("(a) 消融准确率与拒答率")
        ax.legend(loc="upper right", ncol=2, fontsize=9)
        for i, v in enumerate(accs):
            ax.text(
                i - w / 2,
                v + accs_s[i] + 0.015,
                f"{v:.3f}",
                ha="center",
                fontsize=8.5,
                color="#1e1b4b",
            )

        ax2 = axes[1]
        hrs = [ab[k]["HR"] for k in keys]
        hrs_s = [ab[k].get("HR_std", 0.0) for k in keys]
        ax2.bar(x, hrs, width=0.5, yerr=hrs_s, capsize=4, color="#ef4444")
        ax2.set_xticks(x, x_labels)
        ax2.set_ylim(0, max(max(hrs) + max(hrs_s), 0.02) * 1.28)
        ax2.set_ylabel("幻觉率 HR（越低越好）")
        ax2.set_title("(b) 消融幻觉率（去对比编码使 HR 放大约 21 倍）")
        for i, v in enumerate(hrs):
            ax2.text(
                i,
                v + hrs_s[i] + max(max(hrs), 0.02) * 0.04,
                f"{v * 100:.2f}%",
                ha="center",
                fontsize=9,
            )
        _save(fig, fig_dir / "fig2_ablation.png")

        with open(tab_dir / "ablation.csv", "w", newline="", encoding="utf-8-sig") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(
                [
                    "variant",
                    "Acc",
                    "Acc_std",
                    "HR",
                    "AbstainRate",
                    "Coverage",
                    "SelectiveAcc",
                    "Ext",
                ]
            )
            for k in keys:
                d = ab[k]
                wcsv.writerow(
                    [
                        k,
                        d.get("Acc"),
                        d.get("Acc_std"),
                        d.get("HR"),
                        d.get("AbstainRate"),
                        d.get("Coverage"),
                        d.get("SelectiveAcc"),
                        d.get("Ext"),
                    ]
                )

    # 3. Hallucination curve
    hc_path = res_dir / "hallucination_curve.json"
    if hc_path.exists():
        hc = read_json(hc_path)
        xs = sorted(float(k) for k in hc.keys())
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        for m in (
            "ga_astar",
            "ga_astar_soft",
            "naive_fusion_astar",
            "caco_ablation_no_calib",
            "caco_full",
        ):
            if m not in hc[str(xs[0])]:
                continue
            ys = np.array([hc[str(float(x))][m]["Acc"] for x in xs])
            sds = np.array([hc[str(float(x))][m].get("Acc_std", 0.0) for x in xs])
            col = COLORS.get(m, "#333")
            axes[0].plot(
                xs,
                ys,
                marker="o",
                label=METHOD_ZH[m],
                color=col,
                linewidth=2.2 if m == "caco_full" else 1.6,
            )
            axes[0].fill_between(
                xs,
                np.clip(ys - sds, 0, 1),
                np.clip(ys + sds, 0, 1),
                color=col,
                alpha=0.12,
            )

            yh = np.array([hc[str(float(x))][m]["HR"] for x in xs])
            axes[1].plot(
                xs,
                yh,
                marker="s",
                label=METHOD_ZH[m],
                color=col,
                linewidth=2.2 if m == "caco_full" else 1.6,
            )
        axes[0].set_xlabel("大模型模拟幻觉率 p_hall（链接噪声固定 0.2）")
        axes[0].set_ylabel("答案准确率 Acc")
        axes[0].set_ylim(0.4, 1.03)
        axes[0].set_title("(a) 准确率随幻觉注入率变化")
        axes[0].legend(fontsize=8.5)
        axes[0].grid(alpha=0.25)

        axes[1].set_xlabel("大模型模拟幻觉率 p_hall（链接噪声固定 0.2）")
        axes[1].set_ylabel("幻觉误答率 HR")
        axes[1].set_title("(b) 幻觉误答率随幻觉注入率变化")
        axes[1].legend(fontsize=8.5)
        axes[1].grid(alpha=0.25)
        _save(fig, fig_dir / "fig3_hallucination_curve.png")

    # 4. Link noise curve
    ln_path = res_dir / "link_noise_curve.json"
    if ln_path.exists():
        ln = read_json(ln_path)
        xs = sorted(float(k) for k in ln.keys())
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        for m in (
            "bfs",
            "ga_astar",
            "ml_astar_pool",
            "caco_ablation_no_contrastive",
            "caco_full",
        ):
            if m not in ln[str(xs[0])]:
                continue
            ys = [ln[str(float(x))][m]["Acc"] for x in xs]
            ye = [ln[str(float(x))][m]["Ext"] for x in xs]
            col = COLORS.get(m, "#64748b")
            axes[0].plot(
                xs,
                ys,
                marker="o",
                label=METHOD_ZH[m],
                color=col,
                linewidth=2.2 if m == "caco_full" else 1.6,
            )
            axes[1].plot(
                xs,
                ye,
                marker="s",
                label=METHOD_ZH[m],
                color=col,
                linewidth=2.2 if m == "caco_full" else 1.6,
            )
        axes[0].set_xlabel("实体链接噪声率")
        axes[0].set_ylabel("Acc")
        axes[0].set_title("(a) 桥实体错链/丢失下准确率变化")
        axes[0].legend(fontsize=8.5)
        axes[0].grid(alpha=0.25)
        axes[1].set_xlabel("实体链接噪声率")
        axes[1].set_ylabel("平均扩展/评估节点数 Ext")
        axes[1].set_title("(b) 桥实体错链/丢失下搜索开销变化")
        axes[1].grid(alpha=0.25)
        _save(fig, fig_dir / "fig4_link_noise_curve.png")

    # 5. Few-shot calibration ECE + search transfer (Report 4 mechanism transplanted)
    fs_det = res_dir / "fewshot_details.json"
    if fs_det.exists():
        d = read_json(fs_det)["details"]
        ks = sorted(d.keys(), key=int)
        kvals = [int(k) for k in ks]
        strats = ["none", "support_bn", "sample_cov", "shrink", "caco_full"]
        s_zh = {
            "none": "源分布直接迁移 (none)",
            "support_bn": "朴素支持集 BN",
            "sample_cov": "小样本全协方差白化",
            "shrink": "收缩 FMC+DAR (无温度)",
            "caco_full": "交叉验证门控校准 (本文)",
        }
        cols = {
            "none": "#64748b",
            "support_bn": "#ef4444",
            "sample_cov": "#f59e0b",
            "shrink": "#0ea5e9",
            "caco_full": "#4338ca",
        }
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
        for st in strats:
            ece = [d[k][st]["ECE_mean"] for k in ks]
            ece_s = [d[k][st]["ECE_std"] for k in ks]
            sacc = [d[k][st]["SearchAcc_mean"] for k in ks]
            axes[0].errorbar(
                kvals,
                ece,
                yerr=ece_s,
                marker="o",
                capsize=3,
                label=s_zh[st],
                color=cols[st],
                linewidth=2.2 if st == "caco_full" else 1.6,
            )
            axes[1].plot(
                kvals,
                sacc,
                marker="s",
                label=s_zh[st],
                color=cols[st],
                linewidth=2.2 if st == "caco_full" else 1.6,
            )
        axes[0].set_xlabel("每类支持集样本数 K-shot")
        axes[0].set_ylabel("测试过渡特征校准误差 ECE ↓")
        axes[0].set_title("(a) 目标关系模式 T9/T10 概率校准误差（3 种子均值±标准差）")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.25)

        axes[1].set_xlabel("每类支持集样本数 K-shot")
        axes[1].set_ylabel("目标域搜索准确率 Acc ↑")
        axes[1].set_title("(b) 校准适配器用于目标域多跳搜索的准确率")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)
        _save(fig, fig_dir / "fig5_fewshot_calibration.png")

    # 6. Budget curve
    bg_path = res_dir / "budget_curve.json"
    if bg_path.exists():
        bg = read_json(bg_path)
        xs = sorted(int(k) for k in bg.keys())
        fig, ax = plt.subplots(figsize=(7.4, 4.3))
        for m in ("ga_astar", "ga_astar_pool", "caco_full"):
            ys = [bg[str(x)][m]["Acc"] for x in xs]
            is_pool = m == "ga_astar_pool"
            lbl = METHOD_ZH[m] + ("（数值与 GA-A* 重合）" if is_pool else "")
            ax.plot(
                xs,
                ys,
                marker="s" if is_pool else "o",
                linestyle="--" if is_pool else "-",
                markerfacecolor="none" if is_pool else COLORS.get(m, "#555"),
                label=lbl,
                color=COLORS.get(m, "#555")
                if m == "caco_full"
                else ("#d97706" if is_pool else "#64748b"),
                linewidth=2.2 if m == "caco_full" else 1.8,
            )
        ax.set_ylim(0.85, 1.005)
        ax.set_xlabel("最大搜索扩展预算 max_expansions")
        ax.set_ylabel("Acc")
        ax.set_title("不同搜索预算下的准确率（主压力条件；GA-A* 与候选池对照数值重合）")
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(alpha=0.25)
        _save(fig, fig_dir / "fig6_budget_curve.png")


def make_offline_rag_figures(res_dir: Path) -> None:
    """Plot low-resource RAG results produced by the offline simulator benchmark."""
    fig_dir = res_dir / "figures"
    tab_dir = res_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    rag_p = res_dir / "offline_rag_results.json"
    if not rag_p.exists():
        return
    rag = read_json(rag_p)
    ov = rag.get("overall", {})
    order = [m for m in ("B0", "B1", "B3", "M1", "M2", "M3") if m in ov]
    labels_map = {
        "B0": "B0 闭卷",
        "B1": "B1 单语基础RAG",
        "B3": "B3 冻结双语",
        "M1": "M1 对比编码",
        "M2": "M2 +重排过滤",
        "M3": "M3 +校验修正",
    }
    labels = [labels_map[m] for m in order]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(order))
    w = 0.34
    f1s = [ov[m]["F1"] for m in order]
    ems = [ov[m]["EM"] for m in order]
    bars1 = axes[0].bar(x - w / 2, f1s, w, label="F1", color="#4338ca")
    axes[0].bar(x + w / 2, ems, w, label="EM", color="#93c5fd")
    axes[0].set_xticks(x, labels, fontsize=8.5)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("F1 / EM")
    axes[0].set_title("(a) 低资源问答总体 F1 与 EM（中/泰/越/阿合并）")
    axes[0].legend()
    for b in bars1:
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.01,
            f"{b.get_height():.3f}",
            ha="center",
            fontsize=8,
        )

    hrs = [ov[m]["HR"] for m in order]
    abs_r = [ov[m]["AbstainRate"] for m in order]
    b2 = axes[1].bar(x - w / 2, hrs, w, label="事实误答率 HR", color="#ef4444")
    axes[1].bar(x + w / 2, abs_r, w, label="拒答率 Abstain", color="#fbbf24")
    axes[1].set_xticks(x, labels, fontsize=8.5)
    axes[1].set_ylim(0, max(0.6, max(hrs + abs_r, default=0.2) * 1.25))
    axes[1].set_ylabel("比例")
    axes[1].set_title("(b) 事实误答率与拒答率权衡（联合报告防刷指标）")
    axes[1].legend()
    for b in b2:
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.005,
            f"{b.get_height() * 100:.1f}%",
            ha="center",
            fontsize=8.5,
        )
    fig.suptitle("离线受控模拟生成下 XQuAD 低资源 RAG 结果（零外部 API）", fontsize=11)
    _save(fig, fig_dir / "fig7_offline_rag.png")

    retr = rag.get("retrieval_overall", {})
    r_order = [m for m in ("B1", "B3", "M1", "M2") if m in retr]
    if r_order:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
        rx = np.arange(len(r_order))
        axes[0].bar(
            rx - w / 2,
            [retr[m]["P_hit@5"] for m in r_order],
            w,
            label="平行英文证据 P_hit@5",
            color="#10b981",
        )
        axes[0].bar(
            rx + w / 2,
            [retr[m]["HitRate@5"] for m in r_order],
            w,
            label="整体 HitRate@5",
            color="#4338ca",
        )
        axes[0].set_xticks(rx, [labels_map[m] for m in r_order], fontsize=8.5)
        axes[0].set_ylim(0, 1.05)
        axes[0].set_ylabel("命中率")
        axes[0].set_title("(a) 真实检索跨语言平行证据命中与总体命中")
        axes[0].legend(fontsize=8.5)
        axes[1].bar(
            rx,
            [retr[m]["Noise@5"] for m in r_order],
            width=0.5,
            color="#f59e0b",
            label="Noise@5（越低越好）",
        )
        axes[1].set_xticks(rx, [labels_map[m] for m in r_order], fontsize=8.5)
        axes[1].set_ylabel("前 5 篇中非金标段落占比")
        axes[1].set_title("(b) 前 5 证据噪声占比")
        axes[1].legend(fontsize=8.5)
        for i, m in enumerate(r_order):
            axes[1].text(
                i,
                retr[m]["Noise@5"] + 0.01,
                f"{retr[m]['Noise@5']:.3f}",
                ha="center",
                fontsize=8.5,
            )
        _save(fig, fig_dir / "fig7b_rag_retrieval.png")

        with open(
            tab_dir / "offline_rag_retrieval.csv", "w", newline="", encoding="utf-8-sig"
        ) as f:
            wc = csv.writer(f)
            wc.writerow(
                [
                    "system",
                    "HitRate@5",
                    "Recall@5_set",
                    "Recall@20_set",
                    "MRR@10",
                    "P_hit@5",
                    "Noise@5",
                ]
            )
            for m in r_order:
                d = retr[m]
                wc.writerow(
                    [
                        m,
                        d.get("HitRate@5"),
                        d.get("Recall@5_set"),
                        d.get("Recall@20_set"),
                        d.get("MRR@10"),
                        d.get("P_hit@5"),
                        d.get("Noise@5"),
                    ]
                )

    by_lang = rag.get("by_language", {})
    langs = list(by_lang.keys())
    if langs:
        fig, ax = plt.subplots(figsize=(10.5, 4.4))
        lx = np.arange(len(langs))
        width = 0.12
        palette = ["#64748b", "#ef4444", "#f59e0b", "#0ea5e9", "#10b981", "#4338ca"]
        for idx, m in enumerate(order):
            vals = [by_lang[lang][m]["F1"] for lang in langs]
            ax.bar(
                lx + (idx - (len(order) - 1) / 2) * width,
                vals,
                width,
                label=labels_map[m],
                color=palette[idx % len(palette)],
            )
        ax.set_xticks(
            lx, ["中文 ZH", "泰语 TH", "越南语 VI", "阿拉伯语 AR"][: len(langs)]
        )
        ax.set_ylabel("答案 F1")
        ax.set_title("各语言问答 F1 对比（离线受控模拟生成）")
        ax.legend(fontsize=8, ncol=3)
        ax.grid(axis="y", alpha=0.25)
        _save(fig, fig_dir / "fig7c_rag_by_language.png")

    with open(
        tab_dir / "offline_rag_summary.csv", "w", newline="", encoding="utf-8-sig"
    ) as f:
        wcsv = csv.writer(f)
        cols = [
            "n",
            "F1",
            "EM",
            "HR",
            "AbstainRate",
            "SelectiveF1",
            "Recall@5",
            "MRR@10",
            "P_hit@5",
            "Noise@5",
            "RevisionTriggerRate",
            "RevisedBetterCount",
            "OverCorrectedWorseCount",
        ]
        wcsv.writerow(["scope", "system"] + cols)
        for m in order:
            d = ov[m]
            wcsv.writerow(["overall", m] + [d.get(c) for c in cols])
            for lang in langs:
                ld = by_lang[lang][m]
                wcsv.writerow([lang, m] + [ld.get(c) for c in cols])


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    res_dir = repo / "results"
    make_kg_figures(res_dir)
    make_offline_rag_figures(res_dir)


if __name__ == "__main__":
    main()
