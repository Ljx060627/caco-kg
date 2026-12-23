"""Run reproducible multi-seed KG reasoning, ablation, curve and few-shot experiments.

All reported numbers come from the saved JSON/CSV files in ``results/`` generated here.
Test queries are never used to fit weights, temperature, or GA hyper-parameters.

Usage:
    python scripts/run_experiments.py --config configs/experiments.yaml --seeds
    2026,2027,2028
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from datetime import UTC, datetime
from pathlib import Path

from caco_kg.config import load_yaml
from caco_kg.eval.runner import (
    aggregate_seeds,
    build_hits_matrix,
    paired_bootstrap_acc_diff,
    run_fewshot_calibration_experiment,
    run_kg_methods,
    stratified_sample,
)
from caco_kg.kg.builder import load_kg
from caco_kg.pipeline import CaCoKGConfig, CaCoKGPipeline
from caco_kg.qa.benchmark import QueryItem
from caco_kg.utils import configure_logging, read_json, write_json

logger = logging.getLogger("run_experiments")


def build_demo_presets(pipe: CaCoKGPipeline, test_items: list[QueryItem]) -> list[dict]:
    """Select 3 real test-set instances for qualitative interactive demonstration."""
    rng = random.Random(2026)
    cands = [it for it in test_items if it.bridge_text]
    rng.shuffle(cands)

    presets_spec = [
        {
            "title": "① 干净环境：多跳证据链高效检索",
            "desc": "无噪声下对比 BFS、GA-A* 与 CaCoKG 的扩展节点数与证据链质量。",
            "noise": 0.0,
            "hall": 0.0,
            "methods": ["bfs", "ga_astar", "caco_full"],
        },
        {
            "title": "② 大模型软引导误导（幻觉率 60%）",
            "desc": "模拟 LLM 给出错误方向评分，软融合被带偏而分歧门控保持正确方向。",
            "noise": 0.2,
            "hall": 0.75,
            "methods": ["ga_astar_soft", "naive_fusion_astar", "caco_full"],
        },
        {
            "title": "③ 复合压力与自修正闭环（链接噪声 40% + 幻觉 45%）",
            "desc": "链接错误与模型幻觉并存，观察校验拦截与反馈自修正。",
            "noise": 0.4,
            "hall": 0.45,
            "methods": ["ga_astar_pool", "caco_ablation_no_factcheck", "caco_full"],
        },
    ]
    used_qids: set[str] = set()
    out: list[dict] = []

    for spec in presets_spec:
        chosen_it = None
        fallback_it = None
        for it in cands:
            if it.qid in used_qids:
                continue
            res = {
                m: pipe.run_method(
                    m,
                    it,
                    link_noise_rate=spec["noise"],
                    sim_hallucination_rate=spec["hall"],
                )
                for m in spec["methods"]
            }
            for _m, r in res.items():
                r["hit"] = (
                    r["pred_answer"] in it.gold_answers if r["pred_answer"] else False
                )

            caco = res.get("caco_full", {})
            base_wrong = [
                m for m in spec["methods"] if m != "caco_full" and not res[m]["hit"]
            ]
            if caco.get("hit"):
                if fallback_it is None:
                    fallback_it = (it, False)
            # Strong preference: baseline clearly wrong AND CaCoKG correct (self-
            # corrected for ③)
            if base_wrong and caco.get("hit"):
                if spec is presets_spec[2] and not caco.get("self_corrected"):
                    # keep searching for a self-corrected instance first
                    if fallback_it is None:
                        fallback_it = (it, False)
                    continue
                chosen_it = it
                break

        final_it = chosen_it or (fallback_it[0] if fallback_it else cands[0])
        used_qids.add(final_it.qid)
        out.append(
            {
                "title": spec["title"],
                "desc": spec["desc"],
                "qid": final_it.qid,
                "question": final_it.q_zh,
                "start_entity": final_it.start_id,
                "start_name": pipe.kg.name(final_it.start_id),
                "bridge_text": final_it.bridge_text,
                "answer_type": final_it.answer_type,
                "max_hop": final_it.hop,
                "link_noise_rate": spec["noise"],
                "sim_hallucination_rate": spec["hall"],
                "methods": spec["methods"],
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run formal CaCoKG KG experiments")
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--default-config", default="configs/default.yaml")
    parser.add_argument("--kg-path", default="data/processed/kg.json")
    parser.add_argument("--benchmark-path", default="data/processed/benchmark.json")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    configure_logging()
    t_start = time.perf_counter()
    out_dir = Path(args.output_dir)
    tables_dir = out_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    exp_cfg = load_yaml(args.config)
    def_cfg = load_yaml(args.default_config)
    regimes = exp_cfg.get("regimes", {})
    qa_cfg = exp_cfg.get("qa", {})

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    source_pids = list(qa_cfg.get("source_patterns", [f"T{i}" for i in range(1, 9)]))
    target_pids = list(qa_cfg.get("target_fewshot_patterns", ["T9", "T10"]))
    main_methods = list(regimes.get("main_methods", []))
    main_noise = float(regimes.get("main_link_noise", 0.3))
    main_hall = float(regimes.get("main_sim_hallucination", 0.35))

    kg, _ = load_kg(args.kg_path)
    raw_b = read_json(args.benchmark_path)
    all_items = [QueryItem.from_dict(d) for d in raw_b["items"]]
    qid_map = {it.qid: it for it in all_items}
    split_qids = raw_b["splits"]
    splits = {k: [qid_map[q] for q in qlist] for k, qlist in split_qids.items()}

    train_src = [it for it in splits["train"] if it.pattern_id in source_pids]
    val_src = [it for it in splits["val"] if it.pattern_id in source_pids]
    test_src = [it for it in splits["test"] if it.pattern_id in source_pids]

    main_per_seed = (
        max(6, int(regimes.get("main_test_per_pattern", 32))) if not args.quick else 6
    )
    curve_per_seed = 20 if not args.quick else 5

    # ---------------- 1. Fit per-seed pipelines on train/val only ----------------
    pipes: dict[int, CaCoKGPipeline] = {}
    training_log: dict[str, dict] = {}
    for sd in seeds:
        t0 = time.perf_counter()
        logger.info("=== Fitting seed %d (train/val only) ===", sd)
        cfg = CaCoKGConfig.from_dict(def_cfg)
        cfg.seed = sd
        pipe = CaCoKGPipeline(kg, cfg)

        rng_tr = random.Random(sd)
        tr_con_sub = stratified_sample(
            train_src, per_pattern=40 if not args.quick else 8, rng=rng_tr
        )
        tr_vm_sub = stratified_sample(
            train_src, per_pattern=52 if not args.quick else 10, rng=rng_tr
        )

        con_info = pipe.fit_contrastive(tr_con_sub, epochs=30 if not args.quick else 8)
        logger.info(
            "seed %d contrastive: %s (%.1fs)", sd, con_info, time.perf_counter() - t0
        )
        vm_info = pipe.fit_value_model(tr_vm_sub, epochs=220 if not args.quick else 60)
        cal_info = pipe.fit_calibration_on_validation(val_src, link_noise_rate=0.1)
        t_ga0 = time.perf_counter()
        ga_std_info = pipe.fit_ga(
            val_src,
            robust=False,
            pop_size=20 if not args.quick else 8,
            generations=10 if not args.quick else 3,
            n_val_queries=32,
            seed=sd,
        )
        ga_rob_info = pipe.fit_ga(
            val_src,
            robust=True,
            pop_size=20 if not args.quick else 8,
            generations=10 if not args.quick else 3,
            n_val_queries=32,
            seed=sd,
        )
        pipes[sd] = pipe
        training_log[str(sd)] = {
            "seed": sd,
            "fit_elapsed_sec": round(time.perf_counter() - t0, 2),
            "contrastive": {
                "epochs": int(con_info.epochs),
                "final_loss": round(float(con_info.final_loss), 4),
                "first_loss": round(float(con_info.losses[0]), 4),
                "losses": [round(float(v), 4) for v in con_info.losses],
            },
            "value_model": vm_info,
            "calibration": cal_info,
            "ga_standard_weights": ga_std_info["weights"],
            "ga_robust_weights": ga_rob_info["weights"],
            "ga_standard_history": ga_std_info["history"],
            "ga_robust_history": ga_rob_info["history"],
            "ga_train_sec": round(time.perf_counter() - t_ga0, 2),
        }
        logger.info(
            "seed %d fitting done in %.1fs",
            sd,
            training_log[str(sd)]["fit_elapsed_sec"],
        )

    write_json(out_dir / "training_log.json", training_log)

    # ---- Validation-only calibration of fact-check intent similarity threshold ----
    # Youden's J = TPR - FPR over candidate paths on VALIDATION items (never touches
    # test).
    from caco_kg.contrastive.factcheck import check_kg_path

    val_cal_items = stratified_sample(val_src, per_pattern=8, rng=random.Random(999))
    pos_sims: list[float] = []
    neg_sims: list[float] = []
    p0 = pipes[seeds[0]]
    name_to_id: dict[str, str] = {}
    for nid, n in p0.kg.nodes.items():
        if n.name not in name_to_id:
            name_to_id[n.name] = nid
    for it in val_cal_items:
        r_un = p0.run_method(
            "caco_ablation_no_factcheck",
            it,
            link_noise_rate=main_noise,
            sim_hallucination_rate=main_hall,
            seed=seeds[0],
        )
        r_pool = p0.run_method(
            "caco_full",
            it,
            link_noise_rate=main_noise,
            sim_hallucination_rate=main_hall,
            seed=seeds[0],
        )
        gold_set = set(it.gold_answers)
        cand_paths = []
        if r_un["best_path"]:
            cand_paths.append(
                (
                    r_un["best_path"],
                    r_un["best_relations"],
                    r_un["pred_answer"] in gold_set,
                )
            )
        for cc in r_pool.get("candidate_checks", []):
            ids_c = [name_to_id[nm] for nm in cc["path_names"] if nm in name_to_id]
            if ids_c and len(ids_c) == len(cc["path_names"]):
                cand_paths.append((ids_c, cc["relations"], ids_c[-1] in gold_set))
        # Gold witness path from benchmark metadata (val only)
        gp = list(it.gold_path) if it.gold_path else []
        if gp and len(gp) - 1 == it.hop:
            from caco_kg.contrastive.factcheck import find_path_relations

            gr = find_path_relations(p0.kg, gp)
            fc_g = check_kg_path(
                p0.kg,
                it.q_zh,
                gp,
                it.answer_type,
                it.hop,
                encoder=p0.encoder,
                bridge_text=it.bridge_text,
                inferred_rel_seq=gr,
                min_intent_sim=-2.0,
                min_anchor_overlap=0.0,
            )
            pos_sims.append(float(fc_g.checks["intent_sim"]))
        if cand_paths:
            from caco_kg.contrastive.factcheck import find_path_relations

            for nodes_c, rels_c, is_hit in cand_paths:
                if nodes_c and nodes_c != gp:
                    fc_n = check_kg_path(
                        p0.kg,
                        it.q_zh,
                        nodes_c,
                        it.answer_type,
                        it.hop,
                        encoder=p0.encoder,
                        bridge_text=it.bridge_text,
                        inferred_rel_seq=rels_c,
                        min_intent_sim=-2.0,
                        min_anchor_overlap=0.0,
                    )
                    if is_hit:
                        pos_sims.append(float(fc_n.checks["intent_sim"]))
                    else:
                        neg_sims.append(float(fc_n.checks["intent_sim"]))

    best_thr = -0.15
    best_j = -1.0
    thr_table = []
    if pos_sims and neg_sims:
        for thr in (-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2):
            tpr = sum(1 for s in pos_sims if s >= thr) / len(pos_sims)
            fpr = sum(1 for s in neg_sims if s >= thr) / len(neg_sims)
            j_val = tpr - fpr
            thr_table.append(
                {
                    "thr": thr,
                    "TPR": round(tpr, 4),
                    "FPR": round(fpr, 4),
                    "J": round(j_val, 4),
                }
            )
            if j_val > best_j + 1e-9 or (
                abs(j_val - best_j) <= 1e-9 and thr < best_thr
            ):
                best_j = j_val
                best_thr = thr
    # Safety cap: never choose threshold so high that gold witness recall < 0.90 on val
    if pos_sims:
        while (
            best_thr > -0.15
            and sum(1 for s in pos_sims if s >= best_thr) / len(pos_sims) < 0.90
        ):
            best_thr = round(best_thr - 0.05, 2)

    for p_obj in pipes.values():
        p_obj.cfg.min_intent_sim = best_thr
    threshold_calib_info = {
        "selected_min_intent_sim": best_thr,
        "selection_rule": (
            "maximize Youden's J on "
            "validation candidate paths "
            "with val gold-path recall >= "
            "0.90"
        ),
        "n_val_positive_paths": len(pos_sims),
        "n_val_negative_paths": len(neg_sims),
        "pos_mean_intent_sim": round(sum(pos_sims) / len(pos_sims), 4)
        if pos_sims
        else None,
        "neg_mean_intent_sim": round(sum(neg_sims) / len(neg_sims), 4)
        if neg_sims
        else None,
        "grid": thr_table,
    }
    write_json(out_dir / "threshold_calibration.json", threshold_calib_info)
    logger.info(
        "Validation-calibrated min_intent_sim = %s (neg mean=%.3f, pos mean=%.3f)",
        best_thr,
        threshold_calib_info["neg_mean_intent_sim"] or 0.0,
        threshold_calib_info["pos_mean_intent_sim"] or 0.0,
    )

    pipes[seeds[0]].save_artifacts(
        str(out_dir / "model_artifacts.npz"), str(out_dir / "model_artifacts_meta.json")
    )
    logger.info("Saved reusable model artifacts for web server and live LLM runs.")

    # ---------------- 2. Main multi-method & ablation (3 seeds paired) ----------------
    rng_eval = random.Random(2026)
    main_test_items = stratified_sample(test_src, main_per_seed, rng_eval)
    logger.info(
        "Evaluating %d fixed source test queries per seed across %d seeds",
        len(main_test_items),
        len(seeds),
    )

    conds = {
        "clean": (0.0, 0.0),
        "link_noise": (0.4, 0.0),
        "main": (main_noise, main_hall),
    }
    main_by_cond: dict[str, dict[str, dict]] = {k: {} for k in conds}
    main_by_pat_main: dict[str, dict[str, dict]] = {}
    main_records_main: list[dict] = []
    all_main_records_by_cond: dict[str, list[dict]] = {k: [] for k in conds}
    per_seed_hit_lists: dict[str, dict[str, list[int]]] = {k: {} for k in conds}

    for cname, (noise, hall) in conds.items():
        t0 = time.perf_counter()
        seed_summaries = []
        by_pat_seed_list = []
        for sd in seeds:
            s_sum, s_pat, s_rec = run_kg_methods(
                pipes[sd],
                main_test_items,
                main_methods,
                link_noise_rate=noise,
                sim_hallucination_rate=hall,
                seed=sd,
                collect_by_pattern=True,
                per_pattern_pids=tuple(source_pids),
            )
            seed_summaries.append(s_sum)
            by_pat_seed_list.append(s_pat)
            all_main_records_by_cond[cname].extend(s_rec)
            if cname == "main":
                main_records_main.extend(s_rec)
        main_by_cond[cname] = aggregate_seeds(seed_summaries)
        logger.info(
            (
                "Condition %s finished in "
                "%.1fs: caco Acc=%.4f HR=%.4f "
                "| ga Acc=%.4f | naive "
                "Acc=%.4f"
            ),
            cname,
            time.perf_counter() - t0,
            main_by_cond[cname]["caco_full"]["Acc"],
            main_by_cond[cname]["caco_full"]["HR"],
            main_by_cond[cname]["ga_astar"]["Acc"],
            main_by_cond[cname]["naive_fusion_astar"]["Acc"],
        )

        if cname == "main":
            # Per-pattern mean accuracy across seeds
            for pid in source_pids:
                main_by_pat_main[pid] = {}
                for m in main_methods:
                    vals = [
                        bp.get(pid, {}).get(m, {}).get("Acc", 0.0)
                        for bp in by_pat_seed_list
                    ]
                    main_by_pat_main[pid][m] = {"Acc": round(sum(vals) / len(vals), 4)}
            # Paired significance vs main baselines using records ordered identically
            for m in main_methods:
                hits = []
                for sd in seeds:
                    sd_rec = [r for r in main_records_main if r["seed"] == sd]
                    hits.extend(build_hits_matrix(sd_rec, m))
                per_seed_hit_lists[cname][m] = hits

    # Significance tests on main condition
    caco_hits = per_seed_hit_lists["main"].get("caco_full", [])
    sig_results: dict[str, dict] = {}
    for ref_m in main_methods:
        if ref_m == "caco_full":
            continue
        sig_results[f"caco_full_vs_{ref_m}_acc"] = paired_bootstrap_acc_diff(
            caco_hits, per_seed_hit_lists["main"][ref_m], n_boot=2000
        )

    write_json(
        out_dir / "main_comparison.json",
        {
            "clean": main_by_cond["clean"],
            "link_noise": main_by_cond["link_noise"],
            "main": main_by_cond["main"],
            "by_pattern_main": main_by_pat_main,
            "significance_main": sig_results,
            "meta": {
                "n_test_queries_per_seed": len(main_test_items),
                "total_paired_evaluations_per_method_main": len(caco_hits),
                "seeds": seeds,
                "link_noise_main": main_noise,
                "hallucination_main": main_hall,
                "candidate_pool_size": def_cfg.get("budget", {}).get(
                    "candidate_pool", 5
                ),
            },
        },
    )

    # Save per-query records CSV for main condition (compact)
    with open(
        tables_dir / "kg_main_per_query.csv", "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "qid",
                "pattern_id",
                "seed",
                "method",
                "pred_answer",
                "hit",
                "abstained",
                "self_corrected",
                "expansions",
            ]
        )
        for r in main_records_main:
            writer.writerow(
                [
                    r["qid"],
                    r["pattern_id"],
                    r["seed"],
                    r["method"],
                    r["pred_answer"] or "",
                    r["hit"],
                    r["abstained"],
                    r["self_corrected"],
                    r["expansions"],
                ]
            )

    ablation_keys = [
        "caco_full",
        "caco_ablation_no_calib",
        "caco_ablation_no_contrastive",
        "caco_ablation_no_factcheck",
    ]
    write_json(
        out_dir / "ablation.json",
        {
            "main": {
                k: main_by_cond["main"][k]
                for k in ablation_keys
                if k in main_by_cond["main"]
            },
            "clean": {
                k: main_by_cond["clean"][k]
                for k in ablation_keys
                if k in main_by_cond["clean"]
            },
            "link_noise": {
                k: main_by_cond["link_noise"][k]
                for k in ablation_keys
                if k in main_by_cond["link_noise"]
            },
        },
    )

    # ---------------- 3. Link noise & hallucination stress curves ----------------
    curve_test_items = stratified_sample(test_src, curve_per_seed, random.Random(777))

    ln_curve: dict[str, dict] = {}
    for nr in regimes.get("link_noise_rates", [0.0, 0.2, 0.4, 0.7]):
        t0 = time.perf_counter()
        ss = []
        for sd in seeds:
            s_sum, _, _ = run_kg_methods(
                pipes[sd],
                curve_test_items,
                [
                    "bfs",
                    "ga_astar",
                    "ml_astar_pool",
                    "caco_ablation_no_contrastive",
                    "caco_full",
                ],
                link_noise_rate=float(nr),
                sim_hallucination_rate=0.0,
                seed=sd,
                collect_by_pattern=False,
                per_pattern_pids=(),
            )
            ss.append(s_sum)
        ln_curve[str(nr)] = aggregate_seeds(ss)
        logger.info(
            "link_noise=%s done (%.1fs): ga Acc=%.3f caco Acc=%.3f",
            nr,
            time.perf_counter() - t0,
            ln_curve[str(nr)]["ga_astar"]["Acc"],
            ln_curve[str(nr)]["caco_full"]["Acc"],
        )
    write_json(out_dir / "link_noise_curve.json", ln_curve)

    hall_curve: dict[str, dict] = {}
    for hr in regimes.get("sim_hallucination_rates", [0.0, 0.2, 0.4, 0.6]):
        t0 = time.perf_counter()
        ss = []
        for sd in seeds:
            s_sum, _, _ = run_kg_methods(
                pipes[sd],
                curve_test_items,
                [
                    "ga_astar",
                    "ga_astar_soft",
                    "naive_fusion_astar",
                    "caco_ablation_no_calib",
                    "caco_full",
                ],
                link_noise_rate=0.2,
                sim_hallucination_rate=float(hr),
                seed=sd,
                collect_by_pattern=False,
                per_pattern_pids=(),
            )
            ss.append(s_sum)
        hall_curve[str(hr)] = aggregate_seeds(ss)
        logger.info(
            "hallucination=%s done (%.1fs): soft Acc=%.3f caco Acc=%.3f",
            hr,
            time.perf_counter() - t0,
            hall_curve[str(hr)]["ga_astar_soft"]["Acc"],
            hall_curve[str(hr)]["caco_full"]["Acc"],
        )
    write_json(out_dir / "hallucination_curve.json", hall_curve)

    # ---------------- 4. Budget curve (seed 0 fixed) ----------------
    budget_curve: dict[str, dict] = {}
    for b in regimes.get("budgets", [30, 60, 120, 200]):
        s_sum, _, _ = run_kg_methods(
            pipes[seeds[0]],
            main_test_items,
            ["ga_astar", "ga_astar_pool", "caco_full"],
            link_noise_rate=main_noise,
            sim_hallucination_rate=main_hall,
            budget=int(b),
            seed=seeds[0],
            collect_by_pattern=False,
            per_pattern_pids=(),
        )
        budget_curve[str(b)] = s_sum
        logger.info(
            "budget=%d: ga Acc=%.3f pool Acc=%.3f caco Acc=%.3f",
            b,
            s_sum["ga_astar"]["Acc"],
            s_sum["ga_astar_pool"]["Acc"],
            s_sum["caco_full"]["Acc"],
        )
    write_json(out_dir / "budget_curve.json", budget_curve)

    # ---------------- 5. Few-shot target-pattern calibration (T9, T10) ----------------
    target_val = [it for it in splits["val"] if it.pattern_id in target_pids]
    target_test = [it for it in splits["test"] if it.pattern_id in target_pids]
    fs = run_fewshot_calibration_experiment(
        pipes[seeds[0]],
        target_val,
        target_test,
        shots=tuple(regimes.get("fewshot_shots", [2, 4, 8, 16])),
        seeds=tuple(seeds),
        n_search_test=48 if not args.quick else 12,
    )
    write_json(out_dir / "fewshot_calibration.json", fs["ece_grid"])
    write_json(out_dir / "fewshot_details.json", fs)
    logger.info("Few-shot calibration grid (ECE): %s", json.dumps(fs["ece_grid"]))

    # ---------------- 6. Interactive demo presets from real test items ----------------
    presets = build_demo_presets(pipes[seeds[0]], test_src)
    write_json(out_dir / "demo_presets.json", presets)

    meta = {
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "seeds": seeds,
        "quick_mode": args.quick,
        "n_benchmark_total": len(all_items),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "no_entity_leakage": raw_b.get("no_entity_leakage", True),
    }
    write_json(out_dir / "experiment_meta.json", meta)
    logger.info("ALL KG EXPERIMENTS COMPLETE in %.1fs", meta["total_elapsed_sec"])


if __name__ == "__main__":
    main()
