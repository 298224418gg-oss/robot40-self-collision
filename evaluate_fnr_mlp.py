"""Lock the validation choices, then evaluate both official test sets."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from data_utils import encoding, read_split
from run_threshold_study import choose_threshold, load_mlp, metrics, read_official, write_json
from train_classical import build
from train_fnr_mlp import CAPS, LEVELS, OUT, SEEDS, THREADS, predict_logits, validation_indices
from train_neural import make_model

TEST_SETS = ("Robot40 1M test", "Robot40 2M test, deduplicated")
BASELINES = ("Previous MLP3 raw", "Previous MLP3 PE", "Gradient boosting")


def optimize_validation(*, levels=LEVELS, out=OUT, include_baselines=True, model_name="MLP3"):
    val_x, val_y = read_official("val", 100_000)
    a, b = validation_indices(val_y)
    assert len(np.intersect1d(a, b)) == 0
    selection_rows, candidates = [], []
    for level in levels:
        for seed in SEEDS:
            key = f"{model_name.lower()}_L{level}_s{seed}"
            record = json.loads((out / f"{key}.json").read_text(encoding="utf-8"))
            fields = ("level", "seed", "best_epoch", "validation_a_fn_at_cap", "elapsed_seconds")
            selection_rows.append({field: record[field] for field in fields})
            model = make_model(model_name, 6*(1+2*level))
            model.load_state_dict(torch.load(out / f"{key}.pt", map_location="cpu", weights_only=True))

            def predict(x, model=model, level=level):
                logits = predict_logits(model, torch.from_numpy(encoding(x, level)))
                return expit(logits.astype(np.float64))

            candidates.append({"name": key, "family": f"Optimized {model_name}", "level": level,
                               "seed": seed, "predict": predict})
    detail = pd.DataFrame(selection_rows)
    detail["validation_a_fnr"] = detail.validation_a_fn_at_cap / np.count_nonzero(val_y[a] == 1)
    detail.to_csv(out / "validation_a_model_selection.csv", index=False)
    mean_fnr = detail.groupby("level").validation_a_fnr.mean()
    selected_l = int(mean_fnr.idxmin())
    if include_baselines:
        candidates.extend(baseline_candidates())
    calibration_rows, thresholds = [], {}
    for candidate in candidates:
        score = candidate["predict"](val_x[b])
        name = candidate["name"]
        thresholds[name] = {}
        for cap in CAPS:
            threshold = choose_threshold(val_y[b], score, cap=cap)
            observed = metrics(val_y[b], score, threshold)
            assert observed["fpr"] <= cap
            thresholds[name][str(cap)] = threshold
            calibration_rows.append({"name": name, "cap": cap, "threshold": threshold, **observed})
    pd.DataFrame(calibration_rows).to_csv(out / "validation_b_thresholds.csv", index=False)
    write_json(out / "locked_selection.json", {"selected_level": selected_l, "thresholds": thresholds,
               "validation_a_rows": len(a), "validation_b_rows": len(b),
               "validation_a_mean_fnr": {str(k): float(v) for k, v in mean_fnr.items()}})
    print(f"Locked L={selected_l} and {len(calibration_rows)} validation-B threshold settings.", flush=True)
    return candidates, selected_l, thresholds


def baseline_candidates():
    candidates = []
    for name, level in zip(BASELINES[:2], (0, 3)):
        predict, _ = load_mlp(level)
        candidates.append({"name": name, "family": name, "level": level, "seed": 42, "predict": predict})
    train_x, train_y = read_official("train", 700_000)
    gb = build("GB", gb_iter=1000, gb_leaves=127)
    with threadpool_limits(limits=8):
        gb.fit(train_x, train_y)

    def predict_gb(x):
        with threadpool_limits(limits=8):
            return gb.predict_proba(x)[:, int(np.flatnonzero(gb.classes_ == 1)[0])]

    candidates.append({"name": BASELINES[2], "family": BASELINES[2], "level": 0,
                       "seed": 42, "predict": predict_gb})
    return candidates


def joint_hash(x):
    # Hash the six model inputs, independent of their collision labels.
    return pd.util.hash_pandas_object(pd.DataFrame(x + np.float32(0.0)), index=False).to_numpy()


def confirmation_dataset(x_1m, *, out=OUT):
    x_2m, y_2m = read_split("robot40_2M", "test")
    if x_2m.shape != (400_000, 6) or not np.isfinite(x_2m).all() or not np.isin(y_2m, [0, 1]).all():
        raise ValueError("Unexpected Robot40 2M test inputs")
    y_2m = y_2m.astype(np.int8)
    hashes = joint_hash(x_2m)
    all_1m = [joint_hash(x_1m)]
    for split, count in (("train", 700_000), ("val", 100_000)):
        x, _ = read_official(split, count)
        all_1m.append(joint_hash(x))
    overlap = np.isin(hashes, np.concatenate(all_1m))
    _, unique_indices = np.unique(hashes, return_index=True)
    unique = np.zeros(len(hashes), dtype=bool)
    unique[unique_indices] = True
    keep = unique & ~overlap
    if min(np.count_nonzero(y_2m[keep] == label) for label in (0, 1)) < 1000:
        raise ValueError("Too few distinct examples after the exact-overlap check")
    audit = {"input_rows": len(hashes), "exact_overlap_with_1m": int(overlap.sum()),
             "within_2m_repeats_outside_1m": int(np.sum(~unique & ~overlap)),
             "kept_rows": int(keep.sum()), "kept_positive": int(y_2m[keep].sum())}
    write_json(out / "confirmation_overlap_audit.json", audit)
    print("Confirmation-set audit:", audit, flush=True)
    return x_2m[keep], y_2m[keep], audit


def evaluate(candidates, thresholds, *, out=OUT):
    test_x, test_y = read_official("test", 200_000)
    confirm_x, confirm_y, audit = confirmation_dataset(test_x, out=out)
    rows = []
    for dataset, x, labels in zip(TEST_SETS, (test_x, confirm_x), (test_y, confirm_y)):
        for c in candidates:
            score = c["predict"](x)
            for cap in CAPS:
                threshold = thresholds[c["name"]][str(cap)]
                row = {k: c[k] for k in ("name", "family", "level", "seed")}
                rows.append({**row, "test_set": dataset, "validation_cap": cap, "threshold": threshold,
                             **metrics(labels, score, threshold)})
        print("Evaluated frozen thresholds on", dataset, flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == len(candidates) * len(TEST_SETS) * len(CAPS)
    assert not table.duplicated(["name", "test_set", "validation_cap"]).any()
    table.to_csv(out / "all_test_results.csv", index=False)
    return table, audit


def report(table, audit, selected_l):
    mlp = table[table.family == "Optimized MLP3"]
    summary = mlp.groupby(["test_set", "validation_cap", "level"]).agg(
        fnr_mean=("fnr", "mean"), fnr_sd=("fnr", "std"), fpr_mean=("fpr", "mean"),
        fpr_sd=("fpr", "std"), runs_in_budget=("fpr", lambda x: int((x <= 0.03).sum())),
        accuracy_mean=("accuracy", "mean"), f1_mean=("f1", "mean")).reset_index()
    assert len(summary) == 16
    summary.to_csv(OUT / "mlp_level_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for dataset, label in zip(TEST_SETS, ("1M official test", "2M duplicate-filtered test")):
        rows = summary[(summary.test_set == dataset) & (summary.validation_cap == .03)]
        for ax, metric, title in zip(axes, ("fnr", "fpr"), ("Test missed collision rate", "Test false alarm rate")):
            ax.errorbar(rows.level, rows[f"{metric}_mean"], yerr=rows[f"{metric}_sd"],
                        marker="o", capsize=3, label=label)
            ax.set(xlabel="Fourier encoding levels (L)", ylabel=title, xticks=LEVELS)
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.axvline(selected_l, color="#777777", alpha=.5, ls=":")
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    axes[1].axhline(.03, color="#333333", alpha=.8, ls="--", label="3% test reference")
    axes[1].legend(fontsize=8)
    fig.suptitle("MLP3 with thresholds selected at 3% validation FPR · three seeds")
    fig.savefig(OUT / "encoding_level_at_3pct.png", dpi=180)
    plt.close(fig)

    lines = ["# MLP3 漏检率优化实验", "",
             "使用 Robot40 1M 的 70 万训练样本。固定 MLP3 结构，分别对 L=0、1、2、3 跑 3 个随机种子，每组 50 轮。原有 10 万验证样本分成 5 万选模型和 5 万选阈值。", "",
             f"在验证 A 的 3% 误报约束下，按三个种子的平均漏检率选出 **L={selected_l}**。验证 B 独立选择每个模型的阈值，3% 为主分析，2.8% 为预先保留余量的对照。", "",
             "## 3% 验证误报上限下的测试结果", "",
             "| L | 1M 测试 FNR（均值 ± 标准差） | 1M 测试 FPR | 2M 测试 FNR（均值 ± 标准差） | 2M 测试 FPR |",
             "|---:|---:|---:|---:|---:|"]
    primary = summary[summary.validation_cap == .03].set_index(["test_set", "level"])
    for level in LEVELS:
        v, w = (primary.loc[(dataset, level)] for dataset in TEST_SETS)
        lines.append(f"| {level} | {v.fnr_mean:.3%} ± {v.fnr_sd:.3%} | {v.fpr_mean:.3%} | "
                     f"{w.fnr_mean:.3%} ± {w.fnr_sd:.3%} | {w.fpr_mean:.3%} |")
    lines += ["", "## 验证集预留误报余量的效果", "",
              "| 测试集 | 验证上限 | 所选 MLP3 平均 FNR | 平均 FPR | 测试 FPR ≤ 3% 的种子数 | 梯度提升树 FNR | 梯度提升树 FPR |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for dataset in TEST_SETS:
        for cap in CAPS:
            row = summary[(summary.test_set == dataset) & (summary.level == selected_l) & (summary.validation_cap == cap)].iloc[0]
            gb = table[(table.test_set == dataset) & (table.family == BASELINES[2]) & (table.validation_cap == cap)].iloc[0]
            lines.append(f"| {dataset} | {cap:.1%} | {row.fnr_mean:.3%} | {row.fpr_mean:.3%} | "
                         f"{row.runs_in_budget}/3 | {gb.fnr:.3%} | {gb.fpr:.3%} |")
    first, second = TEST_SETS
    old_and_new = table[(table.test_set == first) & (table.validation_cap == .03)]
    old_pe = old_and_new[old_and_new.family == BASELINES[1]].iloc[0]
    winner = primary.loc[(first, selected_l)]
    raw = primary.loc[(first, 0)]
    extra = summary[(summary.test_set == second) & (summary.level == selected_l)].set_index("validation_cap")
    lines += ["", "## 与原方案对照", "",
              f"- 对同样只训练 50 轮的 MLP3，所选 L 相比 L=0 的 1M 平均测试漏检率变化为 "
              f"{100*(winner.fnr_mean - raw.fnr_mean):+.3f} 个百分点。",
              f"- 此前训练 100 轮的编码 MLP3 在同一个验证 B 上重新定阈值，1M 测试漏检率为 {old_pe.fnr:.3%}，"
              f"实际误报率为 {old_pe.fpr:.3%}。所选的 50 轮 MLP3 平均测试漏检率为 {winner.fnr_mean:.3%}，"
              f"误报率为 {winner.fpr_mean:.3%}。两阶段训练轮数不同。",
              f"- 在 2M 测试文件上，所选 L 预留误报余量后，平均漏检率变化 "
              f"{100*(extra.loc[.028, 'fnr_mean'] - extra.loc[.03, 'fnr_mean']):+.3f} 个百分点，"
              f"同时测试误报率不超过 3% 的次数从 {extra.loc[.03, 'runs_in_budget']:.0f}/3 到 {extra.loc[.028, 'runs_in_budget']:.0f}/3。"]
    lines += ["", f"Robot40 2M 的官方测试文件保留了 {audit['kept_rows']:,} 行。按六个模型输入检查与 Robot40 1M 三个划分的完全重复，并去掉文件内部重复。2M 测试文件曾用于其他模型的数据规模实验，本次将其用于跨数据文件核对。两套测试数据均用于评价已经固定的阈值。", "",
              "[全部测试结果及原 MLP3 对照](all_test_results.csv) · [分层数汇总](mlp_level_summary.csv) · [性能图](encoding_level_at_3pct.png)", ""]
    (OUT / "OPTIMIZATION_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    torch.set_num_threads(THREADS)
    candidates, selected_l, thresholds = optimize_validation()
    table, audit = evaluate(candidates, thresholds)
    report(table, audit, selected_l)
    print("Verified and wrote 60 threshold evaluations.")


if __name__ == "__main__":
    main()
