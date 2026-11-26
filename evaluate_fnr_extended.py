"""Compare L=2 and L=3 on matched 50- and 100-epoch training budgets."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch

from evaluate_fnr_mlp import TEST_SETS, evaluate, optimize_validation
from train_fnr_extended import EPOCHS, LEVELS, OUT
from train_fnr_mlp import OUT as SCREEN, THREADS


def match_old_protocol():
    previous = json.loads((SCREEN / "protocol.json").read_text(encoding="utf-8"))
    current = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    fields = set(previous) | set(current)
    if any(previous.get(key) != current.get(key) for key in fields - {"levels", "epochs"}):
        raise ValueError("The previous and current studies use different validation or training rules")


def plot_summary(summary):
    primary = summary[summary.validation_cap == .03]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), layout="constrained")
    for dataset, style in zip(TEST_SETS, ("-", "--")):
        for level, color in zip(LEVELS, ("#266693", "#ae533a")):
            rows = primary[(primary.test_set == dataset) & (primary.level == level)]
            short_name = "1M" if dataset == TEST_SETS[0] else "2M"
            for ax, metric in zip(axes, ("fnr", "fpr")):
                ax.errorbar(rows.epoch_budget, rows[f"{metric}_mean"],
                            yerr=rows[f"{metric}_sd"], color=color, ls=style,
                            capsize=4, marker="o", label=f"L={level} · {short_name}")
    for ax, label in zip(axes, ("Test missed collision rate", "Test false alarm rate")):
        ax.set(xlabel="Training epoch budget", ylabel=label, xticks=[50, 100], xlim=(43, 107))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=8)
    axes[1].axhline(.03, color="#555555", ls=":", label="3% test reference")
    axes[1].legend(fontsize=8)
    fig.suptitle("Matched MLP3 comparison under a 3% validation FPR cap · three seeds")
    fig.savefig(OUT / "mlp3_50_vs_100.png", dpi=185)
    plt.close(fig)


def report(new, chosen, audit):
    previous_audit = json.loads((SCREEN / "confirmation_overlap_audit.json").read_text(encoding="utf-8"))
    if audit != previous_audit:
        raise ValueError("The 2M evaluation data differ from the previous study")
    prior = pd.read_csv(SCREEN / "all_test_results.csv")
    fifty = prior[(prior.family == "Optimized MLP3") & prior.level.isin(LEVELS)]
    joined = pd.concat([fifty.assign(epoch_budget=50), new.assign(epoch_budget=EPOCHS)], ignore_index=True)
    assert len(joined) == 48 and not joined.duplicated(["name", "test_set", "validation_cap", "epoch_budget"]).any()
    joined.to_csv(OUT / "mlp3_50_vs_100_trials.csv", index=False)
    summary = joined.groupby(["test_set", "validation_cap", "epoch_budget", "level"]).agg(
        fnr_mean=("fnr", "mean"), fnr_sd=("fnr", "std"), fpr_mean=("fpr", "mean"),
        fpr_sd=("fpr", "std"), accuracy_mean=("accuracy", "mean"), f1_mean=("f1", "mean"),
        runs_in_budget=("fpr", lambda x: int((x <= .03).sum()))).reset_index()
    summary.to_csv(OUT / "mlp3_50_vs_100_summary.csv", index=False)
    plot_summary(summary)

    current = summary[summary.epoch_budget == EPOCHS].set_index(["test_set", "validation_cap", "level"])
    validation = pd.read_csv(OUT / "validation_a_model_selection.csv")
    means = validation.groupby("level").validation_a_fnr.mean()
    text = ["# MLP3 的 100 轮对照优化", "",
            "固定 MLP3、训练数据、优化器、批大小和验证集划分。L=2 和 L=3 分别用种子 42、43、44 训练 100 轮。"
            "验证 A 按同一误报约束选轮次和编码级数，验证 B 按预先确定的 3% 和 2.8% 上限选阈值。此后才评价测试集。", "",
            f"验证 A 选出 **L={chosen}**。3% 误报约束下，L=2 与 L=3 的三种子平均漏检率分别为 {means.loc[2]:.3%} 和 {means.loc[3]:.3%}。", "",
            "## 同为 100 轮时的测试结果", "",
            "| 测试文件 | 验证 FPR 上限 | L | 测试 FNR（均值 ± 标准差） | 测试 FPR 均值 | FPR 不超过 3% |",
            "|---|---:|---:|---:|---:|---:|"]
    for dataset, short_name in zip(TEST_SETS, ("Robot40 1M", "Robot40 2M")):
        for cap in (.03, .028):
            for level in LEVELS:
                row = current.loc[(dataset, cap, level)]
                text.append(f"| {short_name} | {cap:.1%} | {level} | {row.fnr_mean:.3%} ± {row.fnr_sd:.3%} | "
                            f"{row.fpr_mean:.3%} | {int(row.runs_in_budget)}/3 |")
    text += ["", "## 结论与原方案比较", ""]
    for dataset, short_name in zip(TEST_SETS, ("1M", "2M")):
        l2, l3 = (current.loc[(dataset, .03, level)] for level in LEVELS)
        selection = new[(new.test_set == dataset) & (new.validation_cap == .03)]
        paired = selection.pivot(index="seed", columns="level", values="fnr")
        text.append(f"- {short_name} 上同为 100 轮且按 3% 验证上限选阈值时，L=2 的平均漏检率比 L=3 变化 "
                    f"{100*(l2.fnr_mean-l3.fnr_mean):+.3f} 个百分点。L=2 在 {int((paired[2]<paired[3]).sum())}/3 个配对种子中漏检更少。")
    first = TEST_SETS[0]
    best = current.loc[(first, .03, chosen)]
    short_run = summary[(summary.test_set == first) & (summary.validation_cap == .03)
                        & (summary.level == chosen) & (summary.epoch_budget == 50)].iloc[0]
    gb = prior[(prior.test_set == first) & (prior.validation_cap == .03) & (prior.family == "Gradient boosting")].iloc[0]
    previous_pe = prior[(prior.test_set == first) & (prior.validation_cap == .03)
                        & (prior.family == "Previous MLP3 PE")].iloc[0]
    text += [f"- 按同一选择规则，L={chosen} 在 1M 上从 50 轮延长到 100 轮，平均漏检率从 {short_run.fnr_mean:.3%} 变为 {best.fnr_mean:.3%}，平均误报率从 {short_run.fpr_mean:.3%} 变为 {best.fpr_mean:.3%}。",
             f"- 此前单次训练的编码 MLP3，在同一验证 B 上重选阈值后的 1M 测试漏检率为 {previous_pe.fnr:.3%}、误报率为 {previous_pe.fpr:.3%}。未编码梯度提升树分别为 {gb.fnr:.3%} 和 {gb.fpr:.3%}。两条基线沿用上轮在相同测试数据和选阈规则下的实测值。", "",
             f"2M 测试文件有 {audit['kept_rows']:,} 条，按六个关节输入核对与 1M 的三份划分没有完全重复。这两个官方测试文件此前已经用于其他实验，本轮评估规则在读取它们之前锁定。", "",
             "[训练预算对比图](mlp3_50_vs_100.png) · [每个种子的结果](mlp3_50_vs_100_trials.csv) · [汇总表](mlp3_50_vs_100_summary.csv)", ""]
    (OUT / "EXTENDED_OPTIMIZATION.md").write_text("\n".join(text), encoding="utf-8")


def main():
    match_old_protocol()
    torch.set_num_threads(THREADS)
    for level in LEVELS:
        for seed in (42, 43, 44):
            path = OUT / f"mlp3_L{level}_s{seed}.json"
            history = json.loads(path.read_text(encoding="utf-8"))["history"]
            if len(history) != EPOCHS or history[-1]["epoch"] != EPOCHS:
                raise ValueError(f"Incomplete training run {path.name}")
    candidates, chosen, thresholds = optimize_validation(levels=LEVELS, out=OUT, include_baselines=False)
    results, audit = evaluate(candidates, thresholds, out=OUT)
    assert len(results) == 24
    assert np.allclose(results.fnr, results.fn/(results.fn+results.tp))
    assert np.allclose(results.fpr, results.fp/(results.fp+results.tn))
    report(results, chosen, audit)
    print("Verified six paired training runs and 24 frozen-threshold evaluations.")


if __name__ == "__main__":
    main()
