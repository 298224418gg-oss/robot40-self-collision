"""Compare MLP1 and MLP3 with the same Fourier encoding and threshold protocol."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch

from evaluate_fnr_mlp import TEST_SETS, evaluate, optimize_validation
from train_fnr_extended import CAPACITY_OUT as OUT, EPOCHS, OUT as MLP3_OUT
from train_fnr_mlp import CAPS, OUT as SCREEN, SEEDS, THREADS
from train_neural import make_model

LEVEL = 2
PRIMARY_CAP = 0.028
MODELS = ("MLP3", "MLP1")


def check_protocol():
    previous = json.loads((MLP3_OUT / "protocol.json").read_text(encoding="utf-8"))
    current = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    if any(current.get(field) != value for field, value in previous.items() if field != "levels"):
        raise ValueError("The two models use different training or evaluation rules")
    if (current["levels"], current["model"], current["primary_validation_cap"]) != ([LEVEL], "MLP1", PRIMARY_CAP):
        raise ValueError("The planned model, encoding level or primary cap changed")
    for seed in SEEDS:
        history = json.loads((OUT / f"mlp1_L{LEVEL}_s{seed}.json").read_text(encoding="utf-8"))["history"]
        if len(history) != EPOCHS or history[-1]["epoch"] != EPOCHS:
            raise ValueError(f"Incomplete training run for seed {seed}")


def plot_primary(summary):
    data = summary[summary.validation_cap == PRIMARY_CAP].set_index(["test_set", "architecture"])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained")
    centers = np.arange(len(TEST_SETS))
    for i, (model, color) in enumerate(zip(MODELS, ("#24668c", "#a65139"))):
        part = data.xs(model, level="architecture").reindex(TEST_SETS)
        for ax, metric in zip(axes, ("fnr", "fpr")):
            ax.errorbar(centers + (i-.5)*.2, part[f"{metric}_mean"], yerr=part[f"{metric}_sd"],
                        color=color, fmt="o", capsize=5, label=model)
    for ax, title in zip(axes, ("Test missed collision rate", "Test false alarm rate")):
        ax.set(ylabel=title, xticks=centers, xticklabels=("Robot40 1M test", "Robot40 2M test"), xlim=(-.45, 1.45))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(axis="y", alpha=.24)
    axes[1].axhline(.03, color="#555555", ls="--", lw=1, label="3% test target")
    axes[0].legend(loc="best")
    axes[1].legend(loc="best")
    fig.suptitle("MLP capacity comparison · L=2 · 100 epochs · 2.8% validation FPR cap")
    fig.savefig(OUT / "mlp_capacity_comparison.png", dpi=185)
    plt.close(fig)


def report(new, audit):
    previous_audit = json.loads((MLP3_OUT / "confirmation_overlap_audit.json").read_text(encoding="utf-8"))
    if audit != previous_audit:
        raise ValueError("The 2M evaluation data differ from the earlier comparison")
    old = pd.read_csv(MLP3_OUT / "all_test_results.csv")
    joined = pd.concat([old[old.level == LEVEL].assign(architecture="MLP3"),
                        new.assign(architecture="MLP1")], ignore_index=True)
    assert len(joined) == 24 and not joined.duplicated(["architecture", "seed", "test_set", "validation_cap"]).any()
    joined.to_csv(OUT / "paired_trials.csv", index=False)
    grouped = joined.groupby(["test_set", "validation_cap", "architecture"])
    summary = grouped.agg(fnr_mean=("fnr", "mean"), fnr_sd=("fnr", "std"),
                          fpr_mean=("fpr", "mean"), fpr_sd=("fpr", "std"),
                          runs_in_budget=("fpr", lambda x: int((x <= .03).sum())),
                          accuracy_mean=("accuracy", "mean"), f1_mean=("f1", "mean")).reset_index()
    summary.to_csv(OUT / "mlp_capacity_summary.csv", index=False)
    plot_primary(summary)

    parameters = {name: sum(p.numel() for p in make_model(name, 6*(1+2*LEVEL)).parameters()) for name in MODELS}
    stats = summary.set_index(["test_set", "validation_cap", "architecture"])
    baseline = pd.read_csv(SCREEN / "all_test_results.csv")
    lines = ["# MLP1 与 MLP3 的同条件对照", "",
             "用同一份 Robot40 1M 训练数据、相同的三个随机种子、相同训练预算和验证集划分。"
             "两种网络都采用 3 层 ReLU 隐藏层、L=2 的傅里叶位置编码和 30 维输入。"
             "验证 A 按 3% 误报约束选择轮次，验证 B 按 2.8% 和 3.0% 两档选择固定阈值，2.8% 是本轮主比较。", "",
             f"MLP3 每层 51 个神经元，参数 {parameters['MLP3']:,} 个。MLP1 每层 176 个，参数 {parameters['MLP1']:,} 个。"
             f"在相同轮数下，MLP1 的参数量约为 MLP3 的 {parameters['MLP1']/parameters['MLP3']:.1f} 倍。", "",
             "| 测试数据 | 验证上限 | 模型 | 平均漏检率 ± 标准差 | 平均误报率 | 误报率 ≤ 3% 的次数 |",
             "|---|---:|---|---:|---:|---:|"]
    for dataset, name in zip(TEST_SETS, ("Robot40 1M", "Robot40 2M")):
        for cap in reversed(CAPS):
            for model in MODELS:
                row = stats.loc[(dataset, cap, model)]
                lines.append(f"| {name} | {cap:.1%} | {model} | {row.fnr_mean:.3%} ± {row.fnr_sd:.3%} | "
                             f"{row.fpr_mean:.3%} | {int(row.runs_in_budget)}/3 |")
    lines += ["", "## 主比较结果", ""]
    for dataset, name in zip(TEST_SETS, ("1M", "2M")):
        narrow, wide = (stats.loc[(dataset, PRIMARY_CAP, m)] for m in MODELS)
        pairs = joined[(joined.test_set == dataset) & (joined.validation_cap == PRIMARY_CAP)]
        paired = pairs.pivot(index="seed", columns="architecture", values="fnr")
        gb = baseline[(baseline.family == "Gradient boosting") & (baseline.test_set == dataset)
                      & (baseline.validation_cap == PRIMARY_CAP)].iloc[0]
        lines.append(f"- {name} 上 MLP1 相对 MLP3 的漏检率变化为 {100*(wide.fnr_mean-narrow.fnr_mean):+.3f} 个百分点，"
                     f"误报率变化为 {100*(wide.fpr_mean-narrow.fpr_mean):+.3f} 个百分点。"
                     f"MLP1 在 {int((paired.MLP1 < paired.MLP3).sum())}/3 个配对种子中漏检更少。"
                     f"沿用此前相同验证上限的梯度提升树结果，漏检率为 {gb.fnr:.3%}，误报率为 {gb.fpr:.3%}。")
    lines += ["", "两份官方测试数据此前用于过项目评估。这里沿用相同数据便于比较，先在验证集锁定轮次与阈值，再评价测试集。"
              "2M 测试文件的 400,000 条输入与 1M 三个划分没有完全重复。", "",
              "[对比图](mlp_capacity_comparison.png) · [结果汇总](mlp_capacity_summary.csv) · [配对种子明细](paired_trials.csv)", ""]
    (OUT / "MLP_CAPACITY_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    check_protocol()
    torch.set_num_threads(THREADS)
    candidates, _, thresholds = optimize_validation(levels=(LEVEL,), out=OUT,
                                                     include_baselines=False, model_name="MLP1")
    table, audit = evaluate(candidates, thresholds, out=OUT)
    assert len(table) == 12
    assert np.allclose(table.fnr, table.fn/(table.fn+table.tp))
    assert np.allclose(table.fpr, table.fp/(table.fp+table.tn))
    report(table, audit)
    print("Verified three new MLP1 runs and compared their 12 evaluations to the matched MLP3 runs.")


if __name__ == "__main__":
    main()
