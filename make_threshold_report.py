"""Build the figures and tables for the Robot40 threshold study."""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from run_threshold_study import DATASET, MODEL_IDS, NAMES, OUT, RESULTS, metrics, read_official

COLORS = {"mlp3_raw": "#275984", "mlp3_pe": "#a3482c", "gb_raw": "#317455"}
RULE_NAMES = {"default": "默认", "validation_selected": "验证集所选"}
MODEL_NAMES = {"mlp3_raw": "MLP3 原始输入", "mlp3_pe": "MLP3 位置编码", "gb_raw": "梯度提升树原始输入"}


def plot_validation_curve(scores, validation, cap):
    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    for name in MODEL_IDS:
        color = COLORS[name]
        fpr, recall, _ = roc_curve(scores["labels"], scores[name])
        ax.plot(fpr, 1 - recall, lw=2, color=color, label=NAMES[name])
        rows = validation[validation.model_id == name].set_index("rule")
        default = rows.loc["default"]
        selected = rows.loc["validation_selected"]
        ax.scatter(default.fpr, default.fnr, marker="x", s=67, color=color, zorder=4)
        ax.scatter(selected.fpr, selected.fnr, marker="o", s=59,
                   facecolors="white", edgecolors=color, linewidths=2, zorder=5)
    ax.axvline(cap, color="#444444", linestyle="--", lw=1.1, label=f"{cap:.0%} validation FPR cap")
    ax.plot([], [], marker="x", color="#444444", ls="", label="Default threshold")
    ax.plot([], [], marker="o", mfc="white", color="#444444", ls="", label="Selected threshold")
    ax.set(xlabel="False positive rate", ylabel="False negative rate",
           title="Robot40 1M validation trade-off near the false positive limit", xlim=(0, .09), ylim=(0, .21))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    ax.grid(alpha=.22)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(OUT / "fig03_validation_fpr_fnr.png", dpi=190)
    plt.close(fig)


def plot_baseline(baseline):
    shown = baseline.set_index("model").loc[["MLP1", "MLP3", "MLP12", "GB"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    y = np.arange(len(shown))
    for ax, raw, pe, label in ((axes[0], "local_raw_accuracy", "local_pe_accuracy", "Test accuracy"),
                               (axes[1], "local_raw_fnr", "local_pe_fnr", "Test false negative rate")):
        a, b = shown[raw], shown[pe]
        ax.hlines(y, a, b, color="#aabac5", lw=2)
        ax.scatter(a, y, s=75, color="#275984", label="Raw input", zorder=3)
        ax.scatter(b, y, s=75, marker="D", color="#a3482c", label="Positional encoding", zorder=3)
        ax.set(xlabel=label, yticks=y, yticklabels=["MLP1", "MLP3", "MLP12", "Gradient boosting"])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(axis="x", alpha=.22)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.17), ncol=2, frameon=False)
    fig.suptitle("Positional encoding at the default decision threshold")
    fig.savefig(OUT / "fig02_baseline_accuracy_fnr.png", dpi=190)
    plt.close(fig)


def plot_error_projection(scores, selected):
    x, y = read_official("test", 200_000)
    if not np.array_equal(y, scores["labels"]):
        raise ValueError("Test score order differs from the dataset")
    positive = y == 1
    q2_edges = np.linspace(-2*np.pi, 0, 13)
    q3_edges = np.linspace(-np.pi, np.pi, 13)

    def counts(mask):
        return np.histogram2d(x[mask, 1], x[mask, 2], bins=(q2_edges, q3_edges))[0]

    total = counts(positive)
    if total.sum() != positive.sum():
        raise ValueError("Joint-angle bin bounds exclude test collisions")
    misses = {name: counts(positive & (scores[name] < selected[name]))
              for name in ("mlp3_raw", "mlp3_pe")}
    rows = []
    for i in range(len(q2_edges)-1):
        for j in range(len(q3_edges)-1):
            n = int(total[i, j])
            row = {"q2_left": q2_edges[i], "q2_right": q2_edges[i+1],
                   "q3_left": q3_edges[j], "q3_right": q3_edges[j+1], "collision_samples": n}
            for name, values in misses.items():
                row[f"{name}_fn"] = int(values[i, j])
                row[f"{name}_fnr"] = values[i, j] / n if n else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "q2_q3_test_miss_bins.csv", index=False)
    rates = {name: np.divide(values, total, out=np.full_like(total, np.nan), where=total > 0)
             for name, values in misses.items()}
    ceiling = max(np.nanmax(rate) for rate in rates.values())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    amount = axes[0].pcolormesh(q2_edges, q3_edges, total.T, cmap="Blues")
    fig.colorbar(amount, ax=axes[0], label="Collision samples")
    axes[0].set_title("Support per bin")
    for ax, (name, rate) in zip(axes[1:], rates.items()):
        image = ax.pcolormesh(q2_edges, q3_edges, rate.T, cmap="magma", vmin=0, vmax=ceiling)
        ax.set_title(NAMES[name])
    fig.colorbar(image, ax=axes[1:], format=PercentFormatter(1), label="False negative rate")
    for ax in axes:
        ax.set_xlabel("Joint 2 (rad)")
    axes[0].set_ylabel("Joint 3 (rad)")
    fig.suptitle("Test-set projection of labeled collisions and misses at selected thresholds")
    fig.savefig(OUT / "fig04_q2_q3_misses.png", dpi=190)
    plt.close(fig)


def write_summary(test, validation, locked, baseline):
    cap = locked["validation_fpr_cap"]
    rows = ["# 位置编码与判定阈值对机器人自碰撞检测的影响", "",
            "使用官方 Robot40 1M 数据，训练集 70 万条、验证集 10 万条、测试集 20 万条，各划分碰撞率均为 50%。正类为碰撞。项目使用探索性数据分析与二分类。", "",
            "复用先前训练的两组 MLP3 权重。梯度提升树按先前参数在官方训练集重新拟合。两组 MLP3 对照 L=0 和 L=3。", "",
            f"默认阈值为 0.5。新阈值在验证集上从所有不同的碰撞分数中搜索，选择 FPR 不超过 {cap:.0%} 且漏检数最少的点。并列时优先选误报少者，再取较高的阈值。阈值记录写入文件后再计算测试指标。", "",
            "## 13 种配置的基线对照", "",
            f"在之前使用的默认判定规则下，13 种配置中有 {(baseline.local_pe_accuracy > baseline.local_raw_accuracy).sum()} 种加入编码后准确率提高，{(baseline.local_pe_fnr < baseline.local_raw_fnr).sum()} 种漏检率下降。完整结果见 [表 2](table02_baseline_13_models.csv)。", "",
            "## 表 3 阈值对照测试结果", "",
            "| 模型 | 规则 | 阈值 | 验证 FPR | 测试 FPR | 测试 FNR | 测试漏检数 | 测试 Accuracy | 测试 F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    combined = test.merge(validation[["model_id", "rule", "fpr"]], on=["model_id", "rule"],
                          suffixes=("", "_val"), validate="one_to_one")
    for r in combined.itertuples():
        rows.append(f"| {MODEL_NAMES[r.model_id]} | {RULE_NAMES[r.rule]} | {r.threshold:.6f} | "
                    f"{r.fpr_val:.3%} | {r.fpr:.3%} | {r.fnr:.3%} | {r.fn:,} | {r.accuracy:.3%} | {r.f1:.3%} |")
    chosen = combined[combined.rule == "validation_selected"].set_index("model_id")
    raw, pe = chosen.loc["mlp3_raw"], chosen.loc["mlp3_pe"]
    baseline_raw = combined[(combined.model_id == "mlp3_raw") & (combined.rule == "default")].iloc[0]
    baseline_pe = combined[(combined.model_id == "mlp3_pe") & (combined.rule == "default")].iloc[0]
    gb = chosen.loc["gb_raw"]
    gb_default = combined[(combined.model_id == "gb_raw") & (combined.rule == "default")].iloc[0]
    over_cap = [MODEL_NAMES[name] for name, row in chosen.iterrows() if row.fpr > cap]
    cap_note = ("测试集超过预算的配置包括" + "、".join(over_cap) + "。" if over_cap
                else "三个所选阈值在测试集上的实际误报率均在预算以内。")
    rows += ["", "## 结果解读", "",
             f"- 默认阈值下，MLP3 加位置编码后准确率从 {baseline_raw.accuracy:.2%} 变为 {baseline_pe.accuracy:.2%}，漏检率从 {baseline_raw.fnr:.2%} 变为 {baseline_pe.fnr:.2%}。",
             f"- 两个 MLP3 版本在同一个验证集误报上限下选阈值。编码版测试漏检率相对原始版变化 {100*(pe.fnr-raw.fnr):+.3f} 个百分点，漏检数变化 {int(pe.fn-raw.fn):+,}。对应的测试误报率分别为 {pe.fpr:.3%} 和 {raw.fpr:.3%}。",
             f"- 梯度提升树在该规则下的测试漏检率从 {gb_default.fnr:.3%} 降到 {gb.fnr:.3%}，少漏检 {int(gb_default.fn - gb.fn):,} 条。测试误报率从 {gb_default.fpr:.3%} 升到 {gb.fpr:.3%}。",
             f"- 此处的误报上限只约束验证集阈值选择。{cap_note}官方测试集此前已用于基线实验，本次复用它评估阈值规则。关节图是离线测试样本的二维投影，项目结论限于本数据。", "",
             "[验证集曲线](fig03_validation_fpr_fnr.png) · [主结果图](fig02_baseline_accuracy_fnr.png) · [关节投影图](fig04_q2_q3_misses.png) · [测试集完整指标](test_threshold_results.csv)", ""]
    (OUT / "THRESHOLD_STUDY_RESULTS.md").write_text("\n".join(rows), encoding="utf-8")


def main():
    locked = json.loads((OUT / "locked_thresholds.json").read_text(encoding="utf-8"))
    validation = pd.read_csv(OUT / "validation_threshold_results.csv")
    test = pd.read_csv(OUT / "test_threshold_results.csv")
    with np.load(OUT / "validation_scores.npz") as val, np.load(OUT / "test_scores.npz") as tst:
        for table, scores in ((validation, val), (test, tst)):
            assert len(table) == 6 and not table.duplicated(["model_id", "rule"]).any()
            for row in table.itertuples():
                cutoff = (locked["default_threshold"] if row.rule == "default"
                          else locked["thresholds"][row.model_id])
                assert np.isclose(cutoff, row.threshold, rtol=0, atol=1e-14)
                for key, value in metrics(scores["labels"], scores[row.model_id], cutoff).items():
                    if key in {"tn", "fp", "fn", "tp"}:
                        assert getattr(row, key) == value
                    else:
                        assert np.isclose(getattr(row, key), value)
        assert (validation.loc[validation.rule == "validation_selected", "fpr"] <= locked["validation_fpr_cap"]).all()
        plot_validation_curve(val, validation, locked["validation_fpr_cap"])
        plot_error_projection(tst, locked["thresholds"])
    data = pd.read_csv(RESULTS / "data_audit.csv")
    data[data.dataset == DATASET][["split", "rows", "collision", "no_collision", "collision_rate"]].to_csv(
        OUT / "table01_dataset_splits.csv", index=False)
    baseline = pd.read_csv(RESULTS / "paper_vs_local.csv")
    baseline = baseline[(baseline.dataset == DATASET) & ~baseline.model.str.startswith("NeRF")]
    assert len(baseline) == 13
    baseline.to_csv(OUT / "table02_baseline_13_models.csv", index=False)
    shutil.copyfile(RESULTS / "figures/eda_joint_distributions.png", OUT / "fig01_joint_distributions.png")
    plot_baseline(baseline)
    write_summary(test, validation, locked, baseline)
    print("Verified six validation and six test rows and generated threshold study tables and figures.")


if __name__ == "__main__":
    main()
