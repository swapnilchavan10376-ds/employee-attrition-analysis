"""Charts for the attrition report. Inputs are computed in analysis.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parent
INK, TEAL, RUST = "#142E43", "#08796F", "#C0502C"
DARK, LIGHT, GREY = "#245479", "#D9EAE8", "#506677"
sns.set_theme(style="white", font="DejaVu Sans", rc={
    "text.color": INK, "axes.labelcolor": GREY, "axes.edgecolor": LIGHT,
    "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.labelsize": 11,
})


def canvas(title, subtitle, height=7):
    fig = plt.figure(figsize=(13, height))
    fig.text(.045, .928, title, weight="bold", fontsize=22)
    fig.text(.045, .873, subtitle, fontsize=12, color=GREY)
    return fig


def save(fig, name, foot):
    fig.text(.045, .029, foot, color=GREY, fontsize=10)
    fig.savefig(ROOT / name, facecolor="white", dpi=160)
    plt.close(fig)


def heading(ax, text, pad=12):
    ax.set_title(text, loc="left", fontsize=14, color=INK, pad=pad, weight="bold")


def overview(df, rates):
    n = len(df)
    left = df.Attrition.eq("Yes")
    fig = canvas("Employee attrition at a glance",
                 f"{n:,} employee records   /   {left.sum():,} left   /   {(~left).sum():,} stayed")
    pie = fig.add_axes([.035, .45, .29, .345])
    pie.pie([left.sum(), (~left).sum()], startangle=90, counterclock=False,
            colors=[RUST, LIGHT], wedgeprops={"width": .25, "edgecolor": "white"})
    pie.text(0, .075, f"{left.mean():.1%}", ha="center", fontsize=23, weight="bold")
    pie.text(0, -.2, "left", ha="center", color=RUST, fontsize=12)
    bar = fig.add_axes([.52, .505, .415, .229])
    heading(bar, "Attrition by department")
    dept = rates["Department"].sort_values("rate")
    bar.barh(dept.index, dept.rate, height=.54, color=TEAL)
    bar.set_xlim(0, .30)
    bar.set_xticks([])
    bar.tick_params(axis="y", labelsize=11)
    for i, row in enumerate(dept.itertuples()):
        bar.text(row.rate + .006, i, f"{row.rate:.1%}   ({row.exits}/{row.employees})",
                 va="center", fontsize=11)
    ax = fig.add_axes([.085, .13, .85, .222])
    heading(ax, "Monthly income distribution")
    ax.hist([df.loc[left, "MonthlyIncome"], df.loc[~left, "MonthlyIncome"]],
            bins=np.arange(1000, 21000, 1000), stacked=True, label=["Left", "Stayed"],
            color=[RUST, LIGHT], edgecolor="white", linewidth=.9)
    ax.set_xlim(1000, 20000)
    ax.set_xticks([1000, 4000, 8000, 12000, 16000, 20000])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel("Employees")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    save(fig, "overview.png", "Income is in the original dataset units. The files do not specify a currency or an observation period.")


def segments(df, rates):
    base = df.Attrition.eq("Yes").mean()
    fig = canvas("Where do exit rates differ?",
                 f"Each bar shows exits within a group. The dotted line marks the overall rate of {base:.1%}.", 8.4)
    panels = [("OverTime", "Overtime"), ("JobSatisfaction", "Job satisfaction"),
              ("WorkLifeBalance", "Work-life balance"), ("IncomeBand", "Monthly income"),
              ("ExperienceBand", "Years of experience"), ("AgeBand", "Age in years")]
    for idx, (col, title) in enumerate(panels):
        row, pos = divmod(idx, 3)
        ax = fig.add_axes([.098 + .323*pos, .525 - .393*row, .218, .25])
        heading(ax, title, 15)
        table = rates[col]
        ax.barh(range(len(table)), table.rate, color=TEAL, height=.53)
        ax.axvline(base, ls=(0, (2, 2)), color=INK, lw=1.2)
        ax.set_xlim(0, .56)
        ax.set_yticks(range(len(table)), table.index.astype(str))
        ax.invert_yaxis()
        ax.set_xticks([0, .2, .4])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for i, rec in enumerate(table.itertuples()):
            ax.text(rec.rate + .012, i, f"{rec.rate:.1%}", va="center", fontsize=10,
                    weight="bold", bbox=dict(fc="white", ec="none", pad=.8))
    save(fig, "segments.png", "Ratings run from 1 (lowest) to 4 (highest). Group sizes and counts are in the Segments sheet. Comparisons are descriptive.")


def heatmap(corr):
    labels = {"Attrition": "Attrition", "OverTime": "Overtime", "Age": "Age",
              "MonthlyIncome": "Income", "JobLevel": "Job level", "TotalWorkingYears": "Experience",
              "YearsAtCompany": "Tenure", "YearsSinceLastPromotion": "Promotion gap",
              "JobSatisfaction": "Satisfaction", "WorkLifeBalance": "Work-life balance"}
    sub = corr.loc[list(labels), list(labels)].rename(index=labels, columns=labels)
    fig = canvas("How the numeric features move together",
                 "Pearson correlations for selected variables. Positive values indicate that the two measures tend to rise together.", 9.2)
    ax = fig.add_axes([.182, .207, .733, .612])
    scale = fig.add_axes([.935, .24, .013, .54])
    sns.heatmap(sub, ax=ax, cmap=sns.diverging_palette(23, 175, s=90, l=41, as_cmap=True),
                vmin=-1, vmax=1, center=0, annot=True, fmt=".2f",
                annot_kws={"size": 10}, linewidths=1.0, linecolor="white",
                cbar_ax=scale, cbar_kws={"ticks": [-1, -.5, 0, .5, 1]})
    plt.setp(ax.get_xticklabels(), rotation=32, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    save(fig, "correlations.png", "Attrition and overtime use Yes = 1 and No = 0. The full numeric matrix is in the Correlations sheet.")


def validation(y, scores, preds):
    fig = canvas("Performance on unseen employees",
                 f"{len(y):,} test records   /   {int(y.sum())} actual exits   /   Positive class = left", 8.2)
    roc = fig.add_axes([.10, .525, .36, .25])
    pr = fig.add_axes([.585, .525, .36, .25])
    heading(roc, "ROC curve")
    heading(pr, "Precision and recall")
    roc.plot([0, 1], [0, 1], "--", color=GREY, lw=1)
    pr.axhline(y.mean(), ls="--", color=GREY, lw=1)
    for i, (name, color) in enumerate(zip(["Logistic regression", "Random forest"], [TEAL, RUST])):
        row = scores.loc[name]
        prob = preds[name][0]
        fpr, tpr, _ = roc_curve(y, prob)
        precision, recall, _ = precision_recall_curve(y, prob)
        roc.plot(fpr, tpr, color=color, lw=2, label=f"{name}   {row.ROC_AUC:.3f}")
        pr.step(recall, precision, where="post", color=color, lw=1.6, label=f"{name}   {row.AP:.3f}")
        ax = fig.add_axes([.148 + .485*i, .122, .26, .207])
        mat = row[["TN", "FP", "FN", "TP"]].to_numpy(dtype=int).reshape(2, 2)
        heading(ax, name, 10)
        sns.heatmap(mat, ax=ax, cmap=sns.light_palette(color, as_cmap=True),
                    annot=True, fmt="d", linewidths=2, cbar=False,
                    annot_kws={"weight": "bold", "size": 14}, vmin=0, vmax=250,
                    xticklabels=["Stayed", "Left"], yticklabels=["Stayed", "Left"])
        ax.tick_params(axis="y", rotation=0)
        ax.set(xlabel="Predicted", ylabel="Actual")
    for ax, xlabel, ylabel in [(roc, "False positive rate", "True positive rate"),
                               (pr, "Recall", "Precision")]:
        ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.03), xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.45, color=LIGHT)
        ax.legend(frameon=False, loc="lower right" if ax is roc else "upper right",
                  fontsize=9, facecolor="white", framealpha=.94, edgecolor="white")
    save(fig, "evaluation.png", "Curve legends show ROC-AUC (left) and average precision (right). Each matrix uses a cutoff chosen on training folds.")
