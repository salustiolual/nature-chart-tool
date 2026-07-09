#!/usr/bin/env python3
"""
nature_bar_chart.py
--------------------
自动化科研柱状图生成工具（Nature期刊审美风格）

输入：长格式CSV，包含两列：分组列 + 数值列（每行一个重复观测值）
处理：单因素ANOVA + Tukey HSD多重比较 -> 自动标注显著性字母
输出：300dpi的PNG + 矢量PDF，Nature风格配色与排版

用法：
    python nature_bar_chart.py data.csv --group-col group --value-col value --output out/mychart

作者：为王立安定制的AI应用demo工具
"""

import argparse
import re
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# ---------- Nature 风格配色（色盲友好，低饱和度）----------
NATURE_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52",
    "#8172B2", "#937860", "#DA8BC3", "#8C8C8C",
]

# 中文检测：CJK统一表意文字 + 兼容区
CJK_PATTERN = re.compile(r"[一-鿿㐀-䶿豈-﫿]")

# 常见中文字体候选（按优先级排列），用于在标签含中文时自动追加为字体回退
CJK_FONT_CANDIDATES = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC",
    "PingFang SC", "Source Han Sans SC", "WenQuanYi Zen Hei", "SimSun",
]


def contains_cjk(text):
    """判断文本中是否包含中文字符"""
    return bool(CJK_PATTERN.search(str(text)))


def find_available_cjk_font():
    """在系统已安装字体中查找一个支持中文的字体，找不到返回 None"""
    installed = {f.name for f in fm.fontManager.ttflist}
    for name in CJK_FONT_CANDIDATES:
        if name in installed:
            return name
    return None


def set_nature_style():
    """设置符合Nature/Science系列期刊审美的全局绘图参数

    字体回退列表里追加了系统上找到的中文字体（如 Microsoft YaHei），
    这样英文/数字仍走 Arial 风格，中文字符缺字形时自动回退到中文字体，
    不会出现方框(tofu)。返回找到的中文字体名，找不到则返回 None。
    """
    cjk_font = find_available_cjk_font()
    # 注意：必须把具体字体名直接放进 font.family 列表（而不是用
    # font.family="sans-serif" + font.sans-serif=[...] 这种别名写法），
    # matplotlib 逐字符回退（英文走Arial、中文缺字形时自动换下一个字体）
    # 只在 font.family 本身是字体名列表时才会生效，用 sans-serif 别名
    # 只会解析出列表里第一个"可用"的字体、不会做逐字符回退。
    font_family_list = ["Arial", "Helvetica", "DejaVu Sans"]
    if cjk_font:
        font_family_list.append(cjk_font)

    mpl.rcParams.update({
        "font.family": font_family_list,
        "font.sans-serif": font_family_list,
        "font.size": 8,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "black",
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",  # 保持矢量图中文字可编辑
        "pdf.fonttype": 42,
    })
    return cjk_font


def compute_stats(df, group_col, value_col):
    """单因素ANOVA + Tukey HSD 多重比较，返回分组统计和显著性字母"""
    groups = df[group_col].unique()
    group_data = [df.loc[df[group_col] == g, value_col].values for g in groups]

    # 单因素方差分析
    f_stat, p_anova = stats.f_oneway(*group_data)

    # Tukey HSD 事后检验
    tukey = pairwise_tukeyhsd(endog=df[value_col], groups=df[group_col], alpha=0.05)
    tukey_df = pd.DataFrame(
        data=tukey._results_table.data[1:], columns=tukey._results_table.data[0]
    )

    # 由显著性结果生成字母标记（compact letter display, 简化版）
    letters = assign_letters(groups, tukey_df)

    summary = df.groupby(group_col)[value_col].agg(["mean", "std", "count"]).reindex(groups)
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary["letter"] = [letters[g] for g in summary.index]

    return summary, f_stat, p_anova, tukey_df


def assign_letters(groups, tukey_df):
    """简化版 compact letter display：基于成对显著性结果分配字母"""
    groups = list(groups)
    n = len(groups)
    # 构建"不显著（可共享字母）"矩阵
    same = {g: set([g]) for g in groups}
    for _, row in tukey_df.iterrows():
        g1, g2, reject = row["group1"], row["group2"], row["reject"]
        if not reject:  # 不拒绝原假设 = 无显著差异 = 可共享字母
            same[g1].add(g2)
            same[g2].add(g1)

    letters_map = {g: "" for g in groups}
    used_letters = []
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    letter_idx = 0

    sorted_groups = sorted(groups, key=lambda g: -np.mean([1]))  # 占位，按出现顺序即可
    for g in groups:
        assigned = False
        for existing_letter_group in used_letters:
            # 如果g和这个字母组里所有成员都互相"无显著差异"，可以共用字母
            if all(g in same[member] for member in existing_letter_group):
                existing_letter_group.append(g)
                letters_map[g] += alphabet[used_letters.index(existing_letter_group)]
                assigned = True
        if not assigned:
            new_group = [g]
            used_letters.append(new_group)
            letters_map[g] += alphabet[len(used_letters) - 1]

    return letters_map


def plot_nature_bar(summary, output_prefix=None, ylabel="Value", title=None,
                     figsize=(3.5, 2.8), palette=None, xlabel=None):
    """绘制Nature风格柱状图：误差棒 + 显著性字母 + 极简坐标轴

    参数说明（新增部分，供网页应用调用）：
        output_prefix: 若提供，则把图落盘到该路径前缀（原CLI行为）；
                        若为 None，则只返回 fig 对象，不写文件（供Streamlit内存展示/下载用）。
        palette:       自定义配色列表，不传则使用默认 NATURE_PALETTE。
        xlabel:        X轴标签（原版没有，网页版侧边栏新增了这个自定义项）。

    返回值：
        (fig, png_path, pdf_path, svg_path)
        当 output_prefix 为 None 时，三个路径均为 None，只有 fig 有效。
    """
    set_nature_style()

    n_groups = len(summary)

    # 分组较多时，固定宽度会导致X轴标签挤在一起，按组数动态放宽
    # （每组至少0.5英寸，超过10组才启用，10组以内沿用传入/预设的宽度）
    base_width, base_height = figsize
    width = max(base_width, n_groups * 0.5) if n_groups > 10 else base_width
    figsize = (width, base_height)

    fig, ax = plt.subplots(figsize=figsize, dpi=300)

    x = np.arange(n_groups)
    colors_source = palette if palette else NATURE_PALETTE
    colors = [colors_source[i % len(colors_source)] for i in range(n_groups)]

    bars = ax.bar(
        x, summary["mean"], yerr=summary["sem"],
        capsize=3, color=colors, edgecolor="black", linewidth=0.8,
        error_kw={"elinewidth": 0.8, "capthick": 0.8},
        width=0.6,
    )

    # 显著性字母标注在误差棒上方
    for i, (idx, row) in enumerate(summary.iterrows()):
        y_pos = row["mean"] + row["sem"] * 1.15 + (summary["mean"].max() * 0.02)
        ax.text(i, y_pos, row["letter"], ha="center", va="bottom",
                fontsize=8, fontweight="bold")

    # 标签越长/组数越多，旋转角度越大，避免相邻标签重叠
    max_label_len = max(len(str(g)) for g in summary.index)
    if max_label_len > 10:
        rotation = 75
    elif n_groups > 6:
        rotation = 45
    else:
        rotation = 0
    ha = "right" if rotation else "center"

    ax.set_xticks(x)
    ax.set_xticklabels(summary.index, rotation=rotation, ha=ha)
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title, fontsize=9, pad=8)

    # Nature风格：只保留左侧和底部坐标轴
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.set_ylim(0, summary["mean"].max() * 1.35)
    plt.tight_layout()

    if output_prefix is None:
        return fig, None, None, None

    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    fig.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.svg", bbox_inches="tight")

    return fig, f"{output_prefix}.png", f"{output_prefix}.pdf", f"{output_prefix}.svg"


def main():
    parser = argparse.ArgumentParser(description="自动生成Nature风格柱状图（含统计检验）")
    parser.add_argument("csv_path", help="输入CSV文件路径（长格式：分组列+数值列）")
    parser.add_argument("--group-col", default="group", help="分组列名，默认 'group'")
    parser.add_argument("--value-col", default="value", help="数值列名，默认 'value'")
    parser.add_argument("--ylabel", default="Value", help="Y轴标签")
    parser.add_argument("--title", default=None, help="图表标题（可选）")
    parser.add_argument("--output", default="output/chart", help="输出文件前缀（不含扩展名）")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    if args.group_col not in df.columns or args.value_col not in df.columns:
        print(f"错误：CSV中找不到列 '{args.group_col}' 或 '{args.value_col}'")
        print(f"实际列名：{list(df.columns)}")
        sys.exit(1)

    summary, f_stat, p_anova, tukey_df = compute_stats(df, args.group_col, args.value_col)

    print("=" * 50)
    print(f"单因素ANOVA结果：F = {f_stat:.3f}, p = {p_anova:.4f}")
    print("=" * 50)
    print(summary[["mean", "sem", "count", "letter"]])
    print("=" * 50)

    fig, png, pdf, svg = plot_nature_bar(summary, args.output, ylabel=args.ylabel, title=args.title)
    plt.close(fig)
    print(f"\n图表已生成：\n  {png}\n  {pdf}\n  {svg}")

    # 保存统计结果表
    summary.to_csv(f"{args.output}_stats_summary.csv")
    tukey_df.to_csv(f"{args.output}_tukey_posthoc.csv", index=False)
    print(f"统计结果已保存：\n  {args.output}_stats_summary.csv\n  {args.output}_tukey_posthoc.csv")


if __name__ == "__main__":
    main()
