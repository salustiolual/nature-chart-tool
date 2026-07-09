#!/usr/bin/env python3
"""
nature_boxplot.py
--------------------
Nature风格箱线图模块

输入：长格式数据（分组列 + 数值列，每行一个观测值）
处理：
    - 箱体本身（中位数、四分位数、须、异常值）直接由 matplotlib boxplot 从原始
      分组数据计算，不依赖外部统计量
    - 显著性字母标注是可选的：可以是 compute_stats() 现算的（原始数据模式），
      也可以是调用方直接传入的字典（预处理数据模式：已经有算好的字母，跳过
      ANOVA/Tukey，本模块只负责画图）

设计上复用 nature_bar_chart.py 的 set_nature_style / NATURE_PALETTE，保持
和柱状图统一的 Nature 期刊视觉风格。
"""

import numpy as np
import matplotlib.pyplot as plt

from nature_bar_chart import set_nature_style, NATURE_PALETTE


def plot_nature_boxplot(df, group_col, value_col, letters=None, ylabel="Value",
                         title=None, figsize=(3.5, 2.8), palette=None, xlabel=None):
    """绘制Nature风格箱线图：中位数/四分位数/异常值 + 可选显著性字母标注

    参数：
        df:        长格式 DataFrame（分组列 + 数值列，数值列必须已是数字类型）
        group_col: 分组列名
        value_col: 数值列名
        letters:   可选，{组名: 字母} 字典。提供则在每个箱体上方标注字母；
                   不提供或某组没有对应字母则不标注该组。
        figsize:   图片尺寸（英寸），组数较多时会自动加宽（逻辑同柱状图）。
        palette:   自定义配色列表，不传则用默认 NATURE_PALETTE。
        xlabel:    X轴标签（可选）。

    返回：
        fig 对象（不落盘，由调用方决定如何展示/导出）
    """
    set_nature_style()

    groups = list(df[group_col].unique())
    data = [df.loc[df[group_col] == g, value_col].values for g in groups]
    n_groups = len(groups)

    # 分组较多时动态加宽，避免X轴标签拥挤（逻辑与柱状图保持一致）
    base_width, base_height = figsize
    width = max(base_width, n_groups * 0.5) if n_groups > 10 else base_width
    figsize = (width, base_height)

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    colors_source = palette if palette else NATURE_PALETTE
    colors = [colors_source[i % len(colors_source)] for i in range(n_groups)]

    bp = ax.boxplot(
        data, patch_artist=True, widths=0.5,
        medianprops={"color": "black", "linewidth": 1.2},
        boxprops={"linewidth": 0.8, "edgecolor": "black"},
        whiskerprops={"linewidth": 0.8, "color": "black"},
        capprops={"linewidth": 0.8, "color": "black"},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "none",
                    "markeredgecolor": "black", "markeredgewidth": 0.6},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    # 显著性字母标注在每组箱体（含异常值）最高点上方
    group_max = [np.max(d) for d in data]
    group_min = [np.min(d) for d in data]
    overall_range = max(group_max) - min(group_min)
    if letters:
        for i, g in enumerate(groups):
            letter = letters.get(g, "")
            if letter:
                y_pos = group_max[i] + overall_range * 0.04
                ax.text(i + 1, y_pos, letter, ha="center", va="bottom",
                        fontsize=8, fontweight="bold")

    # 标签越长/组数越多，旋转角度越大，避免相邻标签重叠（逻辑与柱状图一致）
    max_label_len = max(len(str(g)) for g in groups)
    if max_label_len > 10:
        rotation = 75
    elif n_groups > 6:
        rotation = 45
    else:
        rotation = 0
    ha = "right" if rotation else "center"

    ax.set_xticks(range(1, n_groups + 1))
    ax.set_xticklabels(groups, rotation=rotation, ha=ha)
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

    # 给字母标注和异常值留出顶部空间
    top_pad = overall_range * 0.15 if letters else overall_range * 0.08
    ax.set_ylim(min(group_min) - overall_range * 0.05, max(group_max) + top_pad)

    plt.tight_layout()

    return fig
