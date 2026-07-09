#!/usr/bin/env python3
"""
nature_heatmap.py
--------------------
Nature风格相关系数热图模块

输入：宽格式数值表（每列一个变量，每行一个样本）
处理：两两计算 Pearson 相关系数 r 和显著性 p 值
输出：RdBu_r 配色的相关矩阵热图，格子内标注 r 值 + 显著性星号
      （*p<0.05, **p<0.01, ***p<0.001）

设计上与 nature_bar_chart.py 共用同一套 Nature 风格视觉参数（set_nature_style），
供 app.py 网页应用统一调用。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from nature_bar_chart import set_nature_style


def compute_corr_matrix(df):
    """对宽格式数值表两两计算 Pearson 相关系数和 p 值

    参数：
        df: 宽格式 DataFrame，每列一个变量，每行一个样本（数值列）

    返回：
        (corr_df, pval_df) 两个 n x n 的方阵 DataFrame，index/columns 均为变量名
    """
    cols = df.columns
    n = len(cols)
    corr = pd.DataFrame(np.ones((n, n)), index=cols, columns=cols)
    pval = pd.DataFrame(np.zeros((n, n)), index=cols, columns=cols)

    for i in range(n):
        for j in range(n):
            if i == j:
                corr.iloc[i, j] = 1.0
                pval.iloc[i, j] = 0.0
                continue
            r, p = stats.pearsonr(df[cols[i]], df[cols[j]])
            corr.iloc[i, j] = r
            pval.iloc[i, j] = p

    return corr, pval


def _p_to_stars(p):
    """把 p 值转换成显著性星号标记"""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def plot_nature_heatmap(corr_df, pval_df, title=None, figsize=(4.0, 3.6),
                         xlabel=None, ylabel=None, cmap="RdBu_r"):
    """绘制Nature风格相关系数热图：RdBu_r配色 + 数值/星号标注 + 极简坐标轴

    参数：
        corr_df, pval_df: compute_corr_matrix() 的返回值
        title:  图表标题（可选）
        figsize: 图片尺寸（英寸），由侧边栏"图片尺寸"预设换算而来
        xlabel/ylabel: 坐标轴标签（可选，相关矩阵通常不需要）
        cmap:   配色方案，默认 Nature 期刊常用的 RdBu_r 红蓝渐变

    返回：
        fig 对象（不落盘，由调用方决定如何展示/导出）
    """
    set_nature_style()

    labels = corr_df.columns.tolist()
    n = len(labels)

    fig, ax = plt.subplots(figsize=figsize, dpi=300)

    im = ax.imshow(corr_df.values, cmap=cmap, vmin=-1, vmax=1, aspect="equal")

    # 格子内标注：相关系数（保留2位小数）+ 显著性星号
    for i in range(n):
        for j in range(n):
            r = corr_df.iloc[i, j]
            p = pval_df.iloc[i, j]
            stars = _p_to_stars(p) if i != j else ""
            text = f"{r:.2f}{stars}"
            # 根据背景深浅自动选择文字颜色，保证可读性
            text_color = "white" if abs(r) > 0.6 else "black"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=6.5, color=text_color)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=9, pad=8)

    # Nature极简风格：不画网格线，去掉四周坐标轴框线
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", visible=False)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0)

    # 色条（colorbar）极简样式
    cbar = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.03)
    cbar.outline.set_linewidth(0.5)
    cbar.ax.tick_params(labelsize=7, length=2)
    cbar.set_label("Pearson r", fontsize=8)

    plt.tight_layout()

    return fig
