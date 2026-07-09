#!/usr/bin/env python3
"""
nature_scatter.py
--------------------
Nature风格散点图 + 线性回归模块

输入：两列数值数据（X、Y），可选一个分组列用于按组着色
处理：scipy.stats.linregress 拟合线性回归，计算 R² 和 p 值
输出：散点 + 回归线（虚线）+ 图上角标注 R²/p 值

数据清洗（比如"均值±标准误"格式的自动解析）不在本模块处理，由调用方
（app.py）在传入前统一转换成纯数值列，本模块只负责统计拟合和画图，
和 nature_heatmap.py 的分工方式一致。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from nature_bar_chart import set_nature_style, NATURE_PALETTE


def compute_regression(x, y):
    """线性回归拟合，返回 (斜率, 截距, R², p值)"""
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    return slope, intercept, r_value ** 2, p_value


def plot_nature_scatter(df, x_col, y_col, group_col=None, xlabel=None, ylabel=None,
                         title=None, figsize=(3.5, 2.8), palette=None):
    """绘制Nature风格散点图：散点 + 线性回归虚线 + R²/p值标注

    参数：
        df:        DataFrame，须包含 x_col、y_col（数值列），以及可选的 group_col
        x_col, y_col: X、Y轴对应的列名
        group_col: 可选，按该列分组并用不同颜色着色（有图例）
        xlabel/ylabel: 坐标轴标签，不传则用列名
        figsize:   图片尺寸（英寸）
        palette:   自定义配色列表，不传则用默认 NATURE_PALETTE

    返回：
        (fig, slope, intercept, r_squared, p_value)
    """
    set_nature_style()

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    colors_source = palette if palette else NATURE_PALETTE

    x = df[x_col].astype(float).values
    y = df[y_col].astype(float).values

    if group_col:
        groups = df[group_col].unique()
        for i, g in enumerate(groups):
            mask = df[group_col] == g
            ax.scatter(
                df.loc[mask, x_col], df.loc[mask, y_col],
                color=colors_source[i % len(colors_source)], s=18,
                edgecolor="black", linewidth=0.4, alpha=0.85, label=str(g),
            )
        ax.legend(loc="best", fontsize=7, frameon=False)
    else:
        ax.scatter(x, y, color=colors_source[0], s=18,
                   edgecolor="black", linewidth=0.4, alpha=0.85)

    slope, intercept, r_squared, p_value = compute_regression(x, y)
    x_fit = np.linspace(x.min(), x.max(), 100)
    y_fit = slope * x_fit + intercept
    ax.plot(x_fit, y_fit, color="black", linewidth=1.0, linestyle="--")

    stats_text = f"R² = {r_squared:.3f}\np = {p_value:.4g}"
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=7,
            va="top", ha="left")

    ax.set_xlabel(xlabel or x_col)
    ax.set_ylabel(ylabel or y_col)
    if title:
        ax.set_title(title, fontsize=9, pad=8)

    # Nature风格：只保留左侧和底部坐标轴
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    plt.tight_layout()

    return fig, slope, intercept, r_squared, p_value
