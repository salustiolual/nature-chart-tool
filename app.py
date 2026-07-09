#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
app.py
--------------------
Nature风格科研图表生成工具 —— Streamlit 网页版

功能：
    - 柱状图模式：复用 nature_bar_chart.py 的 ANOVA + Tukey HSD + 显著性字母标注
    - 热图模式：复用 nature_heatmap.py 的 Pearson 相关矩阵计算 + 显著性星号标注
    - 支持上传CSV / 网页粘贴两种数据输入方式
    - 支持自定义标题、轴标签、图片尺寸（期刊投稿标准）、配色方案
    - 支持下载 PNG(300dpi) / PDF(矢量图) / SVG(矢量图) / 统计结果CSV

本地运行：
    streamlit run app.py
"""

import io
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from nature_bar_chart import (
    compute_stats, plot_nature_bar, NATURE_PALETTE,
    contains_cjk, find_available_cjk_font,
)
from nature_heatmap import compute_corr_matrix, plot_nature_heatmap
from nature_boxplot import plot_nature_boxplot
from nature_scatter import plot_nature_scatter


# ============================================================
# 全局配置
# ============================================================

st.set_page_config(page_title="Nature风格科研图表生成工具", layout="wide")

# 三套可选配色方案（柱状图和热图共用色系逻辑，热图额外固定用 RdBu_r）
COLOR_SCHEMES = {
    "经典多色（默认）": NATURE_PALETTE,
    "蓝橙对比色": ["#4C72B0", "#DD8452", "#4C72B0", "#DD8452",
                  "#4C72B0", "#DD8452", "#4C72B0", "#DD8452"],
    "灰阶+强调色（适合黑白印刷）": ["#C44E52", "#8C8C8C", "#ABABAB", "#C4C4C4",
                              "#8C8C8C", "#ABABAB", "#C4C4C4", "#8C8C8C"],
}

# 图片尺寸预设（期刊投稿标准宽度，单位 mm，换算成英寸给 matplotlib 用）
MM_TO_INCH = 1 / 25.4
SIZE_PRESETS = {
    "单栏 89mm（默认）": (89 * MM_TO_INCH, 89 * MM_TO_INCH * 0.8),
    "双栏 183mm": (183 * MM_TO_INCH, 183 * MM_TO_INCH * 0.45),
    "自定义": None,
}


# ============================================================
# 工具函数
# ============================================================

def parse_pasted_text(text):
    """解析用户粘贴的表格文本（兼容 Excel 复制的 Tab 分隔，或逗号分隔）"""
    text = text.strip()
    if not text:
        return None
    return pd.read_csv(io.StringIO(text), sep=None, engine="python")


# "均值 ± 标准误"文本格式的正则：兼容 ±、+/-、+- 三种写法
MEAN_SEM_PATTERN = re.compile(r"^\s*(-?\d+\.?\d*)\s*(?:±|\+/-|\+-)\s*(-?\d+\.?\d*)\s*$")


def parse_mean_sem_column(series):
    """把"均值±标准误"格式的文本列（如 "19.86 ± 1.37"）拆分成两个数字列

    返回：
        (mean_series, sem_series, bad_rows)
        bad_rows 是解析失败的 [(第几条数据, 原始文本), ...] 列表，供报错提示用
    """
    means, sems, bad_rows = [], [], []
    for i, val in enumerate(series):
        text = str(val).strip()
        m = MEAN_SEM_PATTERN.match(text)
        if m:
            means.append(float(m.group(1)))
            sems.append(float(m.group(2)))
        else:
            means.append(np.nan)
            sems.append(np.nan)
            bad_rows.append((i + 1, text))
    return (
        pd.Series(means, index=series.index),
        pd.Series(sems, index=series.index),
        bad_rows,
    )


def to_numeric_series(series):
    """把一列尽量转换成纯数值 Series：

    优先尝试直接转数字；如果转不了，再尝试按"均值±标准误"格式解析
    （只取均值部分，标准误部分丢弃 —— 用于热图相关性计算场景）。
    两种都失败则返回 None。
    """
    numeric = pd.to_numeric(series, errors="coerce")
    if not numeric.isna().any():
        return numeric
    mean_series, _, bad_rows = parse_mean_sem_column(series)
    if not bad_rows:
        return mean_series
    return None


def is_numeric_like_column(series):
    """判断一列是否"可以当数值列用"：纯数字列，或者整列都是"均值±标准误"格式"""
    return to_numeric_series(series) is not None


def fig_to_bytes(fig, fmt):
    """把 matplotlib fig 对象导出为内存中的字节流，供下载按钮使用"""
    buf = io.BytesIO()
    dpi = 300 if fmt == "png" else None
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def warn_if_cjk_font_missing(*texts):
    """标签里如果含中文、但系统又找不到能显示中文的字体，就提示用户装字体包

    texts: 图表标题、轴标签、分组名等所有可能出现中文的文本
    """
    has_cjk = any(contains_cjk(t) for t in texts if t)
    if has_cjk and find_available_cjk_font() is None:
        st.warning(
            "检测到图表文字中包含中文，但当前服务器环境没有找到可用的中文字体，"
            "中文可能会显示成方框(□)。如果部署在 Linux 服务器（比如 Streamlit "
            "Community Cloud），请在项目根目录加一个 packages.txt 文件，写入一行 "
            "`fonts-noto-cjk`，重新部署后会自动安装 Noto Sans CJK 字体。"
        )


def show_download_buttons(fig, file_prefix, key_prefix):
    """统一的三个图片格式下载按钮（PNG 300dpi / PDF / SVG）"""
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "下载 PNG（300dpi）", data=fig_to_bytes(fig, "png"),
            file_name=f"{file_prefix}.png", mime="image/png",
            key=f"{key_prefix}_png",
        )
    with col2:
        st.download_button(
            "下载 PDF（矢量图）", data=fig_to_bytes(fig, "pdf"),
            file_name=f"{file_prefix}.pdf", mime="application/pdf",
            key=f"{key_prefix}_pdf",
        )
    with col3:
        st.download_button(
            "下载 SVG（矢量图）", data=fig_to_bytes(fig, "svg"),
            file_name=f"{file_prefix}.svg", mime="image/svg+xml",
            key=f"{key_prefix}_svg",
        )


# ============================================================
# 页面顶部说明
# ============================================================

st.title("Nature风格科研图表生成工具")
st.markdown(
    """
本工具可以一键生成符合 **Nature/Science 系列期刊审美**的科研图表，自动完成统计检验，无需自己写代码或调整绘图细节。

**支持四种图表：**
- **柱状图**：输入"长格式"数据（一列分组 + 一列数值，每行一个观测），自动做单因素方差分析(ANOVA)和 Tukey HSD 事后检验，并在图上标注显著性字母（相同字母=无显著差异）。
- **箱线图**：输入同柱状图，展示中位数/四分位数/异常值，同样可自动做统计检验并标注显著性字母。
- **热图**：输入"宽格式"数值表（每列一个变量，每行一个样本），自动计算 Pearson 相关系数矩阵并标注显著性星号（*p<0.05, **p<0.01, ***p<0.001）。
- **散点图**：输入两列数值数据，自动拟合线性回归线并标注 R² 和 p 值，可选按分组着色。

**数据输入方式：** 上传 CSV 文件，或者直接从 Excel 复制表格粘贴到文本框。也可以点击"加载示例数据"直接体验。
    """
)

st.divider()


# ============================================================
# 侧边栏：图表类型 + 自定义参数
# ============================================================

st.sidebar.header("图表设置")

chart_type = st.sidebar.radio("图表类型", ["柱状图", "箱线图", "热图", "散点图"], horizontal=True)

st.sidebar.subheader("文字标签")
chart_title = st.sidebar.text_input("图表标题", value="")
if chart_type in ("柱状图", "箱线图"):
    xlabel = st.sidebar.text_input("X轴标签（可留空）", value="")
    ylabel = st.sidebar.text_input("Y轴标签", value="Value")
else:
    xlabel = st.sidebar.text_input("X轴标签（可留空，散点图留空则用列名）", value="")
    ylabel = st.sidebar.text_input("Y轴标签（可留空，散点图留空则用列名）", value="")

st.sidebar.subheader("图片尺寸（期刊投稿标准）")
size_choice = st.sidebar.selectbox("尺寸预设", list(SIZE_PRESETS.keys()))
if size_choice == "自定义":
    custom_w = st.sidebar.number_input("宽度（mm）", min_value=30.0, max_value=300.0, value=89.0)
    custom_h = st.sidebar.number_input("高度（mm）", min_value=30.0, max_value=300.0, value=71.0)
    figsize = (custom_w * MM_TO_INCH, custom_h * MM_TO_INCH)
else:
    figsize = SIZE_PRESETS[size_choice]

if chart_type in ("柱状图", "箱线图", "散点图"):
    st.sidebar.subheader("配色方案")
    color_choice = st.sidebar.selectbox("配色", list(COLOR_SCHEMES.keys()))
    palette = COLOR_SCHEMES[color_choice]
else:
    st.sidebar.caption("热图固定使用 Nature 期刊常见的 RdBu_r 红蓝渐变配色")
    palette = None


# ============================================================
# 主区域：数据输入
# ============================================================

st.header("第一步：输入数据")

# 柱状图/箱线图有两种数据模式：原始数据（工具帮你算统计）/ 预处理数据（你已经算好了，工具只负责画图）
# 热图、散点图不区分模式，始终是宽格式原始数值表
if chart_type in ("柱状图", "箱线图"):
    data_mode = st.radio(
        "数据模式",
        ["原始数据模式（工具帮我计算统计）", "预处理数据模式（我已有均值/标准误/字母）"],
        horizontal=True,
    )
    if data_mode == "原始数据模式（工具帮我计算统计）":
        st.caption("需要长格式数据：一列为分组名称，一列为数值（每行一个重复测量的原始观测值）。")
    elif chart_type == "柱状图":
        st.caption(
            "需要每组一行的汇总数据：分组列 + 均值列 + 标准误/标准差列（可以是纯数字，"
            "也可以是 \"19.86 ± 1.37\" 这种合并文本，工具会自动拆分），显著性字母列可选。"
        )
    else:
        st.caption(
            "箱线图的箱体本身仍需要原始重复测量值（分组列+数值列，每行一个观测），"
            "\"预处理\"指的是显著性字母：如果你已经用别的软件算好了字母，"
            "可以在下方指定字母列，工具会跳过ANOVA/Tukey，直接用你提供的字母标注。"
        )
else:
    data_mode = None
    if chart_type == "热图":
        st.caption("需要宽格式数值表：每一列是一个变量，每一行是一个样本（全部为数值列）。")
    else:
        st.caption("需要包含至少两列数值数据（X、Y），可选一列作为分组着色依据。")

input_mode = st.radio("数据输入方式", ["上传CSV文件", "粘贴表格数据"], horizontal=True)

# 示例数据按钮：不同图表类型/数据模式分别对应不同的示例文件
if chart_type in ("柱状图", "箱线图"):
    if data_mode == "原始数据模式（工具帮我计算统计）":
        sample_file = "sample_data.csv"
    elif chart_type == "柱状图":
        sample_file = "sample_data_preprocessed.csv"
    else:
        sample_file = "sample_data_with_letters.csv"
else:
    sample_file = "sample_corr_data.csv"

if "raw_df" not in st.session_state:
    st.session_state.raw_df = None

col_load, _ = st.columns([1, 4])
with col_load:
    if st.button("加载示例数据"):
        try:
            st.session_state.raw_df = pd.read_csv(sample_file)
            st.success(f"已加载示例数据：{sample_file}")
        except FileNotFoundError:
            st.error(f"找不到示例数据文件 {sample_file}，请确认该文件和 app.py 在同一目录下。")

if input_mode == "上传CSV文件":
    uploaded = st.file_uploader("上传CSV文件", type=["csv"])
    if uploaded is not None:
        try:
            st.session_state.raw_df = pd.read_csv(uploaded)
        except Exception:
            st.error("文件解析失败，请检查是否为标准的CSV格式（逗号分隔、UTF-8编码）。")
else:
    pasted_text = st.text_area(
        "粘贴表格数据（支持从Excel直接复制粘贴，也支持逗号分隔的CSV文本）",
        height=180,
        placeholder="例如从Excel复制的表格，第一行为列名，直接 Ctrl+V 粘贴到这里即可",
    )
    if st.button("解析粘贴的数据"):
        try:
            parsed = parse_pasted_text(pasted_text)
            if parsed is None:
                st.warning("文本框还是空的，请先粘贴数据。")
            else:
                st.session_state.raw_df = parsed
        except Exception:
            st.error("粘贴内容解析失败，请检查是否包含完整的表头和数据行，且分隔符统一（Tab或逗号）。")


# ============================================================
# 数据预览
# ============================================================

df = st.session_state.raw_df

if df is not None:
    st.subheader("数据预览（前5行）")
    st.dataframe(df.head())
    st.caption(f"共 {df.shape[0]} 行，{df.shape[1]} 列。列名：{list(df.columns)}")


# ============================================================
# 第二步：选择列 + 生成图表
# ============================================================

st.header("第二步：生成图表")

if df is None:
    st.info("请先在上方上传/粘贴数据，或点击「加载示例数据」。")
else:
    if chart_type == "柱状图" and data_mode == "原始数据模式（工具帮我计算统计）":
        cols = list(df.columns)
        c1, c2 = st.columns(2)
        with c1:
            group_col = st.selectbox("选择分组列", cols, index=0)
        with c2:
            value_col = st.selectbox(
                "选择数值列", cols, index=min(1, len(cols) - 1)
            )

        if st.button("生成图表", type="primary"):
            # ---- 数据校验：给出清晰中文报错，而不是让程序崩溃 ----
            error_msg = None
            if group_col == value_col:
                error_msg = "分组列和数值列不能是同一列，请重新选择。"
            elif df[group_col].nunique() < 2:
                error_msg = "分组列中至少需要2个不同的组别，才能进行方差分析。"
            else:
                raw_text = df[value_col].astype(str)
                numeric_value = pd.to_numeric(df[value_col], errors="coerce")
                if numeric_value.isna().any() and raw_text.str.contains("±").any():
                    error_msg = (
                        "检测到这一列是\"均值±标准误\"格式，不是原始数值。"
                        "如果你已经有算好的统计结果，请在上方切换到\"预处理数据模式\"；"
                        "如果需要工具帮你计算统计检验，请提供原始的每次重复测量数值"
                        "（每行一个观测值，不要预先计算均值）。"
                    )
                elif numeric_value.isna().any():
                    error_msg = "请检查数值列是否包含非数字内容（比如空格、文字或缺失值）。"
                elif df.groupby(group_col)[value_col].count().min() < 2:
                    error_msg = "存在某个分组的样本量小于2，无法计算标准误和方差分析，请检查数据。"

            if error_msg:
                st.error(error_msg)
            else:
                try:
                    clean_df = df.copy()
                    clean_df[value_col] = pd.to_numeric(clean_df[value_col])
                    summary, f_stat, p_anova, tukey_df = compute_stats(
                        clean_df, group_col, value_col
                    )
                    fig, _, _, _ = plot_nature_bar(
                        summary, output_prefix=None,
                        ylabel=ylabel, xlabel=xlabel or None,
                        title=chart_title or None,
                        figsize=figsize, palette=palette,
                    )
                    st.session_state.last_fig = fig
                    st.session_state.last_summary = summary
                    st.session_state.last_tukey = tukey_df
                    st.session_state.last_anova = (f_stat, p_anova)
                    st.session_state.last_chart_type = "柱状图"
                    st.session_state.last_bar_mode = "raw"
                    warn_if_cjk_font_missing(chart_title, xlabel, ylabel, *summary.index)
                except Exception as e:
                    st.error(f"图表生成过程中出现问题，请检查数据格式是否正确。（详细信息：{e}）")

    elif chart_type == "柱状图":  # 预处理数据模式：跳过ANOVA/Tukey，直接用用户提供的统计量画图
        cols = list(df.columns)
        col_options_with_none = ["（无）"] + cols

        c1, c2 = st.columns(2)
        with c1:
            group_col = st.selectbox("分组列", cols, index=0)
        with c2:
            mean_col = st.selectbox("均值列", cols, index=min(1, len(cols) - 1))

        c3, c4 = st.columns(2)
        with c3:
            sem_col = st.selectbox(
                "标准误/标准差列",
                ["（自动从均值列解析 \"均值±标准误\" 格式）"] + cols,
                index=0,
            )
        with c4:
            letter_col = st.selectbox("显著性字母列（可选）", col_options_with_none, index=0)

        if st.button("生成图表", type="primary"):
            error_msg = None
            auto_parse = sem_col == "（自动从均值列解析 \"均值±标准误\" 格式）"

            if not auto_parse and mean_col == sem_col:
                error_msg = "均值列和标准误列不能是同一列，请重新选择。"
            elif df[group_col].duplicated().any():
                error_msg = (
                    "分组列中存在重复的组名：预处理数据模式下每个组应该只有一行"
                    "（已经是汇总好的均值/标准误），如果是原始重复测量数据，"
                    "请切换到上方的\"原始数据模式\"。"
                )

            mean_series = sem_series = None
            if not error_msg:
                if auto_parse:
                    mean_series, sem_series, bad_rows = parse_mean_sem_column(df[mean_col])
                    if bad_rows:
                        row_no, bad_text = bad_rows[0]
                        error_msg = (
                            f"第{row_no}条数据「{bad_text}」无法解析为\"均值 ± 标准误\"格式"
                            f"（应类似 \"19.86 ± 1.37\"）。请检查该列格式是否统一，"
                            f"或者改为手动分别选择均值列和标准误列。"
                        )
                else:
                    mean_series = pd.to_numeric(df[mean_col], errors="coerce")
                    sem_series = pd.to_numeric(df[sem_col], errors="coerce")
                    if mean_series.isna().any():
                        error_msg = f"请检查\"{mean_col}\"列是否包含非数字内容（比如空格、文字或缺失值）。"
                    elif sem_series.isna().any():
                        error_msg = f"请检查\"{sem_col}\"列是否包含非数字内容（比如空格、文字或缺失值）。"

            if error_msg:
                st.error(error_msg)
            else:
                try:
                    summary = pd.DataFrame({
                        "mean": mean_series.values,
                        "sem": sem_series.values,
                    }, index=df[group_col].values)
                    if letter_col != "（无）":
                        summary["letter"] = df[letter_col].astype(str).str.strip().values
                    else:
                        summary["letter"] = ""

                    fig, _, _, _ = plot_nature_bar(
                        summary, output_prefix=None,
                        ylabel=ylabel, xlabel=xlabel or None,
                        title=chart_title or None,
                        figsize=figsize, palette=palette,
                    )
                    st.session_state.last_fig = fig
                    st.session_state.last_summary = summary
                    st.session_state.last_chart_type = "柱状图"
                    st.session_state.last_bar_mode = "preprocessed"
                    warn_if_cjk_font_missing(chart_title, xlabel, ylabel, *summary.index)
                except Exception as e:
                    st.error(f"图表生成过程中出现问题，请检查数据格式是否正确。（详细信息：{e}）")

    elif chart_type == "箱线图" and data_mode == "原始数据模式（工具帮我计算统计）":
        cols = list(df.columns)
        c1, c2 = st.columns(2)
        with c1:
            group_col = st.selectbox("选择分组列", cols, index=0, key="box_group_raw")
        with c2:
            value_col = st.selectbox(
                "选择数值列", cols, index=min(1, len(cols) - 1), key="box_value_raw"
            )

        if st.button("生成图表", type="primary", key="box_gen_raw"):
            # ---- 数据校验，与柱状图原始模式保持一致的报错提示 ----
            error_msg = None
            if group_col == value_col:
                error_msg = "分组列和数值列不能是同一列，请重新选择。"
            elif df[group_col].nunique() < 2:
                error_msg = "分组列中至少需要2个不同的组别，才能进行方差分析。"
            else:
                raw_text = df[value_col].astype(str)
                numeric_value = pd.to_numeric(df[value_col], errors="coerce")
                if numeric_value.isna().any() and raw_text.str.contains("±").any():
                    error_msg = (
                        "检测到这一列是\"均值±标准误\"格式，不是原始数值。箱线图需要每次"
                        "重复测量的原始观测值才能画出箱体，请提供原始数据"
                        "（每行一个观测值，不要预先计算均值）。"
                    )
                elif numeric_value.isna().any():
                    error_msg = "请检查数值列是否包含非数字内容（比如空格、文字或缺失值）。"
                elif df.groupby(group_col)[value_col].count().min() < 2:
                    error_msg = "存在某个分组的样本量小于2，无法计算标准误和方差分析，请检查数据。"

            if error_msg:
                st.error(error_msg)
            else:
                try:
                    clean_df = df.copy()
                    clean_df[value_col] = pd.to_numeric(clean_df[value_col])
                    summary, f_stat, p_anova, tukey_df = compute_stats(
                        clean_df, group_col, value_col
                    )
                    letters = summary["letter"].to_dict()
                    fig = plot_nature_boxplot(
                        clean_df, group_col, value_col, letters=letters,
                        ylabel=ylabel, xlabel=xlabel or None,
                        title=chart_title or None,
                        figsize=figsize, palette=palette,
                    )
                    st.session_state.last_fig = fig
                    st.session_state.last_summary = summary
                    st.session_state.last_tukey = tukey_df
                    st.session_state.last_anova = (f_stat, p_anova)
                    st.session_state.last_chart_type = "箱线图"
                    st.session_state.last_box_mode = "raw"
                    warn_if_cjk_font_missing(chart_title, xlabel, ylabel, *summary.index)
                except Exception as e:
                    st.error(f"图表生成过程中出现问题，请检查数据格式是否正确。（详细信息：{e}）")

    elif chart_type == "箱线图":  # 预处理数据模式：仍需原始观测值画箱体，但跳过ANOVA/Tukey，字母由用户提供
        cols = list(df.columns)
        col_options_with_none = ["（无）"] + cols

        c1, c2 = st.columns(2)
        with c1:
            group_col = st.selectbox("分组列", cols, index=0, key="box_group_pre")
        with c2:
            value_col = st.selectbox(
                "数值列（原始重复测量值，用于画箱体）", cols,
                index=min(1, len(cols) - 1), key="box_value_pre",
            )
        letter_col = st.selectbox(
            "显著性字母列（可选，同一组内应保持同一个字母）",
            col_options_with_none, index=0, key="box_letter_pre",
        )

        if st.button("生成图表", type="primary", key="box_gen_pre"):
            error_msg = None
            if group_col == value_col:
                error_msg = "分组列和数值列不能是同一列，请重新选择。"
            else:
                raw_text = df[value_col].astype(str)
                numeric_value = pd.to_numeric(df[value_col], errors="coerce")
                if numeric_value.isna().any() and raw_text.str.contains("±").any():
                    error_msg = (
                        "检测到这一列是\"均值±标准误\"格式，不是原始数值。箱线图无论哪种"
                        "模式都需要原始重复测量值来画箱体，请提供原始数据。"
                    )
                elif numeric_value.isna().any():
                    error_msg = "请检查数值列是否包含非数字内容（比如空格、文字或缺失值）。"

            if error_msg:
                st.error(error_msg)
            else:
                try:
                    clean_df = df.copy()
                    clean_df[value_col] = pd.to_numeric(clean_df[value_col])

                    letters = None
                    if letter_col != "（无）":
                        letters = {
                            g: str(sub[letter_col].iloc[0]).strip()
                            for g, sub in df.groupby(group_col)
                        }

                    fig = plot_nature_boxplot(
                        clean_df, group_col, value_col, letters=letters,
                        ylabel=ylabel, xlabel=xlabel or None,
                        title=chart_title or None,
                        figsize=figsize, palette=palette,
                    )
                    st.session_state.last_fig = fig
                    st.session_state.last_box_summary = clean_df.groupby(group_col)[value_col].describe()
                    st.session_state.last_chart_type = "箱线图"
                    st.session_state.last_box_mode = "preprocessed"
                    warn_if_cjk_font_missing(chart_title, xlabel, ylabel, *clean_df[group_col].unique())
                except Exception as e:
                    st.error(f"图表生成过程中出现问题，请检查数据格式是否正确。（详细信息：{e}）")

    elif chart_type == "热图":
        cols = list(df.columns)
        # 自动过滤掉非数值列（比如"处理组"这种文字分组列），不让用户选到；
        # "均值±标准误"格式的文本列视为数值列（后面会自动解析取均值）
        numeric_like_cols = [c for c in cols if is_numeric_like_column(df[c])]
        excluded_cols = [c for c in cols if c not in numeric_like_cols]
        if excluded_cols:
            st.caption(f"以下列不是数值列，已自动从可选范围中排除：{excluded_cols}")

        selected_cols = st.multiselect(
            "选择参与相关性计算的数值列（至少2列，支持自动解析\"均值±标准误\"格式）",
            numeric_like_cols, default=numeric_like_cols,
        )

        if st.button("生成图表", type="primary", key="heatmap_gen"):
            error_msg = None
            if len(selected_cols) < 2:
                error_msg = "请至少选择2个数值列才能计算相关系数矩阵。"
            elif len(df) < 3:
                error_msg = "样本量过少（少于3行），无法计算有意义的相关系数，请检查数据。"

            if error_msg:
                st.error(error_msg)
            else:
                try:
                    numeric_df = pd.DataFrame(
                        {c: to_numeric_series(df[c]) for c in selected_cols}
                    )
                    corr_df, pval_df = compute_corr_matrix(numeric_df)
                    fig = plot_nature_heatmap(
                        corr_df, pval_df,
                        title=chart_title or None,
                        figsize=figsize,
                        xlabel=xlabel or None, ylabel=ylabel or None,
                    )
                    st.session_state.last_fig = fig
                    st.session_state.last_corr = corr_df
                    st.session_state.last_pval = pval_df
                    st.session_state.last_chart_type = "热图"
                    warn_if_cjk_font_missing(chart_title, xlabel, ylabel, *selected_cols)
                except Exception as e:
                    st.error(f"图表生成过程中出现问题，请检查数据格式是否正确。（详细信息：{e}）")

    else:  # 散点图模式
        cols = list(df.columns)
        numeric_like_cols = [c for c in cols if is_numeric_like_column(df[c])]
        excluded_cols = [c for c in cols if c not in numeric_like_cols]
        if excluded_cols:
            st.caption(f"以下列不是数值列，已自动从可选范围中排除：{excluded_cols}")

        c1, c2 = st.columns(2)
        with c1:
            x_col = st.selectbox("X轴数值列", numeric_like_cols, index=0 if numeric_like_cols else None)
        with c2:
            y_idx = min(1, len(numeric_like_cols) - 1) if numeric_like_cols else None
            y_col = st.selectbox("Y轴数值列", numeric_like_cols, index=y_idx)
        group_col_choice = st.selectbox("按分组着色（可选）", ["（无）"] + cols, index=0)

        if st.button("生成图表", type="primary", key="scatter_gen"):
            error_msg = None
            if len(numeric_like_cols) < 2:
                error_msg = "至少需要2个可用的数值列才能画散点图，请检查数据。"
            elif x_col == y_col:
                error_msg = "X轴和Y轴不能选同一列，请重新选择。"
            elif len(df) < 3:
                error_msg = "样本量过少（少于3行），无法计算有意义的回归线，请检查数据。"

            if error_msg:
                st.error(error_msg)
            else:
                try:
                    plot_df = pd.DataFrame({
                        x_col: to_numeric_series(df[x_col]),
                        y_col: to_numeric_series(df[y_col]),
                    })
                    group_col = None
                    if group_col_choice != "（无）":
                        plot_df[group_col_choice] = df[group_col_choice].values
                        group_col = group_col_choice

                    fig, slope, intercept, r_squared, p_value = plot_nature_scatter(
                        plot_df, x_col, y_col, group_col=group_col,
                        xlabel=xlabel or None, ylabel=ylabel or None,
                        title=chart_title or None,
                        figsize=figsize, palette=palette,
                    )
                    st.session_state.last_fig = fig
                    st.session_state.last_regression = (slope, intercept, r_squared, p_value)
                    st.session_state.last_chart_type = "散点图"
                    cjk_check_texts = [chart_title, xlabel, ylabel, x_col, y_col]
                    if group_col:
                        cjk_check_texts += list(df[group_col].unique())
                    warn_if_cjk_font_missing(*cjk_check_texts)
                except Exception as e:
                    st.error(f"图表生成过程中出现问题，请检查数据格式是否正确。（详细信息：{e}）")


# ============================================================
# 第三步：展示图表 + 统计结果 + 下载
# ============================================================

if st.session_state.get("last_fig") is not None:
    st.header("第三步：查看结果与下载")
    st.pyplot(st.session_state.last_fig)

    show_download_buttons(st.session_state.last_fig, "nature_chart", "chart")

    if st.session_state.get("last_chart_type") == "柱状图" and st.session_state.get("last_bar_mode") == "raw":
        f_stat, p_anova = st.session_state.last_anova
        st.subheader("统计结果")
        st.write(f"单因素方差分析（ANOVA）：**F = {f_stat:.3f}, p = {p_anova:.4g}**")
        st.dataframe(st.session_state.last_summary[["mean", "sem", "count", "letter"]])

        with st.expander("查看 Tukey HSD 事后检验明细"):
            st.dataframe(st.session_state.last_tukey)

        # 统计结果CSV下载：分组摘要 + Tukey明细 合并为两个下载按钮
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "下载统计摘要CSV",
                data=st.session_state.last_summary.to_csv().encode("utf-8-sig"),
                file_name="stats_summary.csv", mime="text/csv",
            )
        with d2:
            st.download_button(
                "下载Tukey事后检验CSV",
                data=st.session_state.last_tukey.to_csv(index=False).encode("utf-8-sig"),
                file_name="tukey_posthoc.csv", mime="text/csv",
            )

    elif st.session_state.get("last_chart_type") == "柱状图" and st.session_state.get("last_bar_mode") == "preprocessed":
        st.subheader("统计结果")
        st.caption("预处理数据模式：图表直接使用你提供的均值/标准误/字母绘制，未做ANOVA或Tukey HSD计算。")
        st.dataframe(st.session_state.last_summary[["mean", "sem", "letter"]])

        st.download_button(
            "下载统计摘要CSV",
            data=st.session_state.last_summary.to_csv().encode("utf-8-sig"),
            file_name="stats_summary.csv", mime="text/csv",
        )

    elif st.session_state.get("last_chart_type") == "箱线图" and st.session_state.get("last_box_mode") == "raw":
        f_stat, p_anova = st.session_state.last_anova
        st.subheader("统计结果")
        st.write(f"单因素方差分析（ANOVA）：**F = {f_stat:.3f}, p = {p_anova:.4g}**")
        st.dataframe(st.session_state.last_summary[["mean", "sem", "count", "letter"]])

        with st.expander("查看 Tukey HSD 事后检验明细"):
            st.dataframe(st.session_state.last_tukey)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "下载统计摘要CSV",
                data=st.session_state.last_summary.to_csv().encode("utf-8-sig"),
                file_name="stats_summary.csv", mime="text/csv",
            )
        with d2:
            st.download_button(
                "下载Tukey事后检验CSV",
                data=st.session_state.last_tukey.to_csv(index=False).encode("utf-8-sig"),
                file_name="tukey_posthoc.csv", mime="text/csv",
            )

    elif st.session_state.get("last_chart_type") == "箱线图" and st.session_state.get("last_box_mode") == "preprocessed":
        st.subheader("统计结果")
        st.caption("预处理数据模式：箱体由原始数据计算，字母（如果提供）直接采用你给的标注，未做ANOVA或Tukey HSD计算。")
        st.dataframe(st.session_state.last_box_summary)

        st.download_button(
            "下载分组描述统计CSV",
            data=st.session_state.last_box_summary.to_csv().encode("utf-8-sig"),
            file_name="box_summary.csv", mime="text/csv",
        )

    elif st.session_state.get("last_chart_type") == "热图":
        st.subheader("统计结果")
        st.write("Pearson 相关系数矩阵：")
        st.dataframe(st.session_state.last_corr.round(3))
        with st.expander("查看显著性 p 值矩阵"):
            st.dataframe(st.session_state.last_pval.round(4))

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "下载相关系数矩阵CSV",
                data=st.session_state.last_corr.to_csv().encode("utf-8-sig"),
                file_name="correlation_matrix.csv", mime="text/csv",
            )
        with d2:
            st.download_button(
                "下载p值矩阵CSV",
                data=st.session_state.last_pval.to_csv().encode("utf-8-sig"),
                file_name="pvalue_matrix.csv", mime="text/csv",
            )

    else:  # 散点图
        slope, intercept, r_squared, p_value = st.session_state.last_regression
        st.subheader("统计结果")
        st.write(
            f"线性回归：**y = {slope:.4g}x + {intercept:.4g}**，"
            f"**R² = {r_squared:.3f}，p = {p_value:.4g}**"
        )
        reg_df = pd.DataFrame({
            "slope": [slope], "intercept": [intercept],
            "r_squared": [r_squared], "p_value": [p_value],
        })
        st.dataframe(reg_df)

        st.download_button(
            "下载回归结果CSV",
            data=reg_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="regression_result.csv", mime="text/csv",
        )
