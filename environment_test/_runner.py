# -*- coding: utf-8 -*-
"""environment_test 包的核心实现。

输入梯形标定板图像 -> 输出 (passed, image, params)：
  - passed : bool，所有 metric 是否同时落在阈值范围内（即标定板已摆正且曝光合适）
  - image  : BGR ndarray，左侧原图 + 右侧上下两张斜率散点图，最右产测面板
  - params : metric 数值列表，顺序见 ``METRIC_NAMES``

算法移植自单文件版 report.py，并改造为：
  · 阈值集中到 thresholds.json（slope < 0.3、最亮梯形亮度 140~220）
  · 统一对外接口 run_all_checks，返回 pass / 图片 / 数据
"""

from __future__ import annotations

import json
import os
from typing import Any

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # noqa: E402  # 包内不弹窗
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402


# ---------------------------------------------------------------------------
# 包路径 / 资源
# ---------------------------------------------------------------------------
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_THRESHOLDS_PATH = os.path.join(_PACKAGE_DIR, "thresholds.json")


def _load_thresholds() -> dict[str, dict[str, float]]:
    with open(_THRESHOLDS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


_THRESHOLDS = _load_thresholds()


# ---------------------------------------------------------------------------
# 算法常量
# ---------------------------------------------------------------------------
BIN = 2            # 读图下采样倍数: 2x2 binning 消除 bayer 马赛克并降噪
FIELD_LIMIT = 0.7  # 只用 0.7 视场以内(到角点距离的归一化半径)的区域做分析
_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

# 散点拟合时剔除过大/过小的残格
_REL_LO = 0.55
_REL_HI = 1.7

# 对外暴露的 metric 顺序（params 列表与此一致）
METRIC_NAMES: tuple[str, ...] = (
    "slope_x", "slope_y", "brightness", "n_cells",
)


# ---------------------------------------------------------------------------
# 视场工具
# ---------------------------------------------------------------------------
def _in_field_cell(cx: float, cy: float, w: int, h: int, limit: float = FIELD_LIMIT) -> bool:
    r = np.hypot(cx - w / 2.0, cy - h / 2.0)
    r_max = np.hypot(w / 2.0, h / 2.0)
    return (r / r_max) <= limit


# ---------------------------------------------------------------------------
# 读图 + 光照归一化
# ---------------------------------------------------------------------------
def _imread_unicode(path: str, flags: int = cv2.IMREAD_GRAYSCALE) -> np.ndarray | None:
    """Unicode 路径安全读图: Windows 下 cv2.imread 不支持非 ASCII 路径,
    改用 np.fromfile + cv2.imdecode 兜底。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def _imread_binned(path: str, bin_factor: int = BIN) -> np.ndarray:
    gray = _imread_unicode(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    if bin_factor <= 1:
        return gray
    h, w = gray.shape
    bh, bw = h // bin_factor * bin_factor, w // bin_factor * bin_factor
    g = gray[:bh, :bw].astype(np.float32)
    g = g.reshape(bh // bin_factor, bin_factor, bw // bin_factor, bin_factor)
    return g.mean(axis=(1, 3)).astype(np.uint8)


def _flatten_illumination(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    k = (max(h, w) // 5) | 1
    bg = np.maximum(cv2.GaussianBlur(gray, (k, k), 0).astype(np.float32), 1)
    return gray.astype(np.float32) / bg


# ---------------------------------------------------------------------------
# 梯形单元提取(黑/白都统计): 腐蚀取种子 + 分水岭切开对角暗桥
# ---------------------------------------------------------------------------
def _split_mask(mask: np.ndarray, f8: np.ndarray, img_area: int, polarity: int,
                erode_it: int = 2) -> list[dict[str, Any]]:
    seeds = cv2.erode(mask, _ELL, iterations=erode_it)
    n_seed, seed_lab = cv2.connectedComponents(seeds)
    if n_seed <= 1:
        return []
    markers = seed_lab.astype(np.int32) + 1
    markers[cv2.dilate(mask, _ELL, iterations=erode_it) == 0] = 1   # 确定背景
    markers[(mask > 0) & (seeds == 0)] = 0                          # 待分配边缘
    cv2.watershed(cv2.cvtColor(f8, cv2.COLOR_GRAY2BGR), markers)

    out: list[dict[str, Any]] = []
    for lbl in range(2, n_seed + 1):
        comp = (markers == lbl).astype(np.uint8)
        if comp.sum() < img_area * 0.0006:
            continue
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < img_area * 0.0006 or area > img_area * 0.04:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        x, y, ww, hh = cv2.boundingRect(c)
        solidity = area / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        rectfill = area / (rw * rh + 1e-6)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True).reshape(-1, 2)
        out.append(dict(cx=cx, cy=cy, area=float(area), polarity=polarity,
                        poly=approx.astype(np.float64),
                        bbox=(int(x), int(y), int(ww), int(hh)),
                        solidity=float(solidity), rectfill=float(rectfill)))
    return out


def _extract_cells_polys(gray: np.ndarray) -> list[dict[str, Any]]:
    """干净的整格梯形(黑+白), 已剔除贴边/被裁/粘连的残格。"""
    h, w = gray.shape
    flat = _flatten_illumination(gray)
    f8 = np.clip(flat / (np.median(flat) * 1.6) * 255, 0, 255).astype(np.uint8)
    _, otsu = cv2.threshold(f8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ia = h * w
    cells = (_split_mask(otsu, f8, ia, 1) +          # 白格(亮)
             _split_mask(255 - otsu, f8, ia, 0))     # 黑格(暗)
    if not cells:
        return []
    med = float(np.median([c["area"] for c in cells]))
    side = float(np.sqrt(med))
    margin = max(2.0, 0.15 * side)
    out: list[dict[str, Any]] = []
    for c in cells:
        x, y, ww, hh = c["bbox"]
        if (x <= margin or y <= margin or
                x + ww >= w - 1 - margin or y + hh >= h - 1 - margin):
            continue
        rel = c["area"] / med
        if rel < 0.55 or rel > 1.7:
            continue
        if c["solidity"] < 0.90:
            continue
        if c["rectfill"] < 0.70:
            continue
        if not _in_field_cell(c["cx"], c["cy"], w, h):
            continue
        out.append(c)
    return out


def _extract_cells_array(gray: np.ndarray) -> np.ndarray:
    cells = _extract_cells_polys(gray)
    if not cells:
        return np.array([], dtype=np.float64).reshape(0, 4)
    return np.array([[c["cx"], c["cy"], c["area"], c["polarity"]]
                     for c in cells], dtype=np.float64)


# ---------------------------------------------------------------------------
# 斜率拟合: 梯形相对面积 vs 归一化位置
# ---------------------------------------------------------------------------
def _fit_slope(cells: np.ndarray, w: int, h: int) -> dict[str, Any]:
    """返回横向 / 纵向斜率与散点数据。

    斜率 = 相对面积随归一化位置的一次拟合系数，几何含义是梯形面积沿该方向
    「近大远小」的程度：sx 量水平方向(左右是否一边大一边小)、sy 量垂直方向。
    斜率≈0 表示面积处处相等(已对正)，斜率越大表示倾斜越厉害。
    """
    if len(cells) < 2:
        empty = np.array([])
        return dict(sx=0.0, sy=0.0, x=empty, y=empty, a=empty,
                    bx=1.0, by=1.0, xd=empty, yd=empty,
                    sx_d=0.0, bx_d=1.0, sy_d=0.0, by_d=1.0)
    med = np.median(cells[:, 2])
    rel_all = cells[:, 2] / med
    keep = (rel_all > _REL_LO) & (rel_all < _REL_HI)
    c = cells[keep]
    if len(c) < 2:
        c = cells
    x = (c[:, 0] - w / 2.0) / ((w + h) / 2.0)
    y = (c[:, 1] - h / 2.0) / ((w + h) / 2.0)
    a = c[:, 2] / np.median(c[:, 2])
    sx, bx = (np.polyfit(x, a, 1) if len(x) > 2 else (0.0, 1.0))
    sy, by = (np.polyfit(y, a, 1) if len(y) > 2 else (0.0, 1.0))
    # 显示坐标：把位置统一成 0~1（0=左/上，1=右/下），仅用于画图，不影响指标 sx/sy。
    # 同时把拟合线换算到该显示坐标系，保证线和散点一致。
    s = (w + h) / 2.0
    xd = c[:, 0] / w
    yd = c[:, 1] / h
    sx_d = sx * w / s
    bx_d = bx - sx_d * 0.5
    sy_d = sy * h / s
    by_d = by - sy_d * 0.5
    return dict(sx=float(sx), sy=float(sy), x=x, y=y, a=a,
                bx=float(bx), by=float(by),
                xd=xd, yd=yd,
                sx_d=float(sx_d), bx_d=float(bx_d),
                sy_d=float(sy_d), by_d=float(by_d))


# ---------------------------------------------------------------------------
# 最亮梯形亮度（曝光检测）
# ---------------------------------------------------------------------------
def _cell_mean_brightness(gray: np.ndarray, c: dict[str, Any]) -> float:
    """单个梯形内部平均亮度(原图灰度)。略微腐蚀避开边缘过渡像素。"""
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [c["poly"].astype(np.int32)], 255)
    eroded = cv2.erode(mask, _ELL, iterations=1)
    vals = gray[eroded > 0]
    if vals.size == 0:
        vals = gray[mask > 0]
    return float(vals.mean()) if vals.size else 0.0


def _brightest_cell_brightness(gray: np.ndarray, polys: list[dict[str, Any]]
                               ) -> tuple[float, dict[str, Any] | None]:
    """返回亮度最高梯形内部的平均亮度(原图灰度)及该梯形。"""
    if not polys:
        return 0.0, None
    best_b = -1.0
    best_c: dict[str, Any] | None = None
    for c in polys:
        b = _cell_mean_brightness(gray, c)
        if b > best_b:
            best_b, best_c = b, c
    return (best_b if best_b >= 0 else 0.0), best_c


# ---------------------------------------------------------------------------
# 分析单张图
# ---------------------------------------------------------------------------
def _analyze(path: str) -> dict[str, Any]:
    gray = _imread_binned(path)
    h, w = gray.shape
    cells = _extract_cells_array(gray)
    polys = _extract_cells_polys(gray)
    fit = _fit_slope(cells, w, h)
    brightness, bright_cell = _brightest_cell_brightness(gray, polys)
    return dict(
        path=path.replace("\\", "/"), shape=[h, w],
        slope_x=fit["sx"], slope_y=fit["sy"],
        brightness=brightness, bright_cell=bright_cell,
        img_center=[w / 2.0, h / 2.0],
        _gray=gray, _cells=cells, _cellpolys=polys, _fit=fit,
    )


# ---------------------------------------------------------------------------
# 阈值检查
# ---------------------------------------------------------------------------
def _metric_in_range(value: float, cfg: dict[str, float]) -> tuple[bool, float | None, float | None]:
    has_min = "min" in cfg
    has_max = "max" in cfg
    if not has_min and not has_max:
        raise ValueError("threshold config must contain at least one of 'min' / 'max'")
    min_v = float(cfg["min"]) if has_min else None
    max_v = float(cfg["max"]) if has_max else None
    ok = True
    if min_v is not None and value < min_v:
        ok = False
    if max_v is not None and value > max_v:
        ok = False
    return ok, min_v, max_v


def _format_threshold(min_v: float | None, max_v: float | None, fmt: str) -> str:
    if min_v is not None and max_v is not None:
        return f"[{fmt.format(min_v)}, {fmt.format(max_v)}]"
    if max_v is not None:
        return f"<= {fmt.format(max_v)}"
    if min_v is not None:
        return f">= {fmt.format(min_v)}"
    return "-"


def _mk_item(name: str, status: str, measured: str, threshold: str, note: str = "") -> dict[str, str]:
    return {"name": name, "status": status, "measured": measured,
            "threshold": threshold, "note": note}


# name -> (中文名, 单位, 数值格式)
_METRIC_DISPLAY: dict[str, tuple[str, str, str]] = {
    "slope_x":    ("水平倾斜 k", "",  "{:.3f}"),
    "slope_y":    ("垂直倾斜 k", "",  "{:.3f}"),
    "brightness": ("最亮梯形亮度",      "",  "{:.1f}"),
    "n_cells":    ("有效梯形数",        "",  "{:.0f}"),
}

# metric -> thresholds.json 中的阈值键。水平/垂直斜率共用同一个 "slope" 阈值。
_METRIC_THRESHOLD_KEY: dict[str, str] = {
    "slope_x":    "slope",
    "slope_y":    "slope",
    "brightness": "brightness",
    "n_cells":    "n_cells",
}

_SECTIONS_LAYOUT: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("倾斜检测", ("slope_x", "slope_y")),
    ("亮度检测",                   ("brightness",)),
    ("检测有效性",                 ("n_cells",)),
)


def _build_status_tag(values: dict[str, float], overall_pass: bool) -> str:
    """根据各指标是否超阈值，生成具体的状态文案（区分没摆正 / 曝光异常 / 梯形不足）。"""
    if overall_pass:
        return "已摆正，曝光正常"
    reasons: list[str] = []
    slope_cfg = _THRESHOLDS.get("slope")
    if slope_cfg is not None and not (
        _metric_in_range(values["slope_x"], slope_cfg)[0]
        and _metric_in_range(values["slope_y"], slope_cfg)[0]
    ):
        reasons.append("没摆正")
    bright_cfg = _THRESHOLDS.get("brightness")
    if bright_cfg is not None and not _metric_in_range(values["brightness"], bright_cfg)[0]:
        reasons.append("曝光异常")
    cells_cfg = _THRESHOLDS.get("n_cells")
    if cells_cfg is not None and not _metric_in_range(values["n_cells"], cells_cfg)[0]:
        reasons.append("梯形不足")
    return " / ".join(reasons) if reasons else "检测异常"


def _build_sections(values: dict[str, float]) -> tuple[list[tuple[str, list[dict[str, str]]]], bool]:
    sections: list[tuple[str, list[dict[str, str]]]] = []
    overall_pass = True
    for sec_title, names in _SECTIONS_LAYOUT:
        items: list[dict[str, str]] = []
        for name in names:
            key = _METRIC_THRESHOLD_KEY.get(name)
            cfg = _THRESHOLDS.get(key) if key else None
            cn_name, unit, fmt = _METRIC_DISPLAY.get(name, (name, "", "{:.4f}"))
            value = float(values[name])
            measured = fmt.format(value) + (f" {unit}" if unit else "")
            if cfg is None:
                items.append(_mk_item(cn_name, "SKIP", measured, "-", "参考"))
                continue
            ok, lo, hi = _metric_in_range(value, cfg)
            threshold = _format_threshold(lo, hi, fmt)
            note = "" if ok else "超出范围"
            items.append(_mk_item(cn_name, "PASS" if ok else "FAIL", measured, threshold, note))
            if not ok:
                overall_pass = False
        sections.append((sec_title, items))
    return sections, overall_pass


# ---------------------------------------------------------------------------
# 版面：从左到右 [检测框 | 两张散点 | 产测面板]，顶部一条标题栏。
#   · 检测框固定 4:3、高 800，原图按高度撑满、宽度不足处用黑边补齐。
#   · 散点列与检测框等高(800)，上下各一张图。
#   · 右侧产测面板同样等高。
#   所有 cv2 / matplotlib 都直接按目标像素绘制，仅做拼接 / 黑边，无 resize 缩放。
# ---------------------------------------------------------------------------
PHI = 1.6180339887498949

_FIG_DPI = 100
_HEADER_HEIGHT = 48
_SEP_WIDTH = 2

_DET_BOX_H = 800                                  # 检测框高度
_DET_BOX_W = int(round(_DET_BOX_H * 4 / 3))       # 1067, 4:3 检测框宽度
_PLOT_W = 440                                     # 散点列宽度(上下两张)
_PANEL_WIDTH = 520                                # 右侧产测面板宽度

_OUTPUT_HEIGHT = _HEADER_HEIGHT + _DET_BOX_H
_OUTPUT_WIDTH = _DET_BOX_W + _PLOT_W + _PANEL_WIDTH + 2 * _SEP_WIDTH


# ---------------------------------------------------------------------------
# 左侧可视化（matplotlib 渲染：原图 + 两张散点）
# ---------------------------------------------------------------------------
_CN_FONT_FAMILY = [
    "Microsoft YaHei", "SimHei", "Microsoft JhengHei",
    "Noto Sans CJK SC", "WenQuanYi Micro Hei", "PingFang SC",
    "Arial", "DejaVu Sans",
]
_PLOT_RC = {
    "font.family":        "sans-serif",
    "font.sans-serif":    _CN_FONT_FAMILY,
    "axes.unicode_minus": False,
    "font.size":          10,
    "axes.titlesize":     12,
    "axes.labelsize":     10,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
    "lines.antialiased":  True,
}


def _fig_to_rgb_image(fig: Any) -> np.ndarray:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return np.asarray(buf[:, :, :3], dtype=np.uint8)


def _draw_annot(ax: Any, m: dict[str, Any], passed: bool, full_bleed: bool = False,
                disp_scale: float = 1.0) -> None:
    gray = m["_gray"]; h, w = gray.shape
    polys = m["_cellpolys"]
    areas = np.array([c["area"] for c in polys]) if polys else np.array([1.0])
    side = float(np.sqrt(np.median(areas)))
    # 字号按"最终显示出来的梯形大小"(side*disp_scale)算，
    # 这样不同分辨率的图缩放进检测框后，梯形里的字看起来一样大。
    fs = float(np.clip(side * disp_scale * 0.208, 8.0, 22.0))
    ax.imshow(gray, cmap="gray", interpolation="nearest")
    cx, cy = m["img_center"]
    ax.axhline(cy, color="#ff5555", lw=0.6, alpha=0.6)
    ax.axvline(cx, color="#ff5555", lw=0.6, alpha=0.6)
    r_field = FIELD_LIMIT * float(np.hypot(w / 2.0, h / 2.0))
    ax.add_patch(plt.Circle((cx, cy), r_field, fill=False,
                            edgecolor="#ff9900", lw=1.0, ls="--", alpha=0.9))
    for c in polys:
        edge = "#19d219" if c["polarity"] == 1 else "#19d2d2"
        ax.add_patch(MplPolygon(c["poly"], closed=True, fill=False,
                                edgecolor=edge, lw=0.7, alpha=0.9))
        ax.text(c["cx"], c["cy"], f"{int(round(c['area']))}", color="#ffe000",
                fontsize=fs, ha="center", va="center", fontweight="bold")
    # 用洋红描出"最亮梯形"(亮度检测对象)。
    bc = m.get("bright_cell")
    if bc is not None:
        ax.add_patch(MplPolygon(bc["poly"], closed=True, fill=False,
                                edgecolor="#ff2fb0", lw=1.6, alpha=0.95))
    if not full_bleed:
        tag = "摆正 OK" if passed else "没摆正/曝光异常"
        ax.set_title(f"原图 + 梯形轮廓 (洋红=最亮梯形)  ->  {tag}", pad=6)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_xticks([]); ax.set_yticks([])
    if full_bleed:
        # 撑满整个坐标轴（figsize 已按图像比例设置，不会变形）。
        ax.set_aspect("auto")
        for sp in ax.spines.values():
            sp.set_visible(False)
        # 注明：梯形里的黄色数字就是该梯形的面积。
        ax.text(0.012, 0.985, "黄色数字 = 梯形面积",
                transform=ax.transAxes, ha="left", va="top",
                color="#ffe000", fontsize=12, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#000000", ec="none", alpha=0.55))


def _draw_scatter(ax: Any, t: np.ndarray, a: np.ndarray, slope: float,
                  slope_d: float, b_d: float, lab: str, thr: float, title: str,
                  near_far: tuple[str, str] = ("", "")) -> None:
    """画「相对面积 vs 位置」散点 + 一次拟合线（位置用 0~1 显示坐标）。

    斜率 = 面积随位置的线性变化率，即「一边大一边小」的程度，本质是在量
    梯形面积沿该方向是否「近大远小」(透视前缩)：
      · 斜率 ≈ 0  -> 各处面积一样大(拟合线≈水平) -> 该方向已对正；
      · 斜率 ≠ 0  -> 面积一头大一头小 -> 相机相对标定板在该方向倾斜了。
    ``slope`` 为指标斜率(归一化坐标，与阈值比较)，``slope_d/b_d`` 是换算到
    0~1 显示坐标后的拟合线参数。``near_far`` 给出负端/正端名称(如 ("左","右"))。
    """
    neg_end, pos_end = near_far
    if t.size:
        ax.scatter(t, a, s=16, c="#2b7bba")
        if t.size > 2:
            xx = np.linspace(0.0, 1.0, 10)
            ok = abs(slope) < thr
            # 斜率符号 -> 面积更大("近")的那一侧
            if abs(slope) < 1e-6 or not (neg_end and pos_end):
                trend = ""
            else:
                big = pos_end if slope > 0 else neg_end
                trend = f"  {big}侧偏大"
            ax.plot(xx, slope_d * xx + b_d, color=("#2e9e5b" if ok else "#d9534f"),
                    lw=2.2,
                    label=f"斜率 k={slope:+.3f} ({'OK' if ok else 'FAIL'}){trend}")
            ax.legend(loc="upper right")
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_title(title, pad=6)
    ax.set_xlabel(lab, labelpad=3)
    ax.set_ylabel("相对面积 (面积/中位面积)", labelpad=3)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.7, 1.3)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.grid(alpha=0.3)


def _render_detection_box(m: dict[str, Any], passed: bool) -> np.ndarray:
    """渲染原图 + 梯形标注，按高度撑满 4:3 检测框，多余宽度用黑边补齐。"""
    gray = m["_gray"]; h, w = gray.shape
    # "contain" 适配：在框内最大化保留比例。常见 4:3 原图会正好撑满高度。
    scale = min(_DET_BOX_W / float(w), _DET_BOX_H / float(h))
    iw = max(1, int(round(w * scale)))
    ih = max(1, int(round(h * scale)))
    with plt.rc_context(_PLOT_RC):
        fig = plt.figure(figsize=(iw / _FIG_DPI, ih / _FIG_DPI), dpi=_FIG_DPI)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        _draw_annot(ax, m, passed, full_bleed=True, disp_scale=scale)
        rgb = _fig_to_rgb_image(fig)
        plt.close(fig)
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    box = np.zeros((_DET_BOX_H, _DET_BOX_W, 3), dtype=np.uint8)
    ih, iw = img.shape[:2]
    ih, iw = min(ih, _DET_BOX_H), min(iw, _DET_BOX_W)
    y0 = (_DET_BOX_H - ih) // 2
    x0 = (_DET_BOX_W - iw) // 2
    box[y0:y0 + ih, x0:x0 + iw] = img[:ih, :iw]
    return box


def _render_plots_column(m: dict[str, Any], slope_thr: float) -> np.ndarray:
    """上下两张散点图，整列与检测框等高 (_DET_BOX_H)。"""
    fit = m["_fit"]
    with plt.rc_context(_PLOT_RC):
        fig = plt.figure(figsize=(_PLOT_W / _FIG_DPI, _DET_BOX_H / _FIG_DPI),
                         dpi=_FIG_DPI)
        gs = fig.add_gridspec(2, 1)
        ax_h = fig.add_subplot(gs[0, 0])
        _draw_scatter(ax_h, fit["xd"], fit["a"], fit["sx"], fit["sx_d"], fit["bx_d"],
                      "水平位置 (0=左  →  1=右)", slope_thr,
                      "水平方向梯形面积",
                      near_far=("左", "右"))
        ax_v = fig.add_subplot(gs[1, 0])
        _draw_scatter(ax_v, fit["yd"], fit["a"], fit["sy"], fit["sy_d"], fit["by_d"],
                      "垂直位置 (0=上  →  1=下)", slope_thr,
                      "垂直方向梯形面积",
                      near_far=("上", "下"))
        fig.tight_layout(pad=1.2, h_pad=1.8)
        rgb = _fig_to_rgb_image(fig)
        plt.close(fig)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# 右侧产测项目面板（中文，PIL 绘制）
# ---------------------------------------------------------------------------
_STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "PASS": (60, 200, 60),
    "FAIL": (60, 80, 230),
    "SKIP": (160, 160, 160),
}
_STATUS_TEXT_CN = {"PASS": "通过", "FAIL": "失败", "SKIP": "参考"}

_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    r"/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    r"/System/Library/Fonts/PingFang.ttc",
)
_FONT_BOLD_CANDIDATES = (
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
)
_FONT_PATH = next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
_FONT_PATH_BOLD = next((p for p in _FONT_BOLD_CANDIDATES if os.path.exists(p)), _FONT_PATH)
_FONT_CACHE: dict[tuple[int, bool], Any] = {}


def _get_font(size: int, bold: bool = False) -> Any:
    key = (size, bool(bold))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    path = _FONT_PATH_BOLD if bold else _FONT_PATH
    if path is None:
        font = ImageFont.load_default()
    else:
        try:
            font = ImageFont.truetype(path, size)
        except Exception:
            font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _put_text(img: np.ndarray, text: str, org: tuple[int, int],
              color: tuple[int, int, int], size: int = 16, bold: bool = False,
              align: str = "left") -> None:
    font = _get_font(size, bold=bold)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x, y = org
    if align == "right":
        x = x - tw
    elif align == "center":
        x = x - tw // 2
    y_top = int(y) - th
    draw.text((int(x), y_top), text, font=font,
              fill=(int(color[2]), int(color[1]), int(color[0])))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _draw_test_panel(sections: list[tuple[str, list[dict[str, str]]]],
                     overall_pass: bool, panel_w: int, panel_h: int) -> np.ndarray:
    """在固定 (panel_h, panel_w) 画布上原生绘制面板，内容垂直居中。"""
    pad_x = 22
    title_h = 64
    line_h = 44
    section_head_h = 46
    section_gap = 18

    n_items = sum(len(its) for _, its in sections)
    content_h = (
        title_h + section_gap
        + len(sections) * (section_head_h + 6 + section_gap)
        + n_items * line_h
    )
    panel = np.full((panel_h, panel_w, 3), 24, dtype=np.uint8)

    title_y = 44
    _put_text(panel, "环境检测项目", (pad_x, title_y), (235, 235, 235), size=27, bold=True)
    overall_text = f"总判定: {'通过' if overall_pass else '失败'}"
    overall_color = _STATUS_COLORS["PASS" if overall_pass else "FAIL"]
    _put_text(panel, overall_text, (panel_w - pad_x, title_y),
              overall_color, size=27, bold=True, align="right")
    cv2.line(panel, (pad_x, title_h - 6), (panel_w - pad_x, title_h - 6), (110, 110, 110), 1)

    col_name_x = pad_x
    col_measured_right = int(panel_w * 0.50)
    col_threshold_x = col_measured_right + 14
    col_status_right = panel_w - pad_x

    section_color = (170, 200, 255)
    # 内容整体在面板内垂直居中（去掉标题分隔线以下的留白对称分配）。
    y = title_h + max(section_gap, (panel_h - content_h) // 2)

    for sec_title, items in sections:
        head_baseline = y + section_head_h - 10
        bar_top = y + 8
        bar_bottom = y + section_head_h - 6
        cv2.rectangle(panel, (pad_x - 8, bar_top), (pad_x - 3, bar_bottom), section_color, -1)
        _put_text(panel, sec_title, (pad_x + 6, head_baseline), section_color, size=22, bold=True)
        sub_sep_y = y + section_head_h - 3
        cv2.line(panel, (pad_x, sub_sep_y), (panel_w - pad_x, sub_sep_y), (70, 70, 90), 1)
        y += section_head_h + 6

        for it in items:
            color = _STATUS_COLORS.get(it["status"], (220, 220, 220))
            status_cn = _STATUS_TEXT_CN.get(it["status"], it["status"])
            _put_text(panel, it["name"], (col_name_x, y + line_h - 12), color, size=18)
            _put_text(panel, it["measured"], (col_measured_right, y + line_h - 12),
                      color, size=18, align="right")
            _put_text(panel, it["threshold"], (col_threshold_x, y + line_h - 12),
                      (210, 210, 210), size=17)
            _put_text(panel, f"[{status_cn}]", (col_status_right, y + line_h - 12),
                      color, size=19, bold=True, align="right")
            y += line_h
        y += section_gap

    return panel


# ---------------------------------------------------------------------------
# 拼接：[检测框 | 散点列 | 面板] 等高拼接，顶部加标题栏（全部原生像素，无 resize）
# ---------------------------------------------------------------------------
def _compose_combined_image(det_box: np.ndarray, plots: np.ndarray,
                            panel: np.ndarray, title: str, passed: bool,
                            tag: str) -> np.ndarray:
    det_box = _fit_exact(det_box, _DET_BOX_H, _DET_BOX_W, fill=0)
    plots = _fit_exact(plots, _DET_BOX_H, _PLOT_W, fill=255)
    panel = _fit_exact(panel, _DET_BOX_H, _PANEL_WIDTH, fill=24)
    sep = np.full((_DET_BOX_H, _SEP_WIDTH, 3), 70, dtype=np.uint8)
    body = np.hstack([det_box, sep, plots, sep, panel])

    header = np.zeros((_HEADER_HEIGHT, body.shape[1], 3), dtype=np.uint8)
    _put_text(header, title, (16, 33), (255, 255, 255), size=22, bold=True)
    _put_text(header, "检测原理：梯形面积应该一致，相机越倾斜，梯形面积差异越大",
              (body.shape[1] // 2, 32), (180, 200, 230), size=17, align="center")
    tag_color = _STATUS_COLORS["PASS" if passed else "FAIL"]
    _put_text(header, tag, (body.shape[1] - 16, 33), tag_color,
              size=22, bold=True, align="right")
    cv2.line(header, (0, _HEADER_HEIGHT - 1), (body.shape[1], _HEADER_HEIGHT - 1),
             (70, 70, 70), 1)
    return np.vstack([header, body])


def _fit_exact(img: np.ndarray, h: int, w: int, fill: int) -> np.ndarray:
    """把图像精确对齐到 (h, w)：多了裁掉、少了补底色。仅整数像素增删，不缩放。"""
    ih, iw = img.shape[:2]
    if ih > h:
        img = img[:h]
    elif ih < h:
        img = np.vstack([img, np.full((h - ih, iw, 3), fill, dtype=np.uint8)])
    ih, iw = img.shape[:2]
    if iw > w:
        img = img[:, :w]
    elif iw < w:
        img = np.hstack([img, np.full((ih, w - iw, 3), fill, dtype=np.uint8)])
    return img


# ---------------------------------------------------------------------------
# 对外接口
# ---------------------------------------------------------------------------
def run_all_checks(image_path: str) -> tuple[bool, np.ndarray, list[float]]:
    """对一张梯形标定板图做「摆正 + 曝光」环境检测。

    参数
    ----
    image_path : str
        标定板图像路径（pgm / png / jpg 等，绝对或相对路径均可）。

    返回
    ----
    tuple ``(passed, image, params)``:
        passed : bool
            所有 metric 同时落在阈值范围内（标定板摆正且曝光合适，可开始清晰度测试）。
        image : numpy.ndarray
            BGR 图像：左侧为原图(叠加梯形轮廓，洋红标出最亮梯形)，
            右侧上下两张「相对面积 vs 位置」散点+斜率拟合
            (上=水平方向是否近大远小、下=垂直方向是否近大远小)，
            最右为环境检测项目面板(摆正判定 / 亮度检测 / 检测有效性)。
        params : list[float]
            metric 数值，顺序固定为 ``METRIC_NAMES``：
            ``[slope_x, slope_y, brightness, n_cells]``。
            slope_x / slope_y 为「相对面积 vs 归一化位置」一次拟合斜率绝对值，
            即梯形面积沿水平 / 垂直方向「近大远小」的程度(越大越没摆正)，
            两者共用同一斜率阈值；brightness = 最亮梯形内部平均灰度。
    """
    abs_path = image_path if os.path.isabs(image_path) else os.path.abspath(image_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"找不到输入图像: {abs_path}")

    m = _analyze(abs_path)
    slope_x = abs(m["slope_x"])
    slope_y = abs(m["slope_y"])
    values: dict[str, float] = {
        "slope_x":    slope_x,
        "slope_y":    slope_y,
        "brightness": m["brightness"],
        "n_cells":    float(len(m["_cells"])),
    }

    sections, overall_pass = _build_sections(values)
    status_tag = _build_status_tag(values, overall_pass)

    slope_thr = float(_THRESHOLDS.get("slope", {}).get("max", 0.3))
    panel = _draw_test_panel(sections, overall_pass, _PANEL_WIDTH, _DET_BOX_H)
    det_box = _render_detection_box(m, overall_pass)
    plots = _render_plots_column(m, slope_thr)
    title = f"环境检测  |  {os.path.basename(abs_path)}"
    image = _compose_combined_image(det_box, plots, panel, title, overall_pass, status_tag)

    params: list[float] = [float(values[name]) for name in METRIC_NAMES]
    return bool(overall_pass), image, params
