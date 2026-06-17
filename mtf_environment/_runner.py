# -*- coding: utf-8 -*-
"""mtf_environment 包的核心实现。

输入梯形标定板图像 -> 输出 (passed, image, params)：
  - passed : bool，所有 metric 是否同时落在阈值范围内（即标定板已摆正且曝光合适）
  - image  : BGR ndarray，左侧原图 + 右侧上下两张斜率散点图，最右产测面板
  - params : metric 数值列表，顺序见 ``METRIC_NAMES``

算法移植自单文件版 report.py，并改造为：
  · 阈值集中到 thresholds.json（slope < 0.3、最大梯形亮度 140~220）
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
    "slope_x", "slope_y", "slope_max", "brightness", "n_cells",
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
    """返回横向 / 纵向斜率与散点数据。斜率 = 相对面积随归一化位置的一次拟合系数。"""
    if len(cells) < 2:
        return dict(sx=0.0, sy=0.0, x=np.array([]), y=np.array([]),
                    a=np.array([]), bx=1.0, by=1.0)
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
    return dict(sx=float(sx), sy=float(sy), x=x, y=y, a=a,
                bx=float(bx), by=float(by))


# ---------------------------------------------------------------------------
# 最大梯形亮度（曝光检测）
# ---------------------------------------------------------------------------
def _largest_cell_brightness(gray: np.ndarray, polys: list[dict[str, Any]]
                             ) -> tuple[float, dict[str, Any] | None]:
    """返回面积最大梯形内部的平均亮度(原图灰度)及该梯形。"""
    if not polys:
        return 0.0, None
    c = max(polys, key=lambda cc: cc["area"])
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [c["poly"].astype(np.int32)], 255)
    # 略微腐蚀, 避开梯形边缘的过渡像素, 只取内部纯色区域。
    mask = cv2.erode(mask, _ELL, iterations=1)
    vals = gray[mask > 0]
    if vals.size == 0:
        vals = gray[cv2.fillPoly(np.zeros(gray.shape, np.uint8),
                                 [c["poly"].astype(np.int32)], 255) > 0]
    return float(vals.mean()) if vals.size else 0.0, c


# ---------------------------------------------------------------------------
# 分析单张图
# ---------------------------------------------------------------------------
def _analyze(path: str) -> dict[str, Any]:
    gray = _imread_binned(path)
    h, w = gray.shape
    cells = _extract_cells_array(gray)
    polys = _extract_cells_polys(gray)
    fit = _fit_slope(cells, w, h)
    brightness, bright_cell = _largest_cell_brightness(gray, polys)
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
    "slope_x":    ("水平斜率 |kx|", "",  "{:.3f}"),
    "slope_y":    ("垂直斜率 |ky|", "",  "{:.3f}"),
    "slope_max":  ("最大斜率",      "",  "{:.3f}"),
    "brightness": ("最大梯形亮度",  "",  "{:.1f}"),
    "n_cells":    ("有效梯形数",    "",  "{:.0f}"),
}

# metric -> thresholds.json 中的阈值键。水平/垂直斜率共用同一个 "slope" 阈值。
_METRIC_THRESHOLD_KEY: dict[str, str] = {
    "slope_x":    "slope",
    "slope_y":    "slope",
    "brightness": "brightness",
    "n_cells":    "n_cells",
}

_SECTIONS_LAYOUT: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("摆正判定(斜率)", ("slope_x", "slope_y", "slope_max")),
    ("亮度检测",       ("brightness",)),
    ("检测有效性",     ("n_cells",)),
)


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
# 版面：黄金比例分割，原生像素绘制（不缩放）。
#   总宽 1600 -> 整体取黄金矩形 1600 x round(1600/φ)。
#   横向: 左视觉区(主) : 右面板(次) = φ : 1。
#   左视觉区内部: 原图(主) : 两张散点(次) = φ : 1。
#   所有 cv2 / matplotlib 都直接按目标像素绘制，无任何 resize。
# ---------------------------------------------------------------------------
PHI = 1.6180339887498949

_OUTPUT_WIDTH = 1600
_OUTPUT_HEIGHT = int(round(_OUTPUT_WIDTH / PHI))               # 989, 整体黄金矩形
_HEADER_HEIGHT = 46
_PANEL_SEP_WIDTH = 2
_LEFT_WIDTH = int(round(_OUTPUT_WIDTH / PHI))                  # 989, 左视觉区(主)
_PANEL_WIDTH = _OUTPUT_WIDTH - _LEFT_WIDTH - _PANEL_SEP_WIDTH  # 609, 右面板(次)
_LEFT_BODY_H = _OUTPUT_HEIGHT - _HEADER_HEIGHT                 # 943, 左 figure 像素高
_FIG_DPI = 100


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


def _draw_annot(ax: Any, m: dict[str, Any], passed: bool) -> None:
    gray = m["_gray"]; h, w = gray.shape
    polys = m["_cellpolys"]
    areas = np.array([c["area"] for c in polys]) if polys else np.array([1.0])
    side = float(np.sqrt(np.median(areas)))
    fs = float(np.clip(side * 0.16, 4.0, 9.0))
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
    # 用洋红描出"最大梯形"(亮度检测对象)。
    bc = m.get("bright_cell")
    if bc is not None:
        ax.add_patch(MplPolygon(bc["poly"], closed=True, fill=False,
                                edgecolor="#ff2fb0", lw=1.6, alpha=0.95))
    tag = "摆正 OK" if passed else "没摆正/曝光异常"
    ax.set_title(f"原图 + 梯形轮廓 (洋红=最大梯形)  ->  {tag}", pad=6)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_xticks([]); ax.set_yticks([])


def _draw_scatter(ax: Any, t: np.ndarray, a: np.ndarray, slope: float, b: float,
                  lab: str, thr: float, title: str) -> None:
    if t.size:
        ax.scatter(t, a, s=16, c="#2b7bba")
        if t.size > 2:
            xx = np.linspace(t.min(), t.max(), 10)
            ok = abs(slope) < thr
            ax.plot(xx, slope * xx + b, color=("#2e9e5b" if ok else "#d9534f"),
                    lw=2.2, label=f"slope={slope:+.3f} ({'OK' if ok else 'FAIL'})")
            ax.legend(loc="upper right")
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)
    ax.set_title(title, pad=6)
    ax.set_xlabel(lab, labelpad=3)
    ax.set_ylabel("相对面积", labelpad=3)
    ax.grid(alpha=0.3)


def _render_visual_left(m: dict[str, Any], passed: bool, slope_thr: float) -> np.ndarray:
    """原生像素绘制: figsize × dpi = (_LEFT_WIDTH, _LEFT_BODY_H)，无任何缩放。"""
    fit = m["_fit"]
    with plt.rc_context(_PLOT_RC):
        fig = plt.figure(figsize=(_LEFT_WIDTH / _FIG_DPI, _LEFT_BODY_H / _FIG_DPI),
                         dpi=_FIG_DPI)
        # 横向黄金分割: 原图(主) : 散点(次) = φ : 1。
        gs = fig.add_gridspec(2, 2, width_ratios=[PHI, 1.0])
        ax_img = fig.add_subplot(gs[:, 0]); _draw_annot(ax_img, m, passed)
        ax_h = fig.add_subplot(gs[0, 1])
        _draw_scatter(ax_h, fit["x"], fit["a"], fit["sx"], fit["bx"],
                      "水平位置 (左- / 右+)", slope_thr, "水平斜率")
        ax_v = fig.add_subplot(gs[1, 1])
        _draw_scatter(ax_v, fit["y"], fit["a"], fit["sy"], fit["by"],
                      "垂直位置 (上- / 下+)", slope_thr, "垂直斜率")

        fig.tight_layout(pad=1.0, w_pad=1.0, h_pad=1.2)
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
# 拼接：左 visual + 右 panel（全部原生像素，仅做拼接，无 resize）
# ---------------------------------------------------------------------------
def _compose_combined_image(visual_left_bgr: np.ndarray, panel: np.ndarray,
                            title: str) -> np.ndarray:
    header = np.zeros((_HEADER_HEIGHT, _LEFT_WIDTH, 3), dtype=np.uint8)
    _put_text(header, title, (14, 32), (255, 255, 255), size=22, bold=True)
    # 左侧 = header + figure，应当恰好等于 _OUTPUT_HEIGHT；做一次性裁/补对齐高度。
    left = np.vstack([header, visual_left_bgr])
    left = _fit_height(left, _OUTPUT_HEIGHT, fill=0)
    panel = _fit_height(panel, _OUTPUT_HEIGHT, fill=24)
    sep = np.full((_OUTPUT_HEIGHT, _PANEL_SEP_WIDTH, 3), 70, dtype=np.uint8)
    return np.hstack([left, sep, panel])


def _fit_height(img: np.ndarray, h: int, fill: int) -> np.ndarray:
    """把图像高度对齐到 h：多了裁掉、少了补底色。仅整数像素增删，不缩放。"""
    cur = img.shape[0]
    if cur == h:
        return img
    if cur > h:
        return img[:h]
    pad = np.full((h - cur, img.shape[1], 3), fill, dtype=np.uint8)
    return np.vstack([img, pad])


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
            所有 metric 同时落在阈值范围内（标定板摆正且曝光合适，可开始 MTF 测试）。
        image : numpy.ndarray
            BGR 图像：左侧为原图(叠加梯形轮廓，洋红标出最大梯形)，
            右侧上下两张「相对面积 vs 位置」散点+斜率拟合(上=水平、下=垂直)，
            最右为环境检测项目面板(摆正判定 / 亮度检测 / 检测有效性)。
        params : list[float]
            metric 数值，顺序固定为 ``METRIC_NAMES``：
            ``[slope_x, slope_y, slope_max, brightness, n_cells]``。
            slope_x / slope_y 为「相对面积 vs 归一化位置」一次拟合斜率绝对值，
            两者共用同一斜率阈值；slope_max = max(slope_x, slope_y)；
            brightness = 面积最大梯形内部平均灰度。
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
        "slope_max":  max(slope_x, slope_y),
        "brightness": m["brightness"],
        "n_cells":    float(len(m["_cells"])),
    }

    sections, overall_pass = _build_sections(values)

    slope_thr = float(_THRESHOLDS.get("slope", {}).get("max", 0.3))
    panel = _draw_test_panel(sections, overall_pass, _PANEL_WIDTH, _OUTPUT_HEIGHT)
    visual_left = _render_visual_left(m, overall_pass, slope_thr)
    title = f"MTF 环境摆正检测  |  {os.path.basename(abs_path)}"
    image = _compose_combined_image(visual_left, panel, title)

    params: list[float] = [float(values[name]) for name in METRIC_NAMES]
    return bool(overall_pass), image, params
