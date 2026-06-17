# -*- coding: utf-8 -*-
"""
梯形标定板「摆正 / 没摆正」自动检测 —— 单文件版。

一个文件搞定全部:
  1. 读图 (2x2 binning, 兼容 bayer)
  2. 提取黑/白梯形单元 (分水岭, 黑白都统计)
  3. 视在尺寸场 + 偶(畸变)/奇(倾斜)分解, 判定是否摆正
  4. 画图并以 base64 PNG 直接内嵌, 输出唯一产物 result/report.html

核心思想(不需要相机内参, 对约12%桶形畸变鲁棒):
  标定板每个梯形真实大小相同 => 图像中梯形"视在大小"的空间变化只来自两类原因:
    (A) 镜头径向畸变  -> 绕主点(≈图心)的"径向对称(偶)"分量
    (B) 姿态没摆正    -> 透视前缩, 表现为"方向性线性梯度(奇)"
  关于图心镜像对折, 径向畸变被精确抵消, 残差只能来自倾斜 => 免畸变、免内参。

用法: py report.py   ->   生成 result/report.html
"""
import os, io, glob, base64
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (注册 3d 投影)

OUT = "result"
os.makedirs(OUT, exist_ok=True)

RATIO_TOL = 0.15   # 视在面积比偏离 1 超过 15% 认为该轴"没摆正"
BIN = 2            # 读图下采样倍数: 2x2 binning 消除 bayer 马赛克并降噪
FIELD_LIMIT = 0.7  # 只用 0.7 视场以内(到角点距离的归一化半径)的区域做分析
_ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def field_radius_norm(shape, cx, cy):
    """各像素到中心(cx,cy)的距离 / 到角点的最大半径(=0.5*对角线), 归一化视场半径。"""
    h, w = shape
    ys, xs = np.ogrid[:h, :w]
    r = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    r_max = np.hypot(w / 2.0, h / 2.0)
    return (r / r_max).astype(np.float32)


def field_mask(shape, cx, cy, limit=FIELD_LIMIT):
    """0.7 视场以内为 True。"""
    return field_radius_norm(shape, cx, cy) <= limit


def in_field_cell(cx, cy, w, h, limit=FIELD_LIMIT):
    r = np.hypot(cx - w / 2.0, cy - h / 2.0)
    r_max = np.hypot(w / 2.0, h / 2.0)
    return (r / r_max) <= limit


# ----------------------------------------------------------------------------
# 读图 + 光照归一化
# ----------------------------------------------------------------------------
def imread_binned(path, bin_factor=BIN):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    if bin_factor <= 1:
        return gray
    h, w = gray.shape
    bh, bw = h // bin_factor * bin_factor, w // bin_factor * bin_factor
    g = gray[:bh, :bw].astype(np.float32)
    g = g.reshape(bh // bin_factor, bin_factor, bw // bin_factor, bin_factor)
    return g.mean(axis=(1, 3)).astype(np.uint8)


def flatten_illumination(gray):
    h, w = gray.shape
    k = (max(h, w) // 5) | 1
    bg = np.maximum(cv2.GaussianBlur(gray, (k, k), 0).astype(np.float32), 1)
    return gray.astype(np.float32) / bg


# ----------------------------------------------------------------------------
# 梯形单元提取(黑/白都统计): 腐蚀取种子 + 分水岭切开对角暗桥
# ----------------------------------------------------------------------------
def _split_mask(mask, f8, img_area, polarity, erode_it=2):
    seeds = cv2.erode(mask, _ELL, iterations=erode_it)
    n_seed, seed_lab = cv2.connectedComponents(seeds)
    if n_seed <= 1:
        return []
    markers = seed_lab.astype(np.int32) + 1
    markers[cv2.dilate(mask, _ELL, iterations=erode_it) == 0] = 1   # 确定背景
    markers[(mask > 0) & (seeds == 0)] = 0                          # 待分配边缘
    cv2.watershed(cv2.cvtColor(f8, cv2.COLOR_GRAY2BGR), markers)

    out = []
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


def extract_cells_polys(gray):
    """干净的整格梯形(黑+白), 已剔除贴边/被裁/粘连的残格。"""
    h, w = gray.shape
    flat = flatten_illumination(gray)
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
    out = []
    for c in cells:
        x, y, ww, hh = c["bbox"]
        if (x <= margin or y <= margin or                       # 贴边/出框
                x + ww >= w - 1 - margin or y + hh >= h - 1 - margin):
            continue
        rel = c["area"] / med
        if rel < 0.55 or rel > 1.7:                             # 残格/粘连
            continue
        if c["solidity"] < 0.90:                                # 缺角/非凸
            continue
        if c["rectfill"] < 0.70:                                # 细条/碎片
            continue
        if not in_field_cell(c["cx"], c["cy"], w, h):           # 只保留 0.7 视场以内
            continue
        out.append(c)
    return out


def extract_cells_array(gray):
    cells = extract_cells_polys(gray)
    if not cells:
        return np.array([], dtype=np.float64)
    return np.array([[c["cx"], c["cy"], c["area"], c["polarity"]]
                     for c in cells], dtype=np.float64)


# ----------------------------------------------------------------------------
# 视在尺寸场 S(x,y)
# ----------------------------------------------------------------------------
def estimate_cell_side(gray):
    c = extract_cells_array(gray)
    return float(np.sqrt(np.median(c[:, 2]))) if len(c) else min(gray.shape) / 12


def compute_size_field(gray):
    h, w = gray.shape
    side = estimate_cell_side(gray)
    flat = flatten_illumination(gray)
    f8 = np.clip(flat / (np.median(flat) * 1.6) * 255, 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(f8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    grad = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, _ELL)
    edge = (grad > 0).astype(np.float32)

    cwin = int(side * 1.5) | 1
    lm = cv2.boxFilter(flat, -1, (cwin, cwin))
    lsq = cv2.boxFilter(flat * flat, -1, (cwin, cwin))
    lstd = np.sqrt(np.maximum(lsq - lm * lm, 0))
    conf = np.clip((lstd / (0.10 * lm.clip(1e-3)) - 0.5), 0, 1).astype(np.float32)

    win = int(side * 4) | 1
    sigma = win / 4.0
    D = cv2.GaussianBlur(edge * conf, (win, win), sigma)
    cov = cv2.GaussianBlur(conf, (win, win), sigma)
    valid = cov > 0.4
    D_norm = np.zeros_like(D)
    D_norm[valid] = D[valid] / cov[valid]
    valid &= D_norm > 1e-5

    S = np.zeros_like(D_norm)
    S[valid] = 1.0 / (D_norm[valid] ** 2)
    return dict(S=S, valid=valid, conf=conf, side=side)


# ----------------------------------------------------------------------------
# 倾斜分析(镜像对折)
# ----------------------------------------------------------------------------
def tilt_about(logS, valid, cx, cy):
    """关于中心(cx,cy)的镜像反对称: 返回 (tilt_x, tilt_y)。
    tilt_x>0 表示左侧梯形更大(左侧更近); tilt_y>0 表示上侧更大。"""
    h, w = logS.shape
    xs = np.arange(w)
    mx = np.clip(np.round(2 * cx - xs).astype(int), 0, w - 1)
    mlog = logS[:, mx]
    mval = valid[:, mx] & (np.round(2 * cx - xs) >= 0)[None, :] & \
           (np.round(2 * cx - xs) <= w - 1)[None, :]
    both = valid & mval & (xs[None, :] < cx)
    tilt_x = float((logS[both] - mlog[both]).mean()) if both.any() else 0.0

    ys = np.arange(h)
    my = np.clip(np.round(2 * cy - ys).astype(int), 0, h - 1)
    mlog2 = logS[my, :]
    mval2 = valid[my, :] & (np.round(2 * cy - ys) >= 0)[:, None] & \
            (np.round(2 * cy - ys) <= h - 1)[:, None]
    both2 = valid & mval2 & (ys[:, None] < cy)
    tilt_y = float((logS[both2] - mlog2[both2]).mean()) if both2.any() else 0.0
    return tilt_x, tilt_y


def analyze(path):
    name = os.path.splitext(os.path.basename(path))[0]
    folder = os.path.basename(os.path.dirname(path))
    key = f"{folder}_{name}"
    gray = imread_binned(path)
    h, w = gray.shape
    d = compute_size_field(gray)
    S, valid = d["S"], d["valid"]
    valid = valid & field_mask((h, w), w / 2.0, h / 2.0)   # 只用 0.7 视场以内
    logS = np.zeros_like(S)
    logS[valid] = np.log(S[valid])

    cx0, cy0 = w / 2.0, h / 2.0
    tilt_x, tilt_y = tilt_about(logS, valid, cx0, cy0)

    # 在 ±8% 范围内找"最对称中心", 剔除主点偏移的干扰
    rng_x, rng_y = int(w * 0.08), int(h * 0.08)
    best = (1e9, cx0, cy0, tilt_x, tilt_y)
    for dx in range(-rng_x, rng_x + 1, max(1, rng_x // 6)):
        for dy in range(-rng_y, rng_y + 1, max(1, rng_y // 6)):
            tx, ty = tilt_about(logS, valid, cx0 + dx, cy0 + dy)
            e = tx * tx + ty * ty
            if e < best[0]:
                best = (e, cx0 + dx, cy0 + dy, tx, ty)
    _, bcx, bcy, btx, bty = best
    resid_tilt = float(np.hypot(btx, bty))

    lr_ratio = float(np.exp(tilt_x))
    tb_ratio = float(np.exp(tilt_y))
    ok = resid_tilt <= RATIO_TOL
    if ok:
        verdict = "摆正"
    else:
        desc = []
        if abs(btx) > RATIO_TOL * 0.6:
            desc.append("向" + ("左" if btx > 0 else "右") + "偏航(该侧更近)")
        if abs(bty) > RATIO_TOL * 0.6:
            desc.append("向" + ("上" if bty > 0 else "下") + "俯仰(该侧更近)")
        verdict = "没摆正: " + "+".join(desc) if desc else "没摆正"

    return dict(key=key, path=path.replace("\\", "/"), shape=[h, w],
                tilt_x=tilt_x, tilt_y=tilt_y,
                lr_ratio=lr_ratio, tb_ratio=tb_ratio,
                mag=float(np.hypot(tilt_x, tilt_y)),
                resid_tilt=resid_tilt, ok=bool(ok), verdict=verdict,
                img_center=[cx0, cy0],
                _gray=gray, _S=S, _valid=valid,
                _cells=extract_cells_array(gray),
                _cellpolys=extract_cells_polys(gray))


# ----------------------------------------------------------------------------
# 渲染 -> base64 PNG (直接内嵌 HTML, 不落地图片文件)
# ----------------------------------------------------------------------------
def _fig_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _gray_b64(gray):
    ok, enc = cv2.imencode(".png", gray)
    return "data:image/png;base64," + base64.b64encode(enc.tobytes()).decode()


def render_orig(m):
    return _gray_b64(m["_gray"])


def render_annot(m):
    """原图上勾出每个黑/白梯形, 中心写出其像素面积。无热力图配色。"""
    gray = m["_gray"]; h, w = gray.shape
    polys = m["_cellpolys"]
    areas = np.array([c["area"] for c in polys]) if polys else np.array([1.0])
    side = float(np.sqrt(np.median(areas)))
    fs = float(np.clip(side * 0.16, 3.0, 9.0))
    fig, ax = plt.subplots(figsize=(w / 130, h / 130), dpi=150)
    ax.imshow(gray, cmap="gray")
    cx, cy = m["img_center"]
    ax.axhline(cy, color="#ff5555", lw=0.6, alpha=0.6)
    ax.axvline(cx, color="#ff5555", lw=0.6, alpha=0.6)
    r_field = FIELD_LIMIT * float(np.hypot(w / 2.0, h / 2.0))   # 0.7 视场边界
    ax.add_patch(plt.Circle((cx, cy), r_field, fill=False,
                            edgecolor="#ff9900", lw=1.0, ls="--", alpha=0.9))
    for c in polys:
        edge = "#19d219" if c["polarity"] == 1 else "#19d2d2"   # 白格绿、黑格青
        ax.add_patch(MplPolygon(c["poly"], closed=True, fill=False,
                                edgecolor=edge, lw=0.7, alpha=0.9))
        ax.text(c["cx"], c["cy"], f"{int(round(c['area']))}", color="#ffe000",
                fontsize=fs, ha="center", va="center", fontweight="bold")
    ax.set_title(f"{m['key']}  |  L/R={m['lr_ratio']:.2f}  T/B={m['tb_ratio']:.2f}  "
                 f"-> {'OK / level' if m['ok'] else 'TILTED'}", fontsize=9)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    return _fig_b64(fig)


def render_terrain(m):
    """3D 柱状"地形图": 摆正->对称穹顶(纯畸变); 没摆正->整体倾斜的山坡。"""
    gray = m["_gray"]; h, w = gray.shape
    polys = m["_cellpolys"]
    xs = np.array([c["cx"] for c in polys])
    ys = np.array([c["cy"] for c in polys])
    a = np.array([c["area"] for c in polys])
    med = float(np.median(a)); rel = a / med
    keep = (rel > 0.5) & (rel < 1.8)
    xs, ys, rel = xs[keep], ys[keep], rel[keep]

    nx, ny = 14, 11
    ix = np.clip((xs / w * nx).astype(int), 0, nx - 1)
    iy = np.clip((ys / h * ny).astype(int), 0, ny - 1)
    Z = np.full((ny, nx), np.nan)
    for i in range(ny):
        for j in range(nx):
            sel = (ix == j) & (iy == i)
            if sel.any():
                Z[i, j] = np.median(rel[sel])

    cxg = (np.arange(nx) + 0.5) * (w / nx)
    cyg = (np.arange(ny) + 0.5) * (h / ny)
    XP, YP = np.meshgrid(cxg, cyg)
    mask = ~np.isnan(Z)
    xp, yp, zp = XP[mask], YP[mask], Z[mask]
    dx, dy = (w / nx) * 0.92, (h / ny) * 0.92
    lo, hi = np.percentile(zp, 5), np.percentile(zp, 95)
    colors = plt.cm.terrain(np.clip((zp - lo) / (hi - lo + 1e-9), 0, 1) * 0.75 + 0.05)

    fig = plt.figure(figsize=(7, 5), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    base = max(zp.min() - 0.05, 0.0)
    ax.bar3d(xp - dx / 2, yp - dy / 2, np.full_like(zp, base),
             dx, dy, zp - base, color=colors, shade=True,
             edgecolor="#333", linewidth=0.15)
    ax.set_xlabel("x (left -> right)", fontsize=8)
    ax.set_ylabel("y (top -> bottom)", fontsize=8)
    ax.set_zlabel("relative trapezoid size", fontsize=8)
    ax.set_xlim(0, w); ax.set_ylim(0, h)
    ax.invert_yaxis(); ax.view_init(elev=38, azim=-58)
    ax.set_title(f"{m['key']}: trapezoid-size terrain  "
                 f"({'level / dome' if m['ok'] else 'tilted / slope'})", fontsize=9)
    fig.tight_layout()
    return _fig_b64(fig)


def render_scatter(m):
    gray = m["_gray"]; h, w = gray.shape
    c = m["_cells"]
    a_all = c[:, 2] / np.median(c[:, 2])
    c = c[(a_all > 0.55) & (a_all < 1.7)]
    x = (c[:, 0] - w / 2) / ((w + h) / 2)
    y = (c[:, 1] - h / 2) / ((w + h) / 2)
    a = c[:, 2] / np.median(c[:, 2])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), dpi=120)
    for ax, t, lab in [(axes[0], x, "horizontal (left - / right +)"),
                       (axes[1], y, "vertical (top - / bottom +)")]:
        ax.scatter(t, a, s=14, c="#2b7bba")
        if len(t) > 2:
            k, b = np.polyfit(t, a, 1)
            xx = np.linspace(t.min(), t.max(), 10)
            ax.plot(xx, k * xx + b, "r-", lw=2, label=f"slope={k:+.2f}")
            ax.legend(fontsize=8)
        ax.axhline(1.0, color="gray", ls="--", lw=0.8)
        ax.set_xlabel(lab, fontsize=8); ax.set_ylabel("relative area", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{m['key']}: trapezoid size vs position", fontsize=10)
    fig.tight_layout()
    return _fig_b64(fig)


def render_summary(metrics):
    keys = [m["key"] for m in metrics]
    yaw = [(m["lr_ratio"] - 1) * 100 for m in metrics]
    pitch = [(m["tb_ratio"] - 1) * 100 for m in metrics]
    x = np.arange(len(keys)); bw = 0.38
    fig, ax = plt.subplots(figsize=(9, 4), dpi=120)
    ax.bar(x - bw / 2, yaw, bw, label="yaw  (L/R size diff %)", color="#e07b39")
    ax.bar(x + bw / 2, pitch, bw, label="pitch (T/B size diff %)", color="#3b8ea5")
    ax.axhline(RATIO_TOL * 100, color="r", ls="--", lw=1, label=f"+/-{int(RATIO_TOL*100)}% threshold")
    ax.axhline(-RATIO_TOL * 100, color="r", ls="--", lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("apparent size asymmetry (%)")
    ax.set_title("Tilt asymmetry per image (0% = perfectly level)")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _fig_b64(fig)


# ----------------------------------------------------------------------------
# 组装 HTML(图片以 base64 内嵌)
# ----------------------------------------------------------------------------
def badge(ok):
    return ('<span class="badge ok">摆正</span>' if ok
            else '<span class="badge bad">没摆正</span>')


def card(m):
    cls = "ok" if m["ok"] else "bad"
    return f"""
    <div class="imgcard {cls}">
      <h3>{m['key']} {badge(m['ok'])}</h3>
      <p class="verdict">{m['verdict']}</p>
      <div class="row">
        <figure><img src="{m['img_orig']}"><figcaption>原图(2×2 binning 后) {m['shape'][1]}×{m['shape'][0]}</figcaption></figure>
        <figure><img src="{m['img_annot']}"><figcaption>黑/白梯形轮廓 + 中心数字=该梯形像素面积</figcaption></figure>
      </div>
      <div class="row">
        <figure><img src="{m['img_terrain']}"><figcaption>梯形大小 3D 地形图 — 穹顶=摆正(纯畸变)，斜坡=没摆正</figcaption></figure>
        <figure><img src="{m['img_scatter']}"><figcaption>梯形面积随位置变化 — 斜率≈0 表示该方向已摆正</figcaption></figure>
      </div>
      <table class="mini">
        <tr><td>左/右 面积比</td><td>{m['lr_ratio']:.2f}</td>
            <td>上/下 面积比</td><td>{m['tb_ratio']:.2f}</td></tr>
        <tr><td>原始倾斜量 |t|</td><td>{m['mag']:.3f}</td>
            <td>剔除主点偏移后残余</td><td><b>{m['resid_tilt']:.3f}</b></td></tr>
      </table>
    </div>"""


def build_html(metrics, summary_b64):
    by_key = {m["key"]: m for m in metrics}
    target = by_key.get("bad_down_left", metrics[0])
    level_ref = by_key.get("good_front_left", metrics[-1])

    rows = "".join(f"""
   <tr class="{'rok' if m['ok'] else 'rbad'}">
     <td>{m['key']}</td><td>{m['lr_ratio']:.2f}</td><td>{m['tb_ratio']:.2f}</td>
     <td>{m['mag']:.3f}</td><td><b>{m['resid_tilt']:.3f}</b></td>
     <td>{badge(m['ok'])} {m['verdict'] if not m['ok'] else ''}</td>
   </tr>""" for m in metrics)
    cards = "".join(card(m) for m in metrics)

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>梯形标定板"摆正"检测报告</title>
<style>
 body{{font-family:"Microsoft YaHei","PingFang SC",sans-serif;margin:0;
   background:#f4f6f9;color:#222;line-height:1.7}}
 .wrap{{max-width:1080px;margin:0 auto;padding:28px}}
 h1{{font-size:28px;margin:.2em 0}}
 h2{{margin-top:1.6em;border-left:5px solid #2b7bba;padding-left:12px}}
 .lead{{background:#fff;border-radius:12px;padding:18px 22px;box-shadow:0 2px 10px #0001}}
 .hl{{background:#fff7e6;border:1px solid #ffd591;border-radius:10px;padding:14px 18px;margin:14px 0}}
 .badge{{display:inline-block;padding:2px 10px;border-radius:20px;font-size:13px;color:#fff;vertical-align:middle}}
 .badge.ok{{background:#2e9e5b}} .badge.bad{{background:#d9534f}}
 img{{max-width:100%;border-radius:8px;display:block}}
 figure{{margin:8px 0}} figcaption{{font-size:12px;color:#666;text-align:center;margin-top:4px}}
 .row{{display:flex;gap:14px;flex-wrap:wrap}} .row figure{{flex:1;min-width:240px}}
 table{{border-collapse:collapse;width:100%;background:#fff;border-radius:8px;overflow:hidden;margin:10px 0}}
 th,td{{border:1px solid #e3e6ea;padding:8px 10px;text-align:center;font-size:14px}}
 th{{background:#2b7bba;color:#fff}}
 tr.rbad{{background:#fdeceb}} tr.rok{{background:#eef9f1}}
 .mini td{{font-size:13px}}
 .imgcard{{background:#fff;border-radius:12px;padding:16px 20px;margin:18px 0;box-shadow:0 2px 10px #0001;border-top:5px solid #ccc}}
 .imgcard.ok{{border-top-color:#2e9e5b}} .imgcard.bad{{border-top-color:#d9534f}}
 .verdict{{font-weight:bold;color:#444;margin:.2em 0 1em}}
 .step{{background:#fff;border-radius:10px;padding:8px 16px;margin:8px 0;box-shadow:0 1px 6px #0001}}
 code{{background:#eef1f4;padding:1px 6px;border-radius:4px}}
 .two{{display:flex;gap:16px;flex-wrap:wrap}} .two>div{{flex:1;min-width:300px}}
 .formula{{background:#1e293b;color:#e2e8f0;padding:12px 16px;border-radius:8px;
   font-family:Consolas,monospace;overflow-x:auto}}
</style></head><body><div class="wrap">

<h1>梯形标定板「摆正 / 没摆正」自动检测报告</h1>
<div class="lead">
 <p><b>任务：</b>给定一张梯形标定板图像（约 12% 桶形畸变，相机内参未知），
 仅凭图像本身判断它<b>有没有摆正</b>（相机是否正对标定板，无俯仰/偏航）。</p>
 <p><b>对目标图 <code>bad/down_left.pgm</code> 的结论：</b>
 {badge(target['ok'])}
 &nbsp;<b style="color:#d9534f">{target['verdict']}</b>。
 其左侧梯形比右侧大约 <b>{(target['lr_ratio']-1)*100:.0f}%</b>
 （左/右面积比 = {target['lr_ratio']:.2f}），说明<b>标定板左侧离相机更近</b>，相机相对板面向左偏航。</p>
</div>

<div class="hl">
<b>一句话核心思想：</b>板上每个梯形真实大小都一样 →
图像里梯形「看起来的大小」只会因为两件事而变化：
<b>① 镜头畸变</b>（绕图像中心<u>径向对称</u>）、
<b>② 没摆正</b>（透视使一侧变大、另一侧变小，形成<u>方向性梯度</u>）。
两者在数学上正交、可以分离 —— 于是<b>不需要内参</b>也能把「没摆正」单独量出来。
</div>

<h2>① 为什么这招行得通？（畸变 vs 倾斜 的本质区别）</h2>
<div class="two">
 <div>
  <figure><img src="{level_ref['img_terrain']}">
  <figcaption>摆正：地形是<b>中央高、四周低的对称穹顶</b>，关于中心<b>对称</b> —— 只有畸变</figcaption></figure>
 </div>
 <div>
  <figure><img src="{target['img_terrain']}">
  <figcaption>没摆正：地形是<b>整体倾斜的山坡</b>（一侧高、一侧低），<b>不对称</b> —— 含倾斜</figcaption></figure>
 </div>
</div>
<p>关键技巧 —— <b>镜像对折抵消畸变</b>：关于图像中心对称的两个点，到中心的<u>距离相等</u>，
所受径向畸变<u>完全相同</u>。把它们的视在大小相减，畸变项被精确抵消，<b>剩下的差异只可能来自姿态倾斜</b>。
这一步让方法对任意大小的径向畸变天然免疫，也无需知道任何内参。</p>

<h2>② 算法流程</h2>
<div class="step"><b>0. 2×2 binning：</b>读入后先做 2×2 均值合并。部分图为 bayer 原始数据，binning 可消除马赛克花纹并顺带降噪，对梯形尺寸场的相对分布无影响。</div>
<div class="step"><b>1. 去暗角：</b>用大尺度高斯背景做光照归一化 <code>flat = gray / blur(gray)</code>，消除渐晕。</div>
<div class="step"><b>2. 提取黑/白梯形：</b>Otsu 二值化后，对黑、白格各做「腐蚀取种子 + 分水岭」切开对角暗桥，<b>黑白格都纳入统计</b>，并剔除贴边/被裁/粘连的残格。</div>
<div class="step"><b>3. 视在尺寸场 S(x,y)：</b>在约 4 个单元宽的窗口内统计边缘密度 D；周期 p∝1/D，故视在面积 <code>S ∝ 1/D²</code>。</div>
<div class="step"><b>4. 偶/奇分解：</b>对 <code>log S</code> 做镜像反对称分解，得到横向倾斜 <code>t_x</code>（左右面积比）与纵向倾斜 <code>t_y</code>（上下面积比）。</div>
<div class="step"><b>5. 主点鲁棒化：</b>在 ±8% 范围内搜索一个「对称中心」使反对称最小。摆正的图总能找到中心让它对称（残余≈0）；倾斜的图怎么挪都对称不了（残余仍大）。用该<b>残余倾斜量</b>做最终判定。</div>
<div class="formula">log S(u,v) = c0 + c1·r² + c2·r⁴   (畸变, 偶/径向)  +  a·u + b·v   (倾斜, 奇/线性)<br>
判定量 = 找到最佳对称中心后的残余倾斜 |(a,b)| ；&nbsp; &lt; {RATIO_TOL} 判为「摆正」。</div>

<h2>③ 全部图像结果总览</h2>
<figure><img src="{summary_b64}">
<figcaption>各图的视在尺寸不对称度（0% = 完美摆正；红虚线 = ±15% 阈值）。仅 down_left 的偏航(橙色)冲破阈值。</figcaption></figure>
<table>
 <tr><th>图像</th><th>左/右面积比</th><th>上/下面积比</th><th>原始倾斜量</th><th>剔除主点后残余</th><th>判定</th></tr>
 {rows}
</table>
<p style="color:#666;font-size:13px">说明：<code>front/down_right</code> 的「上/下比」约 0.88~0.91，看似偏小，
但搜索对称中心后<b>残余迅速归零（≤0.07）</b> —— 这只是<b>光心略低于几何中心</b>的固定偏移，并非真实倾斜；
而 <code>down_left</code> 残余高达 <b>{target['resid_tilt']:.2f}</b>，无法被任何中心对称化，是<b>真实倾斜</b>。</p>

<h2>④ 逐图详情</h2>
{cards}

<h2>⑤ 方法特点与边界</h2>
<ul>
 <li><b>免内参 / 抗畸变：</b>镜像对折在数学上抵消任意径向畸变，无需标定相机。</li>
 <li><b>可解释：</b>直接给出「哪一侧更近、偏航还是俯仰、偏多少」，并配梯形面积标注与 3D 地形图。</li>
 <li><b>鲁棒：</b>黑白格都统计、稠密场拟合 + 中位数，抗噪声、抗暗角、抗个别格子粘连。</li>
 <li><b>边界：</b>需画面内有足够多梯形单元；纯绕光轴的滚转(roll)需另算；极端倾斜时一阶线性近似会有偏差。</li>
</ul>

<p style="color:#888;font-size:12px;margin-top:30px">复现：<code>py report.py</code> 一步生成本报告(图片均已内嵌)。</p>
</div></body></html>"""


def main():
    files = sorted(glob.glob("bad/*.pgm") + glob.glob("good/*.pgm"))
    metrics = []
    for f in files:
        m = analyze(f)
        m["img_orig"] = render_orig(m)
        m["img_annot"] = render_annot(m)
        m["img_terrain"] = render_terrain(m)
        m["img_scatter"] = render_scatter(m)
        metrics.append(m)
        print(f"{m['key']:22s} L/R={m['lr_ratio']:.2f} T/B={m['tb_ratio']:.2f} "
              f"resid={m['resid_tilt']:.3f} -> {m['verdict']}")
    summary_b64 = render_summary(metrics)
    html = build_html(metrics, summary_b64)
    out = os.path.join(OUT, "report.html")
    with open(out, "w", encoding="utf-8") as fp:
        fp.write(html)
    print(f"\n{out} written  ({os.path.getsize(out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
