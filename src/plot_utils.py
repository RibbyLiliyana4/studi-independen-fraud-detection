"""Helper rendering grafik PNG 300 DPI via Pillow (pengganti matplotlib yang diblokir Windows Application Control)."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def get_font(size: int = 24, bold: bool = False):
    """Memuat font TrueType Windows (Arial/SegoeUI) dengan fallback ke default."""
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def save_png_300dpi(img: Image.Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), format="PNG", dpi=(300, 300))


def render_table_png(
    title: str,
    headers: List[str],
    rows: List[List[str]],
    out_path: Path,
    width: int = 3200,
    row_height: int = 100,
) -> None:
    """Merender tabel resolusi tinggi 300 DPI ke PNG."""
    n_rows = len(rows) + 1
    top_pad = 150
    bottom_pad = 60
    height = top_pad + n_rows * row_height + bottom_pad

    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    title_font = get_font(40, bold=True)
    header_font = get_font(26, bold=True)
    cell_font = get_font(24, bold=False)

    draw.text((80, 50), title, fill="#1B4F72", font=title_font)

    margin_x = 80
    table_w = width - 2 * margin_x
    n_cols = len(headers)
    col_w = table_w // n_cols

    y = top_pad
    draw.rectangle([margin_x, y, margin_x + table_w, y + row_height], fill="#1B4F72", outline="#BDC3C7")
    for c_idx, h in enumerate(headers):
        cx = margin_x + c_idx * col_w + 18
        draw.text((cx, y + 32), str(h), fill="#FFFFFF", font=header_font)

    for r_idx, row in enumerate(rows):
        y = top_pad + (r_idx + 1) * row_height
        bg = "#F4F6F7" if r_idx % 2 == 1 else "#FFFFFF"
        draw.rectangle([margin_x, y, margin_x + table_w, y + row_height], fill=bg, outline="#D5D8DC")
        for c_idx, val in enumerate(row):
            cx = margin_x + c_idx * col_w + 18
            draw.text((cx, y + 32), str(val), fill="#2C3E50", font=cell_font)

    save_png_300dpi(img, out_path)


def render_grouped_bar_png(
    title: str,
    x_labels: List[str],
    series: List[Tuple[str, Sequence[float], str]],
    y_label: str,
    x_label: str,
    out_path: Path,
    width: int = 2800,
    height: int = 1600,
) -> None:
    """Merender grouped bar chart 300 DPI ke PNG."""
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    title_font = get_font(44, bold=True)
    label_font = get_font(28, bold=True)
    tick_font = get_font(24, bold=False)

    draw.text((120, 55), title, fill="#1A252F", font=title_font)

    left, top, right, bottom = 220, 180, width - 120, height - 220
    plot_w = right - left
    plot_h = bottom - top

    max_val = max(max(vals) for _, vals, _ in series) * 1.15
    if max_val <= 0:
        max_val = 1.0

    for i in range(6):
        frac = i / 5.0
        y_val = max_val * frac
        py = int(bottom - frac * plot_h)
        draw.line([left, py, right, py], fill="#E5E8E8", width=2)
        draw.text((left - 130, py - 14), f"{y_val:.1f}%", fill="#566573", font=tick_font)

    draw.line([left, top, left, bottom], fill="#2C3E50", width=4)
    draw.line([left, bottom, right, bottom], fill="#2C3E50", width=4)

    n_groups = len(x_labels)
    n_series = len(series)
    group_w = plot_w / max(1, n_groups)
    bar_w = (group_w * 0.72) / max(1, n_series)

    for g_idx, g_lbl in enumerate(x_labels):
        gx_start = left + g_idx * group_w + group_w * 0.14
        for s_idx, (_, vals, color) in enumerate(series):
            val = float(vals[g_idx])
            bh = int((val / max_val) * plot_h)
            bx0 = int(gx_start + s_idx * bar_w)
            bx1 = int(bx0 + bar_w - 4)
            by0 = bottom - bh
            draw.rectangle([bx0, by0, bx1, bottom], fill=color, outline="#2C3E50")

        tx = int(left + (g_idx + 0.5) * group_w - 10)
        draw.text((tx, bottom + 24), str(g_lbl), fill="#2C3E50", font=label_font)

    draw.text((left + plot_w // 2 - 220, height - 100), x_label, fill="#2C3E50", font=label_font)
    draw.text((30, top + plot_h // 2), y_label, fill="#2C3E50", font=label_font)

    lx = right - 680
    ly = top + 20
    for s_idx, (name, _, color) in enumerate(series):
        cy = ly + s_idx * 48
        draw.rectangle([lx, cy, lx + 34, cy + 28], fill=color, outline="#2C3E50")
        draw.text((lx + 48, cy), name, fill="#2C3E50", font=tick_font)

    save_png_300dpi(img, out_path)


def render_multi_line_png(
    title: str,
    curves: List[Tuple[str, Sequence[float], Sequence[float], str]],
    x_label: str,
    y_label: str,
    out_path: Path,
    y_fmt: str = "{:.2f}",
    x_fmt: str = "{:.2f}",
    hlines: List[Tuple[str, float, str]] = None,
    width: int = 2800,
    height: int = 1600,
) -> None:
    """Merender multi-line chart 300 DPI (misal Kurva PR & Kurva Sensitivitas Biaya)."""
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    title_font = get_font(42, bold=True)
    label_font = get_font(28, bold=True)
    tick_font = get_font(22, bold=False)

    draw.text((120, 50), title, fill="#1A252F", font=title_font)

    left, top, right, bottom = 280, 170, width - 120, height - 220
    plot_w = right - left
    plot_h = bottom - top

    all_x = [x for _, xs, _, _ in curves for x in xs]
    all_y = [y for _, _, ys, _ in curves for y in ys]
    if hlines:
        all_y.extend([val for _, val, _ in hlines])

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    if max_x == min_x:
        max_x = min_x + 1.0
    if max_y == min_y:
        max_y = min_y + 1.0
    pad_y = (max_y - min_y) * 0.08
    min_y_p = min_y - pad_y if min_y < 0 else 0.0
    max_y_p = max_y + pad_y

    for i in range(6):
        frac = i / 5.0
        yv = min_y_p + frac * (max_y_p - min_y_p)
        py = int(bottom - frac * plot_h)
        draw.line([left, py, right, py], fill="#E5E8E8", width=2)
        draw.text((40, py - 14), y_fmt.format(yv), fill="#566573", font=tick_font)

        xv = min_x + frac * (max_x - min_x)
        px = int(left + frac * plot_w)
        draw.line([px, top, px, bottom], fill="#F2F4F4", width=2)
        draw.text((px - 30, bottom + 22), x_fmt.format(xv), fill="#566573", font=tick_font)

    draw.line([left, top, left, bottom], fill="#2C3E50", width=4)
    draw.line([left, bottom, right, bottom], fill="#2C3E50", width=4)

    def to_px(xv, yv):
        px = int(left + ((xv - min_x) / (max_x - min_x)) * plot_w)
        py = int(bottom - ((yv - min_y_p) / (max_y_p - min_y_p)) * plot_h)
        return px, py

    if hlines:
        for name, y_val, col in hlines:
            _, py = to_px(min_x, y_val)
            for dx in range(left, right, 28):
                draw.line([dx, py, min(dx + 16, right), py], fill=col, width=4)
            draw.text((left + 20, max(top + 10, py - 34)), f"{name}: {y_fmt.format(y_val)}", fill=col, font=tick_font)

    for name, xs, ys, col in curves:
        pts = [to_px(x, y) for x, y in zip(xs, ys)]
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=6)

    draw.text((left + plot_w // 2 - 180, height - 95), x_label, fill="#2C3E50", font=label_font)
    draw.text((25, top - 55), y_label, fill="#2C3E50", font=label_font)

    # Legend box
    lx, ly = right - 820, top + 20
    draw.rectangle([lx - 20, ly - 15, right - 20, ly + len(curves) * 46 + 15], fill="#FFFFFF", outline="#BDC3C7")
    for idx, (name, _, _, col) in enumerate(curves):
        cy = ly + idx * 46
        draw.line([lx, cy + 14, lx + 45, cy + 14], fill=col, width=7)
        draw.text((lx + 60, cy), name, fill="#2C3E50", font=tick_font)

    save_png_300dpi(img, out_path)


def render_confusion_matrices_grid(
    matrices: List[Tuple[str, int, int, int, int]],
    out_path: Path,
    width: int = 2800,
    height: int = 2000,
) -> None:
    """Merender grid 2x2 Confusion Matrix (TN, FP, FN, TP) pada 300 DPI."""
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    title_font = get_font(44, bold=True)
    sub_font = get_font(30, bold=True)
    val_font = get_font(36, bold=True)
    lbl_font = get_font(22, bold=False)

    draw.text((120, 45), "Perbandingan Confusion Matrix (Test Set PaySim)", fill="#1A252F", font=title_font)

    positions = [
        (160, 180),
        (1480, 180),
        (160, 1080),
        (1480, 1080),
    ]
    box_w, box_h = 540, 340

    for (name, tn, fp, fn, tp), (ox, oy) in zip(matrices[:4], positions):
        draw.text((ox + 80, oy), name, fill="#1B4F72", font=sub_font)
        gy = oy + 65
        cells = [
            (0, 0, f"TN: {tn:,}", "#D4EFDF", "#1E8449"),
            (1, 0, f"FP: {fp:,}", "#FADBD8", "#922B21"),
            (0, 1, f"FN: {fn:,}", "#FCF3CF", "#9A7D0A"),
            (1, 1, f"TP: {tp:,}", "#D6EAF8", "#1B4F72"),
        ]
        for cx, cy, txt, bg, fg in cells:
            x0 = ox + cx * box_w
            y0 = gy + cy * box_h
            draw.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=bg, outline="#2C3E50", width=3)
            draw.text((x0 + 80, y0 + 140), txt, fill=fg, font=val_font)

        draw.text((ox + 160, gy - 32), "Pred: Normal", fill="#566573", font=lbl_font)
        draw.text((ox + box_w + 160, gy - 32), "Pred: Fraud", fill="#566573", font=lbl_font)
        draw.text((ox - 135, gy + 150), "Aktual\nNormal", fill="#566573", font=lbl_font)
        draw.text((ox - 135, gy + box_h + 150), "Aktual\nFraud", fill="#566573", font=lbl_font)

    save_png_300dpi(img, out_path)


def render_horizontal_bar_png(
    title: str,
    labels: List[str],
    values: List[float],
    x_label: str,
    out_path: Path,
    color_by_sign: bool = False,
    width: int = 2600,
    height: int = 1500,
) -> None:
    """Merender horizontal bar chart 300 DPI (SHAP Bar Importance & Waterfall)."""
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    title_font = get_font(40, bold=True)
    lbl_font = get_font(24, bold=True)
    val_font = get_font(22, bold=False)

    draw.text((100, 45), title, fill="#1A252F", font=title_font)

    left, top, right, bottom = 520, 170, width - 220, height - 160
    plot_w = right - left
    plot_h = bottom - top

    n = len(labels)
    row_h = plot_h / max(1, n)

    if color_by_sign:
        max_abs = max(max(abs(v) for v in values), 1e-6)
        zero_x = left + plot_w // 2
        draw.line([zero_x, top, zero_x, bottom], fill="#2C3E50", width=4)
        for i, (lbl, val) in enumerate(zip(labels, values)):
            yc = int(top + (i + 0.5) * row_h)
            bh = int(row_h * 0.62)
            bw = int((abs(val) / max_abs) * (plot_w * 0.45))
            if val >= 0:
                draw.rectangle([zero_x, yc - bh // 2, zero_x + bw, yc + bh // 2], fill="#E74C3C", outline="#2C3E50")
                draw.text((zero_x + bw + 12, yc - 14), f"+{val:.4f}", fill="#922B21", font=val_font)
            else:
                draw.rectangle([zero_x - bw, yc - bh // 2, zero_x, yc + bh // 2], fill="#2980B9", outline="#2C3E50")
                draw.text((zero_x - bw - 125, yc - 14), f"{val:.4f}", fill="#1B4F72", font=val_font)
            draw.text((40, yc - 14), str(lbl), fill="#2C3E50", font=lbl_font)
    else:
        max_v = max(max(values), 1e-6)
        draw.line([left, top, left, bottom], fill="#2C3E50", width=4)
        for i, (lbl, val) in enumerate(zip(labels, values)):
            yc = int(top + (i + 0.5) * row_h)
            bh = int(row_h * 0.62)
            bw = int((val / max_v) * (plot_w * 0.90))
            draw.rectangle([left, yc - bh // 2, left + bw, yc + bh // 2], fill="#2471A3", outline="#1B4F72")
            draw.text((left + bw + 14, yc - 14), f"{val:.4f}", fill="#2C3E50", font=val_font)
            draw.text((40, yc - 14), str(lbl), fill="#2C3E50", font=lbl_font)

    draw.text((left + plot_w // 2 - 150, height - 85), x_label, fill="#2C3E50", font=lbl_font)
    save_png_300dpi(img, out_path)


def render_shap_beeswarm_png(
    title: str,
    feature_names: List[str],
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    out_path: Path,
    max_display: int = 12,
    width: int = 2600,
    height: int = 1700,
) -> None:
    """Merender SHAP Summary / Beeswarm Plot (300 DPI) menggunakan Pillow."""
    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    title_font = get_font(40, bold=True)
    lbl_font = get_font(24, bold=True)
    tick_font = get_font(20, bold=False)

    draw.text((100, 45), title, fill="#1A252F", font=title_font)

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(mean_abs)[::-1][:max_display]

    left, top, right, bottom = 500, 170, width - 220, height - 180
    plot_w = right - left
    plot_h = bottom - top

    max_abs_shap = float(np.percentile(np.abs(shap_values[:, order]), 99.5))
    max_abs_shap = max(max_abs_shap, 1e-3)
    zero_x = left + plot_w // 2

    draw.line([zero_x, top, zero_x, bottom], fill="#7F8C8D", width=3)
    draw.line([left, bottom, right, bottom], fill="#2C3E50", width=3)

    rng = np.random.default_rng(42)
    row_h = plot_h / max(1, len(order))
    sample_idx = rng.choice(shap_values.shape[0], size=min(400, shap_values.shape[0]), replace=False)

    for rank, f_idx in enumerate(order):
        yc = top + (rank + 0.5) * row_h
        draw.line([left, int(yc), right, int(yc)], fill="#F2F4F4", width=1)
        draw.text((40, int(yc - 14)), feature_names[f_idx], fill="#2C3E50", font=lbl_font)

        f_col = feature_values[sample_idx, f_idx]
        f_min, f_max = float(np.min(f_col)), float(np.max(f_col))
        denom = (f_max - f_min) if (f_max > f_min) else 1.0

        s_col = shap_values[sample_idx, f_idx]
        jitters = rng.uniform(-row_h * 0.25, row_h * 0.25, size=len(sample_idx))

        for sv, fv, jit in zip(s_col, f_col, jitters):
            norm_f = float(np.clip((fv - f_min) / denom, 0.0, 1.0))
            r_c = int(41 + norm_f * (231 - 41))
            g_c = int(128 + norm_f * (76 - 128))
            b_c = int(185 + norm_f * (60 - 185))
            sv_c = float(np.clip(sv, -max_abs_shap, max_abs_shap))
            px = int(zero_x + (sv_c / max_abs_shap) * (plot_w * 0.46))
            py = int(yc + jit)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(r_c, g_c, b_c))

    draw.text((zero_x - 180, height - 100), "SHAP Value (Dampak ke Log-Odds Fraud)", fill="#2C3E50", font=lbl_font)
    draw.text((right - 160, top + 20), "Tinggi (Merah)", fill="#E74C3C", font=tick_font)
    draw.text((right - 160, top + 55), "Rendah (Biru)", fill="#2980B9", font=tick_font)

    save_png_300dpi(img, out_path)
