from pathlib import Path
import cv2
import svgwrite
import numpy as np


# -------------------- Utilities (unchanged) --------------------

def to_hex(bgr):
    b, g, r = [int(x) for x in bgr]
    return f"#{r:02x}{g:02x}{b:02x}"


def approx_contour(contour, epsilon_factor):
    peri = cv2.arcLength(contour, True)
    eps = max(1.0, epsilon_factor * peri)
    return cv2.approxPolyDP(contour, eps, True)


def contours_ccomp(mask):
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return cnts, np.zeros((0, 4), dtype=np.int32)
    return cnts, hier[0]


def path_from_contour(contour):
    pts = contour.reshape(-1, 2)
    if len(pts) == 0:
        return ""
    cmds = [f"M {pts[0][0]} {pts[0][1]}"]
    for p in pts[1:]:
        cmds.append(f"L {p[0]} {p[1]}")
    cmds.append("Z")
    return " ".join(cmds)


def build_compound_paths(cnts, hier, eps_factor, min_area):
    paths = []
    for i, h in enumerate(hier):
        if h[3] != -1:
            continue
        area = abs(cv2.contourArea(cnts[i]))
        if area < min_area:
            continue
        d_parts = [path_from_contour(approx_contour(cnts[i], eps_factor))]
        child = h[2]
        while child != -1:
            if abs(cv2.contourArea(cnts[child])) >= min_area:
                d_parts.append(path_from_contour(approx_contour(cnts[child], eps_factor)))
            child = hier[child][0]
        paths.append(" ".join(d_parts))
    return paths


def path_polygon_area_approx(d: str):
    return max(1, d.count("L"))


def detect_bg_from_edges(img_bgr):
    h, w = img_bgr.shape[:2]
    frame = np.concatenate([
        img_bgr[0:2].reshape(-1, 3),
        img_bgr[-2:].reshape(-1, 3),
        img_bgr[:, 0:2].reshape(-1, 3),
        img_bgr[:, -2:].reshape(-1, 3)
    ], axis=0)
    med = np.median(frame, axis=0).astype(int)
    b, g, r = med
    return f"#{r:02x}{g:02x}{b:02x}"


# -------------------- Vectorizers (unchanged) --------------------

def vectorize_mono(img_bgr, blur=1, thresh=-1, invert=False, eps_factor=0.006, min_area=20):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if blur > 0:
        gray = cv2.GaussianBlur(gray, (blur | 1, blur | 1), 0)
    if thresh < 0:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    if invert:
        mask = 255 - mask
    cnts, hier = contours_ccomp(mask)
    paths = build_compound_paths(cnts, hier, eps_factor, min_area)
    results = [(d, "#000000", float(path_polygon_area_approx(d))) for d in paths]
    results.sort(key=lambda x: x[2], reverse=True)
    return results


def kmeans_quantize_bgr(img_bgr, k):
    Z = img_bgr.reshape((-1, 3)).astype(np.float32)
    _, labels, centers = cv2.kmeans(
        Z, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5),
        3, cv2.KMEANS_PP_CENTERS
    )
    centers = centers.astype(np.uint8)
    quant = centers[labels.flatten()].reshape(img_bgr.shape)
    palette = [tuple(map(int, c)) for c in centers]
    return quant, palette


def vectorize_color(img_bgr, k_colors=6, clean_kernel=3, eps_factor=0.006, min_area=20, overlap_px=3):
    quant, palette = kmeans_quantize_bgr(img_bgr, k_colors)
    results = []
    for color_bgr in palette:
        mask = cv2.inRange(quant, np.array(color_bgr), np.array(color_bgr))
        if clean_kernel > 0:
            k = clean_kernel | 1
            kernel = np.ones((k, k), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        if overlap_px > 0:
            k2 = overlap_px * 2 + 1
            kernel2 = np.ones((k2, k2), np.uint8)
            mask = cv2.dilate(mask, kernel2, 1)

        cnts, hier = contours_ccomp(mask)
        if len(cnts) == 0:
            continue
        paths = build_compound_paths(cnts, hier, eps_factor, min_area)
        fill_hex = to_hex(color_bgr)
        for d in paths:
            results.append((d, fill_hex, float(path_polygon_area_approx(d))))
    results.sort(key=lambda x: x[2], reverse=True)
    return results


# -------------------- SVG writer --------------------

def write_svg(paths, width, height, out_path, bg="#000000", stroke_px=1.2):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dwg = svgwrite.Drawing(str(out_path), size=(f"{width}px", f"{height}px"))
    dwg.viewbox(0, 0, width, height)
    dwg.add(dwg.rect(insert=(0, 0), size=(width, height), fill=bg))
    style_base = (
        "vector-effect:non-scaling-stroke;"
        "shape-rendering:geometricPrecision;"
        "paint-order:stroke fill;"
    )
    for d, fill, _ in paths:
        dwg.add(dwg.path(
            d=d,
            fill=fill,
            stroke=fill,
            stroke_width=stroke_px,
            stroke_linejoin="round",
            stroke_linecap="round",
            fill_rule="evenodd",
            style=style_base
        ))
    dwg.save()


def vectorize(image):
    in_path = Path("images_input") / image
    out_dir = Path("images_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    mode = "color"
    k_colors = 6
    stroke_px = 1.2
    eps_factor = 0.006
    min_area = 20

    img = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read {in_path}")

    h, w = img.shape[:2]

    if mode == "mono":
        paths = vectorize_mono(img, eps_factor=eps_factor, min_area=min_area)
    else:
        paths = vectorize_color(img, k_colors=k_colors, eps_factor=eps_factor, min_area=min_area)

    bg = detect_bg_from_edges(img)

    out_path = out_dir / f"{in_path.stem}_VECTOR.svg"
    write_svg(paths, width=w, height=h, out_path=out_path, bg=bg, stroke_px=stroke_px)

    return out_path
