import argparse
from pathlib import Path
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageCms
from namex import export


# -------------------- Color-safe helpers --------------------

def pil_to_srgb(pil_img: Image.Image) -> tuple[Image.Image, bytes]:
    """
    Convert the image to sRGB using embedded ICC (if present), preserving appearance.
    Returns (pil_srgb, srgb_icc_bytes) for embedding later.
    """
    srgb_profile = ImageCms.createProfile("sRGB")
    srgb_icc = ImageCms.ImageCmsProfile(srgb_profile).tobytes()
    icc = pil_img.info.get("icc_profile", None)

    if icc:
        try:
            src_profile = ImageCms.ImageCmsProfile(BytesIO(icc))
            pil_srgb = ImageCms.profileToProfile(
                pil_img, src_profile, srgb_profile,
                renderingIntent=0,  # perceptual
                outputMode="RGB"
            )
            return pil_srgb, srgb_icc
        except Exception:
            # Fall back gracefully if the embedded profile is weird
            pass

    return pil_img.convert("RGB"), srgb_icc


def to_cv(img_pil: Image.Image) -> np.ndarray:
    """
    Convert PIL(RGB) -> OpenCV(BGR) without touching PIL.__array__ (avoids NumPy2 deprecation).
    """
    if img_pil.mode != "RGB":
        img_pil = img_pil.convert("RGB")
    w, h = img_pil.size
    arr = np.frombuffer(img_pil.tobytes(), dtype=np.uint8).reshape((h, w, 3))
    return arr[:, :, ::-1].copy()  # RGB->BGR, ensure C-contiguous


def to_pil(img_cv: np.ndarray) -> Image.Image:
    return Image.fromarray(img_cv[:, :, ::-1], mode="RGB")  # BGR->RGB


# -------------------- Resizing --------------------

def resize_single_lanczos(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)


def maybe_make_square(cv_img: np.ndarray) -> np.ndarray:
    h, w = cv_img.shape[:2]
    if w == h:
        return cv_img
    side = max(w, h)
    pad_l = (side - w) // 2
    pad_r = side - w - pad_l
    pad_t = (side - h) // 2
    pad_b = side - h - pad_t
    # Use BORDER_REFLECT_101 to reduce edge seams in prints
    return cv2.copyMakeBorder(cv_img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)


# -------------------- Detail-preserving sharpen --------------------

def edge_mask_from_laplacian(img_bgr: np.ndarray, thresh: float = 6.0, blur_ksize: int = 3) -> np.ndarray:
    """
    Build an edge mask from Laplacian magnitude on luminance.
    - thresh: higher = fewer edges (less sharpening)
    Returns float32 mask in [0,1].
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    mag = np.abs(lap)
    # Smooth the magnitude a bit to avoid salt/pepper edges
    if blur_ksize > 0:
        mag = cv2.GaussianBlur(mag, (blur_ksize, blur_ksize), 0)
    # Normalize and threshold
    m = mag / (mag.max() + 1e-6)
    mask = np.clip((m - (thresh / 255.0)) * (1.0 / max(1e-6, 1.0 - (thresh / 255.0))), 0.0, 1.0)
    # Slight dilation to catch immediate neighborhoods, then feather
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.8)
    return mask.astype(np.float32)


def unsharp_luma_edge_masked(img_bgr: np.ndarray,
                             radius_px: float = 0.5,
                             amount: float = 0.55,
                             threshold: int = 1,
                             edge_thresh: float = 6.0) -> np.ndarray:
    """
    Luma-only unsharp mask, blended by an edge mask to avoid halos/flats changes.
    """
    # Convert to YCrCb and separate luma
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)

    Yf = Y.astype(np.float32)
    blurred = cv2.GaussianBlur(Yf, (0, 0), sigmaX=radius_px, sigmaY=radius_px)
    high = Yf - blurred

    if threshold > 0:
        high[np.abs(high) < threshold] = 0.0

    # Edge mask from the full image (so it follows structural edges)
    mask = edge_mask_from_laplacian(img_bgr, thresh=edge_thresh)  # [0..1]
    # Apply sharpening only where mask is strong
    Y_sharp = Yf + amount * high * mask
    Y_sharp = np.clip(Y_sharp, 0, 255).astype(np.uint8)

    out = cv2.merge([Y_sharp, Cr, Cb])
    return cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)


# -------------------- Main pipeline --------------------

def enhance_to_target(input_path: str,
                      output_path: str,
                      target_px: int = 6000,
                      dpi: int = 300,
                      force_square: bool = False,
                      sharpen_radius: float = 0.5,
                      sharpen_amount: float = 0.55,
                      edge_threshold: float = 6.0):
    # Load & orient
    pil_src = Image.open(input_path)
    pil_src = ImageOps.exif_transpose(pil_src)

    # Convert to sRGB (safe for OpenCV), keep ICC to embed
    pil_srgb, srgb_icc_bytes = pil_to_srgb(pil_src)

    # PIL->OpenCV
    cv_img = to_cv(pil_srgb)

    # Optional square canvas (e.g., for 20x20 prints)
    if force_square:
        cv_img = maybe_make_square(cv_img)

    # Resize (single-step Lanczos tends to keep more micro-contrast)
    out = resize_single_lanczos(cv_img, target_px, target_px if force_square else
    int(round(cv_img.shape[0] * (target_px / cv_img.shape[1]))))

    # If not forcing square and height != target_px, we keep aspect ratio.
    if not force_square and out.shape[1] != target_px:
        out = resize_single_lanczos(cv_img, target_px, target_px)

    # Edge-masked, luma-only unsharp (very conservative defaults)
    out = unsharp_luma_edge_masked(
        out,
        radius_px=sharpen_radius,
        amount=sharpen_amount,
        edge_thresh=edge_threshold
    )

    # Save with sRGB ICC profile & DPI
    pil_out = to_pil(out)
    suffix = Path(output_path).suffix.lower()
    save_kwargs = dict(dpi=(dpi, dpi), icc_profile=srgb_icc_bytes)

    if suffix in {".tif", ".tiff"}:
        pil_out.save(output_path, format="TIFF", compression="tiff_lzw", **save_kwargs)
    elif suffix == ".png":
        pil_out.save(output_path, format="PNG", **save_kwargs)
    else:
        pil_out.save(output_path, format="JPEG", quality=95, subsampling=0, **save_kwargs)

    print(f"✅ Saved {output_path} at {pil_out.size[0]}×{pil_out.size[1]}, {dpi} DPI, sRGB embedded")


def improve(image):
    in_path = Path("images_input") / image
    out_dir = Path("images_output")
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"{in_path.stem}_300DPI{in_path.suffix}"

    force_square = False      # True if you want 20x20 style prints
    sharp_radius = 0.5
    sharp_amount = 0.55
    edge_thresh = 6.0

    enhance_to_target(
        input_path=str(in_path),
        output_path=str(output_path),
        target_px=6000,
        dpi=300,
        force_square=force_square,
        sharpen_radius=sharp_radius,
        sharpen_amount=sharp_amount,
        edge_threshold=edge_thresh,
    )
