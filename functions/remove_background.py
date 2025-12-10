import io
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from PIL import Image, ImageOps

# Optional OpenCV for refinement
try:
    import cv2
except ImportError:
    cv2 = None

# rembg for AI background removal
try:
    from rembg import remove as rembg_remove
except ImportError:
    raise RuntimeError("Please install rembg: pip install rembg pillow numpy opencv-python tqdm")

# -------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------

def load_image(path: Path) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGBA") if im.mode in ("RGBA", "LA") else im.convert("RGB")


def save_image(img: Image.Image, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"✅ Saved: {out_path}")


# -------------------------------------------------------------
# Background removal
# -------------------------------------------------------------

def remove_bg_rembg(img: Image.Image) -> Image.Image:
    """Use rembg (U²-Net) to remove background."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    out = rembg_remove(buf.getvalue())
    return Image.open(io.BytesIO(out)).convert("RGBA")


def refine_alpha(rgba: Image.Image, feather: int = 2, matte_blur: int = 1) -> Image.Image:
    """Optional smoothing of edges."""
    if cv2 is None:
        return rgba
    arr = np.array(rgba)
    bgr, alpha = arr[:, :, :3], arr[:, :, 3]
    if matte_blur > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=matte_blur)
    if feather > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (feather * 2 + 1, feather * 2 + 1))
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, kernel, iterations=1)
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel, iterations=1)
    return Image.fromarray(np.dstack([bgr, alpha]).astype(np.uint8))


# -------------------------------------------------------------
# Main function (simple use)
# -------------------------------------------------------------

def remove_background(input_path: str, output_path: str):
    """
    Removes background from a single image and saves output as PNG.
    Example:
        remove_background("images_input/diamond.png", "images_output/diamond.png")
    """
    inp = Path(input_path)
    out = Path(output_path)

    print(f"🪄 Removing background for: {inp.name}")

    img = load_image(inp)
    rgba = remove_bg_rembg(img)
    rgba = refine_alpha(rgba)
    save_image(rgba, out)

    print("✨ Done!")


def removeBackground(image):
    in_path = Path("images_input") / image
    out_dir = Path("images_output")
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"{in_path.stem}_noBG{in_path.suffix}"

    remove_background(str(in_path), str(output_path))
