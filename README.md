# IMG_tools

A collection of high-quality image-processing utilities written in Python.  
The toolkit includes:

- **AI background removal** (U²-Net via `rembg`)
- **Raster → SVG vectorization** (mono or multi-color)
- **High-resolution enhancement** (6000px upscale, 300 DPI, sharpening, sRGB-safe)

This project is designed for automation workflows—perfect for e-commerce product images, print-on-demand pipelines, AI-generated artwork cleanup, and SVG preparation.

---

## ✨ Features

### **1. Background Removal (AI – U²-Net)**
- Removes background automatically using `rembg`
- Optional edge refinement using OpenCV
- Outputs clean **RGBA PNG** files ready for compositing or printing

### **2. Vectorization to SVG**
- Converts raster images into **clean SVG paths**
- Supports:
  - **Mono** vector mode (line art)
  - **Color** mode using K-Means quantization
- Removes seams using overlap dilation + same-color strokes
- Auto-detects background from image edges

### **3. High-Resolution Enhancement & 300 DPI Export**
- Converts image to **sRGB**, preserving ICC profiles
- Resize to **6000px** (default) using Lanczos
- Applies **luma-only sharpening with edge masking**
  - avoids halos
  - protects flat regions
- Exports TIFF/PNG/JPEG with **embedded ICC** + DPI metadata

---

## 📁 Project Structure

