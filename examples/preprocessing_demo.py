"""
preprocessing_demo.py

Runnable implementation of four NCCT preprocessing candidates evaluated
for infarct visibility: window normalization, CLAHE, unsharp masking, and
an asymmetry map. Runs on a synthetic, generated brain-like image with a
simulated lesion -- no real patient data.

Dependencies: numpy, opencv-python
    pip install numpy opencv-python
"""

import numpy as np
import cv2


# ---------------------------------------------------------------------
# 1. Synthetic example image: a brain-like ellipse with a simulated
#    hypodense "lesion" patch, plus noise -- for illustration only.
# ---------------------------------------------------------------------

def make_synthetic_slice(size=256, lesion=True, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), dtype=np.float32)

    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size // 2, size // 2

    # "brain" as a filled ellipse with mid-range intensity + texture
    brain_mask = ((xx - cx) / (size * 0.35)) ** 2 + ((yy - cy) / (size * 0.42)) ** 2 <= 1
    img[brain_mask] = 120 + rng.normal(0, 8, size=img.shape)[brain_mask]

    # brighter "skull" ring around it
    skull_mask = (((xx - cx) / (size * 0.44)) ** 2 + ((yy - cy) / (size * 0.5)) ** 2 <= 1) & ~brain_mask
    img[skull_mask] = 200 + rng.normal(0, 5, size=img.shape)[skull_mask]

    if lesion:
        # a subtle, low-contrast hypodense patch off-center (one hemisphere)
        lx, ly, lr = int(cx - size * 0.18), int(cy + size * 0.05), int(size * 0.07)
        lesion_mask = ((xx - lx) ** 2 + (yy - ly) ** 2) <= lr ** 2
        lesion_mask &= brain_mask
        img[lesion_mask] -= 12  # subtle hypodensity, the hard-to-see kind

    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


# ---------------------------------------------------------------------
# 2. Window normalization (percentile-based display windowing)
# ---------------------------------------------------------------------

def window_normalize(img, low_pct=1, high_pct=99):
    foreground = img[img > 0]
    lo, hi = np.percentile(foreground, [low_pct, high_pct])
    clipped = np.clip(img, lo, hi)
    normalized = (clipped - lo) / (hi - lo + 1e-6) * 255
    return normalized.astype(np.uint8)


# ---------------------------------------------------------------------
# 3. CLAHE
# ---------------------------------------------------------------------

def apply_clahe(img, clip_limit=1.6, tile_grid=(8, 8)):
    base = window_normalize(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(base)


# ---------------------------------------------------------------------
# 4. Unsharp masking
# ---------------------------------------------------------------------

def unsharp_mask(img, amount=1.45, blur_weight=0.45):
    base = window_normalize(img).astype(np.float32)
    denoised = cv2.bilateralFilter(base.astype(np.uint8), d=5, sigmaColor=50, sigmaSpace=50).astype(np.float32)
    blurred = cv2.GaussianBlur(denoised, (0, 0), sigmaX=2)
    sharpened = amount * denoised - blur_weight * blurred
    return np.clip(sharpened, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------
# 5. Asymmetry map (compare to horizontally flipped version)
# ---------------------------------------------------------------------

def asymmetry_map(img):
    base = window_normalize(img).astype(np.float32)
    smooth = cv2.GaussianBlur(base, (0, 0), sigmaX=2)
    flipped = np.fliplr(smooth)
    diff = np.abs(smooth - flipped)
    diff = (diff / (diff.max() + 1e-6)) * 255
    return diff.astype(np.uint8)


# ---------------------------------------------------------------------
# 6. Multi-channel stack for model input
# ---------------------------------------------------------------------

def build_multichannel_input(img):
    """Returns a (3, H, W) float array: window_norm, CLAHE, asymmetry."""
    channels = np.stack([
        window_normalize(img) / 255.0,
        apply_clahe(img) / 255.0,
        asymmetry_map(img) / 255.0,
    ], axis=0)
    return channels


if __name__ == "__main__":
    img = make_synthetic_slice()

    wn = window_normalize(img)
    cl = apply_clahe(img)
    us = unsharp_mask(img)
    asym = asymmetry_map(img)
    stacked = build_multichannel_input(img)

    print(f"Original shape: {img.shape}, dtype: {img.dtype}")
    print(f"Window-normalized range: [{wn.min()}, {wn.max()}]")
    print(f"CLAHE range: [{cl.min()}, {cl.max()}]")
    print(f"Unsharp range: [{us.min()}, {us.max()}]")
    print(f"Asymmetry map range: [{asym.min()}, {asym.max()}]")
    print(f"Multi-channel model input shape: {stacked.shape} (channels, H, W)")

    # Optional: save a side-by-side comparison image
    try:
        import os
        out_dir = os.path.join(os.path.dirname(__file__), "..", "figures")
        os.makedirs(out_dir, exist_ok=True)
        comparison = np.hstack([img, wn, cl, us, asym])
        out_path = os.path.join(out_dir, "example_comparison.png")
        cv2.imwrite(out_path, comparison)
        print(f"Saved side-by-side comparison to {out_path}")
    except Exception as e:
        print(f"(Skipped saving comparison image: {e})")
