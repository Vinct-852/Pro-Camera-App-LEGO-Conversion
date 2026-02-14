import os
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# --- Configuration ---
MAX_BRICKS = 100
EDGE_STRENGTH = 0.8  # how much edges darken the image (Task 2)
EDGE_STRENGTH_TASK3 = 0.2  # lighter edge darkening so skin stays warm, not gray
# CLAHE: local contrast so cheek highlight vs shadow "pop" (facial volume)
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID_SIZE = (2, 2)

# The three allowed LEGO colors (Task 2)
COLORS = {
    "white": (255, 255, 255),
    "gray": (128, 128, 128),
    "black": (0, 0, 0),
}

# Task 3: extended palette (more than three colors; includes hues for color preservation)
# Multiple skin/beige tones so natural skin (warm, often R>G>B) matches skin bricks, not gray
COLORS_TASK3 = {
    "white": (255, 255, 255),
    "light_gray": (200, 200, 200),
    "gray": (150, 150, 150),
    "dark_gray": (100, 100, 100),
    "charcoal": (60, 60, 60),
    "black": (0, 0, 0),
    "red": (200, 60, 60),
    "blue": (60, 80, 180),
    "green": (60, 140, 80),
    "yellow": (220, 200, 80),
    # Warm skin/beige continuum so (R>G>B) pixels match skin, not light_gray
    "skin_light": (245, 218, 205),
    "skin_peach": (235, 200, 180),
    "skin": (222, 188, 168),
    "skin_warm_beige": (212, 188, 172),
    "skin_beige": (205, 185, 172),
    "skin_soft": (208, 198, 190),
    "skin_mid": (195, 165, 148),
    "skin_tan": (178, 148, 132),
    "skin_dark": (158, 128, 115),
}

# Task 3: brick sizes (width, height) in studs, largest first for greedy placement
BRICK_SIZES_TASK3 = [(2, 4), (2, 3), (2, 2), (1, 4), (1, 3), (1, 2), (1, 1)]

# PIL ImageFilter kernels (3x3, row-major). scale=1, offset=0 unless noted.
# Laplacian
_LAPLACIAN_KERNEL = (-1, -1, -1, -1, 8, -1, -1, -1, -1)
# Sobel X and Y (user-provided)
_SOBEL_X_KERNEL = (1, 2, 1, 0, 0, 0, -1, -2, -1)
_SOBEL_Y_KERNEL = (1, 0, -1, 2, 0, -2, 1, 0, -1)
# Prewitt X and Y
_PREWITT_X_KERNEL = (-1, 0, 1, -1, 0, 1, -1, 0, 1)
_PREWITT_Y_KERNEL = (-1, -1, -1, 0, 0, 0, 1, 1, 1)


def _arr_to_gray_pil(arr: np.ndarray) -> Image.Image:
    """Convert RGB numpy array to PIL grayscale Image (mode L)."""
    pil_rgb = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    return pil_rgb.convert("L")


def _edge_magnitude_normalized(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Compute magnitude from gradient images and normalize to [0, 1]."""
    gx = np.asarray(gx, dtype=np.float64)
    gy = np.asarray(gy, dtype=np.float64)
    mag = np.sqrt(gx * gx + gy * gy)
    if mag.max() > 0:
        mag = mag / mag.max()
    return np.clip(mag, 0, 1).astype(np.float32)


def _gray_and_normalize(arr: np.ndarray) -> np.ndarray:
    """Convert to grayscale float and normalize to [0, 1] using PIL."""
    gray_pil = _arr_to_gray_pil(arr)
    return np.array(gray_pil, dtype=np.float32) / 255.0


def apply_clahe(gray: np.ndarray) -> np.ndarray:
    """
    Contrast Limited Adaptive Histogram Equalization on luminance.
    Enhances contrast locally (e.g. cheek highlight vs shadow) for facial volume.
    gray: float [0, 1]; returns float [0, 1].
    """
    gray_uint8 = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE)
    out = clahe.apply(gray_uint8)
    return out.astype(np.float32) / 255.0


def prewitt_edge_magnitude(arr: np.ndarray) -> np.ndarray:
    """Prewitt edge detection using PIL ImageFilter.Kernel. Returns (H, W) float in [0, 1]."""
    gray = _arr_to_gray_pil(arr)
    edge_x = gray.filter(ImageFilter.Kernel((3, 3), _PREWITT_X_KERNEL, 1, 0))
    edge_y = gray.filter(ImageFilter.Kernel((3, 3), _PREWITT_Y_KERNEL, 1, 0))
    return _edge_magnitude_normalized(np.array(edge_x), np.array(edge_y))


def sobel_edge_magnitude(arr: np.ndarray) -> np.ndarray:
    """Sobel edge detection using PIL ImageFilter.Kernel. Returns (H, W) float in [0, 1]."""
    gray = _arr_to_gray_pil(arr)
    edge_x = gray.filter(ImageFilter.Kernel((3, 3), _SOBEL_X_KERNEL, 1, 0))
    edge_y = gray.filter(ImageFilter.Kernel((3, 3), _SOBEL_Y_KERNEL, 1, 0))
    return _edge_magnitude_normalized(np.array(edge_x), np.array(edge_y))


def laplacian_edge_magnitude(arr: np.ndarray) -> np.ndarray:
    """Laplacian edge detection using PIL ImageFilter.Kernel. Returns (H, W) float in [0, 1]."""
    gray = _arr_to_gray_pil(arr)
    edge = gray.filter(ImageFilter.Kernel((3, 3), _LAPLACIAN_KERNEL, 1, 0))
    mag = np.abs(np.array(edge, dtype=np.float64))
    if mag.max() > 0:
        mag = mag / mag.max()
    return np.clip(mag.astype(np.float32), 0, 1)


def get_closest_color(pixel: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Find which of the 3 allowed colors is closest to the input pixel."""
    pixel_arr = np.array(pixel)
    best_color = (255, 255, 255)
    min_dist = float("inf")

    for _, value in COLORS.items():
        dist = np.linalg.norm(pixel_arr - np.array(value))
        if dist < min_dist:
            min_dist = dist
            best_color = value
    return best_color


def _is_warm_pixel(r: int, g: int, b: int) -> bool:
    """True if pixel has warm undertones (e.g. skin): R >= G >= B with some margin."""
    return r > g - 15 and g > b - 15 and r > b


def _is_neutral_gray(r: int, g: int, b: int) -> bool:
    """True if palette color is neutral gray (R ≈ G ≈ B)."""
    return abs(r - g) <= 5 and abs(g - b) <= 5


def get_closest_color_task3(pixel: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Closest palette color in RGB; warm pixels (skin) are nudged away from neutral gray."""
    r, g, b = pixel
    pixel_arr = np.array(pixel)
    best_color = (255, 255, 255)
    min_dist = float("inf")
    warm = _is_warm_pixel(r, g, b)
    for _, value in COLORS_TASK3.items():
        dist = np.linalg.norm(pixel_arr - np.array(value))
        # Slight penalty so warm skin doesn't pick gray when a skin tone is close
        if warm and _is_neutral_gray(value[0], value[1], value[2]):
            dist *= 1.2
        if dist < min_dist:
            min_dist = dist
            best_color = value
    return best_color


def _brick_key(bw: int, bh: int) -> str:
    """Canonical string key for brick size (e.g. '2x4', '1x1')."""
    return f"{bw}x{bh}"


def _place_bricks_greedy(
    grid: np.ndarray,
) -> List[Tuple[int, int, int, int, Tuple[int, int, int]]]:
    """
    Greedily cover the color grid with bricks (largest first).
    grid: (H, W, 3) uint8 RGB.
    Returns list of (x, y, width, height, color).
    """
    h, w = grid.shape[:2]
    used = np.zeros((h, w), dtype=bool)
    bricks: list[Tuple[int, int, int, int, Tuple[int, int, int]]] = []

    for y in range(h):
        for x in range(w):
            if used[y, x]:
                continue
            color = tuple(int(v) for v in grid[y, x])
            # Try largest brick first that fits and has uniform color
            placed = False
            for bw, bh in BRICK_SIZES_TASK3:
                if x + bw > w or y + bh > h:
                    continue
                # Check all cells in rectangle are unused and same color
                ok = True
                for dy in range(bh):
                    for dx in range(bw):
                        ny, nx = y + dy, x + dx
                        if used[ny, nx]:
                            ok = False
                            break
                        if tuple(int(v) for v in grid[ny, nx]) != color:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    bricks.append((x, y, bw, bh, color))
                    for dy in range(bh):
                        for dx in range(bw):
                            used[y + dy, x + dx] = True
                    placed = True
                    break
            if not placed:
                # Fallback: place 1x1 (should not happen if 1x1 is in BRICK_SIZES_TASK3)
                bricks.append((x, y, 1, 1, color))
                used[y, x] = True
    return bricks


def convert_to_lego_task2(
    image_path: str,
    max_bricks: int = MAX_BRICKS,
    edge_method: Optional[str] = None,
    return_color_grid: bool = False,
    return_before_quant: bool = False,
    return_morph_light: bool = False,
) -> Union[
    Image.Image,
    Tuple[Image.Image, Image.Image],
    Tuple[Image.Image, Image.Image, Image.Image],
    Tuple[Image.Image, Image.Image, Image.Image, Image.Image],
]:
    """
    Convert an image at `image_path` to a LEGO-like image.
    Uses 1x1 bricks and exactly three colors (white, gray, black).
    Processes at full resolution; the at-most-100×100 limit is applied only when
    constructing the brick grid (downscale to max_bricks per side before drawing).
    If edge_method is "prewitt", "sobel", or "laplacian", edges are emphasized
    (darkened) before quantization to preserve facial depth and fine details.
    """
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]

    # Build luminance; CLAHE for local contrast (cheek highlight vs shadow "pop")
    gray = _gray_and_normalize(arr)
    gray = apply_clahe(gray)

    # Darken at edges
    if edge_method == "prewitt":
        edge = prewitt_edge_magnitude(arr)
    elif edge_method == "sobel":
        edge = sobel_edge_magnitude(arr)
    elif edge_method == "laplacian":
        edge = laplacian_edge_magnitude(arr)
    else:
        edge = np.zeros_like(gray)  
    gray = np.clip(gray - EDGE_STRENGTH * edge, 0, 1)
    
    if return_morph_light:
        edge_img = Image.fromarray((edge * 255).astype(np.uint8), mode="L")

    if return_before_quant:
        before_quant_img = Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8), mode="L")

    # Quantize to 3 colors (use gray luminance as RGB for palette choice)
    grid = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            L = int(round(gray[y, x] * 255))
            grid[y, x] = get_closest_color((L, L, L))
    if return_color_grid:
        color_grid_img = Image.fromarray(grid, mode="RGB")

    # 2. Apply at-most-100×100-blocks limit only when constructing the LEGO grid
    scale = min(max_bricks / w, max_bricks / h)
    width = max(1, int(round(w * scale)))
    height = max(1, int(round(h * scale)))
    grid = cv2.resize(grid, (width, height), interpolation=cv2.INTER_AREA)
    # Re-quantize to palette after resize
    for y in range(height):
        for x in range(width):
            grid[y, x] = get_closest_color(tuple(int(v) for v in grid[y, x]))

    # 3. Create high-res canvas (10x scale)
    scale = 10
    output_img = Image.new("RGB", (width * scale, height * scale), (255, 255, 255))
    draw = ImageDraw.Draw(output_img)

    # 4. Draw Bricks
    for y in range(height):
        for x in range(width):
            lego_color = tuple(int(v) for v in grid[y, x])

            # Brick coordinates
            x0, y0 = x * scale, y * scale
            x1, y1 = x0 + scale, y0 + scale

            # Draw base brick
            draw.rectangle([x0, y0, x1, y1], fill=lego_color, outline=(50, 50, 50))

            # Draw LEGO stud (circle)
            stud_margin = 2
            draw.ellipse(
                [x0 + stud_margin, y0 + stud_margin, x1 - stud_margin, y1 - stud_margin],
                outline=(100, 100, 100),
            )

    if return_before_quant and return_color_grid and return_morph_light:
        return output_img, before_quant_img, color_grid_img, edge_img
    if return_before_quant and return_color_grid:
        return output_img, before_quant_img, color_grid_img
    if return_before_quant:
        return output_img, before_quant_img
    if return_color_grid:
        return output_img, color_grid_img
    return output_img


def convert_to_lego_task3(
    image_path: str,
    max_bricks: int = MAX_BRICKS,
) -> Tuple[Image.Image, dict]:
    """
    Task 3: Convert image to LEGO-style using multiple brick sizes and more than
    three colors. Color is preserved (no grayscale): RGB is used for quantization.
    Edge darkening always uses Sobel. Returns:
      1) A rendered LEGO-style image showing how bricks are combined.
      2) A brick summary: total number of bricks and the count for each brick type.
    """
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]

    # Edge magnitude from luminance (for darkening only); Task 3 always uses Sobel
    edge = sobel_edge_magnitude(arr)
    # Light edge darkening so skin and other colors stay accurate (not pushed to gray)
    rgb_float = arr.astype(np.float32) / 255.0
    edge_3d = np.clip(edge, 0, 1)[..., np.newaxis]
    rgb_darkened = np.clip(rgb_float - EDGE_STRENGTH_TASK3 * edge_3d, 0, 1)

    # Quantize to extended palette using actual RGB (color is crucial; no grayscale)
    grid = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            r, g, b = (int(round(c * 255)) for c in rgb_darkened[y, x])
            grid[y, x] = get_closest_color_task3((r, g, b))

    scale_grid = min(max_bricks / w, max_bricks / h)
    width = max(1, int(round(w * scale_grid)))
    height = max(1, int(round(h * scale_grid)))
    grid = cv2.resize(grid, (width, height), interpolation=cv2.INTER_AREA)
    for y in range(height):
        for x in range(width):
            grid[y, x] = get_closest_color_task3(tuple(int(v) for v in grid[y, x]))

    bricks = _place_bricks_greedy(grid)

    # Brick summary: total and per-type counts
    summary: dict = {"total": len(bricks)}
    for _, _, bw, bh, _ in bricks:
        key = _brick_key(bw, bh)
        summary[key] = summary.get(key, 0) + 1

    # Render at 10x scale
    scale = 10
    out_w = width * scale
    out_h = height * scale
    output_img = Image.new("RGB", (out_w, out_h), (255, 255, 255))
    draw = ImageDraw.Draw(output_img)

    for x, y, bw, bh, lego_color in bricks:
        x0 = x * scale
        y0 = y * scale
        x1 = x0 + bw * scale
        y1 = y0 + bh * scale
        draw.rectangle([x0, y0, x1, y1], fill=lego_color, outline=(50, 50, 50))
        # One stud per unit (LEGO stud pattern)
        stud_margin = 2
        stud_r = (scale - 2 * stud_margin) // 2
        for dy in range(bh):
            for dx in range(bw):
                cx = x0 + dx * scale + scale // 2
                cy = y0 + dy * scale + scale // 2
                draw.ellipse(
                    [
                        cx - stud_r,
                        cy - stud_r,
                        cx + stud_r,
                        cy + stud_r,
                    ],
                    outline=(100, 100, 100),
                )

    return output_img, summary

