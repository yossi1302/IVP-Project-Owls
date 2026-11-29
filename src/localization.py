"""Find the clock face in a photo.

locate_clock(image) returns (cx, cy, radius) in the original image's pixels,
or None if no clock is found. Steps: shrink the image, blur, find circle
candidates with Hough, score them by how well edges follow the circle,
pick one, and retry on a contrast-enhanced copy if the result is weak.
"""

import cv2
import numpy as np


# Pixel values are for the resized image.
PARAMS = {
    "work_size": 512,          # longest side after resizing
    "blur_kernel": 5,          # median blur size, <= 1 means no blur
    "hough_dp": 1.2,
    "canny_high": 100,         # low threshold is half of this
    "hough_votes": 30,
    "min_radius_frac": 0.05,   # of the shorter image side
    "max_radius_frac": 0.60,
    "max_candidates": 60,
    "support_samples": 360,    # points checked on each circle
    "support_tolerance": 2,    # search +-2 px along the radius
    "radial_cos_min": 0.8,     # edge direction must be within ~37 deg of the radius
    "prefer_larger_ratio": 0.8,
    "min_score": 0.25,
    "weak_score": 0.45,        # below this we try the fallback
    "fallback_clahe_clip": 2.0,
    "fallback_clahe_tiles": 8,
    "fallback_hough_votes": 20,
    "fallback_canny_high": 60,
}


def resize_for_detection(image, work_size=PARAMS["work_size"]):
    """Shrink so the longest side is work_size. Returns (image, scale)."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= work_size:
        return image, 1.0  # don't upscale small images
    scale = work_size / longest
    new_size = (round(width * scale), round(height * scale))  # cv2 wants (w, h)
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale


def to_original_coordinates(cx, cy, radius, scale):
    return cx / scale, cy / scale, radius / scale


def to_gray(image):
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def radial_support(edges, gx, gy, cx, cy, radius, params=PARAMS):
    """Fraction of circle points with an edge nearby pointing along the radius."""
    height, width = edges.shape
    angles = np.linspace(0, 2 * np.pi, params["support_samples"], endpoint=False)
    ux, uy = np.cos(angles), np.sin(angles)
    supported = np.zeros(len(angles), dtype=bool)

    tol = params["support_tolerance"]
    for offset in range(-tol, tol + 1):
        xs = np.round(cx + (radius + offset) * ux).astype(int)
        ys = np.round(cy + (radius + offset) * uy).astype(int)
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        x, y = xs[inside], ys[inside]
        gxs, gys = gx[y, x], gy[y, x]
        magnitude = np.hypot(gxs, gys) + 1e-9
        cos_angle = np.abs(gxs * ux[inside] + gys * uy[inside]) / magnitude
        radial_edge = (edges[y, x] > 0) & (cos_angle >= params["radial_cos_min"])
        supported[inside] |= radial_edge
    return float(supported.mean())


def chance_support(edges, params=PARAMS):
    """Support a random circle would get on this image by luck.

    Busy images have lots of edges, so we subtract this from the score.
    """
    p = float((edges > 0).mean())
    cone = 4 * np.arccos(params["radial_cos_min"]) / (2 * np.pi)
    checked = 2 * params["support_tolerance"] + 1
    return 1 - (1 - p * cone) ** checked


def score_candidates(gray, params=PARAMS):
    """Blur, run Hough and score every candidate.

    Returns (scored, blurred, edges); scored is a list of (score, cx, cy, r).
    """
    if params["blur_kernel"] > 1:
        blurred = cv2.medianBlur(gray, params["blur_kernel"])
    else:
        blurred = gray
    short_side = min(gray.shape)
    min_r = max(1, int(params["min_radius_frac"] * short_side))
    max_r = int(params["max_radius_frac"] * short_side)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=params["hough_dp"],
        minDist=min_r,
        param1=params["canny_high"],
        param2=params["hough_votes"],
        minRadius=min_r,
        maxRadius=max_r,
    )
    edges = cv2.Canny(blurred, params["canny_high"] // 2, params["canny_high"])
    if circles is None:
        return [], blurred, edges

    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    chance = chance_support(edges, params)

    scored = []
    for cx, cy, r in circles[0][: params["max_candidates"]]:
        score = radial_support(edges, gx, gy, cx, cy, r, params) - chance
        scored.append((score, float(cx), float(cy), float(r)))
    return scored, blurred, edges


def select_circle(scored, params=PARAMS):
    """Pick the biggest circle among the ones scoring close to the best.

    The outer rim and inner rings of the dial often score about the same,
    and we want the rim.
    """
    if not scored:
        return None
    best_score = max(s[0] for s in scored)
    if best_score < params["min_score"]:
        return None
    close = [s for s in scored if s[0] >= params["prefer_larger_ratio"] * best_score]
    score, cx, cy, r = max(close, key=lambda s: s[3])
    return cx, cy, r, score


def detect_circle(gray, params=PARAMS):
    """Returns (cx, cy, r, score) on the given (resized) image, or None."""
    scored, _, _ = score_candidates(gray, params)
    return select_circle(scored, params)


def enhance_contrast(gray, params=PARAMS):
    tiles = params["fallback_clahe_tiles"]
    clahe = cv2.createCLAHE(clipLimit=params["fallback_clahe_clip"], tileGridSize=(tiles, tiles))
    return clahe.apply(gray)


def find_circle(gray, params=PARAMS):
    """Normal pass, plus a CLAHE retry with looser thresholds if it's weak.

    Returns (cx, cy, r, score, method) or None.
    """
    primary = detect_circle(gray, params)
    if primary is not None and primary[3] >= params["weak_score"]:
        return (*primary, "primary")

    fallback_params = dict(params, hough_votes=params["fallback_hough_votes"],
                           canny_high=params["fallback_canny_high"])
    fallback = detect_circle(enhance_contrast(gray, params), fallback_params)

    if fallback is None and primary is None:
        return None
    if primary is None or (fallback is not None and fallback[3] > primary[3]):
        return (*fallback, "fallback")
    return (*primary, "primary")


def locate_clock_details(image, params=PARAMS):
    """Same as locate_clock but returns a dict that also has score, method and scale."""
    if image is None or image.size == 0:
        raise ValueError("locate_clock needs a non-empty image")

    small, scale = resize_for_detection(image, params["work_size"])
    found = find_circle(to_gray(small), params)
    if found is None:
        return None
    cx, cy, radius, score, method = found
    cx, cy, radius = to_original_coordinates(cx, cy, radius, scale)
    return {"cx": cx, "cy": cy, "radius": radius, "score": score,
            "method": method, "scale": scale}


def locate_clock(image, params=PARAMS):
    """Returns (cx, cy, radius) in original image pixels, or None."""
    details = locate_clock_details(image, params)
    if details is None:
        return None
    return details["cx"], details["cy"], details["radius"]
