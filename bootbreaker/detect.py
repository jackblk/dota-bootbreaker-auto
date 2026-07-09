"""Color-based detection of the play region, ball, and cart (OpenCV/HSV)."""

import os

import cv2
import numpy as np

_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
# Larger kernel to merge the ball's fragmented glow ring into a single blob.
_BALL_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

# The play region is found in two stages, as the whole popup modal then the
# play field inside it:
#   1. Template-match the modal's four CORNER DOTS on the raw frame. The popup
#      has a thin tan (#927763) frame whose corners carry a small round bracket
#      dot (tl/bl/br); the top-right corner is the dark X close button. These
#      are distinctive *shapes* at the modal's outer corners, so matching finds
#      them cleanly regardless of the Dota client chrome behind the popup.
#   2. Reconstruct the modal bbox from the matched corner centres, then inset by
#      fixed ratios to the play field (so ball/cart detection runs on the field
#      only, not the curtains/joker in the modal margins, which would otherwise
#      produce false positives).
#
# Why corners and not the gold panel: the old anchor (largest gold contour /
# top panel) was defeated whenever the Dota client is visible behind the popup
# (it always is) — the client's full-width gold menu bar merges into the mask
# and swamps the panel, blowing the region off-screen. Matching is multi-scale
# because the popup's pixel size scales with monitor resolution (templates were
# captured on a 2560-wide frame; scales <1 handle higher-res, >1 lower-res).
_CORNER_FILES = {
    "tl": "corner_tl.png",  # top-left tan bracket dot
    "tr": "corner_tr.png",  # top-right X close button
    "bl": "corner_bl.png",  # bottom-left tan bracket dot
    "br": "corner_br.png",  # bottom-right tan bracket dot
}
_CORNER_TEMPLATES = None  # lazy {name: grayscale template}
_CORNER_SCALES = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6)
_CORNER_THRESHOLD = 0.7  # min TM_CCOEFF_NORMED peak to trust a corner
_MIN_CORNERS = 3  # need >=3 of 4 to reconstruct the rectangle
_MIN_FIELD_PX = 100  # reject degenerate regions
_MODAL_ASPECT = (0.85, 1.20)  # modal is ~square (w/h ~= 1.0); guards junk boxes
# Play field as a fraction of the modal bbox (measured from a reference capture:
# modal (644,90,1259,1256) -> field (864,202,832,1019)). Fixed game-UI geometry.
_FIELD_FROM_MODAL = {"left": 0.1747, "top": 0.0892, "width": 0.6608, "height": 0.8113}


def _corner_templates():
    """Load + cache the four corner templates (grayscale). Missing files are
    skipped, so a partial set still works as long as >=_MIN_CORNERS survive."""
    global _CORNER_TEMPLATES
    if _CORNER_TEMPLATES is None:
        loaded = {}
        for name, fn in _CORNER_FILES.items():
            t = cv2.imread(os.path.join(os.path.dirname(__file__), fn),
                           cv2.IMREAD_GRAYSCALE)
            if t is not None:
                loaded[name] = t
        _CORNER_TEMPLATES = loaded
    return _CORNER_TEMPLATES


def _largest_contour(mask, min_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        return None
    return c


def _centroid(contour):
    m = cv2.moments(contour)
    if m["m00"] == 0:
        return None
    return (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))


def _match_corner(gray, tmpl):
    """Best (score, cx, cy) for one corner template over all scales, with cx,cy
    in full-frame coords. Scales the FRAME (template stays fixed size)."""
    th, tw = tmpl.shape
    best = (-1.0, 0.0, 0.0)
    fh, fw = gray.shape
    for s in _CORNER_SCALES:
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        scaled = cv2.resize(gray, (round(fw * s), round(fh * s)), interpolation=interp)
        if scaled.shape[0] < th or scaled.shape[1] < tw:
            continue
        res = cv2.matchTemplate(scaled, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, mloc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (mx, (mloc[0] + tw / 2) / s, (mloc[1] + th / 2) / s)
    return best


def detect_play_region(image) -> dict | None:
    """Find the play field via the popup modal's four corner dots.

    Multi-scale template-matches each corner dot (tl/bl/br tan brackets, tr X
    button) on the raw frame, keeps those scoring >=_CORNER_THRESHOLD, and needs
    >=_MIN_CORNERS of 4 to reconstruct the modal rectangle from the matched
    centres. Then insets the modal by fixed ratios (_FIELD_FROM_MODAL) to the
    play field. Robust to the Dota client chrome behind the popup, which defeated
    the old gold anchor. Returns None if too few corners match or the modal box
    is implausible (so main asks the user to make the popup visible, not use junk).
    """
    templates = _corner_templates()
    if len(templates) < _MIN_CORNERS:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = {}
    for name, tmpl in templates.items():
        score, cx, cy = _match_corner(gray, tmpl)
        if score >= _CORNER_THRESHOLD:
            found[name] = (cx, cy)
    if len(found) < _MIN_CORNERS:
        return None
    # Modal edges = mean of the corner centres that lie on each edge. With >=3 of
    # 4 corners, every edge has at least one contributor.
    lefts = [found[n][0] for n in ("tl", "bl") if n in found]
    rights = [found[n][0] for n in ("tr", "br") if n in found]
    tops = [found[n][1] for n in ("tl", "tr") if n in found]
    bottoms = [found[n][1] for n in ("bl", "br") if n in found]
    if not (lefts and rights and tops and bottoms):
        return None
    m_left, m_right = sum(lefts) / len(lefts), sum(rights) / len(rights)
    m_top, m_bottom = sum(tops) / len(tops), sum(bottoms) / len(bottoms)
    m_w, m_h = m_right - m_left, m_bottom - m_top
    if m_w < _MIN_FIELD_PX or m_h < _MIN_FIELD_PX:
        return None
    # Modal is ~square; a bad aspect means a mis-matched corner corrupted the box.
    if not (_MODAL_ASPECT[0] <= m_w / m_h <= _MODAL_ASPECT[1]):
        return None
    # Inset the modal to the play field.
    return {
        "left": round(m_left + _FIELD_FROM_MODAL["left"] * m_w),
        "top": round(m_top + _FIELD_FROM_MODAL["top"] * m_h),
        "width": round(_FIELD_FROM_MODAL["width"] * m_w),
        "height": round(_FIELD_FROM_MODAL["height"] * m_h),
    }


_MIN_BALL_AREA = 60  # px; ball glow blobs are ~230+, debris fragments are tiny
_MAX_BALL_WIDTH = 75  # px; wider cyan blobs are steel-blue bricks, not the ball
_MIN_BOOT_BROWN = 400  # px of brown near the glow to confirm it's the boot (ball)
_BOOT_PAD = 30  # px window around the glow to look for the boot
# The cart's teal glass is cyan like the ball glow, and its red body reads as
# "brown" next to it, so we blank the cart before searching. Keep this blank as
# small as possible: a wide/tall blank swallows the ball on a tight-angle
# descent onto the cart (it disappears in the blank's shadow, then re-emerges
# too low to catch). Measured on the reference frames (tmp/probe_cart_blank.py):
# the glass only leaks as a false ball at half-width < ~70 (it sits ~70px off
# centre, below it), and never leaks above the centroid at any height. So the
# width must stay >= 80, but the top can be shallow, keeping the descending ball
# visible right down to just above the cart.
_CART_BLANK_UP = 45  # px above the cart centroid
_CART_BLANK_HALF_W = 80  # px each side of the cart centroid
_MIN_CART_AREA = 40  # px; smallest red blob considered part of the cart
_CART_PART_FRAC = 0.4  # keep red blocks >= this fraction of the largest (awning
#                        halves); rejects small decorations and the move arrows

# The boot's cyan glow is a bright, saturated cyan. The steel-blue bricks share
# its hue but are a flat, dull colour (measured S=110, V=162 vs the glow's
# S~214, V>=180), so a high saturation+value floor rejects the bricks while
# keeping the glow. Upper bound stays wide to survive motion blur.
_CYAN_LO = (80, 130, 170)
_CYAN_HI = (110, 255, 255)


def detect_ball(image, cart: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """Locate the ball (the flying boot). The boot has a cyan glow ring plus a
    brown boot body; we find cyan blobs and keep the one with a brown boot
    beside it. That rejects the pastel steel-blue bricks (same hue as the glow
    but no adjacent boot) and the cart's own teal glass.
    """
    h, w = image.shape[:2]
    roi = image.copy()
    if cart is not None:
        cx, cy = cart
        # Blank just the cart (its teal glass), not the whole bottom strip, so
        # a low ball off to the side is still visible.
        roi[max(0, cy - _CART_BLANK_UP):,
            max(0, cx - _CART_BLANK_HALF_W):min(w, cx + _CART_BLANK_HALF_W)] = 0
    else:
        roi[int(h * 0.82):, :] = 0  # fallback: blank the bottom strip
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Cyan glow: saturated + bright to reject dull steel-blue bricks of the same
    # hue. Closed into one blob.
    cyan = cv2.inRange(hsv, _CYAN_LO, _CYAN_HI)
    cyan = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, _BALL_KERNEL)
    # Brown boot body: warm hue, darker than the bright gold bricks.
    brown = cv2.inRange(hsv, (3, 90, 40), (18, 255, 175))

    contours, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_brown = -1
    best_win = None
    for c in contours:
        if cv2.contourArea(c) < _MIN_BALL_AREA:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw > _MAX_BALL_WIDTH:
            continue
        x1, y1 = max(0, x - _BOOT_PAD), max(0, y - _BOOT_PAD)
        x2, y2 = min(w, x + bw + _BOOT_PAD), min(h, y + bh + _BOOT_PAD)
        brown_near = int(brown[y1:y2, x1:x2].sum() / 255)
        if brown_near > best_brown:
            best_brown = brown_near
            best = c
            best_win = (x1, y1, x2, y2)
    if best is None or best_brown < _MIN_BOOT_BROWN:
        return None
    # Center on the brown boot body, not the cyan glow (the glow sits to one
    # side of the boot, so its centroid is off-centre).
    x1, y1, x2, y2 = best_win
    m = cv2.moments(brown[y1:y2, x1:x2], binaryImage=True)
    if m["m00"] > 0:
        return (int(x1 + m["m10"] / m["m00"]), int(y1 + m["m01"] / m["m00"]))
    return _centroid(best)  # fallback (shouldn't happen: best_brown >= min)


# Aim-dot search band (fractions of region height): below the bricks, above the
# cart body. Exposed so the debug overlay can draw the same band.
_AIM_BAND = (0.52, 0.83)
_AIM_SWEEP = 55  # sweep launch angle over +/- this many degrees from vertical
_AIM_PERP_TOL = 18  # px: a warm dot within this of the cart ray counts as on-aim
_AIM_MIN_INLIERS = 3  # need this many collinear-with-cart dots to trust an aim


def _aim_dots(image):
    """Warm candidate dots in the aim band: small warm blobs (region-local
    centroids). Area floor is low (6) because the launch trajectory fades from
    yellow near the bricks to dim orange/red near the cart."""
    h = image.shape[0]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 120, 150), (30, 255, 255))
    band = np.zeros(mask.shape, dtype=mask.dtype)
    band[int(_AIM_BAND[0] * h):int(_AIM_BAND[1] * h), :] = 255
    mask = cv2.bitwise_and(mask, band)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = []
    for c in contours:
        if cv2.contourArea(c) < 6:
            continue
        _, _, bw, bh = cv2.boundingRect(c)
        if bw > 30 or bh > 30:  # dots are small; skip bricks/blobs
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        pts.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return pts


def aim_fit(image):
    """Fit the launch-trajectory aim line, anchored to the cart. Returns
    (angle, pts, unit):
      angle - degrees from vertical (0 = straight up, + right, - left), or None
              if the aim ray can't be found;
      pts   - the on-aim dot centroids [(x, y), ...] (region-local);
      unit  - the fitted direction unit vector (vx, vy) oriented up, or None.

    Why cart-anchored, not a plain line fit: the aim band is full of warm
    bricks (same hue AND brightness as the aim dots, and they move every level),
    so a total-least-squares fit over all warm dots gets dragged horizontal by
    the brick row and reads ~90deg even when the aim is near vertical. But the
    aim ray ALWAYS emanates from the cart - a game invariant. So we sweep the
    launch angle about the cart and pick the angle whose ray the most warm dots
    line up on (a mini-RANSAC through a fixed point). A horizontal brick row
    doesn't pass through the cart, so it can't win; a real aim column does.
    Only meaningful during the THROW BOOT phase.
    """
    pts = _aim_dots(image)
    cart = detect_cart(image)
    if cart is None or len(pts) < _AIM_MIN_INLIERS:
        return None, pts, None
    cx, cy = cart
    above = [(px, py) for (px, py) in pts if py < cy]  # aim rises from the cart
    if len(above) < _AIM_MIN_INLIERS:
        return None, pts, None
    best = None  # (inlier_count, -mean_perp, angle, inliers, unit)
    for deg in range(-_AIM_SWEEP, _AIM_SWEEP + 1):
        rad = np.radians(deg)
        dx, dy = np.sin(rad), -np.cos(rad)  # ray direction, pointing up
        inliers, perp_sum = [], 0.0
        for (px, py) in above:
            perp = abs((px - cx) * dy - (py - cy) * dx)  # dist to ray thru cart
            if perp <= _AIM_PERP_TOL:
                inliers.append((px, py))
                perp_sum += perp
        if len(inliers) < _AIM_MIN_INLIERS:
            continue
        mean_perp = perp_sum / len(inliers)
        # Prefer more inliers, then a tighter fit, then closer to vertical.
        score = (len(inliers), -mean_perp, -abs(deg))
        if best is None or score > best[0]:
            best = (score, float(deg), inliers, (float(dx), float(dy)))
    if best is None:
        return None, pts, None
    _, angle, inliers, unit = best
    return angle, inliers, unit


def detect_aim_angle(image) -> float | None:
    """Angle (degrees) of the launch trajectory: 0 = straight up, + right,
    - left. None if no aim line found. Thin wrapper over aim_fit."""
    return aim_fit(image)[0]


def detect_cart(image, strip_frac: float = 0.25) -> tuple[int, int] | None:
    h = image.shape[0]
    y0 = int(h * (1 - strip_frac))
    strip = image[y0:, :]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    # Red wraps the hue circle -> two ranges.
    mask = cv2.inRange(hsv, (0, 120, 90), (10, 255, 255)) | cv2.inRange(
        hsv, (170, 120, 90), (179, 255, 255)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= _MIN_CART_AREA]
    if not contours:
        return None
    # The cart's red top is split into two blocks by the central boot ornament.
    # Keep every block comparable in size to the largest (both awning halves) and
    # drop small decorations / the move arrows, then take the midpoint of their
    # combined span so the centre is the true middle of the bounce surface - not
    # the centre of just one half.
    largest = max(cv2.contourArea(c) for c in contours)
    parts = [c for c in contours if cv2.contourArea(c) >= _CART_PART_FRAC * largest]
    boxes = [cv2.boundingRect(c) for c in parts]
    cx = (min(x for x, _, _, _ in boxes) + max(x + bw for x, _, bw, _ in boxes)) // 2
    cy = int(sum(y + bh / 2 for _, y, _, bh in boxes) / len(boxes)) + y0
    return (cx, cy)


# The pre-throw states ("LOCK CART POSITION" and "THROW BOOT") both show the same
# grey space-bar key icon in the centre prompt band. It's a fixed sprite, so we
# template-match it rather than fight its dull-grey colour. Matched in the band
# y[0.5,0.72]; scores ~1.0 in pre-throw frames vs ~0.6 mid-play, so 0.8 is safe.
_KEY_ICON_PATH = os.path.join(os.path.dirname(__file__), "key_icon.png")
_KEY_TEMPLATE = None
_PRETHROW_THRESHOLD = 0.8
_PRETHROW_BAND = (0.5, 0.72)


def detect_prethrow(image, threshold: float = _PRETHROW_THRESHOLD) -> bool:
    """True when the pre-throw prompt (the space-bar key icon) is on screen -
    i.e. the game is waiting for us to lock/throw the boot."""
    global _KEY_TEMPLATE
    if _KEY_TEMPLATE is None:
        tmpl = cv2.imread(_KEY_ICON_PATH, cv2.IMREAD_GRAYSCALE)
        if tmpl is None:
            return False  # template missing -> never claim pre-throw
        _KEY_TEMPLATE = tmpl
    h = image.shape[0]
    band = image[int(_PRETHROW_BAND[0] * h):int(_PRETHROW_BAND[1] * h), :]
    if band.shape[0] < _KEY_TEMPLATE.shape[0] or band.shape[1] < _KEY_TEMPLATE.shape[1]:
        return False
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(gray, _KEY_TEMPLATE, cv2.TM_CCOEFF_NORMED)
    return float(res.max()) >= threshold
