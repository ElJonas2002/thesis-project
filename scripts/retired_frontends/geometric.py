"""
Mask helpers of the retired geometric front-end (ROS node `irs_bgrem_v1_1`), kept for the
segmentation benchmark.

Restored from `git show fa992f6:src/intel_realsense/intel_realsense/bgrem_utils.py`; only
formatting changed (the box filter is a named function instead of a lambda, and `label_blobs` is
de-indented). The table fit they build on is the live `dsqvla.decomposition.bgrem_utils.fit_table`.
"""
import cv2 as cv
import numpy as np


def guided_filter(guide, source, radius, eps):
    """
    O(1) colour guided filter (He et al., TPAMI 2013, eq. 14); hand-rolled because
    cv.ximgproc is not in this build. ``guide`` is ``(H, W, 3)`` float32, ``source`` ``(H, W)``.
    """
    ksize = (2 * radius + 1, 2 * radius + 1)

    def box(x):
        return cv.boxFilter(x, -1, ksize)

    r, g, b = cv.split(guide)
    mr, mg, mb = box(r), box(g), box(b)
    mean_s = box(source)

    cr = box(r * source) - mr * mean_s
    cg = box(g * source) - mg * mean_s
    cb = box(b * source) - mb * mean_s

    # Per-pixel 3x3 covariance of the guide, regularised by eps on the diagonal.
    srr = box(r * r) - mr * mr + eps
    srg = box(r * g) - mr * mg
    srb = box(r * b) - mr * mb
    sgg = box(g * g) - mg * mg + eps
    sgb = box(g * b) - mg * mb
    sbb = box(b * b) - mb * mb + eps

    # Closed-form inverse of the symmetric 3x3 via its adjugate.
    irr = sgg * sbb - sgb * sgb
    irg = sgb * srb - srg * sbb
    irb = srg * sgb - sgg * srb
    igg = srr * sbb - srb * srb
    igb = srb * srg - srr * sgb
    ibb = srr * sgg - srg * srg
    det = srr * irr + srg * irg + srb * irb

    ar = (irr * cr + irg * cg + irb * cb) / det
    ag = (irg * cr + igg * cg + igb * cb) / det
    ab = (irb * cr + igb * cg + ibb * cb) / det
    bias = mean_s - ar * mr - ag * mg - ab * mb
    return box(ar) * r + box(ag) * g + box(ab) * b + box(bias)


def snap_to_colour(mask, colour, guide_radius, guide_eps):
    """
    Let the mask inherit the colour image's edges.

    Aligned depth is interpolated and its borders are soft, so the geometric mask cuts a
    pixel or two inside the real outline; the colour image has that outline sharp.
    """
    if guide_radius <= 0:
        return mask
    guide = colour.astype(np.float32) / 255.0
    soft = guided_filter(guide, mask.astype(np.float32) / 255.0, guide_radius, guide_eps)
    return ((soft > 0.5) * 255).astype(np.uint8)


def label_blobs(min_blob_area, mask):
    """
    Drop the 8-connected components of the binary ``mask`` smaller than ``min_blob_area`` px.

    Returns the cleaned mask (0/255) and the per-pixel component labels (0 = background).
    """
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=np.int32)
    keep[1:] = np.where(stats[1:, cv.CC_STAT_AREA] >= min_blob_area, np.arange(1, count), 0)
    labels = keep[labels]
    return (labels > 0).astype(np.uint8) * 255, labels
