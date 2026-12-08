"""
FastSAM segmentation: "segment everything, keep what stands on the table, then apply the
text (CLIP) and/or box prompts", plus the debug/capture helpers.
"""
import os

import cv2 as cv
import numpy as np
import torch
from ultralytics import FastSAM
from ultralytics.utils.ops import scale_masks


def load_fastsam(weights_path, device_name):
    """Load the FastSAM weights at ``weights_path`` and pick the device."""
    model = FastSAM(weights_path)
    device = torch.device(device_name or ('cuda' if torch.cuda.is_available() else 'cpu'))
    return model, device


def parse_prompt(text):
    """Turn a raw CLI/stdin string into the ``texts`` list FastSAM expects."""
    if not text:
        return None
    terms = [t.strip() for t in text.split(',') if t.strip()]
    return terms or None


def full_masks(result):
    """``(N, H, W)`` boolean mask tensor at the original image resolution."""
    if result.masks is None or len(result) == 0:
        return torch.zeros((0, *result.orig_shape), dtype=torch.bool)
    masks = result.masks.data
    if masks.shape[1:] != result.orig_shape:
        masks = scale_masks(masks[None].float(), result.orig_shape)[0]
    return masks > 0.5


def masks_on_table(masks, in_volume, above, max_mask_ratio, min_blob_area, min_above_ratio):
    """Boolean index of the masks that stand on the table plane."""
    h, w = in_volume.shape
    above_t = torch.from_numpy(above).to(masks.device)
    valid_t = torch.from_numpy(in_volume).to(masks.device)
    area = masks.sum((1, 2))
    raised = (masks & above_t).sum((1, 2))
    valid = (masks & valid_t).sum((1, 2))
    return ((area < max_mask_ratio * h * w)
            & (raised >= min_blob_area)
            & (raised > min_above_ratio * valid))


def segment_on_table(model, images, tables, texts, predict_args, max_mask_ratio, min_blob_area,
                     min_above_ratio, bboxes=None):
    """
    Run FastSAM once over a batch of BGR images and keep the masks standing on each table.

    ``tables`` holds one ``(in_volume, above)`` pair per image. Everything is segmented first so
    the prompts only choose among masks that survived the table filter: CLIP ranks them against
    ``texts`` and each ``(x1, y1, x2, y2)`` box in ``bboxes`` picks its best-IoU mask; the
    selections are united. Returns one ``(N, H, W)`` boolean NumPy array per image.
    """
    texts = texts or None
    bboxes = None if bboxes is None or len(bboxes) == 0 else bboxes
    results = model.predict(list(images), verbose=False, **predict_args)
    out = []
    for result, (in_volume, above) in zip(results, tables):
        masks = full_masks(result)
        if len(masks):
            keep = masks_on_table(masks, in_volume, above, max_mask_ratio, min_blob_area,
                                  min_above_ratio)
            result, masks = result[keep], masks[keep]
        if (texts or bboxes is not None) and len(result):
            result = model.predictor.prompt(result, texts=texts, bboxes=bboxes)[0]
            masks = full_masks(result)
        out.append(masks.cpu().numpy())
    return out


def color_palette(n, seed=0):
    """Deterministic BGR colors so a given mask index keeps its color."""
    rng = np.random.default_rng(seed)
    return rng.integers(64, 255, size=(n, 3), dtype=np.uint8)


def label_rgb(palette, labels):
    """RGB colour of instance label(s) ``i + 1``, matching ``overlay_masks`` for mask ``i``."""
    return palette[(np.asarray(labels, dtype=np.int64) - 1) % len(palette)][..., ::-1]


def overlay_masks(frame, masks, palette, alpha=0.5):
    """Blend ``(N, H, W)`` boolean masks onto ``frame`` and draw their contours."""
    if masks is None or len(masks) == 0:
        return frame

    canvas = np.zeros_like(frame)
    for i, mask in enumerate(masks):
        if mask.shape[:2] != frame.shape[:2]:
            mask = cv.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]),
                             interpolation=cv.INTER_NEAREST).astype(bool)
        color = palette[i % len(palette)]
        canvas[mask] = color
        contours, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL,
                                      cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(frame, contours, -1, color.tolist(), 1)

    painted = canvas.any(axis=2)
    frame[painted] = cv.addWeighted(frame, 1 - alpha, canvas, alpha, 0)[painted]
    return frame


def colorize_depth(depth, valid, low_pct=2, high_pct=98):
    """TURBO-coloured depth (near red, far blue, invalid black) as ``(image, lo, hi)``."""
    image = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not valid.any():
        return image, 0.0, 0.0
    # Percentiles instead of min/max so a few far outliers don't flatten the contrast.
    lo, hi = np.percentile(depth[valid], (low_pct, high_pct))
    norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    image = cv.applyColorMap((255 * (1.0 - norm)).astype(np.uint8), cv.COLORMAP_TURBO)
    image[~valid] = 0
    return image, float(lo), float(hi)


def write_capture(folder, frame, plane_clearance, palette):
    """
    Write the pipeline stages of one processed frame as PNGs plus an ``info.txt`` caption file.

    ``frame`` holds ``color``, ``depth``, ``above``, ``masks``, ``texts`` and ``plane``.
    Returns ``(names, failed)``: every image name attempted, and those that failed to write.
    """
    os.makedirs(folder, exist_ok=True)
    color, depth = frame['color'], frame['depth']
    depth_image, lo, hi = colorize_depth(depth, depth > 0)
    filtered = np.zeros_like(color)
    filtered[frame['above']] = color[frame['above']]
    images = {
        '1_rgb.png': color,
        '2_depth.png': depth_image,
        '3_ransac_filtered.png': filtered,
        '4_masks.png': overlay_masks(color.copy(), frame['masks'], palette),
    }
    failed = [name for name, image in images.items()
              if not cv.imwrite(os.path.join(folder, name), image)]

    # Metadata for figure captions.
    plane = 'none' if frame['plane'] is None else \
        ' '.join(f'{v:+.4f}' for v in (*frame['plane'][0], frame['plane'][1]))
    texts = frame['texts']
    bboxes = frame.get('bboxes')
    with open(os.path.join(folder, 'info.txt'), 'w') as fh:
        prompt = ', '.join(texts) if texts else '(none)'
        fh.write(f'prompt: {prompt}\n'
                 f'bboxes_xyxy: {[list(map(int, b)) for b in bboxes] if bboxes else "none"}\n'
                 f'masks: {len(frame["masks"])}\n'
                 f'depth_colormap_range_m: {lo:.3f} {hi:.3f}\n'
                 f'plane_nx_ny_nz_d: {plane}\n'
                 f'plane_clearance_m: {plane_clearance}\n')
    return list(images), failed
