"""Opt-in, local colour harmonisation before Forge's native mask composite."""
from contextlib import contextmanager
from copy import copy
from functools import wraps
from math import isfinite

import cv2
import numpy as np
from PIL import Image


def _log(message):
    print(f"[ADetailer color matching v0.11] {message}", flush=True)


def match_boundary(source, generated, mask, *, blur=4):
    """Match robust paired Lab offsets in the inner boundary ring.

    Work in generated coordinates, preserving fine detail. Correction tapers
    towards the centre and vanishes beyond the feathered mask neighbourhood.
    No image/mask resizing here: the caller must establish matching geometry.
    """
    if source.size != generated.size or mask.size != generated.size:
        return generated, None
    if generated.mode != 'RGB':
        return generated, None
    m = np.asarray(mask.convert('L')) >= 128
    area = int(m.sum())
    if area < 64 or area == m.size:
        return generated, None
    # Distance to the opposite class; image edges alone are not seams.
    inside = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
    depth = float(inside.max())
    if not isfinite(depth) or depth < 2:
        return generated, None
    ring = max(2.0, min(18.0, depth * 0.25))
    sample = m & (inside <= ring)
    if int(sample.sum()) < 48:
        return generated, None
    a = cv2.cvtColor(np.asarray(source.convert('RGB'), dtype=np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    b = cv2.cvtColor(np.asarray(generated, dtype=np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    # Paired robust estimator; reject clipped/very dark pixels and strong
    # differences caused by changed content rather than illumination.
    x, y = a[sample], b[sample]
    valid = (x[:, 0] > 4) & (x[:, 0] < 96) & (y[:, 0] > 4) & (y[:, 0] < 96)
    if int(valid.sum()) < 48:
        return generated, None
    delta = x[valid] - y[valid]
    centre = np.median(delta, axis=0)
    dev = np.median(np.abs(delta - centre), axis=0)
    good = np.all(np.abs(delta - centre) <= np.maximum(5.0, 3.5 * dev), axis=1)
    if int(good.sum()) < 48:
        return generated, None
    offset = np.clip(np.median(delta[good], axis=0), [-15., -12., -12.], [15., 12., 12.]).astype(np.float32)
    # Estimate a smooth local residual on the boundary, rather than forcing
    # the same correction on shadows, highlights, and both sides of the face.
    # Normalize by sample density; reject extreme changes in content and
    # fall back to the global estimate where local evidence is sparse.
    sample_valid = np.zeros(m.shape, dtype=bool)
    sample_valid[sample] = valid
    residual = np.clip(delta - offset, [-10., -8., -8.], [10., 8., 8.])
    local_samples = np.zeros((*m.shape, 4), dtype=np.float32)
    local_samples[sample_valid, :3] = residual
    local_samples[sample_valid, 3] = 1.0
    sigma = max(3.0, min(24.0, depth * 0.22))
    smooth = cv2.GaussianBlur(local_samples, (0, 0), sigmaX=sigma, sigmaY=sigma)
    density = smooth[..., 3:4]
    local = smooth[..., :3] / np.maximum(density, 1e-6)
    confidence = np.clip(density / 0.10, 0, 1)
    field = np.clip(offset + confidence * local, [-15., -12., -12.], [15., 12., 12.]).astype(np.float32)
    if float(np.max(np.linalg.norm(field[sample], axis=1))) < 0.5:
        return generated, None
    # Strongest near the seam, very little correction in the central area.
    reach = max(4.0, depth * 0.8)
    t = np.clip((inside - ring) / reach, 0, 1)
    weight = 1.0 - 0.9 * (t * t * (3 - 2 * t))
    feather = max(1.0, min(96.0, 2.5 * float(blur)))
    t_out = np.clip(outside / feather, 0, 1)
    weight = np.where(m, weight, 1 - t_out * t_out * (3 - 2 * t_out)).astype(np.float32)
    corrected = b + weight[..., None] * field
    corrected[..., 0] = np.clip(corrected[..., 0], 0, 100)
    rgb = cv2.cvtColor(corrected, cv2.COLOR_LAB2RGB)
    result = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    # Outside the feather keep exact original generated pixels, not roundtrip.
    result[weight <= 0] = np.asarray(generated)[weight <= 0]
    return Image.fromarray(result), tuple(float(v) for v in offset)


def _geometry(source, mask, generated, job):
    """Map source and original mask to the decoded image's coordinates.

    Forge's paste_to is the actual crop rectangle (x,y,w,h) on the original
    canvas. For whole-image inpaint accept proportional scaling only; do not
    hide or repair the independent multiface scaling bug in this feature.
    """
    if source.size != mask.size:
        return None
    paste = getattr(job, 'paste_to', None)
    if paste is not None:
        x, y, w, h = map(int, paste)
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x+w > source.width or y+h > source.height:
            return None
        box = (x, y, x+w, y+h)
        source, mask = source.crop(box), mask.crop(box)
    # Native crop expansion can be off by a pixel due to rounding. Skip
    # ambiguous aspect ratios rather than estimating from misaligned pixels.
    if abs(source.width * generated.height - source.height * generated.width) > max(source.size + generated.size):
        return None
    if source.size != generated.size:
        source = source.resize(generated.size, Image.Resampling.BICUBIC)
        mask = mask.resize(generated.size, Image.Resampling.NEAREST)
    return source, mask


@contextmanager
def color_matching(job, opts, *, enabled=False):
    """Wrap only the copied inner script runner, never global Forge hooks."""
    if not enabled:
        yield
        return
    runner = getattr(job, 'scripts', None)
    init_images = getattr(job, 'init_images', None) or []
    mask = getattr(job, 'image_mask', None)
    if not callable(getattr(runner, 'postprocess_image', None)) or not init_images or not isinstance(mask, Image.Image):
        _log('SKIP: no native image hook or mask')
        yield
        return
    if not getattr(opts, 'overlay_inpaint', True):
        _log('SKIP: native inpaint overlay disabled')
        yield
        return
    source = init_images[0].convert('RGB').copy()
    mask = mask.convert('L').copy()
    local = copy(runner)
    original = local.postprocess_image

    @wraps(original)
    def postprocess(p, pp, *args, **kwargs):
        result = original(p, pp, *args, **kwargs)
        if p is not job:
            return result
        try:
            # Native overlay geometry exists only after init(). If absent,
            # do not change a plain img2img or an interrupted generation.
            if not getattr(job, 'overlay_images', None):
                _log('SKIP: no native inpaint overlay')
                return result
            geometry = _geometry(source, mask, pp.image, job)
            if geometry is None:
                _log('SKIP: incompatible source/mask geometry')
                return result
            ref, aligned_mask = geometry
            # Blur is specified in source coordinates; adapt to actual crop.
            paste = getattr(job, 'paste_to', None)
            source_width = paste[2] if paste else source.width
            blur = float(getattr(job, 'mask_blur', 4)) * pp.image.width / source_width
            corrected, offset = match_boundary(ref, pp.image, aligned_mask, blur=blur)
            if offset is not None:
                pp.image = corrected
                _log(f'applied local Lab matching; baseline L={offset[0]:+.2f}, a={offset[1]:+.2f}, b={offset[2]:+.2f}; size={corrected.size}')
            else:
                _log('SKIP: insufficient boundary samples or minimal colour difference')
        except Exception as exc:
            # Optional postprocessing must never discard a generated image.
            _log(f'SKIP: {type(exc).__name__}: {exc}')
        return result

    local.postprocess_image = postprocess
    job.scripts = local
    try:
        yield
    finally:
        job.scripts = runner
