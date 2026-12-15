"""Prepare ADetailer's explicitly selected checkpoint after Forge loads it.

The main processing object's sd_model property resolves to the current global
engine, not the requested checkpoint before process_images applies overrides.
Never choose the target's shift or reference handling from that earlier model.
"""
from contextlib import contextmanager, ExitStack
from functools import wraps
from math import isfinite

from .ad_reference_isolation import isolate_inner_references


def _log(message):
    print(f'[ADetailer checkpoint v0.9] {message}', flush=True)


def _native_shift(model):
    if not getattr(model, 'use_shift', False):
        return None
    objects = getattr(model, 'forge_objects', None)
    unet = getattr(objects, 'unet', None)
    predictor = getattr(getattr(unet, 'model', None), 'predictor', None)
    try:
        shift = float(predictor.shift)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return shift if isfinite(shift) and shift > 0 else None


def _describe_overlay(job, opts):
    # Geometry is diagnostic only. Never change the user's mask or dimensions.
    original = getattr(job, 'image_mask', None)
    overlay = getattr(job, 'mask_for_overlay', None)
    images = getattr(job, 'overlay_images', None) or []
    image = images[0] if images else None
    if isinstance(image, tuple):
        image = image[0]
    _log(f'overlay enabled={getattr(opts, "overlay_inpaint", None)}; '
         f'precise={getattr(opts, "img2img_inpaint_precise_mask", None)}; '
         f'mask={getattr(original, "size", None)}; '
         f'overlay mask={getattr(overlay, "size", None)}; '
         f'overlay image={getattr(image, "size", None)}; '
         f'paste_to={getattr(job, "paste_to", None)}')


@contextmanager
def prepare_separate_checkpoint(outer, job, opts, *, dynamic=None):
    """Scope one inner call. Native loader still owns all weight transitions.

    No-op for ordinary ADetailer/img2img or an encoder-only/VAE-only override.
    Forge loads the requested model before invoking job.init(). At that point
    read the target's predictor shift before conditioning and sampling. For
    Krea2, block the implicit inpaint-crop reference on the actual target,
    while preserving the user's reference option for normal generations.
    """
    overrides = getattr(job, 'override_settings', None) or {}
    if not overrides.get('sd_model_checkpoint'):
        yield
        return
    init = getattr(job, 'init', None)
    if not callable(init):
        yield
        return
    original_id = id(getattr(job, 'sd_model', None))
    old_local = vars(job).get('init')
    had_local = 'init' in vars(job)
    prepared_id = None
    with ExitStack() as stack:
        @wraps(init)
        def prepared_init(*args, **kwargs):
            nonlocal prepared_id
            # Forge removes an invalid checkpoint override before init.
            if not (getattr(job, 'override_settings', None) or {}).get('sd_model_checkpoint'):
                return init(*args, **kwargs)
            model = job.sd_model
            model_id = id(model)
            if prepared_id != model_id:
                prepared_id = model_id
                shift = _native_shift(model)
                if shift is not None:
                    old = getattr(job, 'distilled_cfg_scale', None)
                    job.distilled_cfg_scale = shift
                    _log(f'actual target={type(model).__name__}; '
                         f'Shift {old} -> {shift} (loaded predictor)')
                else:
                    _log(f'actual target={type(model).__name__}; Shift unchanged')
                # Krea2 is the verified failure case. Other architectures
                # retain their existing reference handling in this preview.
                if (type(model).__module__, type(model).__name__) == ('backend.diffusion_engine.krea', 'Krea2'):
                    token = stack.enter_context(isolate_inner_references(
                        outer, job,
                        enabled=opts.data.get('ad_isolate_inner_references', True),
                        dynamic=dynamic,
                        loaded_checkpoint_override=True,
                        restore_dynamic=model_id == original_id,
                    ))
                    if token is not None:
                        _log('actual Krea2 target: implicit crop reference isolated')
            result = init(*args, **kwargs)
            if opts.data.get('ad_debug_logging', False):
                _describe_overlay(job, opts)
            return result

        job.init = prepared_init
        try:
            yield
        finally:
            if had_local:
                job.init = old_local
            else:
                vars(job).pop('init', None)
