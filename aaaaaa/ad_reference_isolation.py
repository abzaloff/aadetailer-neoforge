"""Scope supported reference state to the ordinary ADetailer inpaint pass.

Do not change reference settings: Forge uses the MOSS setting to choose the
vision-enabled model variant on reload. Do not copy model weights or restore
patcher pointers (the memory manager owns them).
"""
from contextlib import contextmanager

_ENGINES = {
    ('backend.diffusion_engine.krea', 'Krea2'),
    ('backend.diffusion_engine.moss_image', 'MOSSImage'),
    ('backend.diffusion_engine.anima', 'Anima'),
    ('backend.diffusion_engine.qwen21', 'QwenImage21'),
    ('backend.diffusion_engine.flux2', 'Flux2'),
    ('backend.diffusion_engine.flux', 'Flux'),
}

_DYNAMIC = {
    'ref_latents': list,
    'moss_reference_method': lambda: None,
    'moss_ref_kv': lambda: None,
    'is_referencing': lambda: False,
    'last_extra_generation_params': dict,
}
_MISSING = object()


def _log(message):
    print(f'[ADetailer reference isolation] {message}')


def supports_isolation(model, dynamic):
    cls = type(model)
    return ((cls.__module__, cls.__name__) in _ENGINES
            and callable(getattr(model, 'store_reference', None))
            and hasattr(model, 'ini_latent')
            and isinstance(getattr(model, 'ref_latents', None), list)
            and all(hasattr(dynamic, name) for name in _DYNAMIC)
            and (cls.__name__ != 'QwenImage21' or hasattr(dynamic, 'image_slots')))


@contextmanager
def isolate_inner_references(outer, inner, *, enabled=True, dynamic=None,
                             loaded_checkpoint_override=False, restore_dynamic=True):
    if not enabled:
        yield
        return
    model = inner.sd_model
    cls = type(model)
    if (cls.__module__, cls.__name__) not in _ENGINES:
        yield
        return
    overrides = getattr(inner, 'override_settings', {}) or {}
    if (not loaded_checkpoint_override and any(key in overrides for key in
            ('sd_model_checkpoint', 'sd_vae', 'forge_additional_modules',
             'krea2_do_reference', 'moss_do_reference', 'anima_do_reference',
             'qwen21_do_reference', 'klein_do_reference'))):
        _log('SKIP: model/VAE/reference override')
        yield
        return
    if dynamic is None:
        from backend.args import dynamic_args as dynamic
    if not supports_isolation(model, dynamic):
        _log('SKIP: unknown reference API')
        yield
        return
    # Swap containers rather than clear the originals. No tensor clone or
    # device transfer. The outer job's legitimate references remain intact.
    old_ini = model.ini_latent
    old_refs = model.ref_latents
    factories = dict(_DYNAMIC)
    if hasattr(dynamic, 'image_slots'):
        factories['image_slots'] = lambda: None
    old_dynamic = {name: getattr(dynamic, name) for name in factories}
    old_store = vars(model).get('store_reference', _MISSING)
    blocked = 0

    def suppress_store(*args, **kwargs):
        nonlocal blocked
        blocked += 1

    _log(f'BEGIN {cls.__name__}; outer engine refs={len(old_refs)}, '
         f'init={old_ini is not None}, sampler refs={len(old_dynamic["ref_latents"])}')
    try:
        model.ini_latent = None
        model.ref_latents = []
        for name, factory in factories.items():
            setattr(dynamic, name, factory())
        # encode_first_stage still calls its normal VAE path. Only the
        # implicit conversion of the inpaint crop to a reference is blocked.
        model.store_reference = suppress_store
        yield model
    finally:
        model.ini_latent = old_ini
        model.ref_latents = old_refs
        if old_store is _MISSING:
            vars(model).pop('store_reference', None)
        else:
            model.store_reference = old_store
        if inner.sd_model is model:
            if restore_dynamic:
                for name, value in old_dynamic.items():
                    setattr(dynamic, name, value)
                _log(f'END {cls.__name__}; blocked crop references={blocked}; outer state restored')
            else:
                # On a real checkpoint switch the saved global references may
                # belong to the previous architecture. Never reattach them.
                for name, factory in factories.items():
                    setattr(dynamic, name, factory())
                _log(f'END {cls.__name__}; blocked crop references={blocked}; cross-checkpoint reference state cleared')
        else:
            # Unexpected model switch: never install tensors belonging to the
            # previous checkpoint into the new model's global state.
            _log('WARNING: model changed during inner pass; not restoring old global references')
        # The native conditioning key does not encode the global reference
        # state. Force the next job to compute its own conditioning. Do not
        # touch the outer job's already computed c/uc or any AIMDO resources.
        clear = getattr(outer, 'clear_prompt_cache', None)
        if callable(clear):
            clear()
            _log('Native prompt cache invalidated')
