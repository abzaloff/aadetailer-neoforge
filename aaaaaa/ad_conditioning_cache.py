"""Bounded, independent text-encoder cache for plain supported ADetailer jobs.

The native parser, conditioning key (including init_latent), schedules, model
activation and sampler are unchanged. Only the pure text encoding inside the
parser is reused. No global method replacement; CPU storage only.
"""
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
from time import perf_counter
from weakref import ref

import torch

from .ad_reference_isolation import supports_isolation

_MAX_BYTES = 128 * 1024 * 1024
_MAX_ENTRIES = 4
_ENGINES = {
    ('backend.diffusion_engine.krea', 'Krea2'): 'krea',
    ('backend.diffusion_engine.moss_image', 'MOSSImage'): 'moss',
    ('backend.diffusion_engine.anima', 'Anima'): 'anima',
    ('backend.diffusion_engine.qwen21', 'QwenImage21'): 'qwen21',
    ('backend.diffusion_engine.zimage', 'ZImage'): 'zimage',
    ('backend.diffusion_engine.flux2', 'Flux2'): 'klein',
    ('backend.diffusion_engine.flux', 'Flux'): 'flux',
    ('backend.diffusion_engine.sd15', 'StableDiffusion'): 'sd15',
    ('backend.diffusion_engine.sdxl', 'StableDiffusionXL'): 'sdxl',
}
_CLASSIC_ENCODERS = {
    'flux': {'text_processing_engine_l': ('backend.text_processing.sd_engine', 'ClipEngine'),
             'text_processing_engine_t5': ('backend.text_processing.flux_engine', 'T5XXLEngine')},
    'sd15': {'text_processing_engine': ('backend.text_processing.sd_engine', 'ClipEngine')},
    'sdxl': {'text_processing_engine_l': ('backend.text_processing.sd_engine', 'ClipEngine'),
             'text_processing_engine_g': ('backend.text_processing.sd_engine', 'ClipEngine')},
}
_REF_OPTIONS = {'anima': 'anima_do_reference', 'qwen21': 'qwen21_do_reference',
                'klein': 'klein_do_reference'}


def class_key(obj):
    return type(obj).__module__, type(obj).__name__


def family_of(model):
    return _ENGINES.get(class_key(model))


def encoder_objects(model):
    return [getattr(model, attr, None) for attr in
            _CLASSIC_ENCODERS.get(family_of(model), {'text_processing_engine_qwen': None})]


def extended(opts):
    return bool(getattr(opts, 'data', {}).get('ad_debug_logging', False))



# Audited text-only implementations ignore spatial dimensions and guidance.
# SDXL/FLUX retain resolution and guidance in the cache key.
_TEXT_ONLY_ENGINES = {
    ('backend.diffusion_engine.krea', 'Krea2'):
        ('backend.text_processing.krea2_engine', 'Qwen3VL4BEngine'),
    ('backend.diffusion_engine.moss_image', 'MOSSImage'):
        ('backend.text_processing.moss_image_engine', 'Qwen359BEngine'),
    ('backend.diffusion_engine.anima', 'Anima'):
        ('backend.text_processing.anima_engine', 'Qwen06Engine'),
    ('backend.diffusion_engine.qwen21', 'QwenImage21'):
        ('backend.text_processing.qwen_image_21_engine', 'Qwen3VL8BEngine'),
    ('backend.diffusion_engine.zimage', 'ZImage'):
        ('backend.text_processing.z_image_engine', 'Qwen34BEngine'),
    ('backend.diffusion_engine.flux2', 'Flux2'):
        ('backend.text_processing.klein_engine', 'Qwen3_4B_8B_Engine'),
}



def dimension_independent(model):
    if family_of(model) == 'sd15':
        return class_key(getattr(model, 'text_processing_engine', None)) == _CLASSIC_ENCODERS['sd15']['text_processing_engine']
    engine = getattr(model, 'text_processing_engine_qwen', None)
    expected = _TEXT_ONLY_ENGINES.get((type(model).__module__, type(model).__name__))
    return expected is not None and (type(engine).__module__, type(engine).__name__) == expected


def text_key(model, texts):
    key = (tuple(texts), bool(getattr(texts, 'is_negative_prompt', False)))
    if dimension_independent(model):
        # The audited plain text encoders receive only the text tokens. Native
        # scheduling, resolution, image latent and CFG remain handled by Forge.
        return ('text-only-v7', *key)
    return (*key, getattr(texts, 'width', None), getattr(texts, 'height', None),
            getattr(texts, 'distilled_cfg_scale', None))


def cache_signature(model, opts, sd_models):
    clip = model.forge_objects.clip
    engines = encoder_objects(model)
    identities = tuple((id(e), id(getattr(e, 'text_encoder', None)),
                        id(getattr(e, 'tokenizer', None)), id(getattr(e, 'qwen_tokenizer', None)),
                        id(getattr(e, 't5_tokenizer', None))) for e in engines)
    # Keep classic CLIP tokenization and SDXL size/crop settings in the key.
    return (str(sd_models.model_data.forge_loading_parameters), id(clip),
            id(clip.patcher), identities,
            model.current_lora_hash, getattr(opts, 'CLIP_stop_at_last_layers', None),
            getattr(opts, 'emphasis', None), getattr(opts, 'comma_padding_backtrack', None),
            getattr(opts, 'sdxl_crop_left', None), getattr(opts, 'sdxl_crop_top', None),
            getattr(opts, 'sdxl_zero_neg', None), getattr(model, 'use_distilled_cfg_scale', None))


def flatten_result(value, leaves):
    """Only exact, dense tensors and plain containers; reject custom classes."""
    if type(value) is torch.Tensor and value.layout == torch.strided:
        index = len(leaves)
        leaves.append(value)
        return ('tensor', index)
    if type(value) in (list, tuple) and value:
        return (type(value).__name__, tuple(flatten_result(x, leaves) for x in value))
    if type(value) is dict and value and all(type(k) is str for k in value):
        return ('dict', tuple((k, flatten_result(v, leaves)) for k, v in value.items()))
    raise ValueError('unsupported conditioning structure')


def rebuild_result(schema, leaves):
    kind, payload = schema
    if kind == 'tensor':
        return leaves[payload]
    if kind == 'dict':
        return {k: rebuild_result(v, leaves) for k, v in payload}
    items = [rebuild_result(v, leaves) for v in payload]
    return tuple(items) if kind == 'tuple' else items


def log(message):
    print(f'[ADetailer cond cache] {message}', flush=True)


class TextCache:
    def __init__(self):
        self.owner = None
        self.signature = None
        self.entries = OrderedDict()
        self.size = 0

    def clear(self):
        self.entries.clear()
        self.size = 0
        self.owner = None
        self.signature = None

    def bind(self, model, signature, diagnostic=False):
        if self.owner is None or self.owner() is not model or self.signature != signature:
            if diagnostic:
                reason = ('cold cache' if self.owner is None else
                          'model identity changed' if self.owner() is not model else
                          'checkpoint/encoder/LoRA/options signature changed')
                log(f'BIND: {reason}; discarded={len(self.entries)} entries')
            self.clear()
            self.owner = ref(model)
            self.signature = signature

    def get(self, key):
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
        return entry

    def put(self, key, tensors, meta):
        leaves = []
        try:
            schema = flatten_result(tensors, leaves)
        except ValueError:
            return False
        size = sum(t.numel() * t.element_size() for t in leaves)
        if size > _MAX_BYTES or not size:
            return False
        if not all(isinstance(k, str) and isinstance(v, (str, int, float, bool, type(None))) for k, v in meta.items()):
            return False
        old = self.entries.pop(key, None)
        if old is not None:
            self.size -= old[2]
        while self.entries and (len(self.entries) >= _MAX_ENTRIES or self.size + size > _MAX_BYTES):
            _, evicted = self.entries.popitem(last=False)
            self.size -= evicted[2]
        # Never retain CUDA tensors, storage views or a reference to the model.
        with torch.inference_mode():
            stored = [(t.detach().to(device='cpu', copy=True).contiguous(), t.device) for t in leaves]
        self.entries[key] = (stored, dict(meta), size, schema)
        self.size += size
        return True


_CACHE = TextCache()


def eligibility(model, opts, dynamic, extra_network_data, has_override, *, isolated_model=None):
    cls = type(model)
    family = _ENGINES.get((cls.__module__, cls.__name__))
    if family is None:
        return 'unsupported engine'
    if has_override:
        return 'model/settings override'
    if extra_network_data or getattr(model, 'current_lora_hash', None) != '[]':
        return 'LoRA/extra networks active'
    # Even when Reference is enabled, an actually isolated inner job (or a
    # reference-free prewarm for such a job) can encode plain text. Unknown
    # flags and unaudited encoder variants still take the original path.
    isolated = (isolated_model is model and dimension_independent(model)
                and supports_isolation(model, dynamic))
    if family in _REF_OPTIONS:
        mode = getattr(opts, _REF_OPTIONS[family], None)
        if mode is not False and not (isolated and mode is True):
            return f'{family} reference enabled/unknown'
    if family == 'flux' and getattr(dynamic, 'kontext', None) is not False:
        # Kontext can reuse plain text only in an actually isolated inpaint pass.
        if not (isolated_model is model and getattr(dynamic, 'kontext', None) is True
                and supports_isolation(model, dynamic)):
            return 'Kontext reference enabled/unknown'
    if family == 'krea':
        mode = getattr(opts, 'krea2_do_reference', None)
        if mode is not False and not (isolated and mode is True):
            return 'Krea reference enabled/unknown'
    if family == 'moss':
        mode = getattr(opts, 'moss_do_reference', None)
        if mode != 'Disable' and not (isolated and mode in ('ai-toolkit', 'Moss-Image-Edit')):
            return 'MOSS reference enabled/unknown'
    if (getattr(dynamic, 'is_referencing', False)
            or getattr(model, 'ini_latent', None) is not None
            or getattr(model, 'ref_latents', None)
            or getattr(dynamic, 'ref_latents', None)
            or getattr(dynamic, 'moss_reference_method', None) is not None
            or getattr(dynamic, 'moss_ref_kv', None) is not None
            or getattr(dynamic, 'image_slots', None) is not None):
        return 'reference state present'
    method = getattr(model, 'get_learned_conditioning', None)
    if getattr(method, '__func__', None) is not getattr(cls, 'get_learned_conditioning', None):
        return 'custom encoder hook'
    if not callable(method):
        return 'unknown encoder implementation'
    if family in _CLASSIC_ENCODERS:
        for name, expected in _CLASSIC_ENCODERS[family].items():
            engine = getattr(model, name, None)
            if class_key(engine) != expected or not hasattr(engine, 'text_encoder'):
                return 'unknown classic encoder implementation'
            if expected[1] == 'ClipEngine':
                # CLIP accepts bare embedding names. Do not cache while any
                # textual inversion embeddings are loaded (including reloads).
                db = getattr(engine, 'embeddings', None)
                words = getattr(db, 'word_embeddings', None)
                if not isinstance(words, dict) or words:
                    return 'textual inversion database present/unknown'
    elif family not in ('krea', 'moss') and not dimension_independent(model):
        return 'unknown Qwen encoder implementation'
    elif not hasattr(model, 'text_processing_engine_qwen'):
        return 'unknown encoder implementation'
    return None


class EncoderProxy:
    """Only the parser sees this proxy; Forge always retains its real model."""
    def __init__(self, model, opts, dynamic, signature, *, prewarm=False, isolated_model=None):
        self._model = model
        self._opts = opts
        self._dynamic = dynamic
        self._signature = signature
        self._prewarm = prewarm
        self._isolated_model = isolated_model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def get_learned_conditioning(self, texts):
        model = self._model
        reason = eligibility(model, self._opts, self._dynamic, {}, False, isolated_model=self._isolated_model)
        if reason or not isinstance(texts, list) or not all(isinstance(t, str) and 'embedding:' not in t.lower() for t in texts):
            _CACHE.clear()
            log(f'SKIP: {reason or "unsupported prompt"}')
            return model.get_learned_conditioning(texts)
        # Engine-specific reference handling is deliberately excluded. Keep the
        # resolved text and conditioning attributes, not the image latent, as key.
        key = text_key(model, texts)
        meta = self._dynamic.last_extra_generation_params
        # Do not bypass encoder side effects for a pre-populated metadata context.
        if meta:
            log('SKIP: pending encoder metadata')
            return model.get_learned_conditioning(texts)
        _CACHE.bind(model, self._signature, extended(self._opts))
        entry = _CACHE.get(key)
        if entry is not None:
            stored, cached_meta, _, schema = entry
            with torch.inference_mode():
                # A warm-up hit needs no GPU transfer: the parser's temporary
                # result is discarded and the real inner job restores device.
                result = rebuild_result(schema, [t.clone() if self._prewarm else t.to(device=device, copy=True) for t, device in stored])
            meta.update(cached_meta)
            log(f'HIT: {type(model).__name__}; {len(texts)} text(s); CPU cache={_CACHE.size / 1048576:.1f} MiB')
            return result
        if extended(self._opts):
            log(f'MISS reason: no matching resolved text/conditioning key; entries={len(_CACHE.entries)}')
        result = model.get_learned_conditioning(texts)
        try:
            saved = _CACHE.put(key, result, meta)
        except (MemoryError, RuntimeError) as exc:
            # The encoder already succeeded. Caching is optional, so discard
            # only the cache on a failed CPU copy/allocation.
            _CACHE.clear()
            log(f'MISS: cache storage failed ({type(exc).__name__}); using original result')
        else:
            if saved:
                log(f'MISS: encoded and saved; CPU cache={_CACHE.size / 1048576:.1f} MiB')
            else:
                log('MISS: encoded; result not cacheable or exceeds limit')
        return result


@contextmanager
def reuse_text_conditioning(job, opts, *, enabled=True, outer_has_networks=False, isolated_model=None):
    """Patch just one inner job. Native get_conds_with_caching still owns its key."""
    if not enabled:
        _CACHE.clear()
        log('OFF')
        yield
        return
    try:
        from backend.args import dynamic_args
        from modules import prompt_parser, sd_models
    except ImportError:
        log('SKIP: incompatible Forge API')
        yield
        return
    native = getattr(job, 'get_conds_with_caching', None)
    if not callable(native):
        yield
        return
    has_override = bool(getattr(job, 'override_settings', None))
    previous = vars(job).get('get_conds_with_caching')
    had_local = 'get_conds_with_caching' in vars(job)

    @wraps(native)
    def wrapped(function, required_prompts, steps, caches, extra_network_data, hires_steps=None):
        model = job.sd_model
        reason = eligibility(model, opts, dynamic_args, extra_network_data, has_override, isolated_model=isolated_model)
        if outer_has_networks:
            reason = reason or 'outer LoRA/extra networks active'
        if function not in (prompt_parser.get_learned_conditioning, prompt_parser.get_multicond_learned_conditioning):
            reason = reason or 'custom parser'
        if reason:
            _CACHE.clear()
            log(f'SKIP: {reason}')
            return native(function, required_prompts, steps, caches, extra_network_data, hires_steps)
        signature = cache_signature(model, opts, sd_models)

        def encode(real_model, prompts, base_steps, hr_steps=None):
            if real_model is not model:
                return function(real_model, prompts, base_steps, hr_steps)
            return function(EncoderProxy(real_model, opts, dynamic_args, signature, isolated_model=isolated_model), prompts, base_steps, hr_steps)

        return native(encode, required_prompts, steps, caches, extra_network_data, hires_steps)

    job.get_conds_with_caching = wrapped
    try:
        yield
    except BaseException:
        _CACHE.clear()
        raise
    finally:
        if had_local:
            job.get_conds_with_caching = previous
        else:
            vars(job).pop('get_conds_with_caching', None)


def prewarm_text_conditioning(job, opts, text, *, negative=None):
    """Prepare only the raw text results; never create a second processing job.

    Call after outer setup_conds, before sampling. The caller restricts this to
    ordinary single-image txt2img, literal prompts, same model, no references.
    Recheck all actual runtime state, and use the exact native prompt parser.
    The result is not assigned to job.c/uc or any native cache slot.
    """
    from backend.args import dynamic_args
    from modules import prompt_parser, sd_models

    model = job.sd_model
    # No actual reference can be present at this point. Eligibility rechecks
    # every reference field. The model flag is only permission to prepare text
    # for the future isolated inner pass; it does not suppress any outer refs.
    isolated_model = (model if opts.data.get('ad_isolate_inner_references', True)
                      and supports_isolation(model, dynamic_args) else None)
    reason = eligibility(model, opts, dynamic_args,
                         getattr(job, 'extra_network_data', None),
                         bool(getattr(job, 'override_settings', None)),
                         isolated_model=isolated_model)
    if reason or not dimension_independent(model):
        log(f'PREWARM SKIP: {reason or "unknown text encoder"}')
        return False
    metadata = dynamic_args.last_extra_generation_params
    if metadata:
        log('PREWARM SKIP: pending encoder metadata')
        return False
    signature = cache_signature(model, opts, sd_models)
    _CACHE.bind(model, signature, extended(opts))
    start = perf_counter()
    proxy = EncoderProxy(model, opts, dynamic_args, signature, prewarm=True, isolated_model=isolated_model)
    # Preserve the exact metadata dict object; the real inner parser will replay
    # its cached metadata at the appropriate time, not during the outer image.
    saved_metadata = dict(metadata)
    try:
        with torch.inference_mode():
            for value, is_negative in ((text, False), (negative, True)):
                if value is None:
                    continue
                prompts = prompt_parser.SdConditioning(
                    [value], is_negative_prompt=is_negative,
                    width=job.width, height=job.height,
                    distilled_cfg_scale=getattr(job, 'distilled_cfg_scale', None))
                parser = (prompt_parser.get_learned_conditioning if is_negative
                          else prompt_parser.get_multicond_learned_conditioning)
                # For literal prompts step scheduling does not affect the raw
                # encoder call. The actual inner job computes its own schedule.
                parser(proxy, prompts, max(1, int(job.steps)))
                metadata.clear()
    except BaseException:
        _CACHE.clear()
        raise
    finally:
        metadata.clear()
        metadata.update(saved_metadata)
        log(f'PREWARM total (before main sampling): {perf_counter() - start:.3f}s')
    return True
