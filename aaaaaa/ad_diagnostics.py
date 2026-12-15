"""Opt-in per-pass diagnostics. No weight traversal, CUDA sync, or global hooks."""
from contextlib import contextmanager
from time import perf_counter


def diagnostic_enabled(opts):
    return bool(getattr(opts, 'data', {}).get('ad_debug_logging', False))


def emit(message):
    print(f'[ADetailer debug] {message}', flush=True)


def safe_text(value, limit=400):
    value = str(value)
    return value if len(value) <= limit else value[:limit] + '... (truncated)'


def memory_snapshot(label):
    # mem_get_info reports instantaneous device availability, not allocator peak.
    # Never initialize CUDA or synchronize a stream just to measure a pass.
    values = []
    try:
        import psutil
        ram = psutil.virtual_memory()
        values.append(f'RAM available={ram.available / 1048576:.0f}/{ram.total / 1048576:.0f} MiB')
        values.append(f'process RSS={psutil.Process().memory_info().rss / 1048576:.0f} MiB')
    except Exception as exc:
        values.append(f'RAM unavailable ({type(exc).__name__})')
    try:
        import torch
        if torch.cuda.is_initialized():
            device = torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(device)
            values.append(f'cuda:{device} free={free / 1048576:.0f}/{total / 1048576:.0f} MiB')
            values.append(f'torch allocated={torch.cuda.memory_allocated(device) / 1048576:.0f} MiB; reserved={torch.cuda.memory_reserved(device) / 1048576:.0f} MiB')
        else:
            values.append('CUDA not initialized')
    except Exception as exc:
        values.append(f'VRAM unavailable ({type(exc).__name__})')
    emit(f'{label}: ' + '; '.join(values))


def model_snapshot(job):
    model = getattr(job, 'sd_model', None)
    objects = getattr(model, 'forge_objects', None)
    unet = getattr(objects, 'unet', None)
    kmodel = getattr(unet, 'model', None)
    diffusion = getattr(kmodel, 'diffusion_model', None)
    clip = getattr(objects, 'clip', None)
    predictor = getattr(kmodel, 'predictor', None)
    info = getattr(model, 'sd_checkpoint_info', None)
    # Read cheap attributes only. A dtype can be unavailable for mixed weights.
    dtype = getattr(kmodel, 'storage_dtype', None) or getattr(diffusion, 'storage_dtype', None)
    computation = getattr(kmodel, 'computation_dtype', None)
    return (f'engine={type(model).__module__}.{type(model).__name__}; '
            f'checkpoint={safe_text(getattr(info, "name", None) or getattr(job, "sd_model_name", None) or "unknown")}; '
            f'storage_dtype={dtype}; computation_dtype={computation}; '
            f'UNet patcher={type(unet).__name__}; CLIP patcher={type(getattr(clip, "patcher", None)).__name__}; '
            f'predictor={type(predictor).__name__}; predictor.shift={getattr(predictor, "shift", None)}; '
            f'use_shift={getattr(model, "use_shift", None)}; use_distilled_cfg={getattr(model, "use_distilled_cfg_scale", None)}; '
            f'model_id={id(model):x}; lora_hash={safe_text(getattr(model, "current_lora_hash", None))}')


def describe_job(job, opts, *, label):
    try:
        emit(f'{label}: {model_snapshot(job)}')
        fields = ('width', 'height', 'steps', 'cfg_scale', 'distilled_cfg_scale',
                  'sampler_name', 'scheduler', 'denoising_strength', 'seed',
                  'resize_mode', 'inpainting_fill', 'inpaint_full_res',
                  'inpaint_full_res_padding', 'mask_blur', 'batch_size')
        emit(f'{label} parameters: ' + '; '.join(f'{name}={getattr(job, name, None)}' for name in fields))
        emit(f'{label} options: clip_skip={getattr(opts, "CLIP_stop_at_last_layers", None)}; '
             f'extra_network_data={safe_text(getattr(job, "extra_network_data", None))}; '
             f'overrides={safe_text(getattr(job, "override_settings", None))}')
        try:
            from backend.args import dynamic_args as d
            model = job.sd_model
            def count(value):
                return len(value) if isinstance(value, (tuple, list)) else (0 if value is None else 'present')
            emit(f'{label} refs: engine={count(getattr(model, "ref_latents", None))}; '
                 f'init={getattr(model, "ini_latent", None) is not None}; '
                 f'sampler={count(getattr(d, "ref_latents", None))}; '
                 f'image_slots={count(getattr(d, "image_slots", None))}; '
                 f'is_referencing={getattr(d, "is_referencing", None)}; '
                 f'kontext={getattr(d, "kontext", None)}; '
                 f'online_lora={getattr(d, "online_lora", None)}; '
                 f'moss_method={getattr(d, "moss_reference_method", None)}; '
                 f'moss_ref_kv={getattr(d, "moss_ref_kv", None) is not None}; '
                 f'reference_options: anima={getattr(opts, "anima_do_reference", None)}, '
                 f'qwen21={getattr(opts, "qwen21_do_reference", None)}, klein={getattr(opts, "klein_do_reference", None)}, '
                 f'krea2={getattr(opts, "krea2_do_reference", None)}, moss={getattr(opts, "moss_do_reference", None)}')
        except Exception as exc:
            emit(f'{label} reference details unavailable: {type(exc).__name__}')
    except Exception as exc:
        emit(f'{label} details unavailable: {type(exc).__name__}')


@contextmanager
def diagnostic_inner(outer, inner, opts):
    if not diagnostic_enabled(opts):
        yield
        return
    start = perf_counter()
    model = getattr(inner, 'sd_model', None)
    before = getattr(model, 'ref_latents', None)
    ini = getattr(model, 'ini_latent', None)
    describe_job(outer, opts, label='outer before inner')
    memory_snapshot('before inner')
    status = 'OK'
    try:
        yield
    except BaseException as exc:
        status = type(exc).__name__
        raise
    finally:
        try:
            after = getattr(inner, 'sd_model', None)
            emit(f'inner exit={status}; wall={perf_counter() - start:.3f}s; '
                 f'same_model={after is model}; engine_refs_same_object={getattr(model, "ref_latents", None) is before}; '
                 f'init_same_object={getattr(model, "ini_latent", None) is ini}')
            memory_snapshot('after reference restore / before inner close')
        except Exception as exc:
            emit(f'exit details unavailable: {type(exc).__name__}')
