"""Local, wall-clock ADetailer profiling; no global Forge or CUDA hooks."""
from contextlib import contextmanager
from functools import wraps
from time import perf_counter

from .ad_diagnostics import describe_job, memory_snapshot


def emit(message):
    print(f"[ADetailer timing] {message}", flush=True)


@contextmanager
def timed(label):
    start = perf_counter()
    try:
        yield
    finally:
        emit(f"{label}: {perf_counter() - start:.3f}s")


@contextmanager
def profile_inner(job, *, diagnostics=False, opts=None):
    """Instrument only this inner processing object and restore in finally."""
    previous = []
    phases = {
        "setup_prompts": "prompt setup",
        "parse_extra_network_prompts": "parse LoRA tags",
        "setup_conds": "conditioning total",
        "get_conds_with_caching": "conditioning cache/encode",
        "init": "img2img init (crop/mask/VAE encode etc.)",
        "sample": "sample (incl. sampler preparation)",
    }

    def instrument(method, label):
        @wraps(method)
        def wrapped(*args, **kwargs):
            # This is the actual input of Forge's conditioning parser, after
            # prompt replacement/style/extra-network parsing, not UI text.
            if (label == "conditioning cache/encode"
                    and diagnostics):
                prompts = kwargs.get("required_prompts", args[1] if len(args) > 1 else None)
                if isinstance(prompts, (list, tuple)):
                    value = repr(list(prompts))
                    if len(value) > 800:
                        value = value[:800] + "... (truncated)"
                    name = "MOSS" if type(getattr(job, "sd_model", None)).__name__ == "MOSSImage" else type(getattr(job, "sd_model", None)).__name__
                    emit(f"{name} conditioning input; negative={getattr(prompts, 'is_negative_prompt', None)}; "
                         f"shift={getattr(prompts, 'distilled_cfg_scale', None)}; text={value}")
            if diagnostics and label in ("conditioning total", "sample (incl. sampler preparation)"):
                describe_job(job, opts, label=f"actual before {label}")
                memory_snapshot(f"before {label}")
            if diagnostics or label in ("conditioning total", "sample (incl. sampler preparation)"):
                with timed(label):
                    result = method(*args, **kwargs)
            else:
                result = method(*args, **kwargs)
            if diagnostics and label in ("conditioning total", "sample (incl. sampler preparation)"):
                if label == "sample (incl. sampler preparation)":
                    describe_job(job, opts, label="actual after sample")
                memory_snapshot(f"after {label}")
            return result
        return wrapped

    try:
        for name, label in phases.items():
            method = getattr(job, name, None)
            if not callable(method):
                continue
            had_local = name in vars(job)
            old = vars(job).get(name)
            setattr(job, name, instrument(method, label))
            previous.append((name, had_local, old, job))
        # A same-model decode hook measures only the local inner call, never a
        # different checkpoint. Forge serializes generation jobs. Restore on
        # every exit, without replacing the module-level processing functions.
        model = getattr(job, 'sd_model', None)
        decode = getattr(model, 'decode_first_stage', None)
        if diagnostics and callable(decode) and not getattr(job, 'override_settings', None):
            old = vars(model).get('decode_first_stage')
            had_local = 'decode_first_stage' in vars(model)
            @wraps(decode)
            def measured_decode(*args, **kwargs):
                with timed('VAE decode (wall)'):
                    return decode(*args, **kwargs)
            model.decode_first_stage = measured_decode
            previous.append(('decode_first_stage', had_local, old, model))
        with timed("process_images total"):
            yield
    finally:
        for name, had_local, old, owner in reversed(previous):
            if had_local:
                setattr(owner, name, old)
            else:
                vars(owner).pop(name, None)
