"""Conservative cold-pass preparation for a single literal ADetailer tab."""
import re

from .ad_conditioning_cache import prewarm_text_conditioning, log


def literal_prompt(text):
    """Avoid prompt replacement, schedules, extra networks and embeddings."""
    return (isinstance(text, str) and bool(text.strip())
            and not any(ch in text for ch in '<>[]{}')
            and not re.search(r'\bAND\b|embedding\s*:', text, re.IGNORECASE))


def plan_prewarm(script, job, args_list, opts, state):
    if (getattr(state, 'interrupted', False) or getattr(state, 'skipped', False)):
        return None, 'interrupted'
    if (getattr(job, '_ad_disabled', False) or getattr(job, '_ad_inner', False)
            or getattr(job, '_ad_skip_img2img', False)):
        return None, 'disabled/inner job'
    if (getattr(job, 'enable_hr', False) or getattr(job, 'is_hr_pass', False)
            or getattr(job, '_ad_is_hr_pass', False)
            or getattr(job, 'refiner_checkpoint', None) not in (None, '', 'None')
            or getattr(job, 'refiner_checkpoint_info', None) is not None
            or getattr(job, 'override_settings', None)
            or getattr(job, 'styles', None)
            or getattr(job, 'batch_size', None) != 1
            or getattr(job, 'n_iter', None) != 1
            or hasattr(job, '_ad_xyz') or hasattr(job, '_ad_xyz_prompt_sr')):
        return None, 'complex outer job (hires/refiner/styles/batch/overrides/XYZ)'
    active = [a for a in args_list if not a.need_skip()]
    if len(active) != 1:
        return None, 'requires one active tab'
    a = active[0]
    if (a.ad_hires_fix_only or a.ad_use_autotag or a.ad_copy_main_loras
            or a.ad_use_checkpoint or a.ad_use_vae or a.ad_use_clip_skip
            or getattr(a, "ad_use_text_encoders", False)
            or a.ad_controlnet_model != 'None'):
        return None, 'autotag/LoRA copy/override/ControlNet/hires'
    # v0.3 deliberately prewarms only explicit, fixed positive prompts. Inherited
    # negative prompts are irrelevant at CFG=1, and otherwise require explicit
    # literal text to avoid guessing what the inner scripts will resolve.
    if not literal_prompt(a.ad_prompt):
        return None, 'requires explicit literal ADetailer prompt'
    negative = None
    if script.get_cfg_scale(job, a) != 1:
        if not literal_prompt(a.ad_negative_prompt):
            return None, 'requires explicit literal negative prompt when CFG != 1'
        negative = a.ad_negative_prompt
    return (a.ad_prompt, negative), None


def run_prewarm(script, job, args_list, opts, state):
    if not opts.data.get('ad_reuse_text_conditioning', True):
        return False
    if not opts.data.get('ad_prewarm_text_conditioning', True):
        log('PREWARM OFF')
        return False
    plan, reason = plan_prewarm(script, job, args_list, opts, state)
    if reason:
        log(f'PREWARM SKIP: {reason}')
        return False
    return prewarm_text_conditioning(job, opts, plan[0], negative=plan[1])
