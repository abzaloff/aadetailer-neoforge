"""ADetailer v0.8: resolve external text encoders through Forge's module loader.

No direct CLIP/patcher replacement or manual tensor transfer. Native
process_images owns model loading and temporary option restoration.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager

KEY = 'forge_additional_modules'


def _log(message):
    print(f'[ADetailer encoders v0.8] {message}', flush=True)


def _path(value):
    return os.path.normcase(os.path.realpath(os.fspath(value)))


def _under(value, root):
    try:
        return os.path.commonpath([_path(value), _path(root)]) == _path(root)
    except (ValueError, TypeError, OSError):
        return False


def parse_encoder_list(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
        raise ValueError('ADetailer text encoders must be a list of module names')
    return value


def paste_encoder_list(params, *, key):
    if key not in params:
        return None
    try:
        return parse_encoder_list(params[key])
    except (ValueError, TypeError):
        return None


class Catalog:
    def __init__(self, module_list, module_map, vae_dict, vae_roots):
        self.modules = dict(module_list)
        self.relative = dict(module_map)
        self.vaes = dict(vae_dict)
        self.vae_paths = {_path(v) for v in self.vaes.values()}
        self.vae_roots = list(vae_roots)

    def is_vae(self, value):
        return (_path(value) in self.vae_paths or
                any(_under(value, r) for r in self.vae_roots))

    def choices(self, short=True):
        return [name if short else self.relative.get(name, name)
                for name, value in self.modules.items() if not self.is_vae(value)]

    def resolve(self, value):
        # Forge modules_change resolves via basename. Fail rather than silently
        # drop a file or select another file with a colliding basename.
        if not isinstance(value, str) or not value:
            raise ValueError('Invalid ADetailer module selection')
        name = os.path.basename(value.replace('\\', '/'))
        actual = self.modules.get(name)
        if actual is None:
            raise ValueError(f'ADetailer module not found: {value!r}; refresh Forge models')
        actual = os.fspath(actual)
        if value not in (name, self.relative.get(name)) and _path(value) != _path(actual):
            raise ValueError(f'ADetailer module path no longer matches Forge catalog: {value!r}')
        if not os.path.isfile(actual):
            raise ValueError(f'ADetailer module file does not exist: {actual}')
        return actual

    def resolve_vae(self, value):
        raw = self.vaes.get(value, value)
        result = self.resolve(os.fspath(raw))
        if not self.is_vae(result):
            raise ValueError(f'ADetailer VAE is not a known VAE: {value!r}')
        return result


def forge_catalog():
    from modules import paths, sd_vae, shared
    from modules_forge import main_entry
    roots = [os.path.join(paths.models_path, 'VAE'),
             *(getattr(shared.cmd_opts, 'vae_dirs', None) or [])]
    return Catalog(main_entry.module_list, getattr(main_entry, 'module_map', {}),
                   sd_vae.vae_dict, roots)


def encoder_choices(refresh=False):
    from modules import shared
    from modules_forge import main_entry
    # The main UI can populate its catalog only on page load. Populate once
    # if empty, and allow explicit refresh without changing selected modules.
    if refresh or not getattr(main_entry, 'module_list', {}):
        main_entry.refresh_models()
    return forge_catalog().choices(getattr(shared.opts, 'sd_modules_dropdown_use_short', True))


def plan_modules(args, current, catalog):
    """Return the complete external-module list; None means no change requested.

    Empty encoder selection is deliberate: use encoders built into checkpoint.
    Existing VAE is kept unless explicit separate VAE or Automatic is selected.
    """
    if not getattr(args, 'ad_use_text_encoders', False):
        return None
    if not isinstance(current, (list, tuple)):
        raise RuntimeError('ADetailer: Forge external module list is unavailable')
    # Validate that the original selection can be restored by the same loader.
    for value in current:
        catalog.resolve(os.fspath(value))
    selected = parse_encoder_list(args.ad_text_encoders)
    resolved = []
    for value in selected:
        path = catalog.resolve(value)
        if catalog.is_vae(path):
            raise ValueError(f'ADetailer text encoder selection contains a VAE: {value!r}')
        resolved.append(path)
    vae = getattr(args, 'ad_vae', None) if getattr(args, 'ad_use_vae', False) else None
    if vae == 'Automatic':
        vaes = []
    elif vae not in (None, '', 'None', 'Use same VAE'):
        vaes = [catalog.resolve_vae(vae)]
    else:
        vaes = [catalog.resolve(os.fspath(x)) for x in current if catalog.is_vae(x)]
    # Native modules_change sorts paths. Dedup without altering path spelling.
    result = sorted({_path(x): x for x in [*resolved, *vaes]}.values())
    return result


def apply_encoder_override(overrides, args, opts, catalog=None):
    if not getattr(args, 'ad_use_text_encoders', False):
        return overrides
    current = getattr(opts, KEY, None)
    if KEY not in getattr(opts, 'data', {}):
        raise RuntimeError('ADetailer: this Forge version has no native external-module option')
    desired = plan_modules(args, current, catalog if catalog is not None else forge_catalog())
    # When encoders are explicitly selected, use the native initial loader for
    # the whole combination, including VAE, instead of post-load VAE hot-swap.
    overrides.pop('sd_vae', None)
    if desired != list(current):
        overrides[KEY] = desired
        _log(f'inner modules: {[os.path.basename(x) for x in desired]}')
    else:
        _log('same module list; no encoder override / reload required')
    return overrides


@contextmanager
def restore_selection_after_tab(enabled, outer, opts, state, *, sd_models=None, set_config=None):
    """Native process_images restores opts per mask. After a tab, restore the
    configured main model if the actual loader identity changed. Do not retain
    old model/patcher objects, and do not reload on interruption.
    """
    if not enabled:
        yield
        return
    if sd_models is None:
        from modules import sd_models
    if set_config is None:
        from modules.sysinfo import set_config
    data = sd_models.model_data
    prior_hash = getattr(data, 'forge_hash', None)
    # Native process_images only snapshots keys explicitly present in opts.data.
    # Materialize the default empty list temporarily on a fresh Forge config.
    had_module_key = KEY in opts.data
    if not had_module_key:
        default_modules = getattr(opts, KEY, None)
        if not isinstance(default_modules, list):
            raise RuntimeError('ADetailer: native Forge external-module option unavailable')
        opts.data[KEY] = list(default_modules)
    prior = {k: (list(opts.data[k]) if k == KEY else opts.data[k])
             for k in (KEY, 'sd_model_checkpoint', 'CLIP_stop_at_last_layers') if k in opts.data}
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        try:
            # Normally empty: native finally already restored options.
            changed = {k: v for k, v in prior.items() if opts.data.get(k) != v}
            if changed:
                try:
                    set_config(changed, save_config=False)
                except Exception as exc:
                    _log(f'ERROR: native selection restoration failed: {exc}')
                    if not failed:
                        raise
            after_hash = getattr(data, 'forge_hash', None)
            if after_hash != prior_hash or changed:
                clear = getattr(outer, 'clear_prompt_cache', None)
                if callable(clear):
                    clear()
                if not (failed or getattr(state, 'interrupted', False) or getattr(state, 'skipped', False)
                        or getattr(state, 'stopping_generation', False)):
                    if after_hash != str(data.forge_loading_parameters):
                        _log('restoring selected main checkpoint/modules via native Forge loader')
                        sd_models.forge_model_reload()
                else:
                    _log('error/interruption; main selection restoration attempted, reload deferred to next native pass')
        finally:
            if not had_module_key:
                opts.data.pop(KEY, None)
