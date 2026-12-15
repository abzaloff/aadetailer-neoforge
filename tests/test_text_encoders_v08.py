"""CPU tests of the native module override and the actual AD argument schema."""
import ast
import importlib.util
import json
from contextlib import nullcontext
from copy import copy
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from aaaaaa.ad_text_encoders import (
    Catalog, KEY, apply_encoder_override, plan_modules, paste_encoder_list,
    restore_selection_after_tab,
)
from aaaaaa.ad_prewarm import plan_prewarm

ROOT = Path(__file__).resolve().parents[1]
# Load the actual argument module without requiring the upstream package's
# detector dependencies (the overlay contains only modified files).
spec = importlib.util.spec_from_file_location('ad_v08_args_test', ROOT / 'adetailer/args.py')
argmod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = argmod
spec.loader.exec_module(argmod)


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = {}
        for name, folder in [('clip.safetensors', 'text_encoder'),
                             ('t5.safetensors', 'text_encoder/extra'),
                             ('qwen.gguf', 'text_encoder'),
                             ('main.vae.safetensors', 'VAE'),
                             ('other.vae.safetensors', 'custom_vae')]:
            p = self.root / folder / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
            self.paths[name] = str(p)
        self.clip, self.t5, self.qwen, self.vae, self.vae2 = self.paths.values()
        self.catalog = Catalog(self.paths, {'t5.safetensors': 'extra/t5.safetensors'},
                               {'main.vae.safetensors': self.vae, 'other.vae.safetensors': self.vae2},
                               [self.root / 'VAE', self.root / 'custom_vae'])
        self.current = sorted([self.clip, self.vae])
        self.opts = NS(data={KEY: self.current}, forge_additional_modules=self.current)

    def args(self, **kw):
        return argmod.ADetailerArgs(ad_model='face.pt', **kw)

    def test_old_schema_and_disabled_path(self):
        a = self.args()
        self.assertFalse(a.ad_use_text_encoders)
        self.assertEqual(a.ad_text_encoders, [])
        self.assertNotIn('ADetailer text encoders', a.extra_params())
        d = {'sd_vae': 'old', 'CLIP_stop_at_last_layers': 2}
        self.assertIs(apply_encoder_override(d, a, NS(), None), d)
        self.assertEqual(d, {'sd_vae': 'old', 'CLIP_stop_at_last_layers': 2})

    def test_multiple_encoders_preserve_vae(self):
        a = self.args(ad_use_text_encoders=True, ad_text_encoders=['clip.safetensors', 'extra/t5.safetensors'])
        out = apply_encoder_override({}, a, self.opts, self.catalog)
        self.assertEqual(out[KEY], sorted([self.clip, self.t5, self.vae]))
        self.assertEqual(self.opts.data[KEY], self.current)

    def test_checkpoint_and_separate_vae_combination(self):
        a = self.args(ad_use_text_encoders=True, ad_text_encoders=['qwen.gguf'], ad_use_vae=True, ad_vae='other.vae.safetensors')
        d = apply_encoder_override({'sd_model_checkpoint':'other','sd_vae':'other.vae.safetensors'}, a, self.opts, self.catalog)
        self.assertEqual(d, {'sd_model_checkpoint':'other', KEY:sorted([self.qwen,self.vae2])})

    def test_automatic_vae(self):
        a = self.args(ad_use_text_encoders=True, ad_text_encoders=['qwen.gguf'], ad_use_vae=True, ad_vae='Automatic')
        self.assertEqual(plan_modules(a,self.current,self.catalog),[self.qwen])

    def test_builtin_encoder(self):
        a = self.args(ad_use_text_encoders=True)
        self.assertEqual(plan_modules(a,self.current,self.catalog),[self.vae])
        self.assertEqual(plan_modules(a,[],self.catalog),[])

    def test_same_selection_and_duplicates(self):
        a = self.args(ad_use_text_encoders=True, ad_text_encoders=['clip.safetensors', self.clip])
        self.assertEqual(apply_encoder_override({},a,self.opts,self.catalog),{})

    def test_reject_invalid_vae_and_missing_model(self):
        for bad in ['missing.gguf','main.vae.safetensors','elsewhere/clip.safetensors']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                plan_modules(self.args(ad_use_text_encoders=True,ad_text_encoders=[bad]), self.current, self.catalog)
        Path(self.clip).unlink()
        with self.assertRaisesRegex(ValueError,'does not exist'):
            plan_modules(self.args(ad_use_text_encoders=True), self.current,self.catalog)

    def test_catalog_and_metadata_roundtrip(self):
        self.assertEqual(self.catalog.choices(), ['clip.safetensors','t5.safetensors','qwen.gguf'])
        self.assertEqual(self.catalog.choices(False),['clip.safetensors','extra/t5.safetensors','qwen.gguf'])
        a = self.args(ad_use_text_encoders=True,ad_text_encoders=['qwen.gguf','extra/t5.safetensors'])
        meta = a.extra_params(' 2nd')
        key = 'ADetailer text encoders 2nd'
        self.assertIsInstance(meta[key],str)
        self.assertEqual(json.loads(meta[key]),a.ad_text_encoders)
        self.assertEqual(paste_encoder_list(meta,key=key),a.ad_text_encoders)
        self.assertIsNone(paste_encoder_list({key:'bad'},key=key))
        self.assertIsNone(paste_encoder_list({},key=key))
        self.assertEqual(self.args(ad_use_text_encoders=True).extra_params()['ADetailer text encoders'],'[]')

    def test_independent_per_tab_args(self):
        one, two = self.args(), self.args()
        one.ad_text_encoders.append('qwen.gguf')
        self.assertEqual(two.ad_text_encoders,[])
        self.assertIn('ad_text_encoders',argmod.ALL_ARGS.attrs)

    def test_actual_script_get_override_settings(self):
        tree = ast.parse((ROOT/'scripts/!adetailer.py').read_text())
        node = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='get_override_settings')
        env={'ADetailerArgs':argmod.ADetailerArgs,'Any':object,'opts':self.opts,
             'apply_encoder_override':lambda d,a,o:apply_encoder_override(d,a,o,self.catalog)}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'test','exec'),env)
        d = env['get_override_settings'](None,None,self.args(ad_use_text_encoders=True,ad_text_encoders=['qwen.gguf'],ad_use_clip_skip=True,ad_clip_skip=2))
        self.assertEqual(d,{KEY:sorted([self.qwen,self.vae]),'CLIP_stop_at_last_layers':2})

    def test_prewarm_skip(self):
        a=self.args(ad_use_text_encoders=True,ad_prompt='face')
        p=NS(batch_size=1,n_iter=1)
        plan, reason=plan_prewarm(NS(get_cfg_scale=lambda p,a:1),p,[a],self.opts,NS())
        self.assertIsNone(plan)
        self.assertIn('override',reason)

    def model_state(self):
        self.opts.data['sd_model_checkpoint']='main'
        config={'checkpoint_info':'main','additional_modules':self.current}
        data=NS(forge_loading_parameters=config,forge_hash=str(config))
        def reload(): data.forge_hash=str(data.forge_loading_parameters)
        model=NS(model_data=data,forge_model_reload=Mock(side_effect=reload))
        def set_config(values,**kw): self.opts.data.update(values)
        return model, Mock(side_effect=set_config), NS(clear_prompt_cache=Mock()), data

    def test_restore_after_multiple_masks_once(self):
        model,set_config,p,d=self.model_state()
        with restore_selection_after_tab(True,p,self.opts,NS(),sd_models=model,set_config=set_config):
            # Native per-mask process_images has restored configured params,
            # but the actual loaded model still uses the selected AD modules.
            d.forge_hash='AD model'
            self.assertEqual(model.forge_model_reload.call_count,0)
        self.assertEqual(model.forge_model_reload.call_count,1)
        p.clear_prompt_cache.assert_called_once()
        set_config.assert_not_called()

    def test_same_hash_no_reload(self):
        model,set_config,p,d=self.model_state()
        with restore_selection_after_tab(True,p,self.opts,NS(),sd_models=model,set_config=set_config): pass
        model.forge_model_reload.assert_not_called()
        p.clear_prompt_cache.assert_not_called()

    def test_checkpoint_only_tab_restores_main_before_next_tab(self):
        source = ROOT / "scripts/!adetailer.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        method = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "postprocess_image"
        )
        method.decorator_list.clear()
        model, set_config, outer, data = self.model_state()
        state = NS()
        main_hash = data.forge_hash
        tabs = [
            self.args(ad_use_checkpoint=True, ad_checkpoint="other"),
            self.args(ad_use_checkpoint=True, ad_checkpoint="Use same checkpoint"),
        ]
        loaded_at_tab_start = []

        def process_tab(p, pp, args, *, n):
            loaded_at_tab_start.append(data.forge_hash)
            if n == 0:
                # Forge restores the configured checkpoint after processing,
                # while the temporary checkpoint is still loaded.
                data.forge_hash = "other checkpoint"
            return False

        env = {
            "PPImage": object,
            "copy": copy,
            "ensure_pil_image": lambda image, mode: image,
            "need_call_postprocess": lambda p: False,
            "need_call_process": lambda p: False,
            "CNHijackRestore": nullcontext,
            "pause_total_tqdm": nullcontext,
            "cn_allow_script_control": nullcontext,
            "opts": self.opts,
            "state": state,
            "restore_selection_after_tab": lambda *args: restore_selection_after_tab(
                *args, sd_models=model, set_config=set_config
            ),
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), env)
        script = NS(
            is_ad_enabled=lambda *args: True,
            get_i2i_init_image=lambda p, pp: pp.image,
            get_args=lambda p, *args: tabs,
            read_params_txt=lambda: "",
            write_params_txt=Mock(),
            _postprocess_image_inner=process_tab,
        )

        env["postprocess_image"](script, outer, NS(image=object()))

        self.assertEqual(loaded_at_tab_start, [main_hash, main_hash])
        model.forge_model_reload.assert_called_once()
        set_config.assert_not_called()

    def test_cancel_restores_options_without_eager_reload(self):
        model,set_config,p,d=self.model_state()
        with restore_selection_after_tab(True,p,self.opts,NS(interrupted=True),sd_models=model,set_config=set_config):
            self.opts.data[KEY]=[self.qwen]
            d.forge_hash='AD model'
        set_config.assert_called_once_with({KEY:self.current},save_config=False)
        self.assertEqual(self.opts.data[KEY],self.current)
        model.forge_model_reload.assert_not_called()

    def test_failure_does_not_mask_original_exception(self):
        model,set_config,p,d=self.model_state()
        with self.assertRaisesRegex(RuntimeError,'original error'):
            with restore_selection_after_tab(True,p,self.opts,NS(),sd_models=model,set_config=set_config):
                self.opts.data[KEY]=[self.qwen]
                d.forge_hash=''
                raise RuntimeError('original error')
        self.assertEqual(self.opts.data[KEY],self.current)
        model.forge_model_reload.assert_not_called()

    def test_fresh_config_default_key_scoped(self):
        model,set_config,p,d=self.model_state()
        self.opts.data.pop(KEY)
        self.opts.forge_additional_modules=[]
        with restore_selection_after_tab(True,p,self.opts,NS(),sd_models=model,set_config=set_config):
            self.assertEqual(self.opts.data[KEY],[])
            self.opts.data[KEY]=[self.qwen]
        set_config.assert_called_once_with({KEY:[]},save_config=False)
        self.assertNotIn(KEY,self.opts.data)

    def test_toggle_off_does_not_inspect_forge(self):
        with restore_selection_after_tab(False,None,None,None): pass


if __name__ == '__main__': unittest.main()
