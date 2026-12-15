import ast
import contextlib
import io
from pathlib import Path
import types
import unittest
from aaaaaa.ad_timing import profile_inner


def ns(**kw):
    return types.SimpleNamespace(**kw)


Moss = type('MOSSImage', (), {'__module__': 'backend.diffusion_engine.moss_image', 'use_shift': True})


class ShiftTests(unittest.TestCase):
    def run_constructor(self, model=None, override=None, hr=False, shift=5):
        path = Path(__file__).resolve().parents[1] / 'scripts' / '!adetailer.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        method = next(x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == 'get_i2i_p')
        # Execute actual patched constructor body with tiny stand-ins for Forge.
        source = ast.Module(body=[method], type_ignores=[])
        env = {'StableDiffusionProcessingImg2Img': lambda **kw: ns(distilled_cfg_scale=kw.pop('distilled_cfg_scale', 3.5), **kw),
               'ADetailerArgs': object, 'Image': ns(Image=object), 'schedulers': True,
               'copy_extra_params': dict, 'controlnet_type': 'forge'}
        exec(compile(source, str(path), 'exec'), env)
        p = ns(sd_model=model or Moss(), distilled_cfg_scale=shift, hr_distilled_cfg=7,
               styles=[], subseed_strength=0, seed_resize_from_h=0, seed_resize_from_w=0,
               outpath_samples='', outpath_grids='', tiling=False, extra_generation_params={})
        a = ns(ad_denoising_strength=.6, ad_mask_blur=4, ad_inpaint_only_masked=True,
               ad_inpaint_only_masked_padding=32, ad_restore_face=False, ad_controlnet_model='None')
        s = ns(get_seed=lambda p:(1,2), get_width_height=lambda p,a:(720,1072),
               get_steps=lambda p,a:8, get_cfg_scale=lambda p,a:3,
               get_initial_noise_multiplier=lambda p,a:1, get_sampler=lambda p,a:'Euler',
               get_override_settings=lambda p,a:override or {}, get_scheduler=lambda p,a:{'scheduler':'Simple'},
               is_hires_pass=lambda p:hr, script_filter=lambda p,a:(None,[]))
        return env['get_i2i_p'](s,p,a,object())

    def test_inherit_moss(self):
        self.assertEqual(self.run_constructor().distilled_cfg_scale, 5)

    def test_hires(self):
        self.assertEqual(self.run_constructor(hr=True).distilled_cfg_scale, 7)

    def test_override_unchanged(self):
        self.assertEqual(self.run_constructor(override={'sd_model_checkpoint':'other'}).distilled_cfg_scale, 3.5)

    def test_other_engine_unchanged(self):
        self.assertEqual(self.run_constructor(model=ns(use_shift=True)).distilled_cfg_scale, 3.5)

    def test_log_actual_conditioning_input(self):
        class Prompts(list):
            is_negative_prompt = False
            distilled_cfg_scale = 5
        job = ns(sd_model=Moss(), get_conds_with_caching=lambda *a, **k: 42)
        orig = job.get_conds_with_caching
        out = io.StringIO()
        with contextlib.redirect_stdout(out), profile_inner(job, diagnostics=True):
            self.assertEqual(job.get_conds_with_caching(None, Prompts(['black lipstick']), 8, [], {}),42)
        self.assertIn("text=['black lipstick']",out.getvalue())
        self.assertIn('shift=5',out.getvalue())
        self.assertIs(job.get_conds_with_caching,orig)

if __name__ == '__main__':
    unittest.main()
