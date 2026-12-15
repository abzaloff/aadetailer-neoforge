import ast
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

from aaaaaa.ad_separate_checkpoint import prepare_separate_checkpoint
from aaaaaa.ad_timing import profile_inner


class Engine:
    def __init__(self, shift=1.15, use_shift=True):
        self.use_shift = use_shift
        self.forge_objects = NS(unet=NS(model=NS(predictor=NS(shift=shift))))
        self.ini_latent = None
        self.ref_latents = []

    def store_reference(self, x):
        self.ini_latent = x


Krea = type('Krea2', (Engine,), {'__module__': 'backend.diffusion_engine.krea'})
Moss = type('MOSSImage', (Engine,), {'__module__': 'backend.diffusion_engine.moss_image'})


class Job:
    def __init__(self, model, overrides, *, full_res=False):
        self.sd_model = model
        self.override_settings = overrides
        self.distilled_cfg_scale = 3.5
        self.width, self.height = 720, 1280
        self.inpaint_full_res = full_res
        self.mask_blur = 4
        self.image_mask = NS(size=(720, 1280))
        self.overlay_images = []
        self.paste_to = None
        self.seen = []

    def init(self, *args, **kwargs):
        self.seen.append(self.distilled_cfg_scale)
        self.sd_model.store_reference('crop')
        return 'initialized'


class SeparateCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.outer = NS(clear_prompt_cache=Mock())
        self.opts = NS(data={'ad_isolate_inner_references': True},
                       overlay_inpaint=True, img2img_inpaint_precise_mask=False,
                       krea2_do_reference=True)
        self.dynamic = NS(ref_latents=['outer ref'], moss_reference_method='outer',
                          moss_ref_kv=object(), is_referencing=True,
                          last_extra_generation_params={'outer': 1}, image_slots=[1])

    def test_native_loader_selects_actual_shift_and_blocks_crop_reference(self):
        for full_res in (True, False):
            with self.subTest(full_res=full_res):
                outer_model = Moss(5)
                target = Krea(1.15)
                job = Job(outer_model, {'sd_model_checkpoint': 'Krea'}, full_res=full_res)
                mask = job.image_mask
                with prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic):
                    # Equivalent to Forge's native load before p.init.
                    job.sd_model = target
                    self.assertEqual(job.init([], [], []), 'initialized')
                    self.assertEqual(job.seen, [1.15])
                    self.assertIsNone(target.ini_latent)
                    self.assertFalse(self.dynamic.is_referencing)
                    self.assertEqual(self.dynamic.ref_latents, [])
                    self.assertIsNone(self.dynamic.image_slots)
                    self.assertEqual((job.width, job.height), (720, 1280))
                    self.assertEqual(job.inpaint_full_res, full_res)
                    self.assertEqual(job.mask_blur, 4)
                    self.assertIs(job.image_mask, mask)
                self.assertNotIn('init', vars(job))
                self.assertNotIn('store_reference', vars(target))
                self.assertEqual(self.dynamic.ref_latents, [])
                self.assertTrue(self.opts.krea2_do_reference)
                self.assertEqual(outer_model.forge_objects.unet.model.predictor.shift, 5)
                target.store_reference('normal crop')
                self.assertEqual(target.ini_latent, 'normal crop')

    def test_without_checkpoint_override_never_wraps_init(self):
        for override in ({}, {'forge_additional_modules': ['qwen']}, {'sd_vae': 'vae'}):
            job = Job(Krea(), override)
            with prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic):
                self.assertNotIn('init', vars(job))
                job.init()
            self.assertEqual(job.seen, [3.5])
            self.assertEqual(job.sd_model.ini_latent, 'crop')
        self.outer.clear_prompt_cache.assert_not_called()

    def test_native_loader_rejected_override_does_not_change_main_pass(self):
        model = Krea()
        job = Job(model, {'sd_model_checkpoint': 'missing'})
        with prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic):
            job.override_settings.pop('sd_model_checkpoint')
            job.init()
        self.assertEqual(job.seen, [3.5])
        self.assertEqual(model.ini_latent, 'crop')
        self.outer.clear_prompt_cache.assert_not_called()

    def test_same_object_checkpoint_restores_original_reference_state(self):
        model = Krea(1.15)
        old = self.dynamic.ref_latents
        job = Job(model, {'sd_model_checkpoint': 'Krea'})
        with prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic):
            job.init()
            self.assertIsNone(model.ini_latent)
        self.assertIs(self.dynamic.ref_latents, old)
        self.assertNotIn('store_reference', vars(model))

    def test_scope_and_profile_restore_on_exception(self):
        job = Job(Moss(5), {'sd_model_checkpoint': 'Krea'})
        target = Krea()
        original = Mock(side_effect=RuntimeError('test error'))
        job.init = original
        with self.assertRaisesRegex(RuntimeError, 'test error'):
            with prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic), profile_inner(job):
                job.sd_model = target
                job.init()
        self.assertIs(job.init, original)
        self.assertNotIn('store_reference', vars(target))
        self.assertEqual(self.dynamic.ref_latents, [])
        self.assertTrue(self.opts.krea2_do_reference)

    def test_non_krea_uses_target_shift_without_changing_reference_handling(self):
        job = Job(Krea(), {'sd_model_checkpoint': 'Moss'})
        target = Moss(4.5)
        with prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic):
            job.sd_model = target
            job.init()
        self.assertEqual(job.seen, [4.5])
        self.assertEqual(target.ini_latent, 'crop')

    def test_invalid_or_non_shift_target_preserves_default(self):
        for target in (Moss(float('nan')), Moss(0), Moss(-2), Moss(1.15, False), Moss(None)):
            job = Job(Krea(), {'sd_model_checkpoint': 'other'})
            with prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic):
                job.sd_model = target
                job.init()
            self.assertEqual(job.seen, [3.5])

    def test_reference_isolation_opt_out_respected(self):
        self.opts.data['ad_isolate_inner_references'] = False
        job = Job(Moss(5), {'sd_model_checkpoint': 'Krea'})
        target = Krea()
        old = self.dynamic.ref_latents
        with prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic):
            job.sd_model = target
            job.init()
        self.assertEqual(job.seen, [1.15])
        self.assertEqual(target.ini_latent, 'crop')
        self.assertIs(self.dynamic.ref_latents, old)

    def test_diagnostics_geometry_does_not_change_mask(self):
        self.opts.data['ad_debug_logging'] = True
        job = Job(Moss(5), {'sd_model_checkpoint': 'Krea'}, full_res=True)
        job.overlay_images = [(NS(size=(720,1280)), object())]
        job.mask_for_overlay = NS(size=(720,1280))
        job.paste_to = (0,0,500,700)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), prepare_separate_checkpoint(self.outer, job, self.opts, dynamic=self.dynamic):
            job.sd_model = Krea()
            job.init()
        self.assertIn('overlay enabled=True', stream.getvalue())
        self.assertIn('paste_to=(0, 0, 500, 700)', stream.getvalue())
        self.assertEqual(job.paste_to, (0,0,500,700))

    def test_integration_scopes_native_process_images(self):
        src = Path(__file__).resolve().parents[1] / 'scripts' / '!adetailer.py'
        tree = ast.parse(src.read_text(encoding='utf-8'))
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_postprocess_image_inner')
        scope = next(n for n in ast.walk(fn) if isinstance(n, ast.With) and any(isinstance(i.context_expr, ast.Call) and getattr(i.context_expr.func, 'id', '') == 'prepare_separate_checkpoint' for i in n.items))
        names = [getattr(i.context_expr.func,'id','') for i in scope.items]
        self.assertEqual(names, ['reuse_text_conditioning', 'prepare_separate_checkpoint', 'profile_inner'])
        self.assertTrue(any(isinstance(n,ast.Call) and getattr(n.func,'id','') == 'process_images' for n in ast.walk(scope)))


if __name__ == '__main__':
    unittest.main()
