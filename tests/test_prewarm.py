import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import torch

from . import test_conditioning_cache as base
from aaaaaa import ad_conditioning_cache as cc
from aaaaaa.ad_prewarm import plan_prewarm, run_prewarm


def engine_type(module, name):
    return type(name, (), {'__module__': module})


KreaEngine = engine_type('backend.text_processing.krea2_engine', 'Qwen3VL4BEngine')
MossEngine = engine_type('backend.text_processing.moss_image_engine', 'Qwen359BEngine')


def prompt_class(texts, **kw):
    p = base.Prompt(texts[0], width=kw.get('width'), neg=kw.get('is_negative_prompt', False))
    p.height = kw.get('height')
    p.distilled_cfg_scale = kw.get('distilled_cfg_scale')
    return p


class PrewarmTests(unittest.TestCase):
    def setUp(self):
        cc._CACHE.clear()
        base.dynamic.last_extra_generation_params.clear()
        base.dynamic.ref_latents.clear()
        base.dynamic.moss_reference_method = base.dynamic.moss_ref_kv = None
        base.dynamic.is_referencing = False
        base.opts.krea2_do_reference = False
        base.opts.moss_do_reference = 'Disable'
        base.opts.CLIP_stop_at_last_layers = 1
        base.opts.emphasis = 'Original'
        base.opts.data = {}
        base.modules.sd_models.model_data.forge_loading_parameters = {'checkpoint': 'a'}
        base.modules.prompt_parser.SdConditioning = prompt_class
        self.mock = patch.dict(base.sys.modules, {'backend':base.backend, 'backend.args':base.args, 'modules':base.modules})
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.model = base.FakeKrea()
        self.model.text_processing_engine_qwen = KreaEngine()
        self.model.text_processing_engine_qwen.text_encoder = object()
        self.outer = base.Job(self.model)
        self.outer.width, self.outer.height, self.outer.steps = 720, 1280, 8
        self.outer.distilled_cfg_scale = 1.0
        self.outer.batch_size = self.outer.n_iter = 1
        self.outer.extra_network_data = {}
        self.outer.c = object()
        self.outer.uc = object()
        self.tab = NS(need_skip=lambda: False, ad_hires_fix_only=False,
                      ad_use_autotag=False, ad_copy_main_loras=False,
                      ad_use_checkpoint=False, ad_use_vae=False, ad_use_clip_skip=False,
                      ad_controlnet_model='None', ad_prompt='Perfect Face', ad_negative_prompt='')
        self.state = NS(interrupted=False, skipped=False)
        self.script = NS(get_cfg_scale=lambda p,a: 1)

    def warm(self):
        return run_prewarm(self.script, self.outer, [self.tab], base.opts, self.state)

    def inner(self, text='Perfect Face', width=768, neg=False):
        j = base.Job(self.model)
        with cc.reuse_text_conditioning(j, base.opts):
            value = j.get_conds_with_caching(base.parser, base.Prompt(text,width,neg), 12, [j.cached_c], {})
        return value, j

    def test_cold_first_inner_is_hit_despite_dimensions(self):
        c, uc = self.outer.c, self.outer.uc
        self.assertTrue(self.warm())
        self.assertEqual(self.model.calls,1)
        value,j = self.inner()
        self.assertEqual(self.model.calls,1)
        self.assertTrue(torch.equal(value[0], torch.tensor([12.,1.])))
        self.assertIs(self.outer.c,c); self.assertIs(self.outer.uc,uc)
        self.assertEqual(self.outer.cached_c,[None,None,None])
        self.assertEqual(self.outer.native_calls,0)
        self.assertEqual(self.outer.meta,{})
        self.assertEqual(j.meta,{'Emphasis':'None'})
        self.assertEqual(base.dynamic.last_extra_generation_params,{})

    def test_repeated_warm_does_not_encode(self):
        self.warm(); self.warm(); self.inner()
        self.assertEqual(self.model.calls,1)

    def test_changed_text_requires_new_encoding(self):
        self.warm(); self.inner('other')
        self.assertEqual(self.model.calls,2)

    def test_changed_model_loading_signature(self):
        self.warm()
        base.modules.sd_models.model_data.forge_loading_parameters = {'checkpoint':'b'}
        self.inner()
        self.assertEqual(self.model.calls,2)

    def test_moss_cold_hit(self):
        model=base.FakeMoss(); model.text_processing_engine_qwen=MossEngine(); model.text_processing_engine_qwen.text_encoder=object()
        self.outer.sd_model=self.model=model
        self.assertTrue(self.warm()); self.inner()
        self.assertEqual(model.calls,1)

    def test_negative_independent(self):
        self.script.get_cfg_scale=lambda p,a: 4
        self.tab.ad_negative_prompt='bad face'
        self.assertTrue(self.warm()); self.inner(); self.inner('bad face',neg=True)
        self.assertEqual(self.model.calls,2)

    def test_skip_reference_and_lora(self):
        base.opts.krea2_do_reference=True
        self.assertFalse(self.warm()); base.opts.krea2_do_reference=False
        self.model.current_lora_hash='[patched]'
        self.assertFalse(self.warm()); self.model.current_lora_hash='[]'
        self.outer.extra_network_data={'lora':['x']}
        self.assertFalse(self.warm()); self.outer.extra_network_data={}
        self.model.ini_latent=object()
        self.assertFalse(self.warm()); self.assertEqual(self.model.calls,0)

    def test_skip_unknown_engine(self):
        self.model.text_processing_engine_qwen=NS(text_encoder=object())
        self.assertFalse(self.warm()); self.assertEqual(self.model.calls,0)

    def test_skip_complex_jobs(self):
        for name,value in [('enable_hr',True),('styles',['x']),('batch_size',2),('n_iter',2),('_ad_inner',True),('override_settings',{'x':1})]:
            with self.subTest(name=name):
                with patch.object(self.outer,name,value,create=True):
                    self.assertFalse(self.warm())
        for name,value in [('ad_use_autotag',True),('ad_copy_main_loras',True),('ad_use_checkpoint',True),('ad_controlnet_model','Passthrough'),('ad_prompt','[PROMPT]'),('ad_prompt','[a:b:0.5]'),('ad_prompt','foo <lora:foo:1>')]:
            with self.subTest(name=name):
                with patch.object(self.tab,name,value):
                    self.assertFalse(self.warm())
        self.assertEqual(self.model.calls,0)

    def test_off_and_no_active_tab(self):
        base.opts.data['ad_prewarm_text_conditioning']=False
        self.assertFalse(self.warm())
        base.opts.data['ad_prewarm_text_conditioning']=True
        self.tab.need_skip=lambda:True
        self.assertFalse(self.warm())
        self.assertEqual(self.model.calls,0)

    def test_pending_metadata_not_touched(self):
        base.dynamic.last_extra_generation_params['test']='existing'
        self.assertFalse(self.warm())
        self.assertEqual(base.dynamic.last_extra_generation_params,{'test':'existing'})
        self.assertEqual(self.model.calls,0)

    def test_failed_prewarm_restores_metadata_and_clears(self):
        def fail(model,texts):
            base.dynamic.last_extra_generation_params['failed']='yes'
            raise RuntimeError('test error')
        with patch.object(base.FakeKrea,'get_learned_conditioning',fail):
            with self.assertRaises(RuntimeError): self.warm()
        self.assertEqual(base.dynamic.last_extra_generation_params,{})
        self.assertEqual(cc._CACHE.size,0)
        self.assertEqual(self.outer.native_calls,0)


if __name__ == '__main__':
    unittest.main()
