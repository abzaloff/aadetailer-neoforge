import contextlib
import io
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from . import test_conditioning_cache as base
from . import test_moss_shift
from . import test_prewarm as pw
from aaaaaa import ad_conditioning_cache as cc
from aaaaaa.ad_reference_isolation import isolate_inner_references
from aaaaaa.ad_diagnostics import diagnostic_inner
from aaaaaa.ad_timing import profile_inner


def named(module, name, parent=object):
    return type(name, (parent,), {'__module__': module})


def make_model(family):
    key = next(k for k,v in cc._ENGINES.items() if v == family)
    m = named(*key, parent=base.FakeKrea)()
    m.store_reference = lambda *a: None
    if family in cc._CLASSIC_ENCODERS:
        for attr, signature in cc._CLASSIC_ENCODERS[family].items():
            e = named(*signature)()
            e.text_encoder = object()
            e.embeddings = NS(word_embeddings={})
            setattr(m, attr, e)
    else:
        e = named(*cc._TEXT_ONLY_ENGINES[key])()
        e.text_encoder = object()
        m.text_processing_engine_qwen = e
    return m


class ExtendedTests(unittest.TestCase):
    def setUp(self):
        self.f = pw.PrewarmTests('test_cold_first_inner_is_hit_despite_dimensions')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        for key in ('anima_do_reference', 'qwen21_do_reference', 'klein_do_reference'):
            setattr(base.opts,key,False)
        base.dynamic.kontext = False
        base.dynamic.image_slots = None
        self.addCleanup(lambda: vars(base.dynamic).pop('image_slots',None))
        self.addCleanup(lambda: vars(base.dynamic).pop('kontext',None))
        base.opts.data['ad_debug_logging'] = True

    def run_job(self, model, text='test', width=720, guidance=3.5, isolated=None):
        job = base.Job(model)
        prompt=base.Prompt(text,width)
        prompt.distilled_cfg_scale=guidance
        with cc.reuse_text_conditioning(job,base.opts,isolated_model=isolated):
            return job.get_conds_with_caching(base.parser,prompt,8,[job.cached_c],{})

    def test_new_qwen_families_hit_and_prewarm(self):
        for family in ('anima','qwen21','zimage','klein'):
            with self.subTest(family=family):
                cc._CACHE.clear()
                m = make_model(family)
                self.f.outer.sd_model = m
                self.assertTrue(cc.prewarm_text_conditioning(self.f.outer,base.opts,'test'))
                self.run_job(m,width=1024)
                self.assertEqual(m.calls,1)

    def test_classic_families_cache_with_dimensions(self):
        for family, value in [('sd15',torch.ones(1,2)),('sdxl',{'crossattn':torch.ones(1,2),'vector':torch.ones(1,3)}),('flux',{'crossattn':[torch.ones(2)],'vector':torch.ones(1,3),'guidance':torch.tensor([3.5])})]:
            with self.subTest(family=family):
                cc._CACHE.clear()
                m = make_model(family)
                def encode(self,texts):
                    self.calls+=1
                    return value
                type(m).get_learned_conditioning = encode
                self.run_job(m); self.run_job(m)
                self.assertEqual(m.calls,1)
                self.run_job(m,width=1024)
                self.assertEqual(m.calls,1 if family=='sd15' else 2)
                self.run_job(m,width=1024,guidance=5)
                self.assertEqual(m.calls,1 if family=='sd15' else 3)

    def test_sdxl_crop_and_zero_negative_invalidate(self):
        m=make_model('sdxl')
        self.run_job(m); self.run_job(m)
        base.opts.sdxl_crop_left=12
        self.run_job(m)
        base.opts.sdxl_zero_neg=True
        self.run_job(m)
        self.assertEqual(m.calls,3)
        for key in ('sdxl_crop_left','sdxl_zero_neg'): vars(base.opts).pop(key,None)

    def test_textual_inversion_bypass(self):
        m=make_model('sd15')
        self.run_job(m)
        m.text_processing_engine.embeddings.word_embeddings['test']=object()
        self.run_job(m); self.run_job(m)
        self.assertEqual(m.calls,3)
        self.assertEqual(cc._CACHE.size,0)

    def test_unknown_encoder_bypass(self):
        m=make_model('zimage'); m.text_processing_engine_qwen=NS(text_encoder=object())
        self.run_job(m); self.run_job(m)
        self.assertEqual(m.calls,2)
        self.assertEqual(cc._CACHE.size,0)

    def test_new_reference_state_isolation(self):
        for family,option in [('anima','anima_do_reference'),('qwen21','qwen21_do_reference'),('klein','klein_do_reference'),('flux','kontext')]:
            with self.subTest(family=family):
                m=make_model(family)
                owner=base.dynamic if option=='kontext' else base.opts
                setattr(owner,option,True)
                m.ini_latent=object(); m.ref_latents=[object()]
                base.dynamic.image_slots=[2]
                before=m.ref_latents; slots=base.dynamic.image_slots
                outer=NS(clear_prompt_cache=Mock()); inner=base.Job(m)
                self.run_job(m)
                self.assertEqual(cc._CACHE.size,0)
                with isolate_inner_references(outer,inner,dynamic=base.dynamic) as token:
                    self.assertIs(token,m)
                    self.assertIsNone(base.dynamic.image_slots)
                    self.run_job(m,isolated=token); self.run_job(m,isolated=token)
                    self.assertEqual(m.calls,2)
                self.assertIs(m.ref_latents,before)
                self.assertIs(base.dynamic.image_slots,slots)
                self.assertTrue(getattr(owner,option))
                outer.clear_prompt_cache.assert_called_once()
                base.dynamic.image_slots=None
                setattr(owner,option,False)

    def test_unknown_qwen_slots_bypass(self):
        m=make_model('qwen21'); del base.dynamic.image_slots
        m.ini_latent=object()
        with isolate_inner_references(NS(),base.Job(m),dynamic=base.dynamic) as token:
            self.assertIsNone(token)
            self.assertIsNotNone(m.ini_latent)
        base.dynamic.image_slots=None

    def test_nested_cache_mutation_isolation(self):
        m=make_model('flux'); cache=cc.TextCache()
        src={'crossattn':[torch.tensor([1.])],'vector':torch.tensor([2.])}
        cache.bind(m,('test',)); self.assertTrue(cache.put('x',src,{}))
        src['crossattn'][0].add_(10)
        stored,meta,_,schema=cache.get('x')
        result=cc.rebuild_result(schema,[t.clone() for t,d in stored])
        self.assertEqual(result['crossattn'][0].item(),1)
        result['vector'].add_(100)
        self.assertEqual(stored[1][0].item(),2)

    def test_shift_and_guidance(self):
        old=test_moss_shift.ShiftTests()
        for family in ('anima','zimage','sdxl','flux'):
            model=make_model(family)
            model.use_shift=family!='flux'; model.use_distilled_cfg_scale=family=='flux'
            self.assertEqual(old.run_constructor(model=model).distilled_cfg_scale,5)
            self.assertEqual(old.run_constructor(model=model,hr=True).distilled_cfg_scale,7)
        model=make_model('qwen21'); model.use_shift=False
        self.assertEqual(old.run_constructor(model=model).distilled_cfg_scale,3.5)

    def test_diagnostics_restore_on_error(self):
        m=make_model('zimage'); m.decode_first_stage=Mock(return_value=4)
        before=m.decode_first_stage
        job=base.Job(m); job.sample=Mock(return_value=3)
        out=io.StringIO()
        with patch('aaaaaa.ad_timing.memory_snapshot'),patch('aaaaaa.ad_diagnostics.memory_snapshot'),contextlib.redirect_stdout(out):
            with self.assertRaises(RuntimeError):
                with diagnostic_inner(job,job,base.opts),profile_inner(job,diagnostics=True,opts=base.opts):
                    self.assertEqual(m.decode_first_stage(None),4)
                    self.assertEqual(job.sample(),3)
                    raise RuntimeError('stop')
        self.assertIs(m.decode_first_stage,before)
        self.assertIn('VAE decode (wall)',out.getvalue()); self.assertIn('inner exit=RuntimeError',out.getvalue())
        self.assertIn('actual before sample',out.getvalue())

    def test_diagnostics_disabled(self):
        base.opts.data['ad_debug_logging']=False
        m=make_model('zimage'); job=base.Job(m)
        out=io.StringIO()
        with contextlib.redirect_stdout(out),diagnostic_inner(job,job,base.opts):
            pass
        self.assertEqual(out.getvalue(),'')
