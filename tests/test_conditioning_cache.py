import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aaaaaa import ad_conditioning_cache as cc
from aaaaaa.ad_timing import profile_inner


def ns(**kwargs):
    return types.SimpleNamespace(**kwargs)


class FakeKrea:
    def __init__(self):
        self.current_lora_hash = '[]'
        self.ini_latent = None
        self.ref_latents = []
        self.calls = 0
        self.forge_objects = ns(clip=ns(patcher=object()))
        self.text_processing_engine_qwen = ns(text_encoder=object())

    def get_learned_conditioning(self, texts):
        self.calls += 1
        dynamic.last_extra_generation_params['Emphasis'] = 'None'
        return [torch.tensor([len(t), self.calls], dtype=torch.float32) for t in texts]


FakeKrea.__module__ = 'backend.diffusion_engine.krea'
FakeKrea.__name__ = 'Krea2'


class FakeMoss(FakeKrea):
    pass


FakeMoss.__module__ = 'backend.diffusion_engine.moss_image'
FakeMoss.__name__ = 'MOSSImage'


def parser(model, prompts, steps, hires_steps=None):
    return model.get_learned_conditioning(prompts)


class Prompt(list):
    def __init__(self, value, width=720, neg=False):
        super().__init__([value])
        self.width = width
        self.height = 1280
        self.distilled_cfg_scale = 1.0
        self.is_negative_prompt = neg


class Job:
    def __init__(self, model):
        self.sd_model = model
        self.override_settings = {}
        self.outer_cache = [None, None, None]
        self.cached_c = [None, None, None]
        self.latent = object()
        self.native_calls = 0
        self.meta = {}

    def get_conds_with_caching(self, function, required_prompts, steps, caches, extra_network_data, hires_steps=None):
        self.native_calls += 1
        # Like Forge, the native key retains the image latent and schedule.
        key = (tuple(required_prompts), steps, self.latent)
        slot = caches[0]
        if slot[0] == key:
            self.meta.update(slot[2])
            return slot[1]
        result = function(self.sd_model, required_prompts, steps, hires_steps)
        self.meta.update(dynamic.last_extra_generation_params)
        slot[:] = [key, result, dict(dynamic.last_extra_generation_params)]
        dynamic.last_extra_generation_params.clear()
        return result


dynamic = ns(last_extra_generation_params={}, ref_latents=[], moss_reference_method=None, moss_ref_kv=None, is_referencing=False)
opts = ns(krea2_do_reference=False, moss_do_reference='Disable', CLIP_stop_at_last_layers=1, emphasis='Original')
backend = types.ModuleType('backend')
args = types.ModuleType('backend.args')
args.dynamic_args = dynamic
modules = types.ModuleType('modules')
modules.prompt_parser = ns(get_learned_conditioning=parser, get_multicond_learned_conditioning=parser)
modules.sd_models = ns(model_data=ns(forge_loading_parameters={'checkpoint': 'a'}))


class Tests(unittest.TestCase):
    def setUp(self):
        cc._CACHE.clear()
        dynamic.last_extra_generation_params.clear()
        dynamic.ref_latents.clear()
        dynamic.moss_reference_method = dynamic.moss_ref_kv = None
        dynamic.is_referencing = False
        opts.krea2_do_reference = False
        opts.moss_do_reference = 'Disable'
        opts.CLIP_stop_at_last_layers = 1
        opts.emphasis = 'Original'
        modules.sd_models.model_data.forge_loading_parameters = {'checkpoint': 'a'}
        self.model = FakeKrea()
        self.mock = patch.dict(sys.modules, {'backend': backend, 'backend.args': args, 'modules': modules})
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def run_job(self, prompt='Perfect Face', model=None, enabled=True, outer=False, extra=None, width=720, neg=False, override=None, steps=8):
        job = Job(model or self.model)
        job.override_settings = override or {}
        with cc.reuse_text_conditioning(job, opts, enabled=enabled, outer_has_networks=outer), profile_inner(job):
            result = job.get_conds_with_caching(parser, Prompt(prompt, width, neg), steps, [job.cached_c], extra or {})
        self.assertNotIn('get_conds_with_caching', vars(job))
        self.assertEqual(job.outer_cache, [None, None, None])
        self.assertEqual(job.native_calls, 1)
        return result, job

    def test_hit_different_latent_and_steps(self):
        a, j1 = self.run_job()
        b, j2 = self.run_job(steps=12)
        self.assertEqual(self.model.calls, 1)
        self.assertIsNot(j1.latent, j2.latent)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertEqual(j2.meta, {'Emphasis':'None'})
        self.assertTrue(all(t.device.type == 'cpu' for e in cc._CACHE.entries.values() for t, _ in e[0]))

    def test_cached_tensor_isolation(self):
        a, _ = self.run_job()
        a[0].add_(10)
        b, _ = self.run_job()
        with torch.inference_mode():
            b[0].add_(20)
        c, _ = self.run_job()
        self.assertTrue(torch.equal(c[0], torch.tensor([12., 1.])))

    def test_prompt_and_condition_attributes(self):
        self.run_job(); self.run_job('different'); self.run_job(width=768); self.run_job(neg=True)
        self.assertEqual(self.model.calls, 4)

    def test_model_and_checkpoint_changes(self):
        self.run_job(); other = FakeKrea(); self.run_job(model=other)
        self.assertEqual(other.calls, 1)
        self.run_job(); modules.sd_models.model_data.forge_loading_parameters = {'checkpoint':'b'}; self.run_job()
        self.assertEqual(self.model.calls, 3)

    def test_lora_and_reference_bypass(self):
        self.run_job()
        self.run_job(extra={'lora':['x']}); self.assertEqual(cc._CACHE.size, 0)
        self.run_job(); self.run_job(outer=True); self.assertEqual(cc._CACHE.size, 0)
        self.model.current_lora_hash = '[patched]'; self.run_job(); self.assertEqual(cc._CACHE.size, 0)
        self.model.current_lora_hash = '[]'; opts.krea2_do_reference = True; self.run_job(); self.assertEqual(cc._CACHE.size, 0)
        opts.krea2_do_reference = False; self.model.ini_latent = object(); self.run_job(); self.assertEqual(cc._CACHE.size, 0)
        self.assertEqual(self.model.calls, 7)

    def test_moss_and_disable(self):
        moss = FakeMoss(); self.run_job(model=moss); self.run_job(model=moss)
        self.assertEqual(moss.calls, 1)
        opts.moss_do_reference = 'Moss-Image-Edit'; self.run_job(model=moss); self.assertEqual(cc._CACHE.size,0)
        opts.moss_do_reference = 'Disable'; self.run_job(model=moss); self.run_job(model=moss, enabled=False)
        self.assertEqual(moss.calls,4); self.assertEqual(cc._CACHE.size,0)

    def test_override_and_settings(self):
        self.run_job(); self.run_job(override={'sd_model_checkpoint':'other'}); self.assertEqual(cc._CACHE.size,0)
        self.run_job(); opts.CLIP_stop_at_last_layers=2; self.run_job()
        self.assertEqual(self.model.calls,4)

    def test_eviction_limits(self):
        with patch.object(cc, '_MAX_ENTRIES', 2), patch.object(cc, '_MAX_BYTES', 16):
            self.run_job('a'); self.run_job('b'); self.run_job('c')
            self.assertEqual(len(cc._CACHE.entries),2); self.assertEqual(cc._CACHE.size,16)
            self.run_job('a'); self.assertEqual(self.model.calls,4)

    def test_exception_restores_method(self):
        j=Job(self.model)
        with self.assertRaises(RuntimeError):
            with cc.reuse_text_conditioning(j, opts), profile_inner(j):
                raise RuntimeError('stop')
        self.assertNotIn('get_conds_with_caching',vars(j))


if __name__ == '__main__':
    unittest.main()
