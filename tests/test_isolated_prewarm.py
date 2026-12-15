import unittest
from unittest.mock import Mock, patch

from . import test_conditioning_cache as base
from . import test_prewarm as pw
from aaaaaa import ad_conditioning_cache as cc
from aaaaaa.ad_reference_isolation import isolate_inner_references


class IsolatedPrewarmTests(unittest.TestCase):
    def setUp(self):
        self.f = pw.PrewarmTests('test_cold_first_inner_is_hit_despite_dimensions')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.model = self.f.model
        self.model.store_reference = Mock()
        self.f.outer.clear_prompt_cache = Mock()
        base.opts.krea2_do_reference = True
        base.opts.data['ad_isolate_inner_references'] = True

    def inner(self, inject_ref=False, enabled=True):
        job = base.Job(self.model)
        with isolate_inner_references(self.f.outer, job, enabled=enabled, dynamic=base.dynamic) as isolated:
            if inject_ref:
                base.dynamic.ref_latents.append(object())
            with cc.reuse_text_conditioning(job, base.opts, isolated_model=isolated):
                value = job.get_conds_with_caching(base.parser, base.Prompt('Perfect Face'), 8, [job.cached_c], {})
        return value

    def test_krea_reference_enabled_cold_hit(self):
        self.assertTrue(self.f.warm())
        self.assertEqual(self.model.calls, 1)
        self.inner()
        self.assertEqual(self.model.calls, 1)
        self.assertTrue(base.opts.krea2_do_reference)
        self.assertEqual(base.dynamic.ref_latents, [])
        self.f.outer.clear_prompt_cache.assert_called_once()

    def test_moss_reference_enabled_cold_hit(self):
        model = base.FakeMoss()
        model.text_processing_engine_qwen = pw.MossEngine()
        model.text_processing_engine_qwen.text_encoder = object()
        model.store_reference = Mock()
        self.model = self.f.model = self.f.outer.sd_model = model
        base.opts.moss_do_reference = 'Moss-Image-Edit'
        self.assertTrue(self.f.warm())
        self.inner()
        self.assertEqual(model.calls, 1)
        self.assertEqual(base.opts.moss_do_reference, 'Moss-Image-Edit')

    def test_isolation_off_no_prewarm_or_cache_hit(self):
        base.opts.data['ad_isolate_inner_references'] = False
        self.assertFalse(self.f.warm())
        self.inner(enabled=False)
        self.assertEqual(self.model.calls, 1)
        self.assertEqual(cc._CACHE.size, 0)

    def test_active_outer_reference_skips_prewarm(self):
        base.dynamic.ref_latents = [object()]
        old = base.dynamic.ref_latents
        self.assertFalse(self.f.warm())
        self.assertIs(base.dynamic.ref_latents, old)
        self.assertEqual(self.model.calls, 0)
        base.dynamic.ref_latents = []

    def test_inner_reference_appears_bypass(self):
        self.assertTrue(self.f.warm())
        self.inner(inject_ref=True)
        self.assertEqual(self.model.calls, 2)
        self.assertEqual(cc._CACHE.size, 0)

    def test_prewarm_does_not_authorize_unisolated_inner(self):
        self.assertTrue(self.f.warm())
        self.inner(enabled=False)
        self.assertEqual(self.model.calls, 2)
        self.assertEqual(cc._CACHE.size, 0)

    def test_unknown_reference_option_not_allowed(self):
        base.opts.krea2_do_reference = None
        self.assertFalse(self.f.warm())
        self.assertEqual(self.model.calls, 0)

    def test_no_isolation_api(self):
        del self.model.store_reference
        self.assertFalse(self.f.warm())
        self.assertEqual(self.model.calls, 0)


if __name__ == '__main__':
    unittest.main()
