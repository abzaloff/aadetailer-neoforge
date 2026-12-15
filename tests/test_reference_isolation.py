import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
from aaaaaa.ad_reference_isolation import isolate_inner_references


class Engine:
    def __init__(self):
        self.ini_latent = object()
        self.ref_latents = [object()]
        self.forge_objects = object()

    def store_reference(self, x):
        self.ini_latent = x


Krea = type('Krea2', (Engine,), {'__module__': 'backend.diffusion_engine.krea'})
Moss = type('MOSSImage', (Engine,), {'__module__': 'backend.diffusion_engine.moss_image'})


class IsolationTests(unittest.TestCase):
    def fixture(self, cls=Krea):
        model = cls()
        outer = NS(clear_prompt_cache=Mock(), c=object(), uc=object())
        inner = NS(sd_model=model, override_settings={})
        dynamic = NS(ref_latents=[object()], moss_reference_method='isolated',
                     moss_ref_kv=object(), is_referencing=True,
                     last_extra_generation_params={'outer': 'metadata'})
        return model, outer, inner, dynamic

    def run_isolation(self, cls, fail=False):
        model, outer, inner, dynamic = self.fixture(cls)
        original = vars(dynamic).copy()
        ini, refs, weights = model.ini_latent, model.ref_latents, model.forge_objects
        c, uc = outer.c, outer.uc
        def run():
            with isolate_inner_references(outer, inner, dynamic=dynamic):
                self.assertIsNone(model.ini_latent)
                self.assertEqual(model.ref_latents, [])
                self.assertEqual(dynamic.ref_latents, [])
                self.assertIsNone(dynamic.moss_reference_method)
                self.assertIsNone(dynamic.moss_ref_kv)
                self.assertFalse(dynamic.is_referencing)
                model.store_reference(object())
                self.assertIsNone(model.ini_latent)
                dynamic.ref_latents.append(object())
                dynamic.last_extra_generation_params['inner'] = 'metadata'
                model.ref_latents.append(object())
                if fail:
                    raise RuntimeError('inner failure')
        if fail:
            with self.assertRaisesRegex(RuntimeError, 'inner failure'):
                run()
        else:
            run()
        for name, value in original.items():
            self.assertIs(getattr(dynamic, name), value)
        self.assertEqual(len(dynamic.ref_latents), 1)
        self.assertEqual(dynamic.last_extra_generation_params, {'outer': 'metadata'})
        self.assertIs(model.ini_latent, ini)
        self.assertIs(model.ref_latents, refs)
        self.assertEqual(len(refs), 1)
        self.assertIs(model.forge_objects, weights)
        self.assertNotIn('store_reference', vars(model))
        self.assertIs(outer.c, c)
        self.assertIs(outer.uc, uc)
        outer.clear_prompt_cache.assert_called_once_with()
        new_ref = object()
        model.store_reference(new_ref)
        self.assertIs(model.ini_latent, new_ref)

    def test_krea(self):
        self.run_isolation(Krea)

    def test_moss(self):
        self.run_isolation(Moss)

    def test_exception_restores(self):
        self.run_isolation(Krea, fail=True)

    def test_disabled(self):
        model, outer, inner, dynamic = self.fixture()
        original = model.ini_latent
        with isolate_inner_references(outer, inner, enabled=False, dynamic=dynamic):
            self.assertIs(model.ini_latent, original)
        outer.clear_prompt_cache.assert_not_called()

    def test_checkpoint_override_skips(self):
        model, outer, inner, dynamic = self.fixture()
        inner.override_settings['sd_model_checkpoint'] = 'other'
        original = model.ini_latent
        with isolate_inner_references(outer, inner, dynamic=dynamic):
            self.assertIs(model.ini_latent, original)
        outer.clear_prompt_cache.assert_not_called()

    def test_unsupported_skips(self):
        model, outer, inner, dynamic = self.fixture(Engine)
        original = model.ini_latent
        with isolate_inner_references(outer, inner, dynamic=dynamic):
            self.assertIs(model.ini_latent, original)
        outer.clear_prompt_cache.assert_not_called()

    def test_existing_local_method(self):
        model, outer, inner, dynamic = self.fixture()
        method = Mock()
        model.store_reference = method
        with isolate_inner_references(outer, inner, dynamic=dynamic):
            model.store_reference(object())
        method.assert_not_called()
        self.assertIs(model.store_reference, method)

    def test_unexpected_switch(self):
        model, outer, inner, dynamic = self.fixture()
        original = dynamic.ref_latents
        with isolate_inner_references(outer, inner, dynamic=dynamic):
            inner.sd_model = Moss()
            dynamic.ref_latents = [object()]
            new = dynamic.ref_latents
        self.assertIs(dynamic.ref_latents, new)
        self.assertIsNot(dynamic.ref_latents, original)
        self.assertNotIn('store_reference', vars(model))
        outer.clear_prompt_cache.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
