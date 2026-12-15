import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image, ImageDraw

from aaaaaa.ad_color_matching import color_matching, match_boundary, _geometry

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ad_v010_args_test', ROOT / 'adetailer/args.py')
argmod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = argmod
spec.loader.exec_module(argmod)


class Runner:
    def postprocess_image(self, p, pp):
        self.calls.append(p)
        return 'original'


class ColorMatchingTests(unittest.TestCase):
    def setUp(self):
        self.source = Image.new('RGB', (160, 160), (172, 128, 105))
        self.generated = Image.new('RGB', (160, 160), (156, 142, 128))
        self.mask = Image.new('L', self.source.size)
        ImageDraw.Draw(self.mask).rectangle((25, 25, 134, 134), fill=255)
        self.opts = NS(overlay_inpaint=True)
        self.runner = Runner()
        self.runner.calls = []
        self.job = NS(scripts=self.runner, init_images=[self.source], image_mask=self.mask,
                      overlay_images=[self.source], paste_to=None, mask_blur=4)

    def test_boundary_improves_colour_agreement(self):
        out, offset = match_boundary(self.source, self.generated, self.mask)
        self.assertIsNotNone(offset)
        source = np.asarray(self.source, dtype=float)
        before = np.asarray(self.generated, dtype=float)
        after = np.asarray(out, dtype=float)
        ring = (slice(25, 30), slice(40, 120))
        self.assertLess(np.abs(after[ring]-source[ring]).mean(), .3*np.abs(before[ring]-source[ring]).mean())
        self.assertLess(np.abs(after[80,80]-before[80,80]).mean(), .3*np.abs(after[27,80]-before[27,80]).mean())
        np.testing.assert_array_equal(after[0:10], before[0:10])

    def test_preserves_central_intentional_colour(self):
        ImageDraw.Draw(self.generated).rectangle((65, 75, 95, 85), fill=(195, 25, 50))
        out, offset = match_boundary(self.source, self.generated, self.mask)
        self.assertIsNotNone(offset)
        self.assertLess(np.abs(np.asarray(out,dtype=float)[80,80]-np.array([195,25,50])).max(), 8)

    def test_no_change_when_same_colours_or_invalid_mask(self):
        for mask in (Image.new('L', self.source.size), Image.new('L',self.source.size,255), Image.new('L',(2,2))):
            out, offset = match_boundary(self.source, self.generated, mask)
            self.assertIs(out,self.generated)
            self.assertIsNone(offset)
        out, offset = match_boundary(self.source,self.source,self.mask)
        self.assertIs(out,self.source)
        self.assertIsNone(offset)

    def test_correction_is_bounded(self):
        out, offset = match_boundary(self.source,Image.new('RGB',self.source.size,(50,80,170)),self.mask)
        self.assertIsNotNone(offset)
        self.assertLessEqual(abs(offset[0]),15)
        self.assertLessEqual(max(abs(offset[1]),abs(offset[2])),12)
        self.assertEqual(out.size,self.source.size)

    def test_scope_and_order(self):
        pp=NS(image=self.generated)
        with color_matching(self.job,self.opts,enabled=True):
            self.assertIsNot(self.job.scripts,self.runner)
            self.assertEqual(self.job.scripts.postprocess_image(self.job,pp),'original')
            self.assertEqual(self.runner.calls,[self.job])
            self.assertIsNot(pp.image,self.generated)
        self.assertIs(self.job.scripts,self.runner)
        self.assertNotIn('postprocess_image',vars(self.runner))
        self.assertIs(self.job.image_mask,self.mask)
        self.assertIs(self.job.init_images[0],self.source)

    def test_off_is_exact_noop(self):
        pp=NS(image=self.generated)
        with color_matching(self.job,self.opts):
            self.assertIs(self.job.scripts,self.runner)
            self.job.scripts.postprocess_image(self.job,pp)
        self.assertIs(pp.image,self.generated)

    def test_scope_restored_on_error(self):
        with self.assertRaisesRegex(RuntimeError,'generation failed'):
            with color_matching(self.job,self.opts,enabled=True):
                raise RuntimeError('generation failed')
        self.assertIs(self.job.scripts,self.runner)

    def test_crop_and_resize_geometry(self):
        self.job.paste_to=(20,20,120,120)
        raw=Image.new('RGB',(240,240),(156,142,128))
        pp=NS(image=raw)
        with color_matching(self.job,self.opts,enabled=True):
            self.job.scripts.postprocess_image(self.job,pp)
        self.assertEqual(pp.image.size,raw.size)
        self.assertIsNot(pp.image,raw)
        self.assertEqual(self.job.paste_to,(20,20,120,120))

    def test_ambiguous_geometry_and_disabled_overlay_skip(self):
        raw=Image.new('RGB',(100,160))
        self.assertIsNone(_geometry(self.source,self.mask,raw,self.job))
        self.job.paste_to=(0,0,500,500)
        self.assertIsNone(_geometry(self.source,self.mask,self.generated,self.job))
        self.opts.overlay_inpaint=False
        with color_matching(self.job,self.opts,enabled=True):
            self.assertIs(self.job.scripts,self.runner)

    def test_metadata_and_default(self):
        args=argmod.ADetailerArgs(ad_model='face.pt')
        self.assertFalse(args.ad_color_matching)
        self.assertNotIn('ADetailer color matching',args.extra_params())
        args=argmod.ADetailerArgs(ad_model='face.pt',ad_color_matching=True)
        self.assertTrue(args.extra_params(' 2nd')['ADetailer color matching 2nd'])
        self.assertIn('ad_color_matching',argmod.ALL_ARGS.attrs)

    def test_integration_only_inner(self):
        tree=ast.parse((ROOT/'scripts/!adetailer.py').read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_postprocess_image_inner')
        scopes=[n for n in ast.walk(tree) if isinstance(n,ast.With) and any(isinstance(i.context_expr,ast.Call) and getattr(i.context_expr.func,'id','')=='color_matching' for i in n.items)]
        self.assertEqual(len(scopes),1)
        self.assertIn(scopes[0],list(ast.walk(fn)))
        self.assertTrue(any(isinstance(n,ast.Call) and getattr(n.func,'id','')=='process_images' for n in ast.walk(scopes[0])))


if __name__=='__main__':
    unittest.main()
