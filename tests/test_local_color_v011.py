import importlib.util
import unittest
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('color_matching_v011', ROOT/'aaaaaa/ad_color_matching.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class LocalColorTests(unittest.TestCase):
    def test_opposite_local_shifts_are_corrected_at_both_sides(self):
        src = Image.new('RGB', (160,160), (156,135,118))
        gen = Image.new('RGB', (160,160), (170,143,118))
        ImageDraw.Draw(gen).rectangle((80,0,159,159), fill=(142,127,118))
        mask = Image.new('L', src.size)
        ImageDraw.Draw(mask).rectangle((25,25,134,134), fill=255)
        out, baseline = mod.match_boundary(src,gen,mask)
        self.assertIsNotNone(baseline)
        a,b,c = [np.asarray(i,dtype=float) for i in (src,gen,out)]
        for x in (slice(25,29),slice(131,135)):
            ring=(slice(50,110),x)
            self.assertLess(np.abs(a[ring]-c[ring]).mean(), .45*np.abs(a[ring]-b[ring]).mean())
        np.testing.assert_array_equal(b[:8],c[:8])

    def test_exact_identity_with_no_color_difference(self):
        src = Image.new('RGB', (160,160), (156,135,118))
        mask = Image.new('L', src.size)
        ImageDraw.Draw(mask).rectangle((25,25,134,134),fill=255)
        out, offset = mod.match_boundary(src,src,mask)
        self.assertIs(out,src)
        self.assertIsNone(offset)
