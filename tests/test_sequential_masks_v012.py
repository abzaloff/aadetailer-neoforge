import ast
import importlib.util
import unittest
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sequential_masks_v012', ROOT/'aaaaaa/ad_sequential_masks.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class SequentialMaskTests(unittest.TestCase):
    def setUp(self):
        self.size = (720, 1280)
        self.mask = Image.new('L', self.size)
        ImageDraw.Draw(self.mask).rectangle((359, 183, 500, 405), fill=255)
        self.original = self.mask.tobytes()

    def align(self, size, **kwargs):
        options = dict(detection_size=self.size, previous_pass=True, only_masked=False, resize_mode=0)
        options.update(kwargs)
        return mod.align_sequential_mask(self.mask, Image.new('RGB', size), **options)

    def test_nonuniform_second_pass_regression(self):
        size = (1280, 720)
        old_scales = tuple(y/x for y,x in zip(size, self.mask.size))
        self.assertNotEqual(*old_scales)
        mapped = self.align(size)
        self.assertEqual(mapped.size, size)
        scales = tuple(y/x for y,x in zip(size, mapped.size))
        self.assertEqual(scales, (1., 1.))
        self.assertEqual(scales[0] % .25, 0.)
        expected = tuple(round(v*s) for v,s in zip(self.mask.getbbox(), (1280/720,720/1280,1280/720,720/1280)))
        self.assertTrue(all(abs(x-y)<=1 for x,y in zip(mapped.getbbox(), expected)))

    def test_each_mask_uses_original_coordinates(self):
        a = self.align((1280,720))
        b = self.align((832,1216))
        self.assertEqual(a.size, (1280,720))
        self.assertEqual(b.size, (832,1216))
        self.assertEqual(self.mask.tobytes(), self.original)
        self.assertEqual(set(b.getdata()), {0,255})

    def test_same_size_identity(self):
        self.assertIs(self.align(self.size), self.mask)

    def test_only_masked_unchanged(self):
        self.assertIs(self.align((1280,720), only_masked=True), self.mask)

    def test_first_pass_unchanged(self):
        self.assertIs(self.align((1280,720), previous_pass=False), self.mask)

    def test_other_resize_mode_unchanged(self):
        self.assertIs(self.align((1280,720), resize_mode=1), self.mask)

    def test_unexpected_detection_size_unchanged(self):
        self.assertIs(self.align((1280,720), detection_size=(640,640)), self.mask)

    def test_real_loop_wiring_and_original_resolution_input(self):
        tree = ast.parse((ROOT/'scripts/!adetailer.py').read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_postprocess_image_inner')
        call = next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id == 'align_sequential_mask')
        self.assertEqual(ast.unparse(call.args[0]), 'masks[j]')
        self.assertEqual(ast.unparse(call.args[1]), 'p2.init_images[0]')
        self.assertEqual(ast.unparse(next(k.value for k in call.keywords if k.arg=='previous_pass')), 'processed is not None')
        size_call = next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='get_inpaint_size_for_mask')
        self.assertEqual(ast.unparse(size_call.args[0]), 'masks[j]')

    def test_actual_loop_two_faces_with_resize(self):
        """Execute the actual patched loop with a stand-in for native Forge.

        Simulates its size assertion and full-canvas resizing; verifies the
        second mask and the first pass's image both arrive in the next pass.
        """
        import re
        from contextlib import nullcontext
        from copy import copy
        from types import SimpleNamespace as NS
        tree = ast.parse((ROOT/'scripts/!adetailer.py').read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_postprocess_image_inner')
        source = ast.Module(body=[fn], type_ignores=[])
        first = Image.new('L', self.size)
        ImageDraw.Draw(first).rectangle((167,156,327,376), fill=255)
        masks = [first, self.mask]
        pp = NS(image=Image.new('RGB', self.size))
        pred = NS(preview=pp.image.copy(), masks=masks)
        seen = []
        requested = []
        def native(job):
            img = job.init_images[0]
            assert img.size == job.image_mask.size, 'Only uniform Scaling is supported'
            seen.append((img.size, job.image_mask.getbbox(), job.width, job.height, job.seed, img.getpixel((0,0))))
            output = img.resize((job.width,job.height))
            output.putpixel((0,0),(len(seen),0,0))
            return NS(images=[output])
        def resolution(mask, args, **kw):
            requested.append(mask)
            return (1280,720)
        i2i = NS(init_images=[pp.image], override_settings={}, inpaint_full_res=False, resize_mode=0,
                 width=1280,height=720,sd_model=object(),steps=8,denoising_strength=.4,cfg_scale=1,
                 prompt='face',close=lambda:None)
        s = NS(get_i2i_p=lambda *a:i2i,get_prompt=lambda *a:(['face'],['']),
               get_ad_model=lambda *a:None,ultralytics_device='cpu',pred_preprocessing=lambda *a:masks,
               save_image=lambda *a,**kw:None,get_seed=lambda p:(100,200),
               i2i_prompts_replace=lambda *a:None,get_inpaint_size_for_mask=resolution,
               get_each_tab_seed=lambda seed,j:seed+j,compare_prompt=lambda *a,**kw:None)
        p = NS(width=128,height=128,extra_generation_params={})
        args = NS(is_mediapipe=lambda:False,ad_model='face',ad_confidence=.3,ad_model_classes='',
                  ad_use_autotag=False,ad_use_inpaint_width_height=True,ad_color_matching=False)
        state = NS(interrupted=False,skipped=False,job_count=0,assign_current_image=lambda img:None)
        env = dict(PPImage=object,ADetailerArgs=object,state=state,shared=NS(state=state),get_i=lambda p:0,
                   timed=lambda *a:nullcontext(),ordinal=str,suffix=lambda *a:'',copy=copy,re=re,
                   disable_safe_unpickle=lambda:nullcontext(),ultralytics_predict=lambda *a,**kw:pred,
                   diagnostic_enabled=lambda *a:False,opts=NS(data={}),
                   ensure_pil_image=lambda img,mode:img.convert(mode),align_sequential_mask=mod.align_sequential_mask,
                   align_inpaint_size=lambda size,*a,**kw:size,diagnostic_inner=lambda *a:nullcontext(),
                   suspend_anima_reference=lambda *a,**kw:nullcontext(False),
                   isolate_inner_references=lambda *a,**kw:nullcontext(None),timing_log=lambda *a:None,
                   reuse_text_conditioning=lambda *a,**kw:nullcontext(),prepare_separate_checkpoint=lambda *a:nullcontext(),
                   profile_inner=lambda *a,**kw:nullcontext(),color_matching=lambda *a,**kw:nullcontext(),
                   process_images=native,NansException=RuntimeError)
        exec(compile(source,'<actual ADetailer loop>','exec'),env)
        self.assertTrue(env['_postprocess_image_inner'](s,p,pp,args))
        self.assertEqual(len(seen),2)
        self.assertEqual(seen[0][:5],(self.size,first.getbbox(),1280,720,100))
        self.assertEqual(seen[1][:5],((1280,720),self.align((1280,720)).getbbox(),1280,720,101))
        self.assertEqual(seen[1][5],(1,0,0))
        self.assertEqual(requested,masks)
        self.assertEqual(pp.image.size,(1280,720))
        self.assertEqual(pp.image.getpixel((0,0)),(2,0,0))
