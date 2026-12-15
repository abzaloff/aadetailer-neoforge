import contextlib
import io
from types import SimpleNamespace
from aaaaaa.ad_diagnostics import diagnostic_enabled
from aaaaaa.ad_timing import profile_inner

def test_old_debug_preference_does_not_enable_new_debug():
    assert not diagnostic_enabled(SimpleNamespace(data={'ad_extended_diagnostics': True}))
    assert diagnostic_enabled(SimpleNamespace(data={'ad_debug_logging': True}))

def test_normal_timing_does_not_log_prompt_or_detailed_phases():
    model = type('MOSSImage', (), {})()
    job = SimpleNamespace(sd_model=model, setup_prompts=lambda:None,
                          get_conds_with_caching=lambda *a:42,
                          setup_conds=lambda:None, sample=lambda:None)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), profile_inner(job):
        job.setup_prompts(); job.get_conds_with_caching(None, ['private prompt']); job.setup_conds(); job.sample()
    output = out.getvalue()
    assert 'private prompt' not in output
    assert 'prompt setup' not in output
    assert 'conditioning total' in output
    assert 'sample (incl. sampler preparation)' in output
    assert 'process_images total' in output
