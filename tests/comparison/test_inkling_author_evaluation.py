"""Matched-input and dispatcher contracts; no Torch/CUDA/model execution."""
from contextlib import ExitStack,redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from loop_spec.comparison import inkling_author_evaluation as evaluation


class EvaluationTests(unittest.TestCase):
    def source(self,path):
        prompts=[];rows=[]
        for domain in ('math','code','text'):
            for i in range(2):
                rid=f'{domain}-{i}';text=f'prompt {rid}'
                prompts.append({'id':rid,'domain':domain,'prompt':text,'calib_split':'eval',
                                'input_sha256':hashlib.sha256(text.encode()).hexdigest()})
                rows.append({'request_id':rid,'prompt_len':2,'token_ids':[7,8]})
        (path/'frozen_development_prompts.json').write_text(json.dumps(prompts))
        for method in ('ar','ours_fine7'):(path/(method+'.json')).write_text(json.dumps({'rows':rows}))

    def test_actual_inputs_reject_hash_changes_and_duplicate_control_requests(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.source(path)
            self.assertEqual(len(evaluation.matched_development_inputs(path)[0]),6)
            prompts=json.loads((path/'frozen_development_prompts.json').read_text());prompts[0]['prompt']='changed'
            (path/'frozen_development_prompts.json').write_text(json.dumps(prompts))
            with self.assertRaisesRegex(ValueError,'hash mismatch'):evaluation.matched_development_inputs(path)
            self.source(path)
            data=json.loads((path/'ar.json').read_text());data['rows'].append(data['rows'][0]);(path/'ar.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Duplicate saved request'):evaluation.matched_development_inputs(path)

    def test_full_cli_saves_all_matched_methods_with_natural_eos_and_actual_requested_depths(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.source(root)
            (root/'config.json').write_text(json.dumps({'eos_token_id':6}))
            output=root/'result.json'
            native=SimpleNamespace(token_ids=[7,8],finish_reason='length')
            llm=SimpleNamespace(get_tokenizer=lambda:object(),generate=lambda *a,**k:[SimpleNamespace(outputs=[native])])
            oracle=SimpleNamespace(llm=llm,runner=object(),device='cpu',config=SimpleNamespace(vocab_size=32))
            calls=[]
            def generate(runner,ids,**kwargs):
                calls.append(kwargs)
                self.assertEqual(ids,[2,3]);self.assertEqual(kwargs['eos_token_id'],6)
                return {'token_ids':[7,8],'formal_speed_eligible':False}
            fake_torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda *a:None))
            fake_vllm=SimpleNamespace(SamplingParams=lambda **k:SimpleNamespace(**k))
            argv=['eval','--model',str(root),'--source-run',str(root),'--upstream-root',str(root),
                  '--output',str(output),'--max-new-tokens','2','--methods','native_ar','incremental_ar','wavefront_d1','wavefront_d2']
            with ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules,{'torch':fake_torch,'vllm':fake_vllm}))
                stack.enter_context(patch('loop_spec.comparison.inkling_baselines.VLLMFullPrefixOracle',return_value=oracle))
                stack.enter_context(patch('loop_spec.comparison.inkling_baselines.verify_sources'))
                for name in ('generate_incremental_ar','generate_incremental_wavefront','generate_incremental_loopspec'):
                    stack.enter_context(patch('loop_spec.comparison.inkling_incremental.'+name,side_effect=generate))
                stack.enter_context(patch('loop_spec.phase1.prompts.format_prompt_for_inkling',return_value=[2,3]))
                stack.enter_context(patch.object(sys,'argv',argv));stack.enter_context(redirect_stdout(io.StringIO()))
                evaluation.main()
            result=json.loads(output.read_text())
            self.assertEqual(len(result['requests']),6)
            self.assertEqual(len(calls),18)
            self.assertEqual(sum(c.get('draft_depth')==1 for c in calls),6)
            self.assertEqual(sum(c.get('draft_depth')==2 for c in calls),6)
            self.assertFalse(result['formal_speed_eligible'])
            self.assertTrue(all(v['exact_vs_native_ar']==6 for v in result['summary'].values()))
            self.assertTrue(all(len(r['outputs'])==4 for r in result['requests']))


if __name__=='__main__':unittest.main()
