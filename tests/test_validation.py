import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import run_validation as v
from bench.workload import digest,token_ids,save
from types import SimpleNamespace


def fixture(root, all_fail=False):
    p,manifests=v.read_protocol()
    runtime=dict(protocol=p,protocol_sha256=digest(p),gpu=0,initial_gpu_state='GPU-fixture, 2 MiB, 0 %',python='3.10.12',vllm='0.8.5.post1',torch='2.6.0+cu124',torch_cuda='12.4',scheduler_sha256='a'*64,policy_sha256='b'*64,model_sha256={'model.safetensors':'c'*64},hardware=dict(name='NVIDIA GeForce RTX 2080 Ti',memory_total_mib=11264,driver_version='545.23.08'),hostname='private-host',user_path='/home/private-user')
    save(root/'runtime.json',runtime)
    for step in p['run_order']:
        for name in step['workloads']:
            m=manifests[name]
            rows=[dict(id=r['id'],cohort=r['cohort'],success=not all_fail,output_tokens=r['output_tokens'] if not all_fail else 0,ttft_s=.1,itl_s=[.01]) for r in m['requests']]
            value=dict(model=p['model'],manifest=m,manifest_sha256=digest(m),elapsed_s=8,upstream_backend_sha256='d'*64,requests=rows,experiment=dict(arm=step['arm'],repeat=step['repeat'],protocol_sha256=digest(p),gpu_after='GPU-fixture, 7000 MiB, 50 %',compute_processes='GPU-fixture, 123, /home/private-user/worker, 7000 MiB',command=['/home/private-user/python']))
            save(root/f"{step['arm']}-r{step['repeat']}-{name}.json",value)
    return p,manifests


class ValidationTests(unittest.TestCase):
    def test_frozen_protocol_and_distinct_workloads(self):
        p,manifests=v.read_protocol()
        self.assertEqual(p['static_tokens'],512)
        self.assertEqual(len(p['run_order']),4)
        self.assertEqual([x['arm'] for x in p['run_order']],['chunked-default','static-512','static-512','chunked-default'])
        self.assertEqual(len({digest(m) for m in manifests.values()}),2)
        self.assertEqual(sum(r['cohort']=='long' for r in manifests['interactive-light']['requests']),12)
        self.assertEqual(sum(r['cohort']=='long' for r in manifests['decode-heavy-burst']['requests']),24)
        for m in manifests.values():
            for r in m['requests']:
                self.assertTrue(all(0<=i<49152 for i in token_ids(r)))

    def test_modified_workload_rejected(self):
        p,manifests=v.read_protocol()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=copy.deepcopy(p)
            for name,s in p['workloads'].items():
                s['path']=name+'.json';save(root/s['path'],manifests[name])
            manifests['interactive-light']['requests'][0]['input_tokens']+=1
            save(root/'interactive-light.json',manifests['interactive-light'])
            save(root/'protocol.json',p)
            with patch.object(v,'ROOT',root),patch.object(v,'PROTOCOL',root/'protocol.json'):
                with self.assertRaisesRegex(ValueError,'checksum'):v.read_protocol()

    def test_complete_report_and_private_data_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p,manifests=fixture(root)
            result=v.report(p,manifests,root,root/'output')
            self.assertEqual(len(result['individual_runs']),8)
            self.assertEqual(len(result['raw_files_sha256']),9)
            self.assertEqual(sum(r['requests'] for r in result['individual_runs']),384)
            encoded=json.dumps(result)
            for private in ['private-host','/home/private-user','GPU-fixture','123,']:
                self.assertNotIn(private,encoded)

    def test_all_errors_stay_in_denominator_and_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p,manifests=fixture(root,all_fail=True)
            result=v.report(p,manifests,root,root/'output')
            self.assertEqual(sum(r['failures'] for r in result['individual_runs']),384)
            self.assertEqual(sum(r['fulfilled'] for r in result['individual_runs']),0)
            self.assertIn('n/a',(root/'output/validation-report.md').read_text())

    def test_invalid_run_evidence_refused(self):
        for change in ['timing','cohort','gpu']:
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);p,manifests=fixture(root)
                path=root/'chunked-default-r0-interactive-light.json';r=json.loads(path.read_text())
                if change=='timing':r['requests'][0]['ttft_s']=-1
                elif change=='cohort':r['requests'][0]['cohort']='short'
                else:r['experiment']['gpu_after']='GPU-other, 7000 MiB, 50 %'
                save(path,r)
                with self.assertRaises(ValueError):v.report(p,manifests,root,root/'output')
                self.assertFalse((root/'output').exists())

    def test_report_refuses_missing_run(self):
        p,manifests=v.read_protocol()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            save(root/'runtime.json',dict(protocol=p,protocol_sha256=digest(p),initial_gpu_state='GPU-fixture, 2 MiB, 0 %'))
            with self.assertRaises(FileNotFoundError):v.report(p,manifests,root,root/'output')
            self.assertFalse((root/'output').exists())

if __name__=='__main__':unittest.main()
