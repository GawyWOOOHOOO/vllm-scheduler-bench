#!/usr/bin/env python3
"""Execute one frozen second-model validation; leave the original release intact."""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
import fcntl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.workload import digest, save, validate
from bench.replay import replay
from bench.metrics import summarize
from scripts.run_experiment import gpu_state, wait_ready
from scripts.summarize_results import aggregate, sanitized_runtime

PROTOCOL = ROOT/'configs/validation-v1.json'


def read_protocol():
    p=json.loads(PROTOCOL.read_text())
    manifests={}
    for name,spec in p['workloads'].items():
        m=json.loads((ROOT/spec['path']).read_text())
        validate(m)
        if digest(m)!=spec['sha256'] or m['objectives']!=p['objectives']:
            raise ValueError('frozen workload checksum or objectives changed')
        if len(m['requests'])!=spec['requests']:
            raise ValueError('frozen request count changed')
        if any(r['input_tokens']+r['output_tokens']>p['max_model_len'] for r in m['requests']):
            raise ValueError('request exceeds context')
        manifests[name]=m
    if p['static_tokens']!=512 or p['arms']!=['chunked-default','static-512']:
        raise ValueError('validation must use fixed stock and 512-token arms')
    return p,manifests


def fetch(p):
    target=ROOT/'models'/p['model_revision']
    target.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name in p['model_files']:
        path=target/name
        if not path.exists():
            print('Downloading',name,flush=True)
            url=f'https://huggingface.co/{p["model"]}/resolve/{p["model_revision"]}/{name}'
            temp=path.with_suffix(path.suffix+'.part')
            with urllib.request.urlopen(url,timeout=180) as response,temp.open('wb') as out:
                while chunk:=response.read(4*1024*1024):out.write(chunk)
            temp.rename(path)
        h=hashlib.sha256()
        with path.open('rb') as inp:
            while chunk:=inp.read(4*1024*1024):h.update(chunk)
        hashes[name]=h.hexdigest()
    config=json.loads((target/'config.json').read_text())
    if config['architectures']!=[p['architecture']] or config['vocab_size']<=10000:
        raise ValueError('model architecture or vocabulary differs from protocol')
    save(target/'snapshot-sha256.json',hashes)
    return target


def run(p,manifests,result_dir,gpu):
    if result_dir.exists():
        raise ValueError('result directory already exists; preserve evidence and use a new directory')
    model=ROOT/'models'/p['model_revision']
    if not (model/'snapshot-sha256.json').exists():raise ValueError('fetch model first')
    lock=open(ROOT/f'gpu-{gpu}.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    initial=gpu_state(gpu)
    if int(initial.split(',')[1].strip().split()[0])>100:raise RuntimeError('selected GPU is busy')
    import torch,vllm
    installed=Path(vllm.__file__).parent
    hardware=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip().split(',')
    runtime=dict(gpu=gpu,initial_gpu_state=initial,python=sys.version.split()[0],vllm=vllm.__version__,torch=torch.__version__,torch_cuda=torch.version.cuda,hardware=dict(name=hardware[0].strip(),memory_total_mib=int(hardware[1].strip().split()[0]),driver_version=hardware[2].strip()),model_sha256=json.loads((model/'snapshot-sha256.json').read_text()),scheduler_sha256=hashlib.sha256((installed/'core/scheduler.py').read_bytes()).hexdigest(),policy_sha256=hashlib.sha256((installed/'core/prefill_policy.py').read_bytes()).hexdigest(),protocol=p,protocol_sha256=digest(p))
    result_dir.mkdir(parents=True)
    save(result_dir/'runtime.json',runtime)
    base=f'http://127.0.0.1:{p["port"]}'
    def stop(signum,frame):raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    for step in p['run_order']:
        arm,repeat=step['arm'],step['repeat']
        if int(gpu_state(gpu).split(',')[1].strip().split()[0])>100:raise RuntimeError('GPU became busy')
        env=os.environ.copy()
        headers=ROOT/'runtime-headers/usr/include'
        env.update(CUDA_VISIBLE_DEVICES=str(gpu),VLLM_USE_V1='0',VLLM_ATTENTION_BACKEND='XFORMERS',VLLM_NEW_PREFILL_MODE='static' if arm=='static-512' else 'default',VLLM_NEW_PREFILL_STATIC_TOKENS='512',HF_HOME=str(ROOT/'cache/huggingface'),VLLM_CACHE_ROOT=str(ROOT/'cache/vllm'),TRITON_CACHE_DIR=str(ROOT/'cache/triton'),TORCHINDUCTOR_CACHE_DIR=str(ROOT/'cache/torchinductor'),CPATH=f'{headers}/python3.10:{headers}:'+env.get('CPATH',''),VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1')
        command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',str(model),'--served-model-name',p['model'],'--dtype','half','--max-model-len',str(p['max_model_len']),'--max-num-batched-tokens',str(p['max_num_batched_tokens']),'--max-num-seqs',str(p['max_num_seqs']),'--gpu-memory-utilization',str(p['gpu_memory_utilization']),'--host','127.0.0.1','--port',str(p['port']),'--seed','0','--enforce-eager','--disable-log-requests','--enable-chunked-prefill']
        tag=f'{arm}-r{repeat}'
        with (result_dir/f'{tag}-server.log').open('w') as log:
            proc=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                wait_ready(proc,base)
                for name in step['workloads']:
                    warm=asyncio.run(replay(manifests[name],ROOT/'upstream',base+'/v1/completions',p['model']))
                    save(result_dir/f'{tag}-{name}-warmup.json',warm)
                    if warm['summary']['overall']['failures']:raise RuntimeError('full-workload warmup failed')
                    time.sleep(.5)
                for name in step['workloads']:
                    print('RUN',tag,name,flush=True)
                    result=asyncio.run(replay(manifests[name],ROOT/'upstream',base+'/v1/completions',p['model']))
                    result['experiment']=dict(arm=arm,repeat=repeat,protocol_sha256=digest(p),gpu_after=gpu_state(gpu),compute_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True),command=command)
                    save(result_dir/f'{tag}-{name}.json',result)
                    print(json.dumps(result['summary']['overall']),flush=True)
                    time.sleep(.5)
            finally:
                if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                time.sleep(2)


def report(p,manifests,result_dir,output):
    runtime=json.loads((result_dir/'runtime.json').read_text())
    if runtime['protocol']!=p or runtime['protocol_sha256']!=digest(p):raise ValueError('runtime protocol mismatch')
    indexed={};raw_hashes={};backends=set();process_counts=[]
    uuid=runtime['initial_gpu_state'].split(',')[0]
    for step in p['run_order']:
        for name in step['workloads']:
            path=result_dir/f'{step["arm"]}-r{step["repeat"]}-{name}.json'
            r=json.loads(path.read_text());x=r['experiment']
            if x['arm']!=step['arm'] or x['repeat']!=step['repeat'] or x['protocol_sha256']!=digest(p):raise ValueError('run labels mismatch')
            if r['manifest']!=manifests[name] or r['manifest_sha256']!=digest(manifests[name]):raise ValueError('unpaired manifest')
            if r['model']!=p['model'] or [q['id'] for q in r['requests']]!=[q['id'] for q in manifests[name]['requests']]:raise ValueError('model or outcomes mismatch')
            if not math.isfinite(r['elapsed_s']) or r['elapsed_s']<=0:raise ValueError('invalid elapsed time')
            if x['gpu_after'].split(',')[0]!=uuid:raise ValueError('selected GPU changed')
            for q,target in zip(r['requests'],manifests[name]['requests']):
                if q['cohort']!=target['cohort']:raise ValueError('cohort mismatch')
                if not math.isfinite(q['ttft_s']) or q['ttft_s']<0 or any(not math.isfinite(t) or t<0 for t in q['itl_s']):raise ValueError('invalid timing')
                if q['success'] and q['output_tokens']!=target['output_tokens']:raise ValueError('wrong budget marked successful')
            r['summary']=summarize(r)
            indexed[(name,step['arm'],step['repeat'])]=r
            backends.add(r['upstream_backend_sha256'])
            raw_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
            process_counts.append(sum(line.startswith(uuid+',') for line in x['compute_processes'].splitlines()))
    if len(indexed)!=8 or len(backends)!=1 or None in backends:raise ValueError('incomplete matrix or changed backend')
    raw_hashes['runtime.json']=hashlib.sha256((result_dir/'runtime.json').read_bytes()).hexdigest()
    cases={name:{arm:{cohort:aggregate([indexed[(name,arm,i)] for i in range(2)],cohort) for cohort in ['overall','short','long']} for arm in p['arms']} for name in manifests}
    repeats=[dict(workload=name,arm=arm,repeat=i,**r['summary']['overall']) for (name,arm,i),r in sorted(indexed.items())]
    public=dict(schema=1,protocol=p,protocol_sha256=digest(p),runtime=sanitized_runtime(runtime),python=runtime['python'],backend_sha256=next(iter(backends)),raw_files_sha256=raw_hashes,scenarios=cases,individual_runs=repeats,selected_gpu_process_count_per_snapshot=process_counts)
    def fmt(value):return 'n/a' if value is None else f'{value:.2f}'
    lines=['# Second-model validation','',f"Model: `{p['model']}` revision `{p['model_revision']}`; {p['architecture']}, FP16. Protocol frozen before measurement; no test tuning. Prior release unchanged.",'','Each cell averages two per-run p95s or rates. Targets: TTFT ≤ 1000 ms and every observed stream ITL ≤ 100 ms. Errors and wrong output budgets remain in the fulfillment denominator. ITL is upstream SSE-event spacing.','', '| Workload | Arm | Requests | Fulfilled | Errors | Mean p95 TTFT ms | Mean p95 ITL ms | Output tok/s |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name,arms in cases.items():
        for arm,groups in arms.items():
            g=groups['overall'];lines.append(f"| {name} | {arm} | {g['requests']} | {g['fulfilled']} ({100*g['fulfilled_fraction']:.1f}%) | {g['failures']} ({100*g['failures']/g['requests']:.1f}%) | {fmt(g['mean_run_p95_ttft_ms'])} | {fmt(g['mean_run_p95_itl_ms'])} | {fmt(g['mean_output_tokens_per_s'])} |")
    lines+=['','Counts, short/long cohort outcomes, individual repeats, model/runtime hashes and sampled contention checks are in [validation-results.json](validation-results.json). Warmup traffic is excluded. Full workload warmups ran for each arm before its measured cases. Two repetitions on one shared host are exploratory; no statistical significance or production generalization is claimed. Prompts are synthetic token IDs; this does not measure answer quality.','', 'Reproduce from a configured GPU project directory:','', '```bash','venv/bin/python scripts/run_validation.py fetch','venv/bin/python scripts/run_validation.py run --gpu 0','venv/bin/python scripts/run_validation.py report','```']
    output.mkdir(parents=True,exist_ok=True)
    save(output/'validation-results.json',public)
    (output/'validation-report.md').write_text('\n'.join(lines)+'\n')
    return public


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['fetch','run','report']);parser.add_argument('--gpu',type=int,default=0);parser.add_argument('--results',type=Path,default=ROOT/'work/validation-v1');parser.add_argument('--output',type=Path,default=ROOT/'docs/validation-v1');args=parser.parse_args()
    p,manifests=read_protocol()
    if args.action=='fetch':fetch(p)
    elif args.action=='run':run(p,manifests,args.results,args.gpu)
    else:report(p,manifests,args.results,args.output)

if __name__=='__main__':main()
