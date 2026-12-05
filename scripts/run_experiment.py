#!/usr/bin/env python3
"""Sequential, paired GPU experiment. Run in the isolated remote project directory."""
import argparse
import asyncio
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.workload import azure, synthetic, save, digest
from bench.replay import replay


def gpu_state(gpu):
    return subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader'], text=True).strip()


def wait_ready(proc, url, timeout=240):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited {proc.returncode}; inspect server log')
        try:
            with urllib.request.urlopen(url+'/health', timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise TimeoutError('server startup timeout')


def main():
    def stop(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--resume',action='store_true',help='skip complete paired arms with matching manifests')
    parser.add_argument('--phase',choices=['train','test'],required=True)
    parser.add_argument('--azure',type=Path,required=True)
    parser.add_argument('--result-dir',type=Path,default=ROOT/'work/results')
    args=parser.parse_args()
    c=json.loads((ROOT/'configs/experiment.json').read_text())
    model_path=ROOT/'models'/c['model_revision']
    if not (model_path/'snapshot-sha256.json').exists():
        raise RuntimeError('run scripts/fetch_model.py first')
    args.result_dir.mkdir(parents=True,exist_ok=True)
    lock=open(ROOT/f'gpu-{args.gpu}.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=gpu_state(args.gpu)
    memory=int(state.split(',')[1].strip().split()[0])
    if memory>100:
        raise RuntimeError(f'GPU {args.gpu} busy: {state}')
    # Manifests are generated once per split and shared byte-for-byte by all arms.
    manifests={name:synthetic(name,args.phase,**dict(count=c['synthetic']['count'],seed=c['seed'],interval=c['synthetic']['interval_s'],output_tokens=c['synthetic']['output_tokens'])) for name in ['steady','bursty','long-prefill']}
    az=c['azure']
    manifests['azure']=azure(args.azure,args.phase,az[args.phase+'_start_row'],az['count'],c['seed'],az['max_input'],az['max_output'],az['time_scale'])
    for name,value in manifests.items():
        save(args.result_dir/f'{args.phase}-{name}-manifest.json',value)
    if args.phase=='train':
        arms=[('native-default','default',0),('chunked-default','default',0)]+[(f'static-{cap}','static',cap) for cap in c['static_candidates']]+[('adaptive','adaptive',0)]
        repeats=1
    else:
        selection=json.loads((args.result_dir/'selection.json').read_text())
        cap=selection['static_tokens']
        arms=[('native-default','default',0),('chunked-default','default',0),(f'static-{cap}','static',cap),('adaptive','adaptive',0),('adaptive-no-aging','adaptive',0)]
        repeats=c['test_repetitions']
    import vllm, torch
    installed=Path(vllm.__file__).parent
    provenance=dict(config=c,gpu=args.gpu,initial_gpu_state=state,vllm=vllm.__version__,torch=torch.__version__,torch_cuda=torch.version.cuda,scheduler_sha256=hashlib.sha256((installed/'core/scheduler.py').read_bytes()).hexdigest(),policy_sha256=hashlib.sha256((installed/'core/prefill_policy.py').read_bytes()).hexdigest())
    hardware=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip().split(',')
    provenance['hardware']=dict(name=hardware[0].strip(),memory_total_mib=int(hardware[1].strip().split()[0]),driver_version=hardware[2].strip())
    provenance['nvidia_smi']=subprocess.check_output(['nvidia-smi'],text=True)
    provenance['model_sha256']=json.loads((model_path/'snapshot-sha256.json').read_text())
    provenance['pip_freeze']=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    runtime_path=args.result_dir/f'{args.phase}-runtime.json'
    if args.resume and runtime_path.exists():
        previous=json.loads(runtime_path.read_text())
        for field in ['config','gpu','vllm','torch','torch_cuda','scheduler_sha256','policy_sha256','model_sha256']:
            if previous[field]!=provenance[field]:
                raise RuntimeError(f'cannot resume changed runtime: {field}')
    else:
        save(runtime_path,provenance)
    url=f'http://127.0.0.1:{c["port"]}'
    for repeat in range(repeats):
        # Reverse second repetition to expose order/thermal effects.
        order=arms if repeat%2==0 else list(reversed(arms))
        for label,mode,cap in order:
            state=gpu_state(args.gpu)
            if int(state.split(',')[1].strip().split()[0])>100:
                raise RuntimeError(f'GPU became busy before {label}: {state}')
            env=os.environ.copy()
            headers=ROOT/'runtime-headers/usr/include'
            env['CPATH']=str(headers/'python3.10')+':'+str(headers)+':'+env.get('CPATH','')
            env['TRITON_CACHE_DIR']=str(ROOT/'cache/triton')
            env['TORCHINDUCTOR_CACHE_DIR']=str(ROOT/'cache/torchinductor')
            env.update(CUDA_VISIBLE_DEVICES=str(args.gpu),VLLM_USE_V1='0',VLLM_ATTENTION_BACKEND='XFORMERS',VLLM_NEW_PREFILL_MODE=mode,VLLM_NEW_PREFILL_STATIC_TOKENS=str(cap or 256),VLLM_NEW_PREFILL_MAX_TOKENS=str(c['adaptive']['max_tokens']),VLLM_NEW_PREFILL_MIN_TOKENS=str(c['adaptive']['min_tokens']),VLLM_NEW_PREFILL_TOKENS_PER_DECODE=str(c['adaptive']['tokens_per_decode']),VLLM_NEW_PREFILL_MAX_WAIT_MS=str(0 if label=='adaptive-no-aging' else c['adaptive']['max_wait_ms']),HF_HOME=str(ROOT/'cache/huggingface'),VLLM_CACHE_ROOT=str(ROOT/'cache/vllm'),VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1')
            command=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',str(model_path),'--served-model-name',c['model'],'--dtype',c['dtype'],'--max-model-len',str(c['max_model_len']),'--max-num-batched-tokens',str(c['max_num_batched_tokens']),'--max-num-seqs',str(c['max_num_seqs']),'--gpu-memory-utilization',str(c['gpu_memory_utilization']),'--host','127.0.0.1','--port',str(c['port']),'--seed','0','--enforce-eager','--disable-log-requests']
            if label!='native-default':
                command+=['--enable-chunked-prefill']
            tag=f'{args.phase}-{label}-r{repeat}'
            if args.resume:
                complete=True
                for name,manifest in manifests.items():
                    path=args.result_dir/f'{tag}-{name}.json'
                    try:
                        prior=json.loads(path.read_text())
                        complete=complete and prior['manifest_sha256']==digest(manifest)
                    except (OSError,ValueError,KeyError):
                        complete=False
                if complete:
                    print(f'SKIP complete {tag}',flush=True)
                    continue
            with open(args.result_dir/f'{tag}-server.log','w') as log:
                proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
                try:
                    wait_ready(proc,url)
                    warm=synthetic('steady','train',count=4,interval=.01,output_tokens=16)
                    result=asyncio.run(replay(warm,ROOT/'upstream',url+'/v1/completions',c['model']))
                    if result['summary']['overall']['failures']:
                        raise RuntimeError(f'warmup failed: {result["requests"]}')
                    time.sleep(.5)
                    for name,manifest in manifests.items():
                        print(f'RUN {tag} {name}',flush=True)
                        result=asyncio.run(replay(manifest,ROOT/'upstream',url+'/v1/completions',c['model']))
                        result['experiment']=dict(arm=label,repeat=repeat,command=command,gpu_after=gpu_state(args.gpu),compute_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True))
                        save(args.result_dir/f'{tag}-{name}.json',result)
                        print(json.dumps(result['summary']['overall']),flush=True)
                        time.sleep(.5)
                    if label=='native-default' and repeat==0:
                        smoke=[sys.executable,str(ROOT/'upstream/benchmarks/benchmark_serving.py'),'--backend','vllm','--model',str(model_path),'--served-model-name',c['model'],'--dataset-name','random','--random-input-len','128','--random-output-len','32','--num-prompts','8','--request-rate','4','--host','127.0.0.1','--port',str(c['port']),'--ignore-eos','--save-result','--result-dir',str(args.result_dir),'--result-filename',f'{args.phase}-upstream-smoke.json']
                        with open(args.result_dir/f'{args.phase}-upstream-smoke.log','w') as smoke_log:
                            subprocess.run(smoke,env=env,cwd=ROOT,stdout=smoke_log,stderr=subprocess.STDOUT,check=True,timeout=120)
                finally:
                    os.killpg(proc.pid,signal.SIGTERM) if proc.poll() is None else None
                    try: proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    time.sleep(2)
    if args.phase=='train':
        scores=[]
        for cap in c['static_candidates']:
            runs=[json.loads(p.read_text()) for p in args.result_dir.glob(f'train-static-{cap}-r0-*.json')]
            scores.append((sum(r['summary']['overall']['fulfilled'] for r in runs),-sum(r['summary']['overall']['p95_ttft_ms'] or float('inf') for r in runs),cap))
        selected=max(scores)[2]
        save(args.result_dir/'selection.json',dict(static_tokens=selected,criterion=c['selection'],scores=scores,adaptive=c['adaptive']))

if __name__=='__main__':
    main()
