#!/usr/bin/env python3
"""Pristine stock calibration and frozen same-revision prefill-cap load sweeps."""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import engine_metrics
from bench.load_server import Server
from bench.load_sweep import candidate_grid, manifest, select_candidate
from bench.metrics import summarize
from bench.replay import replay
from bench.workload import digest, synthetic
from scripts.apply_patch import apply


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def read_protocol(path):
    config = json.loads(Path(path).read_text())
    if config['upstream_commit'] != '3015d5634e74d59704e2b39bab0dbe2e6f86a38a':
        raise ValueError('causal comparison requires the exact pinned source')
    if config['static_tokens'] != 512 or config['heldout_repeats'] != 3:
        raise ValueError('this frozen protocol requires cap512 and three repeats')
    for phase in ('calibration', 'heldout'):
        for mix in config['mixes']:
            for rate in config['phases'][phase]['rps']:
                manifest(config, phase, mix, rate)
    if len(candidate_grid(config)) != config.get('candidate_count', 6):
        raise ValueError('calibration grid differs from declared equal-family search budget')
    return config


def provenance(config, upstream):
    scheduler = upstream / 'vllm/core/scheduler.py'
    if sha(scheduler) != config['upstream_pristine_scheduler_sha256']:
        raise ValueError('client/upstream source is not the pinned pristine checkout')
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        target = root / 'vllm/core/scheduler.py'
        target.parent.mkdir(parents=True)
        shutil.copyfile(scheduler, target)
        apply(root)
        patched = sha(target)
        policy = sha(root / 'vllm/core/prefill_policy.py')
    if policy != sha(ROOT / 'scheduler_policy/prefill_policy.py'):
        raise ValueError('reviewed patch and standalone policy differ')
    files = ['bench/load_sweep.py', 'bench/load_server.py', 'bench/engine_metrics.py',
             'bench/replay.py', 'bench/metrics.py', 'scripts/run_load_sweep.py',
             'patches/v0.8.5.post1-new-prefill.patch']
    return {'expected_patch_scheduler_sha256': patched, 'policy_sha256': policy,
            'upstream_backend_sha256': sha(upstream / 'benchmarks/backend_request_func.py'),
            'source_sha256': {name: sha(ROOT / name) for name in files}}


def dependencies(python):
    code = '''
import hashlib,importlib.metadata as m,importlib.util,json,sys,torch
from pathlib import Path
root=Path(importlib.util.find_spec('vllm').origin).parent
h=hashlib.sha256()
for p in sorted(root.rglob('*')):
 if not p.is_file() or '__pycache__' in p.parts or p.suffix=='.pyc': continue
 name=p.relative_to(root).as_posix()
 if name in ('core/scheduler.py','core/prefill_policy.py'): continue
 part=hashlib.sha256()
 with p.open('rb') as f:
  while chunk:=f.read(8*1024*1024): part.update(chunk)
 h.update(name.encode()+b'\\0'+part.digest())
print(json.dumps({'python':sys.version.split()[0],'torch':torch.__version__,
 'torch_cuda':torch.version.cuda,'vllm_unmodified_tree_sha256':h.hexdigest(),
 'packages':{d.metadata['Name'].lower():d.version for d in m.distributions()}}))
'''
    value = subprocess.check_output([str(python.absolute()), '-c', code],
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), text=True)
    return json.loads(value)


def model_hashes(path):
    expected = json.loads((path / 'snapshot-sha256.json').read_text())
    actual = {name: sha(path / name) for name in expected}
    if actual != expected:
        raise ValueError('pinned model snapshot file hash mismatch')
    return actual


def prepare(args, config):
    output = args.results.resolve()
    wrapper = {'config': config, 'protocol_sha256': digest(config),
               'provenance': provenance(config, args.upstream)}
    stock, patch = dependencies(args.stock_python), dependencies(args.patch_python)
    if stock != patch:
        raise ValueError('stock/patch dependency environments differ; causal comparison refused')
    wrapper['provenance']['dependencies'] = {'stock': stock, 'patch': patch}
    if args.action in ('select', 'heldout') or args.resume:
        if json.loads((output / 'protocol.json').read_text()) != wrapper:
            raise ValueError('protocol/source provenance changed; preserve the old matrix')
    else:
        output.mkdir(parents=True, exist_ok=False)
        save(output / 'protocol.json', wrapper)
    return output, wrapper, model_hashes(args.model_path)


def resources(server):
    snapshot = server._gpu_snapshot()
    raw = subprocess.check_output(['nvidia-smi', '-i', str(server.gpu),
                                   '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    own = foreign = 0
    for line in raw.splitlines():
        if not line.strip().isdigit():
            continue
        try:
            group = os.getpgid(int(line.strip()))
        except ProcessLookupError:
            continue
        if group == server._pgid:
            own += 1
        else:
            foreign += 1
    if foreign:
        raise RuntimeError('selected GPU has a foreign compute process; owned server will stop')
    return {**snapshot, 'owned_compute_processes': own, 'foreign_compute_processes': foreign}


async def settled_snapshot(url, model, before=None, successful_requests=0, timeout=15):
    deadline = time.monotonic() + timeout
    previous = None
    while True:
        current = await asyncio.to_thread(engine_metrics.scrape, url, model)
        count = current['histograms']['vllm:request_decode_time_seconds']['count']
        drained = all(current['gauges'][name] == 0 for name in
                      ('vllm:num_requests_running', 'vllm:num_requests_waiting'))
        ready = drained and (before is None or count - before['histograms']['vllm:request_decode_time_seconds']['count'] >= successful_requests)
        # Completed clients plus stable finish counters bound the settling wait.
        signature = (current['counters'], current['histograms'])
        if ready and signature == previous:
            return current, True
        if time.monotonic() >= deadline:
            return current, False
        previous = signature
        await asyncio.sleep(.1)


async def measure(config, workload, upstream, server):
    url = server.base_url + '/metrics'
    model = config['served_model_name']
    before, before_settled = await settled_snapshot(url, model)
    stop = asyncio.Event()
    task = asyncio.create_task(engine_metrics.sample(url, stop,
                              interval_s=config['metrics_sampler_interval_s'], expected_model=model))
    await asyncio.sleep(0)
    try:
        result = await replay(workload, upstream, server.base_url + '/v1/completions', model,
                              timeout=config['request_timeout_s'])
    finally:
        stop.set()
        samples = await task
    after, after_settled = await settled_snapshot(url, model, before,
                                   result['summary']['overall']['succeeded'])
    difference = engine_metrics.delta(before, after)
    end = max(result['elapsed_s'], samples[-1]['offset_s'] if samples else 0)
    return result, {'metrics_before': before, 'metrics_after': after,
                    'metrics_delta': difference, 'metrics_samples': samples,
                    'metrics_end_offset_s': end,
                    'gauge_stats': engine_metrics.gauge_stats(samples, end),
                    'metrics_settled': before_settled and after_settled,
                    'sampling_origin': 'own sampler clock, launched immediately before replay; not exact request-clock alignment'}


def engine(args, family):
    value = {'stock': args.stock_python, 'patch': args.patch_python, 'newer': args.newer_python}[family]
    if value is None:
        raise ValueError('requested engine environment is unavailable')
    return value.absolute()


def verify_runtime(runtime, wrapper, family):
    expected = wrapper['provenance']
    if family == 'patch':
        if runtime['scheduler_sha256'] != expected['expected_patch_scheduler_sha256'] or runtime['policy_sha256'] != expected['policy_sha256']:
            raise ValueError('patched runtime is not the independently reconstructed reviewed patch')
    if family in ('stock', 'patch'):
        expected_env = expected['dependencies'][family]
        if any(runtime[key] != expected_env[key] for key in ('python', 'torch', 'torch_cuda')):
            raise ValueError('engine Python/Torch/CUDA changed from the matched environment')
        if any(version != expected_env['packages'].get(name) for name, version in runtime['packages'].items()):
            raise ValueError('engine dependency version changed')


def validate_case(case, config, wrapper, workload, spec, model_sha, selection_sha=None):
    exp = case['experiment']
    for key, value in spec.items():
        if exp[key] != value:
            raise ValueError('existing case label/config mismatch')
    runtime = exp['server_runtime']
    expected_config = {'model': config['model'], 'model_revision': config['model_revision'],
                       'served_model_name': config['served_model_name'], 'dtype': config['dtype'],
                       'max_model_len': config['max_model_len'],
                       'max_num_batched_tokens': spec['candidate']['max_num_batched_tokens'],
                       'max_num_seqs': spec['candidate']['max_num_seqs'],
                       'gpu_memory_utilization': config['gpu_memory_utilization'],
                       'seed': config['seed'], 'chunked_prefill': spec['chunked_prefill'],
                       'prefix_caching': False, 'enforce_eager': True, 'attention_backend': 'XFORMERS'}
    if runtime['family'] != spec['family'] or runtime['config'] != expected_config:
        raise ValueError('actual engine flags differ from declared candidate/protocol')
    if spec['family'] == 'stock' and (runtime['scheduler_sha256'] != config['upstream_pristine_scheduler_sha256'] or runtime['policy_module_present'] or runtime['policy_sha256'] is not None):
        raise ValueError('existing stock evidence is not unmodified upstream code')
    if exp['protocol_sha256'] != wrapper['protocol_sha256'] or exp['selection_sha256'] != selection_sha:
        raise ValueError('existing case protocol/selection mismatch')
    if exp['model_sha256'] != model_sha or case['manifest'] != workload or case['manifest_sha256'] != digest(workload):
        raise ValueError('existing case model/traffic mismatch')
    if not math.isfinite(case['elapsed_s']) or case['elapsed_s'] <= 0:
        raise ValueError('existing case elapsed time invalid')
    if [r['id'] for r in case['requests']] != [r['id'] for r in workload['requests']]:
        raise ValueError('request identities/order differ from manifest')
    for row, target in zip(case['requests'], workload['requests']):
        timing = [row['ttft_s'], row['dispatch_lag_s'], *row['itl_s']]
        if any(not math.isfinite(t) or t < 0 for t in timing):
            raise ValueError('invalid raw request timing')
        if row['cohort'] != target['cohort'] or row['input_tokens'] != target['input_tokens']:
            raise ValueError('request/cohort token budget mismatch')
        if row['success'] and row['output_tokens'] != target['output_tokens']:
            raise ValueError('wrong output budget marked successful')
    if case['summary'] != summarize(case) or case['summary']['overall']['requests'] != len(workload['requests']):
        raise ValueError('existing case summary/denominator mismatch')
    if case['upstream_backend_sha256'] != wrapper['provenance']['upstream_backend_sha256']:
        raise ValueError('client measurement implementation changed')
    if not exp['metrics_settled']:
        raise ValueError('engine counters did not settle after measured responses')
    verify_runtime(exp['server_runtime'], wrapper, spec['family'])


def path_for(output, spec, mix, rate):
    return output / spec['phase'] / spec['block_id'] / f'{mix}-rps{rate:g}.json'


def block(args, config, wrapper, model_sha, output, spec, plays, selection_sha=None):
    missing = []
    for mix, rate in plays:
        path = path_for(output, spec, mix, rate)
        workload = manifest(config, spec['phase'], mix, rate)
        if path.exists():
            if not args.resume:
                raise ValueError('case already exists; use --resume to validate it')
            validate_case(json.loads(path.read_text()), config, wrapper, workload, spec, model_sha, selection_sha)
        else:
            missing.append((mix, rate, workload, path))
    if not missing:
        print('SKIP verified block', spec['block_id'], flush=True)
        return
    log = output / 'private-logs' / f"{spec['phase']}-{spec['block_id']}-{int(time.time())}.log"
    with Server(engine(args, spec['family']), ROOT, args.model_path, config, spec['candidate'],
                spec['family'], args.gpu, log, spec['chunked_prefill']) as server:
        verify_runtime(server.runtime, wrapper, spec['family'])
        highest = max(config['phases'][spec['phase']]['rps'])
        for mix in config['mixes']:
            warmup = asyncio.run(replay(manifest(config, spec['phase'], mix, highest), args.upstream,
                        server.base_url + '/v1/completions', config['served_model_name'], timeout=config['request_timeout_s']))
            save(output / 'private-warmups' / f"{spec['phase']}-{spec['block_id']}-{mix}-{int(time.time())}.json", warmup)
            if warmup['summary']['overall']['failures']:
                raise RuntimeError('full-workload warmup failed; preserve private evidence and diagnose')
        time.sleep(config['between_plays_s'])
        for mix, rate, workload, path in missing:
            before = resources(server)
            result, metrics = asyncio.run(measure(config, workload, args.upstream, server))
            after = resources(server)
            result['experiment'] = {**spec, 'gpu': args.gpu,
                                    'protocol_sha256': wrapper['protocol_sha256'],
                                    'selection_sha256': selection_sha, 'model_sha256': model_sha,
                                    'server_runtime': server.runtime, 'resources_before': before,
                                    'resources_after': after, **metrics}
            save(path, result)
            # Preserve a failed/undrained case for diagnosis; never silently
            # exclude errors or proceed while earlier traffic is outstanding.
            validate_case(result, config, wrapper, workload, spec, model_sha, selection_sha)
            print(json.dumps({'block': spec['block_id'], 'mix': mix, 'offered_rps': rate,
                              **result['summary']['overall']}), flush=True)
            time.sleep(config['between_plays_s'])


def calibrate(args, config, wrapper, model_sha, output):
    candidates = candidate_grid(config)
    random.Random(config['phases']['calibration']['seed']).shuffle(candidates)
    plays = [(mix, rate) for mix in config['mixes'] for rate in config['phases']['calibration']['rps']]
    for index, candidate in enumerate(candidates):
        for family in (('stock', 'patch') if index % 2 == 0 else ('patch', 'stock')):
            spec = {'phase': 'calibration', 'block_id': f"{family}-{candidate['candidate_id']}",
                    'arm_id': family, 'family': family, 'candidate': candidate,
                    'repeat': 0, 'chunked_prefill': True}
            block(args, config, wrapper, model_sha, output, spec, plays)


def select(args, config, wrapper, model_sha, output):
    plays = [(mix, rate) for mix in config['mixes'] for rate in config['phases']['calibration']['rps']]
    selections, hashes = {}, {}
    for family in ('stock', 'patch'):
        rows = []
        for candidate in candidate_grid(config):
            spec = {'phase': 'calibration', 'block_id': f"{family}-{candidate['candidate_id']}",
                    'arm_id': family, 'family': family, 'candidate': candidate,
                    'repeat': 0, 'chunked_prefill': True}
            for mix, rate in plays:
                path = path_for(output, spec, mix, rate)
                value = json.loads(path.read_text())
                validate_case(value, config, wrapper, manifest(config, 'calibration', mix, rate), spec, model_sha)
                hashes[str(path.relative_to(output))] = sha(path)
                rows.append({'phase': 'calibration', 'candidate_id': candidate['candidate_id'],
                             'mix': mix, 'rps': rate, 'elapsed_s': value['elapsed_s'], 'summary': value['summary']})
        selections[family] = select_candidate(rows, candidate_grid(config), plays)
    stock, patch = selections['stock']['selected'], selections['patch']['selected']
    native = dict(config['default_reference'])
    native.pop('chunked_prefill')
    arms = [{'arm_id': 'stock-default', 'family': 'stock', 'candidate': native, 'chunked_prefill': False},
            {'arm_id': 'stock-tuned', 'family': 'stock', 'candidate': stock, 'chunked_prefill': True},
            {'arm_id': 'patch-tuned', 'family': 'patch', 'candidate': patch, 'chunked_prefill': True}]
    roles = {'default_reference': 'stock-default', 'tuned_stock': 'stock-tuned',
             'tuned_patch': 'patch-tuned', 'causal_patch': 'patch-tuned'}
    if stock != patch:
        arms.append({'arm_id': 'patch-at-stock', 'family': 'patch', 'candidate': stock, 'chunked_prefill': True})
        roles['causal_patch'] = 'patch-at-stock'
    compatibility = output / 'newer-compatibility.json'
    compat_sha = None
    if compatibility.exists():
        compat = json.loads(compatibility.read_text())
        if not compat['compatible'] or compat['protocol_sha256'] != wrapper['protocol_sha256'] or compat['model_sha256'] != model_sha:
            raise ValueError('newer compatibility record mismatches this protocol/model')
        compat_sha = sha(compatibility)
        arms.append({'arm_id': 'newer-reference', 'family': 'newer', 'candidate': stock, 'chunked_prefill': True})
        roles['newer_reference'] = 'newer-reference'
    selected = {'protocol_sha256': wrapper['protocol_sha256'], 'calibration': selections,
                'arms': arms, 'roles': roles, 'input_sha256': hashes,
                'newer_compatibility_sha256': compat_sha}
    target = output / 'selection.json'
    if target.exists() and json.loads(target.read_text()) != selected:
        raise ValueError('frozen selection differs; do not overwrite after heldout work')
    save(target, selected)
    print(json.dumps(selected, indent=2), flush=True)
    return selected


def heldout(args, config, wrapper, model_sha, output):
    saved = json.loads((output / 'selection.json').read_text())
    selected = select(args, config, wrapper, model_sha, output)
    if saved != selected:
        raise ValueError('selection changed')
    arms = list(selected['arms'])
    random.Random(config['phases']['heldout']['seed']).shuffle(arms)
    for repeat in range(config['heldout_repeats']):
        order = arms if repeat == 0 else list(reversed(arms)) if repeat == 1 else arms[1:] + arms[:1]
        mixes = list(config['mixes'])
        rates = list(config['phases']['heldout']['rps'])
        if repeat == 1:
            mixes.reverse()
            rates.reverse()
        if repeat == 2:
            random.Random(config['phases']['heldout']['seed'] + repeat).shuffle(rates)
        plays = [(mix, rate) for mix in mixes for rate in rates]
        for arm in order:
            spec = {**arm, 'phase': 'heldout', 'block_id': f"r{repeat}-{arm['arm_id']}", 'repeat': repeat}
            block(args, config, wrapper, model_sha, output, spec, plays, digest(selected))


def smoke(args, config, wrapper, model_sha, output):
    family = args.family
    candidate = {'candidate_id': 'compatibility-only', 'max_num_batched_tokens': 2048, 'max_num_seqs': 64}
    workload = synthetic('long-prefill', 'train', count=8, seed=5, interval=.05, output_tokens=16)
    with Server(engine(args, family), ROOT, args.model_path, config, candidate, family, args.gpu,
                output / f'private-{family}-smoke.log', True) as server:
        verify_runtime(server.runtime, wrapper, family)
        warm = asyncio.run(replay(workload, args.upstream, server.base_url + '/v1/completions',
                                 config['served_model_name'], timeout=config['request_timeout_s']))
        save(output / f'private-{family}-warmup.json', warm)
        if warm['summary']['overall']['failures']:
            raise RuntimeError('compatibility warmup failed')
        result, counters = asyncio.run(measure(config, workload, args.upstream, server))
        compatible = result['summary']['overall']['failures'] == 0 and counters['metrics_settled']
        record = {'compatible': compatible, 'protocol_sha256': wrapper['protocol_sha256'],
                  'manifest_sha256': result['manifest_sha256'], 'runtime': server.runtime,
                  'summary': result['summary'], 'requests': result['requests'],
                  'model_sha256': model_sha, 'upstream_backend_sha256': result['upstream_backend_sha256'],
                  'mechanism': counters}
        save(output / f'{family}-compatibility.json', record)
        print(json.dumps({'family': family, 'compatible': compatible, 'summary': result['summary']['overall']}), flush=True)
        if not compatible:
            raise RuntimeError('compatibility smoke did not satisfy exact output/metrics contract')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['smoke', 'calibrate', 'select', 'heldout'])
    p.add_argument('--config', type=Path, default=ROOT / 'configs/load-sweep-v2.json')
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--model-path', type=Path)
    p.add_argument('--upstream', type=Path, default=ROOT / 'upstream-load-sweep')
    p.add_argument('--stock-python', type=Path, default=ROOT / 'stock-env/bin/python')
    p.add_argument('--patch-python', type=Path, default=ROOT / 'patch-env/bin/python')
    p.add_argument('--newer-python', type=Path, default=ROOT / 'newer-env/bin/python')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--family', choices=['stock', 'patch', 'newer'], default='stock')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    def stop(signum, frame):
        raise KeyboardInterrupt('termination requested; owned server will be cleaned up')
    signal.signal(signal.SIGTERM, stop)
    config = read_protocol(args.config)
    args.model_path = (args.model_path or ROOT / 'models' / config['model_revision']).resolve()
    args.upstream = args.upstream.resolve()
    output, wrapper, hashes = prepare(args, config)
    {'smoke': smoke, 'calibrate': calibrate, 'select': select, 'heldout': heldout}[args.action](args, config, wrapper, hashes, output)


if __name__ == '__main__':
    main()
