#!/usr/bin/env python3
"""Separate newer-engine native-prefill diagnostic; never a load-sweep arm.

Run only after the primary matrix releases its GPU. This disables chunked
prefill, so it cannot replace the matching-mode compatibility requirement.
"""
import argparse
import asyncio
import json
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.load_server import Server
from bench.replay import replay
from bench.workload import digest, synthetic
from scripts.run_load_sweep import measure, model_hashes, read_protocol, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/load-sweep-v2.json')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--engine-python', type=Path, default=ROOT / 'newer-env/bin/python')
    args = p.parse_args()
    def stop(signum, frame):
        raise KeyboardInterrupt('termination requested; owned diagnostic server will stop')
    signal.signal(signal.SIGTERM, stop)
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = read_protocol(args.config)
    model = ROOT / 'models' / cfg['model_revision']
    hashes = model_hashes(model)
    workload = synthetic('long-prefill', 'train', count=8, seed=5, interval=.05, output_tokens=16)
    candidate = {'candidate_id': 'native-diagnostic-only', 'max_num_batched_tokens': 2048, 'max_num_seqs': 64}
    with Server(args.engine_python, ROOT, model, cfg, candidate, 'newer', args.gpu,
                args.output / 'private-server.log', chunked=False) as server:
        warm = asyncio.run(replay(workload, ROOT / 'upstream-load-sweep',
                       server.base_url + '/v1/completions', cfg['served_model_name'], timeout=60))
        save(args.output / 'private-warmup.json', warm)
        result, counters = (None, None)
        if warm['summary']['overall']['failures'] == 0:
            result, counters = asyncio.run(measure(cfg, workload, ROOT / 'upstream-load-sweep', server))
        compatible = result is not None and result['summary']['overall']['failures'] == 0 and counters['metrics_settled']
        record = {'schema': 1, 'native_compatible': compatible,
                  'scope': 'separate no-chunking diagnostic, not a matching-flags newer load-sweep reference',
                  'protocol_sha256': digest(cfg), 'manifest': workload,
                  'manifest_sha256': digest(workload), 'model_sha256': hashes,
                  'runtime': server.runtime, 'warmup_summary': warm['summary'],
                  'summary': result['summary'] if result else None,
                  'requests': result['requests'] if result else warm['requests'],
                  'mechanism': counters}
        save(args.output / 'native-diagnostic.json', record)
        print(json.dumps({key: record[key] for key in ('native_compatible', 'scope', 'summary')}), flush=True)
        if not compatible:
            raise RuntimeError('newer native diagnostic failed; inspect retained private evidence')


if __name__ == '__main__':
    main()
