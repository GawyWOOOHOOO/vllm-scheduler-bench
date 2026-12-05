"""Contract tests for strict, sanitized pinned-V0 engine telemetry."""
import asyncio
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import unittest
from unittest.mock import patch

from bench.engine_metrics import (COUNTERS, GAUGES, HISTOGRAMS, MetricsError,
                                  delta, gauge_stats, parse, sample, scrape)


def fixture(step=0, model='public-model', worker=None):
    labels = 'model_name=' + json.dumps(model)
    if worker is not None:
        labels += ',worker=' + json.dumps(worker)
    lines = ['# HELP ignored arbitrary exporter metadata', 'unrelated_metric{path="private"} 99']
    for i, name in enumerate(GAUGES):
        lines.append(f'{name}{{{labels}}} {i + step}')
    for name in COUNTERS:
        lines.append(f'{name}{{{labels}}} {10 + step * 3}')
    for name in HISTOGRAMS:
        for bound, value in [('0.1', 1), ('1.0', 2), ('+Inf', 3)]:
            lines.append(f'{name}_bucket{{{labels},le="{bound}"}} {value * (step + 1)}')
        lines.append(f'{name}_sum{{{labels}}} {step + 1}')
        lines.append(f'{name}_count{{{labels}}} {3 * (step + 1)}')
    return '\n'.join(lines)


class MetricsTests(unittest.TestCase):
    def test_names_and_sanitization(self):
        text = fixture(model='/private/model/path', worker='private-worker')
        parsed = parse(text, expected_model='/private/model/path')
        self.assertEqual(set(parsed['gauges']), set(GAUGES))
        self.assertEqual(set(parsed['counters']), set(COUNTERS))
        self.assertEqual(set(parsed['histograms']), set(HISTOGRAMS))
        output = json.dumps(parsed)
        for secret in ['private', 'model_name', 'worker', 'unrelated_metric']:
            self.assertNotIn(secret, output)
        self.assertEqual(set(parsed['histograms'][HISTOGRAMS[0]]['buckets']), {'0.1', '1.0', '+Inf'})

    def test_exact_whitelist_ignores_similar_names(self):
        text = fixture() + '\nvllm:prompt_tokens_total_created{invalid!} nonsense\nvllm:request_queue_time_seconds_created 1\nvllm:prompt_tokens_total_untrusted 8'
        self.assertEqual(parse(text), parse(fixture()))

    def test_label_escapes(self):
        value = 'alias "quoted"\\with\nnewline'
        self.assertEqual(parse(fixture(model=value), value), parse(fixture(model=value)))

    def test_other_model_and_multiple_workers_fail_closed(self):
        for text, expected in [(fixture(), 'different'),
                               (fixture() + '\n' + fixture(model='other'), None),
                               (fixture(worker='0') + '\n' + fixture(worker='1'), None),
                               (fixture() + '\n' + fixture(model='other'), 'public-model')]:
            with self.assertRaises(MetricsError) as raised:
                parse(text, expected)
            self.assertNotIn('other', str(raised.exception))
        with self.assertRaises(MetricsError):
            parse(fixture().replace('model_name=', 'unknown_label='))

    def test_malformed_duplicate_or_nonfinite_series(self):
        base = fixture()
        bad = [base + '\nvllm:num_requests_running{model_name="public-model"} 1',
               base.replace('vllm:num_requests_running{model_name="public-model"} 0',
                            'vllm:num_requests_running{model_name="public-model"} NaN'),
               base.replace('vllm:num_requests_running{model_name="public-model"} 0',
                            'vllm:num_requests_running{model_name="public-model"} -1'),
               base.replace('model_name="public-model"', 'model_name="public-model",model_name="duplicate"'),
               base.replace('le="0.1"', 'le="-0.1"'),
               base.replace('le="+Inf"', 'le="NaN"'),
               base.replace('le="1.0"', 'le="0.10"'),
               base.replace('le="0.1"} 1', 'le="0.1"} 4')]
        for text in bad:
            with self.subTest(text=text[:70]):
                with self.assertRaises(MetricsError):
                    parse(text)

    def test_missing_histogram_component_is_error(self):
        for suffix in ['_sum', '_count', '_bucket']:
            text = '\n'.join(line for line in fixture().splitlines()
                             if not line.startswith(HISTOGRAMS[0] + suffix))
            with self.assertRaises(MetricsError):
                parse(text)

    def test_matched_delta(self):
        result = delta(parse(fixture(0)), parse(fixture(2)))
        self.assertEqual(result['counters'][COUNTERS[0]], 6)
        hist = result['histograms'][HISTOGRAMS[0]]
        self.assertEqual(hist, {'sum': 2, 'count': 6, 'buckets': {'0.1': 2, '1.0': 4, '+Inf': 6}})
        zero = delta(parse(fixture()), parse(fixture()))
        self.assertEqual(zero['counters'][COUNTERS[0]], 0)

    def test_missing_reset_changed_identity_and_boundaries(self):
        before, after = parse(fixture()), parse(fixture(1))
        variants = []
        missing = deepcopy(after)
        del missing['counters'][COUNTERS[0]]
        variants.append(missing)
        missing_hist = deepcopy(after)
        del missing_hist['histograms'][HISTOGRAMS[0]]
        variants.append(missing_hist)
        reset = deepcopy(after)
        reset['counters'][COUNTERS[0]] = 1
        variants.append(reset)
        reset_hist = deepcopy(after)
        reset_hist['histograms'][HISTOGRAMS[0]]['sum'] = 0
        variants.append(reset_hist)
        changed = deepcopy(after)
        hist = changed['histograms'][HISTOGRAMS[0]]
        hist['buckets']['0.2'] = hist['buckets'].pop('0.1')
        variants.extend([changed, parse(fixture(1, worker='different'))])
        for variant in variants:
            with self.assertRaises(MetricsError):
                delta(before, variant)

    def test_time_weighting_and_failed_scrape_coverage(self):
        a, b = parse(fixture()), parse(fixture(2))
        records = [{'offset_s': .2, 'metrics': a},
                   {'offset_s': .7, 'error': 'TimeoutError'},
                   {'offset_s': 1.5, 'metrics': b},
                   {'offset_s': 2.0, 'metrics': b}]
        result = gauge_stats(records, 2.5)
        self.assertAlmostEqual(result['observed_s'], 1.5)
        self.assertAlmostEqual(result['coverage_fraction'], .6)
        self.assertAlmostEqual(result['time_weighted_mean'][GAUGES[0]], 4 / 3)
        self.assertEqual(result['failed_scrapes'], 1)
        self.assertEqual(gauge_stats([], 1)['time_weighted_mean'][GAUGES[0]], None)
        with self.assertRaises(MetricsError):
            gauge_stats(list(reversed(records)))
        with self.assertRaises(MetricsError):
            gauge_stats(records, 1)
        changed = deepcopy(records)
        changed[-1]["metrics"] = parse(fixture(worker="changed"))
        with self.assertRaises(MetricsError):
            gauge_stats(changed, 2.5)

    def test_loopback_fetch_and_invalid_urls(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(fixture().encode())
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            value = scrape(f'http://127.0.0.1:{server.server_port}/metrics', 'public-model')
            self.assertEqual(value, parse(fixture()))
        finally:
            server.shutdown()
            server.server_close()
            worker.join()
        for url in ['http://example.com/metrics', 'https://127.0.0.1/metrics',
                    'http://secret:password@127.0.0.1/metrics']:
            with self.assertRaises(MetricsError):
                scrape(url)

    def test_async_sampling_retains_failure_and_actual_offsets(self):
        calls = []
        def fetch(*args):
            calls.append(time.monotonic())
            time.sleep(.012)
            if len(calls) == 2:
                raise OSError('/private/path must not leak')
            return parse(fixture())
        async def run():
            stop = asyncio.Event()
            async def finish():
                await asyncio.sleep(.075)
                stop.set()
            task = asyncio.create_task(finish())
            records = await sample('http://127.0.0.1/metrics', stop, interval_s=.02)
            await task
            return records
        with patch('bench.engine_metrics.scrape', side_effect=fetch):
            records = asyncio.run(run())
        self.assertGreaterEqual(len(records), 3)
        self.assertEqual(records[1]['error'], 'OSError')
        self.assertNotIn('private', json.dumps(records))
        self.assertTrue(all(r['elapsed_s'] >= .01 for r in records))
        self.assertTrue(all(b['offset_s'] > a['offset_s'] for a, b in zip(records, records[1:])))


if __name__ == '__main__':
    unittest.main()
