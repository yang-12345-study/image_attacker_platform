"""Run from cifar_models with python -m unittest -v test_models test_blackbox."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from blackbox import A07, A08, LabelAdapter, ScoreAdapter
from blackbox.data import sample_ids, verified_batch
from blackbox.experiment import decisions, evaluate_image, request_for, score_level
from blackbox.report import report
from evaluate import ARCHS, load


def config(n=10, **overrides):
    return {**dict(dataset=n, model='cnn', checkpoint='epoch200', threshold=.60,
                   seed=42, timeout_s=60, max_queries=65), **overrides}


def constant(batch, n=10, label=3):
    p = torch.full((len(batch), n), .10 / (n - 1))
    p[:, label] = .90
    return p


class BlackboxTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.full((1, 3, 32, 32), .5)
        self.req7 = request_for(config(), 'A07', 'U', 3, 0, 3, 1)
        self.req8 = request_for(config(), 'A08', 'U', 5, 0, 3, 1)

    def test_classes_and_targets(self):
        for n in (10, 100):
            y = torch.arange(n).repeat_interleave(10000//n)
            ids = sample_ids(y, n, 4)
            self.assertEqual(y[ids].tolist(), list(range(n))*4)
            self.assertEqual(ids[:n], sample_ids(y, n, 1))
            self.assertEqual(len(set(ids)), 4*n)
            req = request_for(config(n), 'A07', 'T', 2, 0, n-1, 1)
            self.assertEqual(req['target'], 0)
            out = A07.run(ScoreAdapter(lambda x: constant(x, n, 0)), self.x, n-1, req)
            self.assertEqual(out['queries'], 1)
            with self.assertRaises(ValueError):
                A07.run(ScoreAdapter(constant), self.x, n-1, dict(req, target=n))

    def test_threshold_and_goals(self):
        p = torch.tensor([[.59, .41], [.60, .40], [.61, .39]])
        self.assertEqual(decisions(p, .6).tolist(), [-1, 0, 0])
        row = dict(eligible=1, algorithm='A08', l2=.75, y=3, target=4)
        for d, expected in [(-1, [0, 0, 1]), (4, [1, 1, 0]), (2, [1, 0, 0])]:
            self.assertEqual([score_level(dict(row, goal=g, adv_decision=d), 3)['success']
                              for g in 'UTR'], expected)
        self.assertEqual(score_level(dict(row, goal='T', adv_decision=4), 2)['success'], 0)
        self.assertEqual(score_level(dict(row, goal='R', adv_decision=None, l2=None), 5)['success'], 0)
        with self.assertRaises(ValueError):
            score_level(dict(row, algorithm='A07', goal='U', linf=.1, adv_decision=4), 1)

    def test_square_five_limits_and_replay(self):
        original = self.x.clone()
        for level in range(1, 6):
            req = request_for(config(max_queries=6), 'A07', 'U', level, 0, 3, 1)
            seen = []

            def score(batch):
                seen.append(float((batch - self.x).abs().max()))
                return constant(batch)

            first = A07.run(ScoreAdapter(score), self.x, 3, req)
            second = A07.run(ScoreAdapter(score), self.x, 3, req)
            self.assertEqual(first['status'], 'query_limit')
            self.assertEqual(len(seen), 12)
            self.assertLessEqual(max(seen), req['budget'] / 255 + 1e-6)
            self.assertTrue(torch.equal(first['candidate'], second['candidate']))
        self.assertTrue(torch.equal(self.x, original))

    def test_label_only_and_output_validation(self):
        with self.assertRaises(TypeError):
            A08.run(ScoreAdapter(constant), self.x, 3, self.req8)
        with self.assertRaises(ValueError):
            A08.run(LabelAdapter(constant), self.x, 3, self.req8)
        with self.assertRaises(ValueError):
            A08.run(LabelAdapter(lambda _: torch.tensor([10])), self.x, 3, self.req8)
        with self.assertRaises(ValueError):
            A07.run(ScoreAdapter(constant), self.x, 3, dict(self.req7, num_classes=100))
        for change in [dict(max_queries=1001), dict(device='cuda'), dict(budget=3),
                       dict(params={'typo': 1}), dict(timeout_s=float('nan'))]:
            with self.assertRaises(ValueError):
                A07.run(ScoreAdapter(constant), self.x, 3, {**self.req7, **change})

    def test_hsja_projection_and_batch_counting(self):
        for goal, hit in [('U', 0), ('T', 99), ('R', -1)]:
            batches = []

            def decide(batch):
                batches.append(len(batch))
                return torch.where(batch.mean((1, 2, 3)) >= .52, hit, 98)

            req = request_for(config(100), 'A08', goal, 5, 0, 98, 1)
            req['initial_images'] = torch.ones_like(self.x)
            result = A08.run(LabelAdapter(decide), self.x, 98, req)
            self.assertGreater(max(batches), 1)
            self.assertEqual(sum(batches), result['queries'])
            self.assertEqual(result['queries'], 65)
            self.assertEqual(result['init_queries'], 1)
            self.assertEqual(decide(result['candidate']).item(), hit)
            self.assertAlmostEqual(float((result['candidate'] - self.x).norm()),
                                   .02 * 3072**.5, delta=.002)

    def test_failed_initialization_and_timeout(self):
        result = A08.run(LabelAdapter(lambda x: torch.full((len(x),), 3)),
                         self.x, 3, self.req8)
        self.assertIsNone(result['candidate'])
        self.assertEqual(result['init_queries'], 64)
        self.assertEqual(result['status'], 'no_candidate')
        with patch('blackbox.common.time.perf_counter', side_effect=[0, 0, 1, 61]):
            stopped = A07.run(ScoreAdapter(constant), self.x, 3, self.req7)
        self.assertEqual(stopped['status'], 'timeout')
        self.assertEqual(stopped['queries'], 1)
        self.assertIsNotNone(stopped['candidate'])

    def test_ineligible_never_queried(self):
        for f in [lambda x: constant(x).log(), lambda x: torch.zeros(len(x), 10)]:
            original, calls, rows = evaluate_image(f, self.x, 4, 0, config())
            self.assertEqual(original['eligible'], 0)
            self.assertFalse(calls)
            self.assertEqual(len(rows), 60)
            self.assertTrue(all(r['success'] is None for r in rows))

    def test_run_id_and_repeat_audit(self):
        cfg = config(max_queries=2, sample_ids=[0])
        data = evaluate_image(lambda x: constant(x).log(), self.x, 3, 0, cfg)
        _, calls, rows = data
        self.assertEqual(len(calls), 36)
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({r['run_id'] for r in calls}), 36)
        group = [r for r in rows if r['algorithm']=='A08' and r['goal']=='T' and r['repeat_id']==1]
        self.assertEqual(len(group), 5)
        self.assertEqual(len({r['run_id'] for r in group}), 1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'parts').mkdir()
            part = root/'parts'/'00000.json'
            part.write_text(json.dumps(data))
            report(root, cfg)
            self.assertEqual(len((root/'differences.csv').read_text().splitlines()), 1)
            rows[0]['success'] = 1
            part.write_text(json.dumps(data))
            with self.assertRaisesRegex(RuntimeError, 'differ'):
                report(root, cfg)

    def test_reject_unknown_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / 'test'
            bad.write_bytes(b'bad input')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verified_batch(bad, '0'*64)

    def test_six_repository_models(self):
        torch.set_num_threads(2)
        for n in (10, 100):
            for arch in ARCHS:
                with self.subTest(dataset=n, arch=arch), torch.inference_mode():
                    model, _, _ = load(arch, n, 'epoch200')
                    label = int(model(self.x).argmax(1))
                    cfg = config(n, model=arch, threshold=0., max_queries=2)
                    _, calls, rows = evaluate_image(model, self.x, label, 0, cfg)
                    self.assertEqual(len(calls), 36)
                    self.assertEqual(len(rows), 60)
                    self.assertTrue(all(0 < c['queries'] <= 2 for c in calls))


if __name__ == '__main__':
    unittest.main()
