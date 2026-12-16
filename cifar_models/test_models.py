import csv
import hashlib
import json
import unittest

import torch

from evaluate import ROOT, load, ARCHS, CHECKPOINTS


class ModelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_weights(self):
        torch.set_num_threads(2)
        for kind in CHECKPOINTS:
            directory = ROOT if kind == 'best' else ROOT / 'epoch200'
            with (directory / 'reference.csv').open(encoding='utf8') as f:
                refs = {(r['model'], r['dataset']): r for r in csv.DictReader(f)}
            self.assertEqual(len(refs), 6)
            for n in (10, 100):
                for arch in ARCHS:
                    with self.subTest(model=arch, classes=n, checkpoint=kind):
                        ref = refs[arch, f'CIFAR-{n}']
                        history = json.loads((ROOT / 'history' / f'{arch}_{n}.json').read_text())
                        self.assertEqual([v['epoch'] for v in history], list(range(1, 201)))
                        selected = max(history, key=lambda v: v['val']) if kind == 'best' else history[-1]
                        model, info, path = load(arch, n, kind)
                        self.assertEqual(info['epoch'], selected['epoch'])
                        self.assertEqual(info['val_accuracy'], selected['val'])
                        self.assertEqual(info['epoch'], int(ref['epoch']))
                        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), ref['sha256'])
                        self.assertEqual(int(ref['correct']) / int(ref['total']), float(ref['top1']))
                        x = torch.linspace(0, 1, 6144).reshape(2, 3, 32, 32)
                        out = model(x)
                        self.assertEqual(tuple(out.shape), (2, n))
                        self.assertTrue(torch.isfinite(out).all())
                        torch.testing.assert_close(model(x), out)
