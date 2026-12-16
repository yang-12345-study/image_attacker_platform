"""Run from cifar_models with python -m unittest -v test_whitebox. No dataset needed."""

import unittest

import torch
from torch import nn

from blackbox import A07, A08, LabelAdapter, ScoreAdapter
from whitebox import cw, deepfool, gradient, sparsefool
from whitebox.common import (achieved, confidence_margin, decide, distances, level_success,
                             violation)


def toy(classes=10, seed=0, shape=(3, 32, 32)):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Flatten(), nn.Linear(shape[0] * shape[1] * shape[2], classes))
    with torch.no_grad():
        model[1].weight.mul_(4)
    return model.eval().requires_grad_(False)


def eligible(model, threshold, count=4, seed=1, shape=(3, 32, 32)):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(64, *shape, generator=g)
    pred, _, dec = decide(model(x), threshold)
    keep = (dec != -1).nonzero().flatten()[:count]
    return x[keep].contiguous(), pred[keep].clone()


class Margins(unittest.TestCase):
    def test_confidence_margin_matches_threshold_rule(self):
        g = torch.Generator().manual_seed(3)
        for scale in (0.1, 3.0, 40.0):           # 40 saturates the softmax
            z = torch.randn(256, 10, generator=g) * scale
            k = torch.randint(10, (256,), generator=g)
            p = z.softmax(1)[torch.arange(256), k]
            m = confidence_margin(z, k, 0.46)
            far = (p - 0.46).abs() > 1e-5
            self.assertTrue(torch.equal((m >= 0)[far], (p >= 0.46)[far]))

    def test_r_margin_has_gradient_when_saturated(self):
        z = torch.tensor([[30.0, 0.0, -1.0]], requires_grad=True)
        m = confidence_margin(z, z.argmax(1), 0.5)
        grad, = torch.autograd.grad(m.sum(), z)
        self.assertGreater(float(grad.abs().max()), 0.5)

    def test_violation_nonpositive_implies_goal(self):
        g = torch.Generator().manual_seed(4)
        z = torch.randn(4000, 10, generator=g) * 3
        y = torch.randint(10, (4000,), generator=g)
        t = (y + 1) % 10
        _, _, d = decide(z, 0.4)
        for goal, target in (('U', None), ('T', t), ('R', None)):
            v = violation(z, goal, y, target, 0.4)
            ok = achieved(d, goal, y, target)
            sure = v.abs() > 1e-4
            self.assertTrue(torch.equal((v <= 0)[sure], ok[sure]), goal)

    def test_cases_from_spec(self):
        y, t = torch.tensor([3]), torch.tensor([5])
        # truth cat (3), target dog (5), final accepted as airplane (0)
        d = torch.tensor([0])
        self.assertEqual([bool(achieved(d, g, y, t if g == 'T' else None)) for g in 'UTR'],
                         [True, False, False])
        _, _, rejected = decide(torch.log(torch.tensor([[.59, .41]])), .60)
        self.assertEqual(int(rejected), -1)
        _, _, kept = decide(torch.log(torch.tensor([[.60, .40]])), .60)
        self.assertEqual(int(kept), 0)

    def test_pixel_l0_and_threshold_mode(self):
        x = torch.full((1, 3, 32, 32), .5)
        c = x.clone()
        c[0, :, 4, 7] += .2                       # one pixel, all three channels
        c[0, 0, 9, 9] -= .3
        linf, l2, l0 = distances(x, c)
        self.assertEqual(int(l0), 2)
        self.assertAlmostEqual(float(l2), (3 * .04 + .09) ** .5, places=6)
        self.assertAlmostEqual(float(linf), .3, places=6)
        # an L2 = 0.6 candidate counts for S3-S5 only; no candidate never counts
        got = [level_success(True, .6, True, b)[1] for b in (.25, .5, 1, 1.5, 2)]
        self.assertEqual(got, [False, False, True, True, True])
        self.assertEqual(level_success(True, .5 + 5e-7, True, .5), (True, True))
        self.assertEqual(level_success(False, 0, True, 2), (False, False))
        self.assertEqual(level_success(True, .1, False, 2), (True, False))


class CW(unittest.TestCase):
    def setUp(self):
        self.model = toy()
        self.thr = 0.5
        self.x, self.y = eligible(self.model, self.thr)

    def run_goal(self, goal, **kw):
        target = (self.y + 1) % 10 if goal == 'T' else None
        return cw.run(self.model, self.x.clone(), self.y, goal, self.thr, target,
                      dict(binary_steps=3, steps=60, **kw)), target

    def test_goals_reached_and_rechecked(self):
        for goal in 'UTR':
            (cands, info), target = self.run_goal(goal)
            self.assertEqual(info['variant'], cw.VARIANTS[goal])
            for j, c in enumerate(cands):
                self.assertIsNotNone(c, goal)
                self.assertTrue(0 <= float(c.min()) and float(c.max()) <= 1)
                _, _, d = decide(self.model(c), self.thr)
                self.assertTrue(bool(achieved(d, goal, self.y[j:j+1],
                                              None if target is None else target[j:j+1])))
                self.assertAlmostEqual(float((c.double() - self.x[j:j+1].double()).norm()),
                                       info['search_l2'][j], places=5)

    def test_repeat_is_identical_and_input_untouched(self):
        before = self.x.clone()
        (a, _), _ = self.run_goal('U')
        (b, _), _ = self.run_goal('U')
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(a, b)))
        self.assertTrue(torch.equal(before, self.x))

    def test_invalid_requests(self):
        with self.assertRaises(ValueError):
            cw.run(self.model, self.x, self.y, 'T', self.thr, self.y.clone())
        with self.assertRaises(ValueError):
            cw.run(self.model, self.x, self.y, 'U', self.thr, (self.y + 1) % 10)
        with self.assertRaises(ValueError):
            cw.run(self.model, self.x, self.y, 'R', 0)
        with self.assertRaises(ValueError):
            cw.run(self.model, self.x.double(), self.y, 'U', self.thr)
        with self.assertRaises(ValueError):
            cw.run(self.model, self.x, self.y, 'U', self.thr, params=dict(steps=0))
        with self.assertRaises(ValueError):
            cw.run(self.model, self.x, self.y, 'U', self.thr, params=dict(unknown=1))


class SparseFool(unittest.TestCase):
    def setUp(self):
        self.model = toy()
        self.thr = 0.5
        self.x, self.y = eligible(self.model, self.thr)

    def test_untargeted_is_sparse_and_valid(self):
        cands, infos = sparsefool.run(self.model, self.x, self.y, 'U', self.thr)
        for j, (c, info) in enumerate(zip(cands, infos)):
            self.assertEqual(info['variant'], 'SparseFool-pixel')
            self.assertIsNotNone(c)
            self.assertTrue(0 <= float(c.min()) and float(c.max()) <= 1)
            _, _, l0 = distances(self.x[j:j+1], c)
            self.assertLess(int(l0), 1024)
            _, _, d = decide(self.model(c), self.thr)
            self.assertTrue(bool(achieved(d, 'U', self.y[j:j+1])))

    def test_extensions_named_and_rechecked(self):
        target = (self.y + 1) % 10
        for goal, t in (('T', target), ('R', None)):
            cands, infos = sparsefool.run(self.model, self.x, self.y, goal, self.thr, t)
            self.assertEqual(infos[0]['variant'], sparsefool.VARIANTS[goal])
            for j, c in enumerate(cands):
                if c is None:
                    self.assertIn(infos[j]['status'], ('no_candidate', 'timeout'))
                    continue
                _, _, d = decide(self.model(c), self.thr)
                self.assertTrue(bool(achieved(d, goal, self.y[j:j+1],
                                              None if t is None else t[j:j+1])))

    def test_deterministic_and_clean_must_be_eligible(self):
        a, _ = sparsefool.run(self.model, self.x, self.y, 'U', self.thr)
        b, _ = sparsefool.run(self.model, self.x, self.y, 'U', self.thr)
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(a, b)))
        wrong = (self.y[:1] + 1) % 10
        with self.assertRaises(ValueError):
            sparsefool.run_one(self.model, self.x[:1], wrong[0], 'U', self.thr)

    def test_timeout_keeps_no_candidate(self):
        c, info = sparsefool.run_one(self.model, self.x[:1], self.y[0], 'U', self.thr,
                                     params=dict(seconds=0.001))
        self.assertIsNone(c)
        self.assertEqual(info['status'], 'timeout')


class Gradient(unittest.TestCase):
    def setUp(self):
        self.model = toy()
        self.thr = 0.5
        self.x, self.y = eligible(self.model, self.thr, count=6)

    def test_fixed_budget_and_box(self):
        for code in gradient.PARAMS:
            for goal in 'UTR':
                t = (self.y + 1) % 10 if goal == 'T' else None
                for eps in (1 / 255, 16 / 255):
                    adv, info = gradient.run(code, self.model, self.x.clone(), self.y, goal, eps,
                                             self.thr, t)
                    linf, _, _ = distances(self.x, adv)
                    self.assertLessEqual(float(linf.max()), eps + 1e-6, (code, goal))
                    self.assertTrue(0 <= float(adv.min()) and float(adv.max()) <= 1)
                    again, _ = gradient.run(code, self.model, self.x.clone(), self.y, goal, eps,
                                            self.thr, t)
                    self.assertTrue(torch.equal(adv, again))
        _, info = gradient.run('A01', self.model, self.x, self.y, 'U', .1, self.thr)
        self.assertEqual(set(info['iterations']), {1})

    def test_mi_fgsm_r_stops_when_rejected(self):
        adv, info = gradient.run('A03', self.model, self.x.clone(), self.y, 'R', 16 / 255, self.thr)
        _, _, d = decide(self.model(adv), self.thr)
        for j, reason in enumerate(info['stop_reason']):
            if reason == 'rejected':
                self.assertEqual(int(d[j]), -1)
                self.assertLess(info['iterations'][j], 10)


class DeepFool(unittest.TestCase):
    def test_untargeted_and_extensions(self):
        model, thr = toy(), 0.5
        x, y = eligible(model, thr)
        cands, infos = deepfool.run(model, x, y, 'U', thr)
        for j, (c, info) in enumerate(zip(cands, infos)):
            self.assertEqual(info['stop_reason'], 'top1_changed')
            self.assertNotEqual(int(model(c).argmax()), int(y[j]))
            self.assertTrue(info['boundary_distances'])
        again, _ = deepfool.run(model, x, y, 'U', thr)
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(cands, again)))
        for goal, t in (('T', (y + 1) % 10), ('R', None)):
            cands, infos = deepfool.run(model, x, y, goal, thr, t)
            self.assertEqual(infos[0]['variant'], deepfool.VARIANTS[goal])
            for j, (c, info) in enumerate(zip(cands, infos)):
                if info['stop_reason'] in ('target_accepted', 'rejected'):
                    _, _, d = decide(model(c), thr)
                    self.assertTrue(bool(achieved(d, goal, y[j:j+1], None if t is None else t[j:j+1])))


class MnistShape(unittest.TestCase):
    """Grayscale 1x28x28: every module accepts it and counts L0 on the 28x28 grid."""

    def test_all_modules_accept_grayscale(self):
        shape, thr = (1, 28, 28), 0.5
        model = toy(shape=shape)
        x, y = eligible(model, thr, count=2, shape=shape)
        adv, _ = gradient.run('A02', model, x, y, 'U', 8 / 255, thr)
        self.assertEqual(tuple(adv.shape), (2, 1, 28, 28))
        for module in (deepfool, cw, sparsefool):
            cands, _ = module.run(model, x, y, 'U', thr, params=dict(steps=20, binary_steps=2)
                                  if module is cw else None)
            for c in cands:
                if c is not None:
                    self.assertEqual(tuple(c.shape), (1, 1, 28, 28))
                    self.assertLessEqual(int(distances(x[:1], c)[2]), 784)
        probs = lambda b: model(b).softmax(1)
        base = dict(sample_id=0, num_classes=10, goal='U', target=None, device='cpu', seed=42,
                    threshold=thr, max_queries=50)
        out = A07.run(ScoreAdapter(probs), x[:1], int(y[0]),
                      dict(base, case_id='A07-U-S5', norm='linf', unit='1/255', budget=16))
        self.assertLessEqual(out['queries'], 50)
        label = LabelAdapter(lambda b: probs(b).argmax(1))
        out = A08.run(label, x[:1], int(y[0]),
                      dict(base, case_id='A08-U-S5', norm='l2', unit='pixel', budget=2.0))
        self.assertLessEqual(out['queries'], 50)
        with self.assertRaises(ValueError):
            gradient.run('A01', model, torch.rand(1, 1, 32, 32), y[:1], 'U', .1, thr)


if __name__ == '__main__':
    unittest.main()
