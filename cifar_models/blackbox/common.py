"""Per-call validation, restricted interfaces and resource accounting."""

import time
from uuid import uuid4

import torch


SPECS = {
    'A07': ('linf', '1/255', [1, 2, 4, 8, 16]),
    'A08': ('l2', 'pixel', [0.25, 0.5, 1.0, 1.5, 2.0]),
}


# CIFAR RGB 32x32, MNIST grayscale 28x28 (padding and channel copy happen inside the model).
SHAPES = {(3, 32, 32), (1, 28, 28)}


def number(name, value, low, high, integer=False):
    if type(value) not in ((int,) if integer else (int, float)) or not low <= value <= high:
        raise ValueError(f'{name} must be in [{low}, {high}]')
    return value


def check_images(x, single=False):
    if (not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or x.dtype != torch.float32
            or x.ndim != 4 or tuple(x.shape[1:]) not in SHAPES or not len(x)
            or (single and len(x) != 1) or not torch.isfinite(x).all()
            or x.min() < 0 or x.max() > 1):
        raise ValueError('Expected finite CPU float32 images in [0,1]: N x 3 x 32 x 32 (CIFAR) '
                         'or N x 1 x 28 x 28 (MNIST)')


def parameters(schema, overrides):
    if not isinstance(overrides, dict) or overrides.keys() - schema.keys():
        raise ValueError('Unknown algorithm parameters')
    return {name: number(name, overrides.get(name, default), lo, hi, type(default) is int)
            for name, (default, lo, hi) in schema.items()}


class ScoreAdapter:
    """Only class probabilities cross this boundary."""

    __slots__ = ('scores',)

    def __init__(self, scores):
        self.scores = scores


class LabelAdapter:
    """The callback returns an integer vector, including -1 for rejection."""

    __slots__ = ('decide',)

    def __init__(self, decide):
        self.decide = decide


class LimitReached(Exception):
    pass


class Task:
    def __init__(self, algorithm, adapter, x, y, request, schema, variant):
        start = time.perf_counter()
        check_images(x, single=True)
        self.classes = request.get('num_classes', 10)
        if type(self.classes) is not int or self.classes not in (10, 100):
            raise ValueError('Expected CIFAR-10 or CIFAR-100')
        number('y', y, 0, self.classes - 1, True)
        self.y = y
        self.goal = request['goal']
        self.target = request.get('target')
        if self.goal == 'T':
            number('target', self.target, 0, self.classes - 1, True)
            if self.target == y:
                raise ValueError('target must differ from y')
        elif self.goal not in ('U', 'R') or self.target is not None:
            raise ValueError('Invalid goal or target')
        norm, unit, levels = SPECS[algorithm]
        budget = request['budget']
        if (request['device'] != 'cpu' or request['norm'] != norm or request['unit'] != unit
                or type(budget) not in (int, float) or budget not in levels
                or (algorithm == 'A07' and type(budget) is not int)):
            raise ValueError(f'Invalid CPU request or budget for {algorithm}')
        expected = f'{algorithm}-{self.goal}-S{levels.index(budget) + 1}'
        if request['case_id'] != expected:
            raise ValueError(f'case_id must be {expected}')
        number('sample_id', request['sample_id'], 0, 9999, True)
        self.threshold = request.get('threshold', 0.60)
        if self.threshold is not None:
            number('threshold', self.threshold, 0, 1)
        self.label_only = algorithm == 'A08'
        if self.label_only:
            if not callable(getattr(adapter, 'decide', None)) or any(
                    hasattr(adapter, k) for k in ('scores', 'logits', 'probabilities', 'model')):
                raise TypeError('A08 requires a decision-only adapter')
            self._query = adapter.decide
        else:
            if not callable(getattr(adapter, 'scores', None)):
                raise TypeError('A07 requires a score adapter')
            self._query = adapter.scores
        self.params = parameters(schema, request.get('params', {}))
        self.rng = torch.Generator().manual_seed(number('seed', request['seed'], 0, 2**63 - 1, True))
        self.max_queries = number('max_queries', request.get('max_queries', 1000), 1, 1000, True)
        self.deadline = start + number('timeout_s', request.get('timeout_s', 60), 1e-12, 60)
        self.queries = self.iterations = self.init_queries = 0
        self.best = None
        self.run_id = request.get('run_id') or uuid4().hex
        self.variant = variant

    @property
    def remaining(self):
        return self.max_queries - self.queries

    def query(self, images):
        check_images(images)
        if time.perf_counter() >= self.deadline:
            raise LimitReached('timeout')
        if len(images) > self.remaining:
            raise LimitReached('query_limit')
        self.queries += len(images)
        out = self._query(images)
        if not isinstance(out, torch.Tensor) or out.device.type != 'cpu':
            raise ValueError('Expected CPU tensor from adapter')
        if self.label_only:
            if (out.shape != (len(images),) or out.dtype not in (torch.int32, torch.int64)
                    or out.min() < -1 or out.max() >= self.classes):
                raise ValueError('Expected final integer decisions only')
        elif (out.shape != (len(images), self.classes) or not out.is_floating_point()
              or not torch.isfinite(out).all() or out.min() < 0 or out.max() > 1
              or (out.sum(1) - 1).abs().max() > 1e-5):
            raise ValueError(f'Expected {self.classes} softmax probabilities per image')
        if time.perf_counter() >= self.deadline:
            raise LimitReached('timeout')
        return out

    def result(self, reason, status='ok'):
        if reason in ('timeout', 'query_limit'):
            status = reason
        return dict(candidate=self.best, status=status, iterations=self.iterations,
                    queries=self.queries, stop_reason=reason, variant=self.variant,
                    run_id=self.run_id, init_queries=self.init_queries)


def matches(decision, goal, y, target):
    if goal == 'U':
        return (decision != -1) & (decision != y)
    if goal == 'T':
        return decision == target
    if goal == 'R':
        return decision == -1
    raise ValueError('Invalid goal')
