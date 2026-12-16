"""Fetch MNIST CPU checkpoints over the existing SSH alias and test on Windows."""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOST = 'srv-fiveages'
REMOTE = 'mnist_cpu_200_20261216'
ARCHS = ('cnn', 'resnet18_narrow', 'vit_conv64')
OPTS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=15']


def remote(command):
    return subprocess.check_output(['ssh', *OPTS, HOST, 'cd ' + REMOTE + ' && ' + command],
                                   text=True, timeout=90).strip()


def progress():
    report = remote('for d in runs/*; do if [ -s "$d/evaluation.json" ]; then state=done; '
                    'elif kill -0 "$(cat "$d/pid")" 2>/dev/null; then state=running; '
                    'else state=stopped; fi; echo "$d $state $(tail -n 1 "$d/train.log")"; done')
    print(report, flush=True)
    if ' stopped ' in report:
        raise RuntimeError('Training stopped. Inspect runs/*/train.log before resuming.')
    return all('runs/' + arch + ' done ' in report for arch in ARCHS)


def fetch(preview):
    names = ['best.pt'] if preview else ['best.pt', 'epoch200.pt', 'history.json', 'evaluation.json']
    for arch in ARCHS:
        directory = ROOT / 'runs' / arch
        directory.mkdir(parents=True, exist_ok=True)
        sources = [f'{HOST}:{REMOTE}/runs/{arch}/{name}' for name in names]
        subprocess.run(['scp', '-q', *OPTS, *sources, str(directory)], check=True, timeout=180)
    if not preview:
        paths = [f'runs/{arch}/{name}' for arch in ARCHS for name in names]
        hashes = remote('sha256sum ' + ' '.join(paths)).splitlines()
        assert len(hashes) == len(paths)
        for path, line in zip(paths, hashes):
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != line.split()[0]:
                raise ValueError('Checksum mismatch: ' + path)
        (ROOT / 'runs' / 'SHA256SUMS').write_text(chr(10).join(hashes) + chr(10))


def verify(preview):
    import sys
    subprocess.run([sys.executable, str(ROOT / 'evaluate.py')] + (['--preview'] if preview else []), check=True)
    if preview:
        return
    results = json.loads((ROOT / 'runs' / 'evaluation_local.json').read_text())
    for arch in ARCHS:
        directory = ROOT / 'runs' / arch
        history = json.loads((directory / 'history.json').read_text())
        assert [r['epoch'] for r in history] == list(range(1, 201))
        best = max(history, key=lambda row: row['val'])
        server = json.loads((directory / 'evaluation.json').read_text())
        local = [r for r in results if r['arch'] == arch]
        assert len(server) == len(local) == 2
        assert local[0]['epoch'] == best['epoch'] and local[1]['epoch'] == 200
        for a, b in zip(server, local):
            if a['correct'] != b['correct']:
                print('Prediction counts differ', a, b, flush=True)
    print('Finished local CPU evaluation of all six checkpoints.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--status', action='store_true')
    mode.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    for attempt in range(121 if args.wait else 1):
        try:
            ready = progress()
            if args.status:
                break
            if ready or args.preview:
                fetch(args.preview and not ready)
                verify(args.preview and not ready)
                break
            if not args.wait:
                raise SystemExit('Training in progress. Use --wait to fetch when ready.')
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if not args.wait or attempt == 120:
                raise
            print(error, flush=True)
        if attempt == 120:
            raise SystemExit('Wait limit reached. Run sync.py again to collect results.')
        time.sleep(90)
