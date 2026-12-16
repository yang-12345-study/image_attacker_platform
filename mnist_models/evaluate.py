import argparse
import json
from mnist_cpu import ROOT, models, load_mnist, read_data, batch, torch


@torch.inference_mode()
def evaluate(directory, files=('best.pt', 'epoch200.pt'), data=None):
    x, y = read_data('t10k') if data is None else data
    results = []
    for filename in files:
        model, info = load_mnist(directory / filename)
        assert info['arch'] == directory.name
        if filename == 'epoch200.pt':
            assert info['epoch'] == 200
        scores = torch.cat([model(batch(x, b)) for b in torch.arange(len(x)).split(256)])
        assert scores.shape == (10000, 10) and torch.isfinite(scores).all()
        correct = int((scores.argmax(1) == y).sum())
        results.append(dict(arch=info['arch'], checkpoint=filename, epoch=info['epoch'],
                            val_accuracy=info['val_accuracy'], test_n=len(y), correct=correct,
                            test_accuracy=correct / len(y), torch=str(torch.__version__)))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true', help='Check only the current best snapshots')
    args = parser.parse_args()
    torch.set_num_threads(8)
    data = read_data('t10k')
    rows = []
    for arch in models:
        d = ROOT / 'runs' / arch
        rows.extend(evaluate(d, ('best.pt',) if args.preview else ('best.pt', 'epoch200.pt'), data))
        for row in rows:
            if row['arch'] == arch:
                print(arch, row['checkpoint'], row['epoch'], row['correct'], '/ 10000', flush=True)
    output = ROOT / 'runs' / ('preview.json' if args.preview else 'evaluation_local.json')
    output.write_text(json.dumps(rows, indent=2))
