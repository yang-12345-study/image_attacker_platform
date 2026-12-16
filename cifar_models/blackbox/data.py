"""Load either the repository's official tar archives or verified test batches."""

import hashlib
import pickle

import numpy as np
import torch

from cifar import archive, stratified


# Verify the original Python distribution before unpickling uncompressed batches.
BATCHES = {
    10: ('cifar-10-batches-py', 'test_batch', 'batches.meta',
         'f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831',
         'f962466ef690d46b226450fb9aadc74ba4bc64a76aa526b5827fe4bc5c7125cb'),
    100: ('cifar-100-python', 'test', 'meta',
          '4b67687d9933c4db8f0831104447f15b93774f4f464bd0516f0f0f2ac83b7864',
          'a5d4786345c961390f865e93b434dbd5c6904ce880667e0cb888c97d449f28b9'),
}


def verified_batch(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected CIFAR checksum: {path}')
    return pickle.loads(data, encoding='latin1')


def test_data(n, extracted):
    if extracted is None:
        return archive(n)
    directory, test, meta, test_hash, meta_hash = BATCHES[n]
    root = extracted / directory
    batch = verified_batch(root / test, test_hash)
    names = verified_batch(root / meta, meta_hash)
    prefix = '' if n == 10 else 'fine_'
    x = torch.from_numpy(np.asarray(batch['data']).reshape(10000, 3, 32, 32))
    return x, torch.tensor(batch[prefix + 'labels']), names[prefix + 'label_names']


def sample_ids(labels, n, per_class):
    if not 1 <= per_class <= 10000 // n:
        raise ValueError('Too many or too few samples per class')
    return stratified(labels, n)[:, :per_class].T.reshape(-1).tolist()
