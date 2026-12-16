"""CPU-only classroom baseline. Read only the two known local archives."""
from pathlib import Path
import os, hashlib, pickle, tarfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
MD5 = {10:'c58f30108f718f92721af3b95e74349a',100:'eb9058c3a382ffc7106e4002c42a8d85'}

def archive(n, train=False):
    path = Path(os.environ.get('CIFAR_DATA', ROOT.parent)) / f'cifar-{n}-python.tar.gz'
    with path.open('rb') as f:
        if hashlib.md5(f.read()).hexdigest()!=MD5[n]:
            raise ValueError(f'Archive checksum mismatch: {path}')
    meta, key = ('batches.meta','label_names') if n==10 else ('meta','fine_label_names')
    label = 'labels' if n==10 else 'fine_labels'
    wanted = ([f'data_batch_{i}' for i in range(1,6)] if n==10 else ['train']) if train else ['test_batch' if n==10 else 'test']
    data = {}
    with tarfile.open(path,'r|gz') as tf:
        for member in tf:
            name=member.name.split('/')[-1]
            if name in wanted+[meta] and member.isfile():
                data[name]=pickle.loads(tf.extractfile(member).read(),encoding='latin1')
    x = np.concatenate([data[k]['data'] for k in wanted]).reshape(-1,3,32,32)
    y = np.concatenate([data[k][label] for k in wanted]).astype('int64')
    names=data[meta][key]
    assert len(names)==n and len(x)==len(y)==(50000 if train else 10000)
    return torch.from_numpy(x), torch.from_numpy(y), names

def stratified(y,n):
    rng=np.random.Generator(np.random.PCG64(42))
    return np.stack([rng.permutation(np.flatnonzero(y.numpy()==c)) for c in range(n)])

class LocalCNN(nn.Module):
    def __init__(self,n):
        super().__init__()
        layers=[]
        for a,b in [(3,32),(32,64),(64,96)]:
            layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
        self.net=nn.Sequential(*layers,nn.Flatten(),nn.Linear(384,n))
    def forward(self,x):
        return self.net((F.avg_pool2d(x,2)-0.48)/0.25)
