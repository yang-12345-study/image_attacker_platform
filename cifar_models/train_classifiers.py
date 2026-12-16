from cifar import LocalCNN
import torch
from torch import nn
from torch.nn import functional as F

def conv(a,b,s=1):
    return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.ReLU())

class Block(nn.Module):
    def __init__(self,a,b,s):
        super().__init__()
        self.path=nn.Sequential(conv(a,b,s),nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b))
        self.skip=nn.Identity() if a==b else nn.Sequential(nn.Conv2d(a,b,1,s,bias=False),nn.BatchNorm2d(b))
    def forward(self,x):
        return F.relu(self.path(x)+self.skip(x))

class ResNet18(nn.Sequential):
    def __init__(self,n):
        layers=[conv(3,16,2)]
        a=16
        for b in (16,32,64,128):
            layers.extend([Block(a,b,1 if a==b else 2),Block(b,b,1)])
            a=b
        super().__init__(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(a,n))
    def forward(self,x):
        return super().forward((x-.48)/.25)

class SmallViT(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.patch=nn.Sequential(conv(3,24,2),conv(24,48,2),conv(48,64,2))
        self.pos=nn.Parameter(torch.randn(1,16,64)*.02)
        self.blocks=nn.Sequential(*[nn.TransformerEncoderLayer(64,4,128,.05,'gelu',batch_first=True,norm_first=True) for _ in range(3)])
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,n))
    def forward(self,x):
        tokens=self.patch((x-.48)/.25).flatten(2).transpose(1,2)
        return self.head(self.blocks(tokens+self.pos).mean(1))

models={'cnn':LocalCNN,'resnet18_narrow':ResNet18,'vit_conv64':SmallViT}

def load_model(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    info=ck['info']
    m=models[info['arch']](info['classes'])
    m.load_state_dict(ck['weights'],strict=True)
    return m.eval().to(memory_format=torch.channels_last),info

def batch(x,b):
    return x[b].float().div_(255).contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def accuracy(m,x,y,ids):
    m.eval()
    scores=torch.cat([m(batch(x,b)) for b in ids.split(256)])
    assert torch.isfinite(scores).all()
    return (scores.argmax(1)==y[ids]).sum().item()/len(ids)
