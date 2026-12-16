import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch, time, json, argparse
from pathlib import Path
from mnist_cpu import models, batch, prepare, read_data, split_ids
from evaluate import evaluate
from torch.nn import functional as F
root=Path(__file__).resolve().parent

def save(obj,p):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(p)

def train(arch):
    n=10
    assert torch.version.cuda is None
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    d=root/'runs'/arch
    d.mkdir(parents=True,exist_ok=True)
    x,y=read_data('train')
    names=list('0123456789')
    ids,val=split_ids(y)
    model=models[arch](n).to(memory_format=torch.channels_last)
    lr,eta,wd,smooth=(.003,.0004,0.,0.) if arch=='cnn' else (.002,.00015,.025,.05)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,200,eta_min=eta)
    best=-1;start=1;history=[]
    resume=d/'resume.pt'
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        model.load_state_dict(ck['weights'])
        opt.load_state_dict(ck['opt'])
        scheduler.load_state_dict(ck['scheduler'])
        torch.set_rng_state(ck['rng'])
        best=ck['best'];history=ck['history'];start=len(history)+1
    print(arch,n,torch.__version__,start,flush=True)
    for epoch in range(start,201):
        t=time.monotonic();model.train();total=0.
        current=opt.param_groups[0]['lr']
        for b in ids[torch.randperm(len(ids))].split(256):
            z=prepare(batch(x,b),augment=True)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(z),y[b],label_smoothing=smooth)
            loss.backward();opt.step()
            total+=loss.item()*len(b)
        scheduler.step();model.eval()
        with torch.inference_mode():
            logits=torch.cat([model(prepare(batch(x,b))) for b in val.split(256)])
            assert torch.isfinite(logits).all()
            acc=(logits.argmax(1)==y[val]).sum().item()/len(val)
            threshold=logits.softmax(1).amax(1).sort().values[250].item()
        info=dict(arch=arch,classes=n,epoch=epoch,max_epochs=200,seed=42,labels=names,
            train_n=len(ids),val_n=len(val),val_accuracy=acc,threshold=threshold,
            dataset='MNIST',input='grayscale float NCHW 28x28 [0,1]',preprocess='zero pad 2, repeat 3 channels',augmentation='shift +/-3 px',lr=lr,eta_min=eta,weight_decay=wd,
            label_smoothing=smooth,batch_size=256,torch=str(torch.__version__),threads=8)
        state=dict(weights=model.state_dict(),info=info)
        if acc>best:
            save(state,d/'best.pt');best=acc
        if epoch==200:save(state,d/'epoch200.pt')
        history.append(dict(epoch=epoch,val=acc,best=best,loss=total/len(ids),lr=current,seconds=round(time.monotonic()-t,2)))
        save(dict(**state,opt=opt.state_dict(),scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),best=best,history=history),resume)
        (d/'history.json').write_text(json.dumps(history))
        print(epoch,acc,best,history[-1]['seconds'],flush=True)
    rows=evaluate(d)
    tmp=d/'evaluation.tmp'
    tmp.write_text(json.dumps(rows,indent=2))
    tmp.replace(d/'evaluation.json')
    print('Finished',rows,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Train one MNIST model for 200 epochs on CPU')
    parser.add_argument('arch',choices=models)
    args=parser.parse_args()
    train(args.arch)
