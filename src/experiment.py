"""Reproducible, modularized implementation of Colab sections 23,25,26,30/31."""
import argparse, csv, json, math, time, os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from .dataset import ROOT, N, L, VIEWS, GRID, CENTERS, basis
from .models import CarLiteUnfoldV3,TransUNet64,loss_fn_v3,gi,tv_batch

RATES=(.01,.02,.05);COUNTS=[math.ceil(N*N*r) for r in RATES]; BATCH=64
THRESHOLDS=(.1,.2,.3,.4,.5,.6,.7,.8,.9)
RUN_ROOT=Path(os.environ.get('GHOST_RUN_ROOT','runs'))

def dataset(split):
    manifest=json.loads((ROOT/'manifest.json').read_text())
    assert len(manifest)==48 and len({m['sha256'] for m in manifest})==48
    assert [sum(m['split']==s for m in manifest) for s in ('train','val','test')]==[32,8,8]
    rows=[m for m in manifest if m['split']==split]
    xs=np.stack([np.load(ROOT/(m['id']+'.npz'))['masks'] for m in rows])
    assert xs.shape[1:]==(8,L,N,N)
    return torch.from_numpy(xs.reshape(-1,N*N)),rows

def matrix(seed,device):
    return torch.randn((COUNTS[-1],N*N),generator=torch.Generator().manual_seed(seed)).to(device)/N

def measure(x,a,seed=None):
    y=x@a.T; sigma=.02*y.square().mean(1,keepdim=True).sqrt().clamp_min(1e-6)
    noise=torch.randn_like(y) if seed is None else torch.randn(y.shape,generator=torch.Generator().manual_seed(seed),dtype=y.dtype).to(x.device)
    return y+sigma*noise

def object_iou(raw,X,t):
    p=raw>=t;y=X.bool();nz=y.any(1);i=((p&y).sum(1)/(p|y).sum(1).clamp_min(1)).reshape(-1,8*L)
    m=nz.reshape_as(i);return ((i*m).sum(1)/m.sum(1).clamp_min(1)).numpy()

@torch.no_grad()
def infer(X,mat,k,seed,fn,device,micro=64):
    a=mat[:k];pp=[];elapsed=0.
    for j in range(0,len(X),BATCH):
        x=X[j:j+BATCH].float().to(device);b=measure(x,a,seed+j)
        if device.type=='cuda':torch.cuda.synchronize()
        t0=time.perf_counter()
        p=torch.cat([fn(a,b[q:q+micro]).float() for q in range(0,len(b),micro)])
        if device.type=='cuda':torch.cuda.synchronize()
        elapsed+=time.perf_counter()-t0;pp.append(p.cpu())
    raw=torch.cat(pp);assert torch.isfinite(raw).all()
    return raw,1000*elapsed/len(X)

def train(name,epochs,device):
    tr,train_rows=dataset('train');val,_=dataset('val')
    assert set(tr.unique().tolist())=={0,1}
    nonempty=torch.where(tr.bool().any(1))[0];empty=torch.where(~tr.bool().any(1))[0]
    mats=[matrix(7221+i,device) for i in range(3)];av=matrix(92271,device)
    torch.manual_seed(20261225)
    trans=name=='transunet';micro=16 if trans else 64
    model=(TransUNet64() if trans else CarLiteUnfoldV3()).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003 if trans else .001,weight_decay=1e-4)
    run=RUN_ROOT/name;run.mkdir(parents=True,exist_ok=True)
    (run/'protocol.json').write_text(json.dumps(dict(model=name,parameters=sum(p.numel() for p in model.parameters()),epochs=epochs,lr=.0003 if trans else .001,batch=BATCH,micro=micro,train_seeds=[7221,7222,7223],validation_seed=92271,test_seed=99271,noise_rms=.02,known_depth_bins=True),indent=2))
    # Original TransUNet preflight uses the same network without changing weights.
    # Its training-mode BatchNorm statistics intentionally match the Colab sequence.
    if trans:
        xx=tr[nonempty[:micro]].float().to(device);aa=mats[0][:COUNTS[0]];bb=measure(xx,aa,1)
        hh=model.logits(aa,bb);assert hh.shape==xx.shape and torch.isfinite(hh).all()
        F.binary_cross_entropy_with_logits(hh.float(),xx).backward()
        assert model.head.weight.grad.abs().sum()>0
        opt.zero_grad(set_to_none=True);del xx,aa,bb,hh
    best=-1;hist=[]
    for ep in range(1,epochs+1):
        model.train();t0=time.perf_counter();total=0.;n=0
        sel=torch.cat([nonempty,empty[torch.randperm(len(empty))[:min(len(empty),len(nonempty)//2)]]]);sel=sel[torch.randperm(len(sel))]
        for j in range(0,len(sel),BATCH):
            idx=sel[j:j+BATCH];x=tr[idx].float().to(device);step=j//BATCH;k=COUNTS[(step+ep)%3];a=mats[(step//3+ep)%3][:k];b=measure(x,a)
            opt.zero_grad(set_to_none=True);ll=0.
            if trans:
                pos=x.bool().any(1);pw=(1-x.mean()).div(x.mean().clamp_min(.005)).clamp(1,30).detach();n_pos=pos.sum().clamp_min(1)
                for q in range(0,len(x),micro):
                    xq=x[q:q+micro];pq=pos[q:q+micro]
                    h=model.logits(a,b[q:q+micro]).float();p=h.sigmoid()
                    loss=F.binary_cross_entropy_with_logits(h,xq,pos_weight=pw,reduction='sum')/x.numel()
                    if pq.any():loss=loss+(1-(2*(p[pq]*xq[pq]).sum(1)+1)/(p[pq].sum(1)+xq[pq].sum(1)+1)).sum()/n_pos
                    assert torch.isfinite(loss) and torch.isfinite(h).all()
                    loss.backward();ll+=float(loss.detach())
            else:
                loss=loss_fn_v3(model.logits(a,b),x);assert torch.isfinite(loss);loss.backward();ll=loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();total+=ll*len(idx);n+=len(idx)
        model.eval();v=[]
        for k in COUNTS:
            p,_=infer(val,av,k,2026,model,device,micro)
            choices=[(float(object_iou(p,val,t).mean()),-float((p[~val.bool().any(1)]>=t).any(1).float().mean()),t) for t in THRESHOLDS]
            v.append(max(choices))
        score=float(np.mean([q[0] for q in v]));row=dict(epoch=ep,loss=total/n,validation=v,mean=score,seconds=time.perf_counter()-t0);hist.append(row)
        print(name,row,flush=True)
        if score>best:
            best=score;torch.save(model.state_dict(),run/'best.tmp');(run/'best.tmp').replace(run/'best.pt')
            (run/'validation_selection.json').write_text(json.dumps(row,indent=2))
        (run/'history.json').write_text(json.dumps(hist,indent=2))
    print('TRAINING_COMPLETE',name,best)

def cloud(masks):
    masks=np.asarray(masks).reshape(8,L,N,N);ps=[]
    for v,(az,el) in enumerate(VIEWS):
        layer,row,col=np.nonzero(masks[v])
        ps.append(np.column_stack([GRID[col],GRID[row],CENTERS[layer]])@basis(az,el).T)
    p=np.concatenate(ps);assert np.isfinite(p).all()
    return np.unique(np.round(p/.018).astype(np.int32),axis=0)*.018 if len(p) else p

def cloud_metrics(p,ref):
    if not len(p):return dict(precision=0.,recall=0.,fscore=0.,symmetric_distance=None,points=0)
    d1=cKDTree(ref).query(p)[0];d2=cKDTree(p).query(ref)[0]
    pre=float((d1<=.035).mean());rec=float((d2<=.035).mean())
    return dict(precision=pre,recall=rec,fscore=2*pre*rec/max(pre+rec,1e-9),symmetric_distance=float((d1.mean()+d2.mean())/2),points=len(p))

def save_ply(path,p):
    with path.open('w') as f:
        f.write(chr(10).join(['ply','format ascii 1.0',f'element vertex {len(p)}','property float x','property float y','property float z','end_header','']))
        np.savetxt(f,p,fmt='%.6f')

def evaluate(device,methods):
    import matplotlib.pyplot as plt
    val,_=dataset('val');test,rows=dataset('test');av=matrix(92271,device);at=matrix(99271,device)
    refs=[cloud(x) for x in test.reshape(-1,8*L,N*N)]
    out=RUN_ROOT/'comparison';out.mkdir(parents=True,exist_ok=True)
    all_rows=[];summary=[];figures={}
    for method in methods:
        if method=='GI':fn=gi;micro=64
        elif method=='TV':fn=tv_batch;micro=64
        else:
            name='transunet' if method=='TransUNet64' else 'liteunfold'
            m=(TransUNet64() if name=='transunet' else CarLiteUnfoldV3()).to(device)
            m.load_state_dict(torch.load(RUN_ROOT/name/'best.pt',map_location=device,weights_only=True));m.eval();fn=m;micro=16 if name=='transunet' else 64
        for r,k in zip(RATES,COUNTS):
            vr,_=infer(val,av,k,2026,fn,device,micro)
            threshold=max(THRESHOLDS,key=lambda t:float(object_iou(vr,val,t).mean()))
            raw,ms=infer(test,at,k,123456,fn,device,micro);pred=raw>=threshold
            scores=object_iou(raw,test,threshold);efp=float(pred[~test.bool().any(1)].any(1).float().mean());fs=[]
            for i,(row,mask,ref) in enumerate(zip(rows,pred.reshape(-1,8*L,N*N),refs)):
                p=cloud(mask);metric=cloud_metrics(p,ref);fs.append(metric['fscore'])
                all_rows.append(dict(rate=r,measurements=k,method=method,object=row['id'],slice_iou=float(scores[i]),empty_slice_fp=efp,ms_slice=ms,**metric))
                if i==0:figures[r,method]=p;save_ply(out/f'car_test0_{r:.0%}_{method}.ply',p)
            summary.append(dict(rate=r,measurements=k,method=method,threshold=threshold,slice_iou=float(scores.mean()),fscore=float(np.mean(fs)),empty_fp=efp,ms_slice=ms))
            print(summary[-1],flush=True)
        if method not in ('GI','TV'):del fn,m;torch.cuda.empty_cache()
    save_ply(out/'car_test0_reference_binned.ply',refs[0])
    fig=plt.figure(figsize=(4*(len(methods)+1),9),facecolor='white')
    for i,r in enumerate(RATES):
        for j,method in enumerate(['Reference']+methods):
            ax=fig.add_subplot(3,len(methods)+1,i*(len(methods)+1)+j+1,projection='3d')
            p=refs[0] if method=='Reference' else figures[r,method]
            if len(p):ax.scatter(*p.T,s=1.5,c='#526173',alpha=.75,depthshade=False)
            ax.set(xlim=(-.6,.6),ylim=(-.6,.6),zlim=(-.6,.6));ax.set_box_aspect([1,1,1]);ax.set_proj_type('ortho');ax.view_init(18,50);ax.set_axis_off();ax.set_title(f'{r:.0%} | {method}')
    fig.suptitle('Held-out ShapeNet car 0: known depth bins, same scale');fig.tight_layout();fig.savefig(out/'paired_cars.png',dpi=220);plt.close(fig)
    with (out/'test_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=all_rows[0].keys());w.writeheader();w.writerows(all_rows)
    (out/'test_summary.json').write_text(json.dumps(summary,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','evaluate'])
    p.add_argument('--model',choices=['liteunfold','transunet'],default='liteunfold');p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--methods',nargs='+',choices=['GI','TV','LiteUnfoldV3','TransUNet64'],default=['GI','TV','LiteUnfoldV3','TransUNet64'])
    p.add_argument('--device',default='cuda');a=p.parse_args()
    device=torch.device(a.device);torch.set_num_threads(2)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA GPU required; use --device cpu only for diagnostics.')
    if a.action=='train':train(a.model,a.epochs,device)
    else:evaluate(device,a.methods)
if __name__=='__main__':main()
