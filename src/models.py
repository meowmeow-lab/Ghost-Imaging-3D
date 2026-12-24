"""Networks from the executed Colab comparison, independently implemented."""
import torch
from torch import nn
import torch.nn.functional as F
N=64
class CarLiteUnfoldV3(nn.Module):
    def __init__(self):
        super().__init__(); self.prior=nn.Sequential(nn.Conv2d(3,24,3,padding=1),nn.GroupNorm(4,24),nn.SiLU(),nn.Conv2d(24,24,3,padding=2,dilation=2),nn.GroupNorm(4,24),nn.SiLU(),nn.Conv2d(24,24,3,padding=4,dilation=4),nn.GroupNorm(4,24),nn.SiLU(),nn.Conv2d(24,1,3,padding=1))
    def logits(self,a,b):
        bp=b@a;z=bp/bp.std(1,keepdim=True,unbiased=False).clamp_min(1e-5);h=-3.+.65*z
        for _ in range(3):
            x=h.sigmoid();r=(b-x@a.T)@a;g=r/r.std(1,keepdim=True,unbiased=False).clamp_min(1e-5)
            p=self.prior(torch.stack([x,z,g],1).reshape(-1,3,N,N)).reshape(-1,N*N)
            h=h+.20*g+.65*p
        return h
    def forward(self,a,b):
        h=self.logits(a,b); return torch.where(b.square().mean(1,keepdim=True).sqrt()<1e-6,torch.zeros_like(h),h.sigmoid())

class DoubleConv(nn.Module):
    def __init__(self,cin,cout):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.BatchNorm2d(cout),nn.LeakyReLU(inplace=True),nn.Conv2d(cout,cout,3,padding=1),nn.BatchNorm2d(cout),nn.LeakyReLU(inplace=True))
    def forward(self,x):return self.net(x)

class AttentionBlock(nn.Module):
    def __init__(self,c=1024):
        super().__init__();self.norm1=nn.LayerNorm(c);self.norm2=nn.LayerNorm(c);self.mha=nn.MultiheadAttention(c,16,batch_first=True);self.mlp=nn.Sequential(nn.Linear(c,c),nn.LeakyReLU(),nn.Linear(c,c))
    def forward(self,x):
        z=self.norm1(x);x=x+self.mha(z,z,z,need_weights=False)[0];return x+self.mlp(self.norm2(x))

class TransUNet64(nn.Module):
    # 64x64 adaptation of the architecture described in Carjz/Ghost_Image/models.py.
    def __init__(self):
        super().__init__();ch=[64,128,256,512,1024];self.enc=nn.ModuleList([DoubleConv(a,b) for a,b in zip([1]+ch[:-1],ch)]);self.attn=nn.Sequential(*[AttentionBlock(1024) for _ in range(6)])
        rev=ch[::-1];self.up=nn.ModuleList([nn.ConvTranspose2d(a,b,2,stride=2) for a,b in zip([1024]+rev[:-1],rev)]);self.dec=nn.ModuleList([DoubleConv(2*c,c) for c in rev]);self.head=nn.Conv2d(64,1,1)
    def logits(self,a,b):
        with torch.autocast(device_type='cuda',enabled=False):
            g=(b-b.mean(1,keepdim=True))@a;g=(g-g.mean(1,keepdim=True))/g.std(1,keepdim=True,unbiased=False).clamp_min(1e-5);x=g.reshape(-1,1,N,N)
        skips=[]
        for block in self.enc:x=block(x);skips.append(x);x=F.max_pool2d(x,2)
        n,c,h,w=x.shape;x=self.attn(x.flatten(2).transpose(1,2)).transpose(1,2).reshape(n,c,h,w)
        for up,dec,skip in zip(self.up,self.dec,reversed(skips)):x=dec(torch.cat([up(x),skip],1))
        return self.head(x).flatten(1)
    def forward(self,a,b):
        p=self.logits(a,b).sigmoid();return torch.where(b.square().mean(1,keepdim=True).sqrt()<1e-6,torch.zeros_like(p),p)

def loss_fn_v3(h,x):
    pos=x.bool().any(1);pw=(1-x.mean()).div(x.mean().clamp_min(.005)).clamp(1,30).detach()
    bce=F.binary_cross_entropy_with_logits(h,x,pos_weight=pw);p=h.sigmoid()
    dice=1-((2*(p[pos]*x[pos]).sum(1)+1)/(p[pos].sum(1)+x[pos].sum(1)+1)).mean() if pos.any() else 0
    return bce+dice

@torch.no_grad()
def gi(a,b):
    g=(b-b.mean(1,keepdim=True))@a
    return (g-g.amin(1,keepdim=True))/(g.amax(1,keepdim=True)-g.amin(1,keepdim=True)).clamp_min(1e-6)

@torch.no_grad()
def tv_batch(a,b,loops=100,lam=.005):
    st=.95/(torch.linalg.matrix_norm(a@a.T,ord=float('inf'))+8).sqrt()
    u=torch.zeros((len(b),N,N),device=b.device);ub=u.clone();px=u.clone();py=u.clone();q=torch.zeros_like(b)
    for _ in range(loops):
        q=(q+st*(ub.flatten(1)@a.T-b))/(1+st)
        dx=torch.zeros_like(u);dy=torch.zeros_like(u);dx[:,:,:-1]=ub[:,:,1:]-ub[:,:,:-1];dy[:,:-1,:]=ub[:,1:,:]-ub[:,:-1,:]
        px=px+st*dx;py=py+st*dy;scale=(px.square()+py.square()).sqrt().div(lam).clamp_min(1);px=px/scale;py=py/scale
        dt=torch.zeros_like(u);dt[:,:,:-1]-=px[:,:,:-1];dt[:,:,1:]+=px[:,:,:-1];dt[:,:-1,:]-=py[:,:-1,:];dt[:,1:,:]+=py[:,:-1,:]
        nxt=(u-st*((q@a).reshape_as(u)+dt)).clamp(0,1);ub=2*nxt-u;u=nxt
    return u.flatten(1)
