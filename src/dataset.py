# ShapeNet car-only dataset: 48 cars; object-disjoint 32/8/8; research use only.
# Adapted from the executed Colab section 19. Requires authorized HF_TOKEN.
from pathlib import Path
import os, io, re, zipfile, requests, hashlib, json, random
import numpy as np, trimesh
from numba import njit
ROOT=Path(os.environ.get('GHOST_DATA_ROOT','data/ghost_car_v2'))
N,L,SPAN=64,28,.72
EDGES=np.linspace(-.75,.75,L+1); CENTERS=(EDGES[:-1]+EDGES[1:])/2
GRID=(np.arange(N)+.5)*2*SPAN/N-SPAN
VIEWS=[(a,15 if i%2==0 else 30) for i,a in enumerate(range(0,360,45))]

@njit
def raster(q,faces,n):
    d=np.full((n,n),-np.inf)
    for tri in faces:
        a,b,c=q[tri[0]],q[tri[1]],q[tri[2]]
        x0=max(0,int(np.ceil(min(a[0],b[0],c[0])))); x1=min(n-1,int(np.floor(max(a[0],b[0],c[0]))))
        y0=max(0,int(np.ceil(min(a[1],b[1],c[1])))); y1=min(n-1,int(np.floor(max(a[1],b[1],c[1]))))
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-10: continue
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/den
                w=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/den
                if u>=-1e-7 and w>=-1e-7 and u+w<=1.0000001:
                    z=u*a[2]+w*b[2]+(1-u-w)*c[2]
                    if z>d[y,x]: d[y,x]=z
    return d

def basis(az,el):
    a,e=np.deg2rad([az,el]); front=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])
    right=np.array([-np.sin(a),np.cos(a),0.]); up=np.cross(front,right)
    return np.stack([right,up,front],axis=1)

def render_obj(raw):
    mesh=trimesh.load(io.BytesIO(raw),file_type='obj',force='mesh',process=False,skip_materials=True)
    v=np.asarray(mesh.vertices)[:,[0,2,1]]*np.array([1,-1,1]); f=np.asarray(mesh.faces,dtype=np.int64)
    assert len(f)>100 and np.isfinite(v).all()
    ext=np.ptp(v,axis=0).max(); assert ext>0
    v=(v-(v.max(0)+v.min(0))/2)/ext
    masks=[]
    for az,el in VIEWS:
        q=v@basis(az,el); q[:,:2]=(q[:,:2]+SPAN)*N/(2*SPAN)-.5
        d=raster(q,f,N); finite=np.isfinite(d)
        z=np.searchsorted(EDGES,d,side='right')-1
        m=(z[None]==np.arange(L)[:,None,None])&finite[None]
        assert m.any() and np.array_equal(m.sum(0)>0,finite)
        masks.append(m.astype(np.uint8))
    return np.stack(masks)

URL='https://huggingface.co/datasets/ShapeNet/ShapeNetCore/resolve/main/02958343.zip'
class RangeFile(io.RawIOBase):
    def __init__(self,session):
        self.session=session; self.name='02958343.zip'; self.pos=0; self.downloaded=0
        _,self.length=self.chunk(0,0)
    def chunk(self,a,b):
        n=b-a+1
        if n>32*1024**2 or self.downloaded+n>256*1024**2: raise RuntimeError('Range download cap reached')
        with self.session.get(URL,headers={'Range':f'bytes={a}-{b}'},stream=True,timeout=(12,45)) as r:
            m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
            if r.status_code!=206 or not m or (int(m[1]),int(m[2]))!=(a,b): raise RuntimeError(f'Range response not usable: HTTP {r.status_code}')
            data=r.raw.read(n)
            if len(data)!=n: raise EOFError('short range response')
        self.downloaded+=n; return data,int(m[3])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        self.pos=max(0,(0,self.pos,self.length)[whence]+offset); return self.pos
    def read(self,n=-1):
        n=min(n if n>=0 else self.length-self.pos,self.length-self.pos)
        if n<=0: return b''
        data,_=self.chunk(self.pos,self.pos+n-1); self.pos+=n; return data

def build():
    token=os.environ.get('HF_TOKEN')
    if not token:
        try:
            from google.colab import userdata
            token=userdata.get('HF_TOKEN')
        except Exception as e:
            raise RuntimeError('Set HF_TOKEN with approved ShapeNet access.') from e
    ROOT.mkdir(parents=True,exist_ok=True)
    session=requests.Session(); session.headers.update({'Authorization':'Bearer '+token.strip(),'Accept-Encoding':'identity'})
    manifest_path=ROOT/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    assert all((ROOT/(m['id']+'.npz')).is_file() for m in manifest)
    seen={m['sha256'] for m in manifest}; used={m['id'] for m in manifest}
    with RangeFile(session) as remote, zipfile.ZipFile(remote) as z:
        choices={i.filename.split('/')[-3]:i for i in z.infolist() if i.filename.endswith('/models/model_normalized.obj') and 40000<i.file_size<3000000}
        ids=sorted(choices); random.Random(20261224).shuffle(ids)
        for oid in ids:
            if len(manifest)>=48: break
            if oid in used or oid=='198d8e274c59511b36a1a31af8f59': continue
            raw=z.read(choices[oid]); digest=hashlib.sha256(raw).hexdigest()
            if digest in seen: continue
            try: masks=render_obj(raw)
            except (ValueError,AssertionError,IndexError) as err:
                print('Skip invalid mesh',oid,type(err).__name__,flush=True); continue
            i=len(manifest); split='train' if i<32 else 'val' if i<40 else 'test'
            np.savez_compressed(ROOT/(oid+'.npz'),masks=masks)
            manifest.append(dict(id=oid,split=split,sha256=digest,source=choices[oid].filename,nonempty=int(masks.any((2,3)).sum())))
            seen.add(digest); used.add(oid)
            manifest_path.write_text(json.dumps(manifest,indent=2))
            print(f'{len(manifest):02d}/48 | {split} | {oid[:8]} | cumulative {remote.downloaded/2**20:.1f} MiB',flush=True)
    assert len(manifest)==48 and len(seen)==48
    assert {s:sum(m['split']==s for m in manifest) for s in ('train','val','test')}=={'train':32,'val':8,'test':8}
    print('DATASET_READY',len(manifest),'objects;',sum(m['nonempty'] for m in manifest),'nonempty slices;',48*8,'views.')

if __name__=='__main__': build()
