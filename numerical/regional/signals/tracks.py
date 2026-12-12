"""Tab-separated Shnapp et al. water-tank records. Strictly consecutive frames only."""
import numpy as np
from pathlib import Path
import json,time,sys,hashlib
from fetch_lab import SCRATCH,HERE,MD5,digest
DATA=HERE/'data'
DATA.mkdir(exist_ok=True)
def parse(i):
    base=SCRATCH/('trimmed_'+str(i))
    target=base.with_suffix('.npy')
    meta=DATA/('file'+str(i)+'.json')
    if target.exists() and meta.exists():return
    assert digest(base)==MD5[i-1]
    with base.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    a=np.loadtxt(base,dtype=float,usecols=(0,10,1,2,3,4,5,6))
    assert np.isfinite(a).all() and np.max(np.abs(a[:,:2]-np.rint(a[:,:2])))<1e-10
    # Some releases may group linkable and very short tracks in separate blocks.
    part=(np.diff(a[:,0])==0)
    d=np.diff(a[:,1])
    counts=dict(rows=len(a),ids=len(np.unique(a[:,0])),dt=float(1./500),gaps=int(np.sum(part&(d!=1))),
               nonincreasing=int(np.sum(part&(d<=0))),start=a[:,1].min(),end=a[:,1].max(),md5=MD5[i-1],sha256=sha)
    sorted_ok=(a[1:,0]>=a[:-1,0]).all() and counts['nonincreasing']==0
    if not sorted_ok:a=a[np.lexsort((a[:,1],a[:,0]))]
    a[:,2:5]*=.001
    a[:,5:8]*=.5
    start,lens=segments(a)
    counts['reordered']=not sorted_ok
    counts.update(segments=len(start),single=int(np.sum(lens==1)),median=float(np.median(lens)),longest=int(lens.max()),
           rms_speed=float(np.sqrt(np.mean(np.sum(a[:,5:]**2,axis=1)))))
    counts['intervals']={str(m):int(np.sum(lens>m)) for m in (8,16,32,64,128,256,512,1024)}
    np.save(target,a,allow_pickle=False)
    meta.write_text(json.dumps(counts,indent=2))
    print(i,counts,flush=True)
def segments(a):
    s=np.flatnonzero((a[1:,0]!=a[:-1,0])|(a[1:,1]-a[:-1,1]!=1))+1
    return np.r_[0,s],np.diff(np.r_[0,s,len(a)])
def open_lab(i):
    parse(i)
    return np.load(SCRATCH/('trimmed_'+str(i)+'.npy'),mmap_mode='r',allow_pickle=False)
def windows(i,count):
    a=open_lab(i)
    s,l=segments(a)
    # Choose the longest continuous span per track if there are gaps.
    order=np.lexsort((s,-l,a[s,0]))
    v=order[np.r_[True,np.diff(a[s[order],0])!=0]]
    ids=v[l[v]>count]
    begin=s[ids]+(l[ids]-count-1)//2
    raw=a[begin[:,None]+np.arange(count+1)[None,:]]
    if len(raw):
        assert np.all(np.diff(raw[:,:,1])==1) and np.all(np.diff(raw[:,:,0])==0)
    return raw
if __name__=='__main__':
    for i in sys.argv[1:] or [1,2]:parse(int(i))
