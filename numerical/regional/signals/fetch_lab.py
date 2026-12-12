"""Download numeric water-tank trajectory tables with published checksum verification.
Use the Zenodo release, DOI 10.5281/zenodo.6802680, Shnapp et al. (2022).
"""
from pathlib import Path
import urllib.request,hashlib,time,sys,json
HERE=Path(__file__).resolve().parent
SCRATCH=HERE.parents[2]/'tmp'/'lab6802680'
MD5=['7a84bc096ca8f7337fa0acf185e056f5','13eef874af856160f92ba5dd2e3b7a11']
def digest(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'md5').hexdigest()
def get(i,api=False):
    assert i in (1,2)
    name='trimmed_'+str(i)
    dest=SCRATCH/name
    if dest.exists():
        assert digest(dest)==MD5[i-1]
        print('already verified',i,flush=True)
        return
    SCRATCH.mkdir(parents=True,exist_ok=True)
    url='https://zenodo.org/records/6802680/files/'+name+'?download=1'
    if api:url='https://zenodo.org/api/records/6802680/files/'+name+'/content'
    temp=SCRATCH/(name+'.partial')
    req=urllib.request.Request(url,headers={'User-Agent':'RegionalExchange-Research/1.0 numeric data verification'})
    begin=time.monotonic();size=0;h=hashlib.sha256()
    with urllib.request.urlopen(req,timeout=140) as response:
        print(response.status,response.headers.get('Content-Length'),flush=True)
        with temp.open('wb') as f:
            while s:=response.read(1048576):
                size+=len(s)
                if size>405000000:raise ValueError(size)
                h.update(s);f.write(s)
                if size%52428800==0:print(name,size,'bytes',round(time.monotonic()-begin,1),flush=True)
    assert digest(temp)==MD5[i-1],(name,size,digest(temp))
    temp.rename(dest)
    print(name,size,h.hexdigest(),flush=True)
if __name__=='__main__':
    for s in sys.argv[1:] or ['1','2']:
        get(int(s[-1]),s.startswith('api'))
