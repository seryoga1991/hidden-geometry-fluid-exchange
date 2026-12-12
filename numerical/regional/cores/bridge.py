"""Carrier inputs, observations and fixed body force used by the paired runs."""
import numpy as np
from particle import HERE,sites,coupling,filter_multiplier
from mobile import irfft,rfft
from solver import geometry,project,curl,cross,dot,density,resize
from inputs import snapshot,SEEDS
def pairing(a,b):
    return float(np.sum(geometry(a.shape[-2])[-1]*dot(a.conj(),b).real))

def obs(n):
    k,k2,keep,w=geometry(n)
    mask=keep.copy();mask[0,0,0]=True
    return k,k2,mask,w

def force(n):
    f=np.zeros((3,n,n,n//2+1),complex)
    f[0,0,(4,-4),0]=.5
    return f

def initial(seed,n):
    if seed=='triad':
        x=np.arange(n)*2.*np.pi/n
        u=np.zeros((3,n,n,n))
        u[0]=.43*np.cos(x[None,None,:])
        u[1]=np.cos(x[:,None,None])
        u[2]=np.cos(x[None,:,None])
        return rfft(u)*geometry(n)[2],np.zeros_like(force(n))
    return resize(snapshot('kol_'+seed,16),n)*geometry(n)[2],force(n)

def sample(z,x,filt):
    m=len(x)
    return coupling(irfft(z*filt),x,np.zeros_like(x),np.ones(m)/m,np.zeros(m))[2]
