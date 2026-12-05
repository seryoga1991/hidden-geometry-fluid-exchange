"""Burgers from normalized history weights, with a Decimal Fourier heat control."""
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np


def histories(x,t,nu,m=256,images=3):
    """Integrate the heat images on the real covering; return velocity and moments."""
    x=np.atleast_1d(x)
    v=(np.arange(images*m)+.5-images*m/2)*(2*np.pi/m)
    u=np.empty_like(x,dtype=float)
    ux=u.copy()
    u0=u.copy()
    var=u.copy()
    log_heat=u.copy()
    for start in range(0,len(x),64):
        keep=slice(start,start+64)
        a=x[keep,None]+v
        logw=-(np.cos(a)+v**2/(2*t))/(2*nu)
        peak=logw.max(axis=1,keepdims=True)
        w=np.exp(logw-peak)
        sums=w.sum(axis=1,keepdims=True)
        log_heat[keep]=peak[:,0]+np.log(sums[:,0]*(2*np.pi/m)/np.sqrt(4*np.pi*nu*t))
        w/=sums
        vmean=(w*v).sum(axis=1)
        var[keep]=(w*(v-vmean[:,None])**2).sum(axis=1)
        u[keep]=-vmean/t
        ux[keep]=1/t-var[keep]/(2*nu*t*t)
        u0[keep]=-(w*np.sin(a)).sum(axis=1)
    return u,ux,u0,var,log_heat


def decimal_modes(t,nu):
    """Positive Taylor series for I_n; no path-integral quadrature is used."""
    dn=Decimal(str(nu))
    dt=Decimal(str(t))
    beta=1/(2*dn)
    kmax=math.ceil(math.sqrt((2*float(beta)+65*math.log(10))/(t*nu)))+2
    guard=Decimal(10)**(-55)
    lead=Decimal(1)
    modes=[]
    for n in range(kmax+1):
        term=lead
        coeff=lead
        j=0
        while True:
            j+=1
            term*=beta*beta/(4*j*(j+n))
            coeff+=term
            if term < guard:
                break
        modes.append((1 if n==0 else 2*(-1)**n)*coeff*(-dn*dt*n*n).exp())
        lead*=beta/(2*(n+1))
    return modes


def decimal_trig(x):
    cos=cn=Decimal(1)
    sin=sn=x
    for j in range(1,145):
        cn*=-x*x/((2*j)*(2*j-1))
        sn*=-x*x/((2*j+1)*(2*j))
        cos+=cn
        sin+=sn
    return cos,sin


def heat_control(x,t,nu):
    with localcontext() as ctx:
        ctx.prec=85
        modes=decimal_modes(t,nu)
        answer=[]
        for v in x:
            cx,sx=decimal_trig(Decimal(str(v)))
            c,s=Decimal(1),Decimal(0)
            z=dz=ddz=Decimal(0)
            for k,coef in enumerate(modes):
                z+=coef*c
                dz-=k*coef*s
                ddz-=k*k*coef*c
                c,s=c*cx-s*sx,s*cx+c*sx
            d=Decimal(str(nu))
            answer.append([float(-2*d*dz/z),float(-2*d*(ddz/z-(dz/z)**2))])
    return np.array(answer).T


def two_stage(xs,t,nu):
    """Check the intermediate time s=t/2 using only positive periodic weights."""
    s=t/2
    grid=np.arange(512)*2*np.pi/512-np.pi
    us,_,_,_,logz=histories(grid,s,nu)
    direct=histories(xs,t,nu)[0]
    deviations=[]
    for x,target in zip(xs,direct):
        diff=x-grid
        weight=sum(np.exp(-(diff+2*np.pi*k)**2/(4*nu*(t-s)))
                   for k in range(-2,3))
        p=weight*np.exp(logz-logz.max())
        deviations.append(abs(p@us/p.sum()-target))
    return max(deviations)


def volume(t,nu,n,m,offset):
    x=(np.arange(n)+offset)*2*np.pi/n-np.pi
    u,ux,u0,_,_=histories(x,t,nu,m)
    return dict(loss=float(2*np.pi*nu*np.mean(ux*ux)),
                energy=float(np.pi*np.mean(u*u)),u0_check=float(np.max(np.abs(u-u0))))


def inner_layer(astar):
    """Normalized weights in a shrinking neighborhood of the shock at t=2."""
    t=2.
    speed=astar/t
    zz=np.linspace(-6.,6.,49)
    target_probability=1/(1+np.exp(-speed*zz))
    target_shape=speed**4/(4*np.cosh(speed*zz/2)**4)
    ans=[]
    for nu in (.02,.01,.005,.0025,.00125):
        x=nu*zz
        _,ux,_,_,_=histories(x,t,nu,384)
        a=(np.arange(1536)+.5-768)*2*np.pi/512
        logw=-(np.cos(a)+(x[:,None]-a)**2/(2*t))/(2*nu)
        w=np.exp(logw-logw.max(axis=1,keepdims=True))
        p=w[:,a>0].sum(axis=1)/w.sum(axis=1)
        ans.append(dict(nu=nu,max_probability_error=float(np.max(abs(p-target_probability))),
                        max_scaled_density_error=float(np.max(abs((nu*ux)**2-target_shape)))))
    return ans


def main():
    xs=np.array([-2.8,-.68,-.075,0.,.13,.71,2.3,3.1])
    controls=[]
    for t in (.5,2.):
        for nu in (.1,.05,.02):
            u,ux,u0,_,_=histories(xs,t,nu)
            f,fx=heat_control(xs,t,nu)
            step=1.e-4
            fd=(histories(xs-2*step,t,nu)[0]-8*histories(xs-step,t,nu)[0]+
                8*histories(xs+step,t,nu)[0]-histories(xs+2*step,t,nu)[0])/(12*step)
            row=dict(t=t,nu=nu,velocity_error=float(max(abs(u-f))),
                     derivative_error=float(max(abs(ux-fx))),finite_diff_error=float(max(abs(ux-fd))),
                     initial_velocity_identity=float(max(abs(u-u0))),
                     intermediate_time_error=float(two_stage(xs,t,nu)))
            assert max(row[k] for k in ('velocity_error','derivative_error',
                       'initial_velocity_identity','intermediate_time_error'))<1e-10
            assert row['finite_diff_error']<1e-8
            controls.append(row)
    lo,hi=.1,np.pi
    for _ in range(70):
        mid=(lo+hi)/2
        if 2*np.sin(mid)>mid:
            lo=mid
        else:
            hi=mid
    astar=(lo+hi)/2
    exact=(2*np.sin(astar))**3/12
    rows=[]
    for t in (.5,2.):
        for nu in (.1,.05,.02,.01,.005,.0025,.00125):
            n=max(256,2**math.ceil(math.log2(14/nu)))
            coarse=volume(t,nu,n,256,.25)
            fine=volume(t,nu,2*n,384,.5)
            _,ux,_,var,_=histories([0.],t,nu,512,5)
            short=histories(xs,t,nu,256,3)
            long=histories(xs,t,nu,512,5)
            image_error=float(max(np.max(abs(a-b)) for a,b in zip(short[:4],long[:4])))
            # Signed derivative of total energy, independent of the variance readout.
            dt=1.e-4
            left=volume(t-dt,nu,n,256,.25)['energy']
            right=volume(t+dt,nu,n,256,.25)['energy']
            budget_error=abs((right-left)/(2*dt)+fine['loss'])
            rows.append(dict(t=t,nu=nu,n_fine=2*n,a_per_period=384,
                             integrated_loss=fine['loss'],mean_loss=fine['loss']/(2*np.pi),
                             loss_grid_change=abs(fine['loss']-coarse['loss']),
                             energy_balance_error=budget_error,cover_change=image_error,
                             initial_velocity_error=fine['u0_check'],
                             variance_at_origin=float(var[0]),gradient_at_origin=float(ux[0])))
            assert abs(fine['loss']-coarse['loss'])<2e-7
            assert budget_error<1.e-6
            assert image_error<1.e-8
            print(t,nu,fine['loss'],budget_error,flush=True)
    out=dict(domain_length=2*np.pi,first_shock_time=1,postshock_labels=[-astar,astar],
             preshock_loss_over_nu_limit=8*np.pi*(1/np.sqrt(.75)-1),
             postshock_inviscid_integrated_loss=exact,postshock_inviscid_mean_loss=exact/(2*np.pi),
             independent_heat_checks=controls,convergence=rows,inner_layer=inner_layer(astar))
    Path(__file__).resolve().with_name('hopf_cole_results.json').write_text(
        json.dumps(out,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
