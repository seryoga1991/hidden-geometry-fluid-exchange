"""Matched instantaneous power through two resolved solenoidal ports in periodic 3D flow."""
import argparse
import json
from pathlib import Path

import numpy as np


A0, B0, C0, D0 = 1.0, 0.4, -0.6, 0.8
POWER, OMEGA, HORIZON = 0.1, 0.65, 0.2
AXES = (0, 1, 2)


class PeriodicFlow:
    def __init__(self, n):
        self.n = n
        k = np.fft.fftfreq(n, 1/n)
        rk = np.fft.rfftfreq(n, 1/n)
        self.k = np.stack(np.meshgrid(k, k, rk, indexing="ij"), axis=-1)
        self.k2 = np.sum(self.k**2, axis=-1)
        self.inverse = np.divide(1., self.k2, out=np.zeros_like(self.k2), where=self.k2>0)
        self.keep = (3*np.max(abs(self.k), axis=-1) < n)
        self.low = self.k2 <= 1
        self.weights = np.full(rk.size, 2.)
        self.weights[[0,-1]] = 1.
        g = np.arange(n)*2*np.pi/n
        x, y, z = np.meshgrid(g, g, g, indexing="ij")
        zero = np.zeros_like(x)
        self.b1 = self.fft(np.stack((np.sin(y), zero, zero), axis=-1))*self.low[...,None]
        self.b2 = self.fft(np.stack((zero, zero, np.sin(x)), axis=-1))*self.low[...,None]
        data = np.stack((A0*np.sin(y), D0*np.sin(z),
                         B0*np.sin(x) + C0*np.sin(y)*np.cos(x)), axis=-1)
        self.initial = self.fft(data)*self.keep[..., None]
        assert abs(self.inner(self.initial,self.b1)*2-A0) < 1e-12
        assert abs(self.inner(self.initial,self.b2)*2-B0) < 1e-12
        assert np.max(abs(np.sum(self.k*self.initial,axis=-1))) < 1e-13

    def fft(self, values):
        return np.fft.rfftn(values, axes=AXES, norm="forward")

    def physical(self, modes):
        return np.fft.irfftn(modes, s=(self.n,)*3, axes=AXES, norm="forward")

    def inner(self, left, right):
        return float(np.sum(np.real(left.conj()*right)*self.weights[None,None,:,None]))

    def advection(self, u):
        omega = self.physical(1j*np.cross(self.k,u))
        nonlinear = self.fft(np.cross(self.physical(u),omega))*self.keep[..., None]
        gradient = self.k*(self.inverse*np.sum(self.k*nonlinear,axis=-1))[...,None]
        return nonlinear-gradient

    def measure(self, u, sign, nu):
        nonlinear = self.advection(u)
        a, b = 2*self.inner(self.b1,u), 2*self.inner(self.b2,u)
        radius2 = a*a+b*b
        if radius2 < 1e-8:
            raise RuntimeError("The constant-power law is undefined near zero port velocity.")
        f1 = 2*POWER*a/radius2 - sign*OMEGA*b
        f2 = 2*POWER*b/radius2 + sign*OMEGA*a
        force = f1*self.b1 + f2*self.b2
        diffused = self.k2[...,None]*u
        data = np.array((self.inner(u,force), nu*self.inner(u,diffused),
                         -self.inner(u*self.low[...,None],nonlinear)))
        return nonlinear - nu*diffused + force, data, radius2

    def run(self, dt, sign, nu):
        u = self.initial.copy()
        energy0 = self.inner(u,u)/2
        integrals = np.zeros(3)
        start_rates = self.measure(u,sign,nu)[1]
        flux_trace = []
        flux_samples = []
        power_error, min_radius2 = 0., np.inf
        sample_stride = round(.05/dt)
        for step in range(round(HORIZON/dt)):
            k1,r1,s1 = self.measure(u,sign,nu)
            k2,r2,s2 = self.measure(u+dt*k1/2,sign,nu)
            k3,r3,s3 = self.measure(u+dt*k2/2,sign,nu)
            k4,r4,s4 = self.measure(u+dt*k3,sign,nu)
            rates = np.array([r1,r2,r3,r4])
            if len(flux_trace) < 3:
                flux_trace.append(float(r1[2]))
            if step % sample_stride == 0:
                flux_samples.append(dict(t=round(step*dt,10),flux=float(r1[2])))
            min_radius2 = min(min_radius2,s1,s2,s3,s4)
            power_error = max(power_error,float(np.max(abs(rates[:,0]-POWER))))
            u += dt*(k1+2*k2+2*k3+k4)/6
            integrals += dt*(r1+2*r2+2*r3+r4)/6
        end_rates = self.measure(u,sign,nu)[1]
        flux_samples.append(dict(t=HORIZON,flux=float(end_rates[2])))
        energy = self.inner(u,u)/2
        return dict(energy=float(energy), flux=float(end_rates[2]),
                    integrated_flux=float(integrals[2]), work=float(integrals[0]),
                    heat=float(integrals[1]),
                    energy_error=float(energy-energy0-integrals[0]+integrals[1]),
                    max_stage_power_error=power_error, min_port_velocity_squared=float(min_radius2),
                    initial_flux=float(start_rates[2]),flux_samples=flux_samples,
                    start_slope=float((-3*flux_trace[0]+4*flux_trace[1]-flux_trace[2])/(2*dt)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("two_ports.json"))
    args=parser.parse_args()
    cases=[]
    exact_flux=-A0*B0*C0/4
    exact_contrast=-OMEGA*C0*(A0*A0-B0*B0)/2
    for n,dt,nu in [(12,.01,.025),(16,.01,.025),(16,.005,.025),(24,.005,.025),(16,.005,.00625)]:
        solver=PeriodicFlow(n)
        plus,minus=(solver.run(dt,s,nu) for s in (1,-1))
        for report in (plus,minus):
            assert abs(report["initial_flux"]-exact_flux)<1e-12
            assert report["max_stage_power_error"]<1e-12
            assert abs(report["energy_error"])<1e-9
        values=dict(grid=n,dt=dt,nu=nu,plus=plus,minus=minus,
                    slope_contrast=plus["start_slope"]-minus["start_slope"],
                    end_flux_contrast=plus["flux"]-minus["flux"],
                    integrated_flux_contrast=plus["integrated_flux"]-minus["integrated_flux"])
        assert abs(values["slope_contrast"]-exact_contrast)<5e-5
        cases.append(values)
        print(n, dt, nu, values["slope_contrast"], values["end_flux_contrast"],
              values["integrated_flux_contrast"],flush=True)
    results=dict(initial_profiles=dict(A=A0,B=B0,C=C0,D=D0),horizon=HORIZON,
                 power=POWER,omega=OMEGA,squared_cutoff=1,exact_initial_flux=exact_flux,
                 exact_initial_slope_contrast=exact_contrast,cases=cases)
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
