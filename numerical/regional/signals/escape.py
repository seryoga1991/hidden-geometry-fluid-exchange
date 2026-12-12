"""Exact laminar counterexample. Energy is supplied at the vanishing spatial scale.
Carrier u=alpha^(-1/2) sin(pi t) sin(k y) e_x, alpha=nu k^2.
"""
from contrast import *
def G(t,a):
    # Integrated cross-covariance density, analytic in the lag.
    r=np.pi*t;T=1-t
    return .25*np.exp(-a*t)*((np.pi**2/a-a)*T*np.cos(r)-(np.pi/a+a/np.pi)*np.sin(r)-4*np.pi*T*np.sin(r)/2)
def direct(t,a):
    x=lambda u:np.pi*np.cos(np.pi*u)/np.sqrt(a)
    y=lambda u:np.sqrt(a)*np.sin(np.pi*u)
    return .5*np.exp(-a*t)*integrate.quad(lambda u:(x(u)+y(u))*(x(u+t)-y(u+t)),0.,1-t)[0]
def energy(s,a):
    # Q(s)=D+int exp(-s*t) G(t) dt. Integrate exactly via complex moments.
    h=np.asarray(s)+a-1j*np.pi
    j0=(1-np.exp(-h))/h
    j1=(1-j0)/h
    return .25+.25*((np.pi**2/a-a)*j1.real-(np.pi/a+a/np.pi)*j0.imag-2*np.pi*j1.imag)
def loop(a,scale,q):
    r,w=modes(q)
    return energy(np.asarray(scale)[...,None]*r,a)@w
def main():
    out=[];curves=[]
    linear=np.linspace(-30,42,6401)
    rates=np.exp(linear)
    low=1.
    for a in [1,2,4,8,16,32,64,128,256,512,1024,4096,65536]:
        for t in (0.,.01/a,.25/a,1./a):
            assert abs(G(t,a)-direct(t,a))<2.e-10
        assert abs(energy(0.,a))<1e-10
        e=loop(a,rates,1);o=loop(a,rates,2)
        contrast=o-e
        k=np.argmax(contrast)
        area=integrate.simpson(contrast,x=linear)
        assert abs(area-Z()/4)<1.e-8
        z=lambda l:sum(s*(w@(1/(1+l*r))) for s,(r,w) in [(1,modes(1)),(-1,modes(2))])*.25
        row=dict(alpha=a,nu=1/a,k=a,energy=.25/a,force_L2_sq=(a+np.pi**2/a)/4,dissipation=.25,
            rate_one=energy(1.,a),scale_matched=energy(a,a),
            fixed_contrast=loop(a,1.,2)-loop(a,1.,1),matched_contrast=loop(a,a,2)-loop(a,a,1),
            matched_limit=z(1.),peak=rates[k],scaled_peak=rates[k]/a,highest=contrast[k],
            measured_area=area,recovered=area/Z())
        out.append(row)
        for t in np.arange(-8.,8.001,.0625):
            d=2.**t
            curves.append(dict(alpha=a,relative_rate=d,rate=d*a,observed=loop(a,d*a,2)-loop(a,d*a,1),asymptote=z(d)))
        print(a,row['rate_one'],row['matched_contrast'],row['matched_limit'],row['recovered'])
    write('escape',out);write('escape_curve',curves)
if __name__=='__main__':main()
