"""Reproduce the three PGFPlots figures of the regional response sections.
All points are read from CSV output. No LaTeX engine or GPU is needed here.
"""
import csv,math,sys
from pathlib import Path
from statistics import mean
def rows(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def series(xy,style,label=''):
    p=''.join('({:.8g},{:.9g})'.format(x,y) for x,y in xy)
    assert p
    if not label:style+=',forget plot'
    return ('\\addplot+['+style+'] coordinates {'+p+'};\n'+
            ('\\addlegendentry{'+label+'}\n' if label else ''))
def axis(options,lines):
    return r"""\begin{minipage}{0.492\textwidth}\centering
\begin{tikzpicture}
\begin{axis}[width=\linewidth,height=5.75cm,
grid=major,grid style={gray!18},axis line style={papermuted},
tick label style={font=\scriptsize},scaled ticks=false,
label style={font=\footnotesize},legend cell align=left,
legend style={font=\scriptsize,draw=none,fill=white,inner sep=2pt},
"""+options+']\n'+''.join(lines)+r"""\end{axis}
\end{tikzpicture}
\end{minipage}"""
def fig(a,b,caption,title):
    return r"""\begin{figure}[htbp]
\centering
"""+a+'\\hfill%\n'+b+'\n\\caption{'+caption+'}\n\\label{fig:'+title+'}\n\\end{figure}'
colors=['paperblue','paperorange','papergreen','black']
styles=['thick,solid,no marks','thick,dashed,no marks','thick,densely dotted,no marks','semithick,dashdotted,no marks']
marks=['mark=*,mark size=1.75pt','mark=square*,mark size=1.55pt']
def active(folder):
    c=rows(folder,'paired_curves')
    p=[r for r in rows(folder,'paired') if r['group']=='equal']
    assert len(c)==420 and len(p)==20
    a=[];b=[]
    seeds=['27','94']+[f'mix{x}' for x in range(101,109)]
    for h,name in enumerate(['Rest','Co-motion']):
        q=[r for r in c if int(r['h'])==h]
        t=sorted(set(float(r['t']) for r in q))
        a.append(series(((u,1000*mean(float(r['delta']) for r in q if float(r['t'])==u)) for u in t),
            colors[h]+','+styles[h],name))
        vals={r['seed']:float(r['relative']) for r in p if int(r['h'])==h}
        b.append(series([(j+1,vals[s]*100) for j,s in enumerate(seeds)],colors[h]+',only marks,'+marks[h],name))
    return fig(axis(r'xlabel={Elapsed time},ylabel={Mean \(10^3(I_e-I_o)\)},xmin=0,xmax=2,xtick={0,.5,1,1.5,2},ymin=-.12,ymax=2.55,legend pos=north west',a),
       axis(r'xlabel={Initial field index},ylabel={Relative change (\%)},xmin=.5,xmax=10.5,xtick={1,...,10},ymin=0,ymax=1.65,legend style={at={(.98,.5)},anchor=east}',b),
       r'Two-way calculation with equal accessible mass. Left, the mean integrated difference at cutoff six develops over time. Right, separate final changes \(100(I_e-I_o)/I_o\) for the archived starts 27 and 94 followed by seeds 101--108. The signs refer to this particular comparison and window.',
       'twoway')
def response(folder):
    z=[r for r in rows(folder,'cohort_curves') if float(r['factor'])==1]
    a=[];b=[]
    for i,(typ,name) in enumerate([('raw','Velocity'),('comp','Corrected'),('force','Impulse'),('cross','Cross term')]):
        q=[r for r in z if r['variable']==typ]
        assert len(q)==85
        a.append(series([(math.log2(float(r['rate'])),100*float(r['change'])) for r in q if -4<=math.log2(float(r['rate']))<=11],
            colors[i]+','+styles[i],name))
    raw=rows(folder,'audit_sampling')
    subset=[r for r in raw if float(r['factor'])==1 and r['stride']=='1']
    b.append(series([(0,0),(20,20)],'papermuted,densely dotted,no marks'))
    for i,name in enumerate(['Prepared','Viscosity sweep']):
        q=[r for r in subset if r['tag'].startswith(('w','nu')[i])]
        assert len(q)==(10,8)[i]
        b.append(series([(100*(float(r['predicted'])/float(r['D'])-1),100*(float(r['raw'])/float(r['D'])-1)) for r in q],
            colors[i]+',only marks,'+marks[i],name))
    return fig(axis(r'xlabel={\(\log_2\lambda\)},ylabel={Contrast (\% of loss per unit mass)},xmin=-4,xmax=11,ymin=-11,ymax=5,xtick={-4,0,4,8},legend pos=south west',a),
        axis(r'xlabel={Predicted bias (\%)},ylabel={Observed bias (\%)},xmin=0,xmax=20,ymin=0,ymax=20,xtick={0,5,10,15,20},ytick={0,5,10,15,20},legend pos=north west',b),
        r'Passive observations. Left, mean odd-minus-even energy divided by \(2M D_\nu\) at \(\kappa=\nu\). The velocity curve is the sum of the corrected, impulse and cross contributions. The corrected curve stays within 0.022 percentage points of zero over the full scan. Right, raw sampling bias at \(h=0.005\) versus the Eulerian prediction. The dotted line is equality. The viscosity sweep uses separate, earlier initial fields.',
        'tracers')
def lab(folder):
    a=[];b=[]
    for i in [1,2]:
        c=[r for r in rows(folder,f'lab{i}_curves') if r['frames']=='64' and r['stride']=='1' and r['kind']=='record']
        p=[r for r in rows(folder,f'sensitivity{i}') if r['method']=='compatible']
        assert len(c)==73 and len(p)==11
        a.append(series([(math.log2(float(r['lag_frames'])),100*float(r['relative'])) for r in c if float(r['lag_frames'])<=64],
            colors[i-1]+','+styles[i-1],'Part '+str(i)))
        b.append(series([(int(r['w']),float(r['max_lag'])) for r in p],
            colors[i-1]+',only marks,'+marks[i-1],'Part '+str(i)))
    return fig(axis(r'xlabel={Kernel lag (frames)},ylabel={Change relative to even heat (\%)},xmin=-1,xmax=6,ymin=-6,ymax=6.5,xtick={-1,0,1,2,3,4,5,6},xticklabels={0.5,1,2,4,8,16,32,64},legend pos=south east',a),
        axis(r'xlabel={Hypothetical fit width (frames)},ylabel={Peak lag (frames)},xmin=4,xmax=26,ymin=1,ymax=56,ymode=log,log basis y=2,xtick={5,9,13,17,21,25},ytick={1,2,4,8,16,32},yticklabels={1,2,4,8,16,32},legend pos=south east',b),
        r'Water-tank observations \cite{shnapp}. Left, the kernel lag is the location of the weight maximum. A subframe label still uses only observed data. Right, lag maximizing the unnormalized difference on a fixed subset of longer tracks. The dominant peak switches to a much longer lag at widths 15 or 17. These variants test sensitivity to processing.',
        'processing')
def make(root):return {'COUPLED_FIG':active(root/'cores'),'RESPONSE_FIG':response(root/'signals'),'LAB_FIG':lab(root/'signals')}
if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'reference'/'regional'
    for k,v in make(root).items():print('%',k,'\n'+v)
