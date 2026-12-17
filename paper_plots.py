'''
The figures of the paper in plain matplotlib, saved to plots/
'''
import matplotlib
matplotlib.use('pdf')
import matplotlib.pylab as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pickle
import glob

import linear_stability
from solutions import gamma
import setup

#Notation for the fully discrete solution
fu = r'\mathcal{U}'
fw = r'\mathcal{W}'

def load(filename):
    file = open(filename,'rb')
    data = pickle.load(file)
    file.close()
    return data

#Leave non-positive values out of a log scale
def positive(v):
    v = np.array(v)
    return np.where(v>0,v,np.nan)

#Test 1, deviation in the invariants of the cnoidal wave from t = 0
def invariants():
    names = ['mass','momentum','energy']
    styles = ['b-','r-','k--']
    plt.rc('font',size=12)
    fig, axes = plt.subplots(1,3,figsize=(13,4.5),sharey=True)
    for q in (1,2,3):
        data = load('data/dynamics_cnoidal_q%s.pickle' % q)
        t = np.array(data['time'])
        for i in range(3):
            F = np.array(data[names[i]])
            axes[q-1].semilogy(t[5::5],positive(abs(F-F[0])[5::5]),styles[i],linewidth=1.5,
                               label=r'$\mathcal{F}_{%s,h}$' % (i+1))
        axes[q-1].set_title(r'$q = %s$' % q)
        axes[q-1].set_xlabel(r'$t_n$')
        axes[q-1].set_xlim([0,100])
    axes[0].set_ylim([1e-16,1e1])
    axes[0].set_ylabel(r'$|\mathcal{F}_{i,h}(%s(t_n)) - \mathcal{F}_{i,h}(%s(t_0))|$' % (fu,fu))
    axes[0].legend(loc='upper left',fontsize=10)
    plt.tight_layout()
    plt.savefig('plots/invariants.pdf',bbox_inches='tight',pad_inches=0)
    plt.close()
    print('Figure saved as plots/invariants.pdf')

#Test 2, (a) the perturbed line soliton under KP-I (solid) and KP-II (dotted)
#against exp(gamma t), (b) the growth from round-off under KP-II
def growth():
    ells = [(2*np.pi/40,r'2\pi/40'),(0.2,'0.2'),(0.24,'0.24')]
    colours = ['c','m','r']
    plt.rc('font',size=12)
    fig, axes = plt.subplots(1,2,figsize=(13,5))
    for i in range(len(ells)):
        ell = ells[i][0]
        for sigma2, style in ((-1,'-'),(1,':')):
            data = load('data/transverse_%s_%s.pickle' % (ell,sigma2))
            axes[0].semilogy(data['time'],np.array(data['normuy'])/data['normuy'][0],color=colours[i],
                             linestyle=style,linewidth=2)
        t = np.arange(0,20.01,2.)
        axes[0].semilogy(t,np.exp(gamma(ell)*t),'ko',markerfacecolor='none')
        axes[0].semilogy([],[],color=colours[i],linewidth=2,label=r'$\ell = %s$' % ells[i][1])
    axes[0].semilogy([],[],'k-',linewidth=2,label='KP-I')
    axes[0].semilogy([],[],'k:',linewidth=2,label='KP-II')
    axes[0].semilogy([],[],'ko',markerfacecolor='none',label=r'$e^{\gamma(\ell) t}$')
    axes[0].set_xlim([0,20])
    axes[0].set_ylim([0.5,1e3])
    axes[0].set_xlabel(r'$t_n$')
    axes[0].set_ylabel(r'$\Vert \partial_y %s \Vert / \Vert \partial_y %s(0) \Vert$' % (fu,fu))
    axes[0].set_title('(a) Perturbed line soliton')
    axes[0].legend(loc='upper left',ncol=2,fontsize=10)

    #Plot from t_1, as W is zero at t = 0
    for case, style, label in (('roundoff','k',r'$M_y = 48$'),('roundoff_stable','b',r'$M_y = 32$'),
                               ('roundoff_p1','r--',r'$p = 1$')):
        data = load('data/dynamics_%s.pickle' % case)
        axes[1].semilogy(data['time'][1:],data['normw'][1:],style,linewidth=2,label=label)
    axes[1].set_xlim([0,4])
    axes[1].set_ylim([1e-16,1e3])
    axes[1].set_xlabel(r'$t_n$')
    axes[1].set_ylabel(r'$\Vert %s \Vert$' % fw)
    axes[1].set_title('(b) Growth from round-off')
    axes[1].legend(loc='upper left',fontsize=10)
    plt.tight_layout()
    plt.savefig('plots/growth.pdf',bbox_inches='tight',pad_inches=0)
    plt.close()
    print('Figure saved as plots/growth.pdf')

#Test 2, stability of the linearisation under KP-II on each mesh
def stability():
    data = load('data/maps.pickle')
    plt.rc('font',size=12)
    fig, axes = plt.subplots(2,3,figsize=(13,9),sharex=True,sharey=True)
    for i in range(len(linear_stability.panels)):
        title, tests, meshes = linear_stability.panels[i]
        ax = axes[i//3,i%3]
        ax.pcolormesh(data['Mx'],data['My'],data['maps'][i],cmap=ListedColormap(['w','grey']),vmin=0,vmax=1,
                      shading='nearest',rasterized=True)
        for (Mx,My) in meshes:
            ax.plot(Mx,My,'ko',markerfacecolor='w')
        ax.set_xscale('log',base=2)
        ax.set_yscale('log',base=2)
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel(r'$M_x$')
    for ax in axes[:,0]:
        ax.set_ylabel(r'$M_y$')
    ticks = [5,10,20,40,80]
    axes[0,0].set_xlim([2.2,150])
    axes[0,0].set_ylim([2.2,150])
    axes[0,0].set_xticks(ticks,labels=ticks)
    axes[0,0].set_yticks(ticks,labels=ticks)
    handles = [Patch(facecolor='grey',label='unstable'),
               Patch(facecolor='w',edgecolor='k',label='stable'),
               Line2D([],[],color='k',marker='o',markerfacecolor='w',linestyle='none',label='simulated')]
    fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=10)
    plt.tight_layout(rect=(0,0.04,1,1))
    plt.savefig('plots/stability.pdf',bbox_inches='tight',pad_inches=0,dpi=200)
    plt.close()
    print('Figure saved as plots/stability.pdf')

    #Compare with the runs of stability_generator.py
    agree = []
    for filename in sorted(glob.glob('data/stability_*.pickle')):
        run = load(filename)
        w = np.array(run['normw'])
        grows = w.max()>1e3*w[:5].max()
        bad = linear_stability.unstable(run['xdegree'],run['ydegree'],run['lx'],run['ly'],[run['Mx']],[run['My']])
        agree.append(grows==bad[0,0])
    print('The runs agree with the linearisation on %s of %s meshes' % (sum(agree),len(agree)))

#Lagrange basis at the points z on a periodic mesh of [0,1] with nodes nd
def basis(nd,M,z):
    p = len(nd)//M
    #Element of each point
    m = np.floor(z*M).astype(int)
    B = linear_stability.lagrange(np.append(nd[:p]*M,1),z*M-m)[0]
    values = np.zeros((len(z),len(nd)))
    for j in range(p+1):
        values[np.arange(len(z)),(p*m+j) % len(nd)] += B[:,j]
    return values

#Evaluate U at time t on the grid of x and y
def evaluate(data,t,x,y):
    #Scale the box to [0,1)^2, moving nodes at 1 to 0
    xd, yd = np.round(data['x']/data['lx'],10) % 1, np.round(data['y']/data['ly'],10) % 1
    xs, ys = np.unique(xd), np.unique(yd)
    grid = np.zeros((len(ys),len(xs)))
    grid[np.searchsorted(ys,yd),np.searchsorted(xs,xd)] = data['snaps'][t]
    Bx, By = basis(xs,data['Mx'],x/data['lx'] % 1), basis(ys,data['My'],y/data['ly'] % 1)
    return By.dot(grid).dot(Bx.T)

#Plot U at time t on the window [x0,x0+lx) x [y0,y0+ly)
def snapshot(fig,ax,data,t,x0=0.,y0=0.):
    x = x0 + (np.arange(400)+0.5)*data['lx']/400
    y = y0 + (np.arange(400)+0.5)*data['ly']/400
    U = evaluate(data,t,x,y)
    vmax = abs(U).max()
    im = ax.pcolormesh(x,y,U,cmap='RdBu_r',vmin=-vmax,vmax=vmax,shading='nearest',rasterized=True)
    fig.colorbar(im,ax=ax)
    ax.set_title(r'$t = %g$' % t)
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')

#Norm of W against time, with circles at the times of the snapshots
def norm_panel(ax,data):
    t, w = np.array(data['time']), np.array(data['normw'])
    times = sorted(data['snaps'])
    ax.plot(t,w,'k',linewidth=1.5)
    ax.plot(times,np.interp(times,t,w),'ko',markerfacecolor='w')
    ax.set_xlim([0,t[-1]])
    ax.set_ylim([0,1.1*w.max()])
    ax.set_xlabel(r'$t_n$')
    ax.set_ylabel(r'$\Vert %s \Vert$' % fw)

#Snapshots of U and the norm of W under KP-I (top) and KP-II (bottom)
def both_equations(name,x0=0.):
    plt.rc('font',size=12)
    fig, axes = plt.subplots(2,5,figsize=(22,8),constrained_layout=True)
    for i, equation in ((0,'KP-I'),(1,'KP-II')):
        data = load('data/dynamics_%s_kp%s.pickle' % (name,i+1))
        times = sorted(data['snaps'])
        for j in range(4):
            snapshot(fig,axes[i,j],data,times[j],x0=x0)
            axes[i,j].set_title('%s, $t = %g$' % (equation,times[j]))
        norm_panel(axes[i,4],data)
        axes[i,4].set_title(equation)
    plt.savefig('plots/%s.pdf' % name,bbox_inches='tight',pad_inches=0,dpi=200)
    plt.close()
    print('Figure saved as plots/%s.pdf' % name)

#Test 3, the bent line soliton
def bent():
    both_equations('bent',x0=10.)

#Test 3, the resonant waves
def resonant():
    both_equations('resonant')

#Test 3, the trigonometric waves under KP-I
def trig():
    data = load('data/dynamics_trig.pickle')
    times = sorted(data['snaps'])
    plt.rc('font',size=12)
    fig = plt.figure(figsize=(22,6),constrained_layout=True)
    grid = fig.add_gridspec(2,4)
    for k in range(6):
        snapshot(fig,fig.add_subplot(grid[k//3,k%3]),data,times[k],x0=5.,y0=-5.)
    ax = fig.add_subplot(grid[:,3])
    norm_panel(ax,data)
    ax.set_yscale('log')
    ax.set_ylim([0.05,3])
    plt.savefig('plots/trig.pdf',bbox_inches='tight',pad_inches=0,dpi=200)
    plt.close()
    print('Figure saved as plots/trig.pdf')


if __name__=="__main__":
    for figure in (invariants,growth,stability,bent,trig,resonant):
        try:
            figure()
        except Exception as e:
            print('%s failed with' % figure.__name__)
            print('Error : ' + str(e))
