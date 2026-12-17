'''
The figures as they appear in the paper, drawn with mpl_helper.py by Matthew
West, which needs LaTeX. Run from the root of the repository, replacing the
figures of paper_plots.py in plots/
'''
#Global imports
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
from matplotlib.lines import Line2D

#Local imports
import mpl_helper
sys.path.insert(0,'./')
from linear_stability import panels
from paper_plots import load, positive, evaluate, fu, fw
from solutions import gamma
import setup

#Titles at the size of the other text
matplotlib.rc('axes',titlesize=8)

#Widths in inches (Tests 1 and 2 are scaled up in the paper)
width = 360/72.27
text_width = 469.755/72.27
blue, orange, aqua = '#257de0', '#f47230', '#00b894'

#Tick labels as plain numbers
def plain(v,pos):
    return '$%g$' % v

#Test 1, deviation in the invariants of the cnoidal wave from t = 0
def invariants():
    (fig, axes_array) = mpl_helper.make_fig_array(
        n_vert=1, n_horiz=3, figure_width=width, axis_ratio=0.95,
        left_margin=0.75, right_margin=0.1, bottom_margin=0.72, top_margin=0.22,
        horiz_sep=0.22, share_x_axes=True, share_y_axes=True)
    names = ['mass','momentum','energy']
    #Energy dashed and drawn last, on top of the mass for q = 1
    styles = [(blue,'solid'),(orange,'solid'),('k','dashed')]
    for q in (1,2,3):
        axes = axes_array[0][q-1]
        data = load('data/dynamics_cnoidal_q%s.pickle' % q)
        t = np.array(data['time'])[5::5]
        lines = []
        for i in range(3):
            F = np.array(data[names[i]])
            lines.append(axes.semilogy(t,positive(abs(F-F[0])[5::5]),color=styles[i][0],
                                       linestyle=styles[i][1])[0])
        axes.set_title(r'$q = %d$' % q)
        axes.set_xlabel(r'$t_n$')
        axes.set_xlim(0,100)
        axes.set_xticks([0,50,100])
    axes = axes_array[0][0]
    axes.set_ylim(1e-16,1e1)
    axes.set_yticks([1e-15,1e-10,1e-5,1e0])
    axes.set_ylabel(r'$|\mathcal{F}_{i,h}(%s(t_n)) - \mathcal{F}_{i,h}(%s(t_0))|$' % (fu,fu))
    mpl_helper.remove_fig_array_axes(axes_array)
    labels = []
    for i in range(3):
        labels.append(r'$\mathcal{F}_{%d,h}$' % (i+1))
    fig.legend(lines,labels,loc='lower center',ncol=3,frameon=False)
    fig.savefig('plots/invariants.pdf')
    plt.close(fig)
    print('Figure saved as plots/invariants.pdf')

#Test 2, (a) the perturbed line soliton under KP-I (solid) and KP-II (dotted)
#against exp(gamma t) (circles), (b) the growth from round-off under KP-II
def growth():
    (fig, axes_array) = mpl_helper.make_fig_array(
        n_vert=1, n_horiz=2, figure_width=width, axis_ratio=1.2,
        left_margin=0.6, right_margin=0.1, bottom_margin=0.45, top_margin=0.22,
        horiz_sep=0.8, share_x_axes=False, share_y_axes=False)
    ells = [(2*np.pi/40,r'2\pi/40',blue),(0.2,'0.2',orange),(0.24,'0.24',aqua)]
    axes = axes_array[0][0]
    for ell, name, colour in ells:
        data = load('data/transverse_%s_-1.pickle' % ell)
        a = np.array(data['normuy'])
        axes.semilogy(data['time'],a/a[0],color=colour,label=r'$\ell = %s$' % name)
        t = np.arange(0,20.01,2.0)
        axes.semilogy(t,np.exp(gamma(ell)*t),linestyle='none',marker='o',markersize=3.5,
                      markerfacecolor='none',markeredgecolor='k',markeredgewidth=0.6)
        data = load('data/transverse_%s_1.pickle' % ell)
        a = np.array(data['normuy'])
        axes.semilogy(data['time'],a/a[0],color=colour,linestyle='dotted')
    axes.semilogy([],[],color='k',label='KP-I')
    axes.semilogy([],[],color='k',linestyle='dotted',label='KP-II')
    axes.semilogy([],[],linestyle='none',marker='o',markersize=3.5,markerfacecolor='none',
                  markeredgecolor='k',markeredgewidth=0.6,label=r'$e^{\gamma(\ell) t}$')
    axes.set_xlim(0,20)
    axes.set_xticks([0,5,10,15,20])
    axes.set_ylim(0.5,1e3)
    axes.set_xlabel(r'$t_n$')
    axes.set_ylabel(r'$\Vert \partial_y %s \Vert / \Vert \partial_y %s(0) \Vert$' % (fu,fu))
    axes.set_title('(a) Perturbed line soliton')
    axes.legend(loc='upper left',ncol=2,frameon=False,handlelength=1.8,columnspacing=1.0)

    #Plot from t_1, as W is zero at t = 0
    axes = axes_array[0][1]
    d = load('data/dynamics_roundoff.pickle')
    s = load('data/dynamics_roundoff_stable.pickle')
    p1 = load('data/dynamics_roundoff_p1.pickle')
    axes.semilogy(d['time'][1:],d['normw'][1:],color='k',label=r'$M_y = 48$')
    axes.semilogy(s['time'][1:],s['normw'][1:],color=blue,label=r'$M_y = 32$')
    axes.semilogy(p1['time'][1:],p1['normw'][1:],color=orange,linestyle=(0,(4,2)),label=r'$p = 1$')
    axes.set_ylim(1e-16,1e3)
    axes.set_yticks([1e-15,1e-10,1e-5,1e0])
    axes.set_xlim(0,4)
    axes.set_xlabel(r'$t_n$')
    axes.set_ylabel(r'$\Vert %s \Vert$' % fw)
    axes.set_title('(b) Growth from round-off')
    axes.legend(loc='upper left',frameon=False,handlelength=1.8)
    for axes in axes_array[0]:
        axes.minorticks_on()
    fig.savefig('plots/growth.pdf')
    plt.close(fig)
    print('Figure saved as plots/growth.pdf')

#Build the unstable region as one path
def region(Mxs,Mys,bad):
    vertices = []
    codes = []
    for j in range(len(Mxs)):
        blocks = []
        for My in Mys[bad[:,j]]:
            if blocks and blocks[-1][1]==My-0.5:
                blocks[-1][1] = My+0.5
            else:
                blocks.append([My-0.5,My+0.5])
        a, b = Mxs[j]-1, Mxs[j]+1
        for (c, d) in blocks:
            vertices += [(a,c),(b,c),(b,d),(a,d),(a,c)]
            codes += [Path.MOVETO,Path.LINETO,Path.LINETO,Path.LINETO,Path.CLOSEPOLY]
    return Path(vertices,codes)

#Test 2, stability of the linearisation under KP-II on each mesh
def stability():
    grey = '#a6a6a6'
    circle = {'linestyle': 'none', 'marker': 'o', 'markersize': 3.6, 'markerfacecolor': 'white',
              'markeredgecolor': 'k', 'markeredgewidth': 0.7}
    #Extra margin on the left and right to centre the panels
    side = 0.5*((width-0.9)/4+0.13)
    (fig, axes_array) = mpl_helper.make_fig_array(
        n_vert=2, n_horiz=3, figure_width=width, axis_ratio=1.0,
        left_margin=0.45+side, right_margin=0.06+side, bottom_margin=0.56, top_margin=0.2,
        horiz_sep=0.13, vert_sep=0.28, share_x_axes=True, share_y_axes=True)
    data = load('data/maps.pickle')
    ticks = [5,10,20,40,80]
    for i in range(len(panels)):
        title, tests, meshes = panels[i]
        axes = axes_array[1-i//3][i%3]
        axes.set_xscale('log',base=2)
        axes.set_yscale('log',base=2)
        axes.set_xlim(2.2,150)
        axes.set_ylim(2.2,150)
        if data['maps'][i].any():
            axes.add_patch(PathPatch(region(data['Mx'],data['My'],data['maps'][i]),facecolor=grey,
                                     edgecolor='none',zorder=1))
        for (Mx,My) in meshes:
            axes.plot(Mx,My,zorder=7,**circle)
        #Name the tests by subsection, as in the paper
        axes.set_title(title.replace('Test ','§6.'))
        axes.set_xticks(ticks)
        axes.set_yticks(ticks)
        axes.xaxis.set_major_formatter(FuncFormatter(plain))
        axes.yaxis.set_major_formatter(FuncFormatter(plain))
        axes.xaxis.set_minor_locator(NullLocator())
        axes.yaxis.set_minor_locator(NullLocator())
        axes.tick_params(axis='both',which='both',pad=3)
    for i in range(3):
        axes_array[0][i].set_xlabel('$M_x$',labelpad=2)
    for i in range(2):
        axes_array[i][0].set_ylabel('$M_y$',labelpad=2)
    mpl_helper.remove_fig_array_axes(axes_array)
    handles = [Patch(facecolor=grey,edgecolor='none',label='unstable'),
               Patch(facecolor='white',edgecolor='0.45',linewidth=0.4,label='stable'),
               Line2D([],[],label='simulated',**circle)]
    #Centre the legend below the panels
    centre = 0.5*(axes_array[0][0].get_position().x0+axes_array[0][2].get_position().x1)
    fig.legend(handles=handles,loc='lower center',ncol=3,bbox_to_anchor=(centre,0.),frameon=False,handlelength=1.0,
               handletextpad=0.5,columnspacing=1.5,borderaxespad=0.1,borderpad=0.2)
    fig.savefig('plots/stability.pdf')
    plt.close(fig)
    print('Figure saved as plots/stability.pdf')

#Set up axes for two rows of n snapshots and the norm of W
def make_axes(n,ratio,norm_rows):
    #Margins in inches
    left, right, bottom, top = 0.43, 0.08, 0.35, 0.2
    horiz_sep, vert_sep = 0.42, 0.25
    last_sep, norm_left = 0.4, 0.4
    axis_width = (text_width-left-(n-1)*horiz_sep-last_sep-norm_left-right)/(n+1)
    axis_height = ratio*axis_width
    figure_height = top+2*axis_height+vert_sep+bottom
    fig = plt.figure(figsize=(text_width,figure_height))

    #Add axes at the position (x,y) with size (w,h) in inches
    def add_axes(x,y,w,h):
        return fig.add_axes([x/text_width,y/figure_height,w/text_width,h/figure_height])

    snapshots = []
    colourbars = []
    norms = []
    for y in (bottom+(axis_height+vert_sep),bottom):
        for j in range(n):
            x = left+j*(axis_width+horiz_sep)
            snapshots.append(add_axes(x,y,axis_width,axis_height))
            colourbars.append(add_axes(x+axis_width+0.03,y,0.05,axis_height))
        if norm_rows==2:
            norms.append(add_axes(text_width-right-axis_width,y,axis_width,axis_height))
    if norm_rows==1:
        norms.append(add_axes(text_width-right-axis_width,bottom,axis_width,2*axis_height+vert_sep))
    return fig, snapshots, colourbars, norms

#Plot U at time t on the window [x0,x0+lx) x [y0,y0+ly)
def snapshot(axes,cax,data,t,x0,y0,vmax,tick):
    x = x0 + (np.arange(400)+0.5)*data['lx']/400
    y = y0 + (np.arange(400)+0.5)*data['ly']/400
    im = axes.pcolormesh(x,y,evaluate(data,t,x,y),cmap='RdBu_r',vmin=-vmax,vmax=vmax,
                         shading='nearest',rasterized=True)
    cb = plt.colorbar(im,cax=cax)
    cb.solids.set_rasterized(True)
    cb.set_ticks([-tick,0,tick])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(plain))
    cax.tick_params(pad=2,labelsize=7)

#Set ticks, with labels on the outer snapshots
def snapshot_ticks(snapshots,xticks,xlabels,yticks,ylabels):
    n = len(snapshots)//2
    for k in range(2*n):
        axes = snapshots[k]
        axes.tick_params(pad=3)
        if k>=n:
            axes.set_xticks(xticks,labels=xlabels)
            axes.set_xlabel('$x$',labelpad=1)
        else:
            axes.set_xticks(xticks,labels=[])
        if k%n==0:
            axes.set_yticks(yticks,labels=ylabels)
            axes.set_ylabel('$y$',labelpad=2)
        else:
            axes.set_yticks(yticks,labels=[])

#Norm of W against time, with circles at the times of the snapshots
def norm_panel(axes,data,tticks):
    t, w = np.array(data['time']), np.array(data['normw'])
    times = sorted(data['snaps'])
    axes.plot(t,w,color='k')
    axes.plot(times,np.interp(times,t,w),linestyle='none',marker='o',markersize=3.5,markerfacecolor='w',
              markeredgecolor='k',markeredgewidth=0.9,zorder=5,clip_on=False)
    axes.set_xlim(0,t[-1])
    axes.set_xticks(tticks)
    axes.yaxis.set_major_formatter(FuncFormatter(plain))
    axes.tick_params(pad=3)
    axes.set_ylabel(r'$\Vert %s \Vert$' % fw,labelpad=2)

#Snapshots of U and the norm of W under KP-I (top) and KP-II (bottom)
def both_equations(name,x0,scales,xticks,xlabels,yticks,ylabels,tticks,wticks,wmax):
    fig, snapshots, colourbars, norms = make_axes(4,1.,2)
    for i, equation in ((0,'KP-I'),(1,'KP-II')):
        data = load('data/dynamics_%s_kp%s.pickle' % (name,i+1))
        times = sorted(data['snaps'])
        for j in range(4):
            k = 4*i+j
            snapshot(snapshots[k],colourbars[k],data,times[j],x0,0.,*scales[k])
            snapshots[k].set_title('%s, $t = %g$' % (equation,times[j]),pad=3)
        norm_panel(norms[i],data,tticks)
        norms[i].set_title(equation,pad=3)
        norms[i].set_yticks(wticks)
        norms[i].set_ylim(0,wmax)
    snapshot_ticks(snapshots,xticks,xlabels,yticks,ylabels)
    norms[0].set_xticklabels([])
    norms[1].set_xlabel('$t_n$',labelpad=1)
    fig.savefig('plots/%s.pdf' % name,dpi=600)
    plt.close(fig)
    print('Figure saved as plots/%s.pdf' % name)

#Test 3, the bent line soliton
def bent():
    scales = [(0.6,0.3),(1.75,0.8),(2.5,1),(0.6,0.3),
              (0.6,0.3),(0.6,0.3),(0.6,0.3),(0.6,0.3)]
    both_equations('bent',10.,scales,[10,30,50],['$10$','$30$','$50$'],[0,20,40],['$0$','$20$','$40$'],
                   [0,20,40],[0,1,2],2.2)

#Test 3, the resonant waves
def resonant():
    ticks = [0,np.pi,2*np.pi]
    labels = ['$0$',r'$\pi$',r'$2\pi$']
    both_equations('resonant',0.,8*[(0.36,0.2)],ticks,labels,ticks,labels,[0,5,10,15],[0,0.5,1],1.1)

#Test 3, the trigonometric waves under KP-I
def trig():
    fig, snapshots, colourbars, norms = make_axes(3,0.5,1)
    data = load('data/dynamics_trig.pickle')
    times = sorted(data['snaps'])
    scales = [(0.75,0.4),(0.75,0.4),(0.75,0.4),(2.25,1),(2.25,1),(0.75,0.4)]
    for k in range(6):
        snapshot(snapshots[k],colourbars[k],data,times[k],5.,-5.,*scales[k])
        snapshots[k].set_title('$t = %g$' % times[k],pad=3)
    snapshot_ticks(snapshots,[5,25,45],['$5$','$25$','$45$'],[-5,5,15],['$-5$','$5$','$15$'])
    axes = norms[0]
    norm_panel(axes,data,[0,20,40,60])
    axes.set_yscale('log')
    axes.yaxis.set_major_locator(FixedLocator([0.1,0.2,0.5,1,2]))
    axes.yaxis.set_minor_locator(NullLocator())
    axes.yaxis.set_major_formatter(FuncFormatter(plain))
    axes.set_ylim(0.05,3)
    axes.set_xlabel('$t_n$',labelpad=1)
    fig.savefig('plots/trig.pdf',dpi=600)
    plt.close(fig)
    print('Figure saved as plots/trig.pdf')


if __name__=="__main__":
    for figure in (invariants,growth,stability,bent,trig,resonant):
        try:
            figure()
        except Exception as e:
            print('%s failed with' % figure.__name__)
            print('Error : ' + str(e))
