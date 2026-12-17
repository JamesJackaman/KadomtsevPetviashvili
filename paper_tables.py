'''
The tables of the paper, saved to plots/, and the largest deviation in the
mass and energy of each run
'''
import numpy as np
import pickle
import glob

import setup

#Norms in the headers
linf_l2 = r'\ell^\infty(\leb{2})'
linf_h1 = r'\ell^\infty(\sobh{1})'
l2_l2 = r'\leb{2}(\leb{2})'

#Initial conditions and sigma2 of the benchmarks
genus2, cnoidal = 2, 1
kp1, kp2 = -1, 1

def load(filename):
    file = open(filename,'rb')
    data = pickle.load(file)
    file.close()
    return data

#Load the levels of a benchmark
def load_levels(direction,ic,sigma2,degree):
    return load('data/benchmark_%s_%s_%s_%s.pickle' % (direction,ic,sigma2,degree))['levels']

#Write x as a times 10^b
def sci(x):
    m, e = ('%.2e' % x).split('e')
    return r'$%s \times 10^{%d}$' % (m,int(e))

#Norm of e in a header
def norm(space,e):
    return r'$\norm{%s}{%s}$' % (space,e)

#Rows of a benchmark with the errors in keys and their EOC
def rows(levels,first,keys):
    out = ''
    for i in range(len(levels)):
        level = levels[i]
        if i==0:
            row = first + ['%s' % level['n']]
        else:
            row = ['']*len(first) + ['%s' % level['n']]
        for key in keys:
            row.append(sci(level['enorm'+key]))
            if i==0:
                row.append('--')
            else:
                row.append('%.2f' % level['eoc'+key])
        out += '  ' + ' & '.join(row) + ' \\\\\n'
    return out

#Save a table, with lines between the blocks of rows
def write_table(name,columns,header,blocks):
    filename = 'plots/%s.tex' % name
    file = open(filename,'w')
    file.write('\\begin{tabular}{%s}\n  \\toprule\n  %s \\\\\n  \\midrule\n' % (columns,header))
    file.write('  \\midrule\n'.join(blocks))
    file.write('  \\bottomrule\n\\end{tabular}\n')
    file.close()
    print('Table saved as %s' % filename)

#Order in t, x and y for the genus two solution under KP-I
def direction_tables():
    blocks = []
    for q in [1,2,3]:
        blocks.append(rows(load_levels('t',genus2,kp1,q),['%s' % q],['','l2','w','wl2']))
    write_table('ordert','cccccccccc','$q$ & $N$ & %s & EOC & %s & EOC & %s & EOC & %s & EOC'
                % (norm(linf_l2,'e_u'),norm(l2_l2,'e_u'),norm(linf_l2,'e_w'),norm(l2_l2,'e_w')),blocks)

    errors = '%s & EOC & %s & EOC & %s & EOC' % (norm(linf_l2,'e_u'),norm(linf_h1,'e_u'),norm(linf_l2,'e_w'))
    blocks = []
    for p in [1,3,5]:
        blocks.append(rows(load_levels('x',genus2,kp1,p),['%s' % p],['','h1','w']))
    write_table('orderx','cccccccc','$p$ & $M_x$ & ' + errors,blocks)

    blocks = []
    for r in [1,2,3,4,5]:
        blocks.append(rows(load_levels('y',genus2,kp1,r),['%s' % r],['','h1','w']))
    write_table('ordery','cccccccc','$r$ & $M_y$ & ' + errors,blocks)

#Order in x and y together for both exact solutions
def exact_table():
    blocks = []
    for (name,ic,sigma2,degree) in [('Genus two, \\kptwo{}',genus2,kp2,1),('Genus two, \\kptwo{}',genus2,kp2,3),
                                    ('Cnoidal, \\kpone{}',cnoidal,kp1,3),('Cnoidal, \\kptwo{}',cnoidal,kp2,3)]:
        blocks.append(rows(load_levels('xy',ic,sigma2,degree),[name,'$(%s,%s)$' % (degree,degree)],['','h1','w']))
    write_table('exact','llccccccc','Solution & $(p,r)$ & $M_x$ & %s & EOC & %s & EOC & %s & EOC'
                % (norm(linf_l2,'e_u'),norm(linf_h1,'e_u'),norm(linf_l2,'e_w')),blocks)

#Summary of the EOC between the last two levels of each benchmark
def order_table():
    u = []
    w = []
    second = []
    for (direction,ic,sigma2,degrees) in [('t',genus2,kp1,[1,2,3]),('x',genus2,kp1,[1,3,5]),
                                          ('y',genus2,kp1,[1,2,3,4,5]),('xy',genus2,kp2,[1,3]),
                                          ('xy',cnoidal,kp1,[3]),('xy',cnoidal,kp2,[3])]:
        for degree in degrees:
            last = load_levels(direction,ic,sigma2,degree)[-1]
            u.append('%.2f' % last['eoc'])
            w.append('%.2f' % last['eocw'])
            #Error of u in L2(L2) for t and in l^infty(H1) for x and y
            if direction=='t':
                second.append('%.2f' % last['eocl2'])
            else:
                second.append('%.2f' % last['eoch1'])

    filename = 'plots/order.tex'
    file = open(filename,'w')
    file.write(order_header % linf_l2)
    file.write('  EOC in $u$ & ' + ' & '.join(u) + ' \\\\\n')
    file.write('  EOC in $w$ & ' + ' & '.join(w) + ' \\\\\n')
    file.write(order_middle % (l2_l2,linf_h1))
    file.write('  EOC in $u$ & ' + ' & '.join(second) + ' \\\\\n')
    file.write('  \\bottomrule\n\\end{tabular}\n')
    file.close()
    print('Table saved as %s' % filename)

#Headers of order.tex
order_header = r'''\setlength{\tabcolsep}{4pt}\begin{tabular}{l*{3}{c}@{\hskip 14pt}*{3}{c}@{\hskip 14pt}*{5}{c}@{\hskip 14pt}*{2}{c}@{\hskip 14pt}*{2}{c}}
  \toprule
  Solution & \multicolumn{13}{c@{\hskip 14pt}}{Genus two} & \multicolumn{2}{@{}c}{Cnoidal} \\
  \cmidrule(l{4pt}r{14pt}){2-14} \cmidrule(l{0pt}r{4pt}){15-16}
  Equation & \multicolumn{11}{c@{\hskip 14pt}}{\kpone{}} & \multicolumn{2}{@{}c@{\hskip 14pt}}{\kptwo{}} & \kpone{} & \kptwo{} \\
  \cmidrule(l{4pt}r{14pt}){2-12} \cmidrule(l{0pt}r{14pt}){13-14} \cmidrule(l{0pt}r{4pt}){15-16}
  Direction & \multicolumn{3}{c@{\hskip 14pt}}{$t$} & \multicolumn{3}{@{}c@{\hskip 14pt}}{$x$} & \multicolumn{5}{@{}c@{\hskip 14pt}}{$y$} & \multicolumn{2}{@{}c@{\hskip 14pt}}{$x$ and $y$} & \multicolumn{2}{@{}c}{$x$ and $y$} \\
  \cmidrule(l{4pt}r{14pt}){2-4} \cmidrule(l{0pt}r{14pt}){5-7} \cmidrule(l{0pt}r{14pt}){8-12} \cmidrule(l{0pt}r{14pt}){13-14} \cmidrule(l{0pt}r{4pt}){15-16}
  Degree & 1 & 2 & 3 & 1 & 3 & 5 & 1 & 2 & 3 & 4 & 5 & 1 & 3 & 3 & 3 \\
  \midrule
   & \multicolumn{15}{c}{$%s$} \\
  \cmidrule(l{4pt}r{4pt}){2-16}
'''
order_middle = r'''  \midrule
   & \multicolumn{3}{c@{\hskip 14pt}}{$%s$} & \multicolumn{12}{@{}c}{$%s$} \\
  \cmidrule(l{4pt}r{14pt}){2-4} \cmidrule(l{0pt}r{4pt}){5-16}
'''

#Print the largest deviation in mass and energy of each run
def deviations():
    def deviation(F):
        return max(abs(np.array(F)-F[0]))

    for filename in sorted(glob.glob('data/*.pickle')):
        data = load(filename)
        if 'levels' in data:
            runs = data['levels']
        elif 'energy' in data:
            runs = [data]
        else:
            continue
        mass = max([deviation(run['mass']) for run in runs])
        energy = max([deviation(run['energy']) for run in runs])
        print('%s: deviation in mass %.1e and energy %.1e' % (filename,mass,energy))


if __name__=="__main__":
    for table in (direction_tables,exact_table,order_table,deviations):
        try:
            table()
        except Exception as e:
            print('%s failed with' % table.__name__)
            print('Error : ' + str(e))
