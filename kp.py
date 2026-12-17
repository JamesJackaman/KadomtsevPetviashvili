'''
Space-time finite element discretisation of the Kadomtsev-Petviashvili
equation which conserves mass and energy
'''
#Global imports
from firedrake import *
import numpy as np
from irksome import Dt, TimeStepper, ContinuousPetrovGalerkinScheme

#Local imports
from solutions import *
import coordinates

#Problem parameters used if running this script
class default_parameters:
    def __init__(self):
        self.N = 400
        self.dt = Constant(0.1)
        self.Mx = 41
        self.My = 16
        self.lx = 40
        self.ly = 40
        self.degree_x = 3 #Mx*degree_x must be odd for CG, and Mx*(degree_x+1) for DG
        self.degree_y = 2
        self.time_deg = 1
        self.family = 'CG' #CG or DG
        self.ip_penalty = 10. #Only used with DG

        self.tol = 1e-12 #Newton tolerance

        self.sigma2 = 1 #1 for KP-II and -1 for KP-I

        self.initial_condition = soliton

        self.verbose = True #Print the energy deviation after each step
        self.monitor = None #Called as monitor(t,u,v,w) at t = 0 and after each step, stops the run if it returns True
        self.sample_points = None #Points in (0,1) where the monitor is also called inside each step
        self.plots = True #Save snapshots of u and w for ParaView
        self.plots_file = 'plots/kp.pvd'
        self.plots_every = 1 #Number of steps between snapshots

def kp(parameters):
    p = parameters

    if p.family not in ['CG','DG']:
        raise ValueError("Invalid choice of family")
    if p.family=='CG' and (p.degree_x==0 or p.degree_y==0):
        raise ValueError("Degree 0 is only valid for DG")

    #Check the number of dofs in x is odd, otherwise the constraint is singular
    Nx = FunctionSpace(PeriodicIntervalMesh(p.Mx,p.lx),p.family,p.degree_x).dim()
    if Nx % 2==0:
        raise ValueError('The number of dofs in x is %s, but it must be odd' % Nx)

    #Define mesh, extruded in x to build the multiplier space
    base = PeriodicIntervalMesh(p.My,p.ly)
    mesh = ExtrudedMesh(base,layers=p.Mx,layer_height=p.lx/p.Mx,periodic=True,
                        extrusion_type='uniform')

    #Coordinate 0 is y and 1 is x, dS_h are facets of constant x and dS_v of constant y
    DY, DX = 0, 1

    #Set up functions/function spaces
    y_element = FiniteElement(p.family,interval,degree=p.degree_y)
    x_element = FiniteElement(p.family,interval,degree=p.degree_x)
    U_ = FunctionSpace(mesh,TensorProductElement(y_element,x_element))
    Lam = FunctionSpace(mesh,p.family,p.degree_y,vfamily='R',vdegree=0)

    U = MixedFunctionSpace((U_,U_,U_,Lam))

    #Set up dG functions
    n = FacetNormal(mesh)
    hx = p.lx/p.Mx

    def g_x(uh,vh):
        if p.degree_x==0:
            g = Constant(0) * vh * dx
        else:
            g = uh.dx(DX) * vh * dx
        if p.family=='DG':
            g = g - jump(uh,n[DX]) * avg(vh) * dS_h
        return g

    def g_y(uh,vh):
        if p.degree_y==0:
            g = Constant(0) * uh * vh * dx
        else:
            g = uh.dx(DY) * vh * dx
        if p.family=='DG':
            g = g - jump(uh,n[DY]) * avg(vh) * dS_v
        return g

    #Symmetric interior penalty in x
    def a_x(uh,vh):
        if p.degree_x==0:
            a = Constant(0) * vh * dx
        else:
            a = uh.dx(DX) * vh.dx(DX) * dx
        if p.family=='DG':
            a = a - (jump(uh,n[DX]) * avg(vh.dx(DX))
                     + jump(vh,n[DX]) * avg(uh.dx(DX))) * dS_h \
                + (p.ip_penalty/hx) * jump(uh,n[DX]) * jump(vh,n[DX]) * dS_h
        return a

    #end of dG functions

    solver_parameters = {'mat_type': 'aij',
                         'ksp_type': 'preonly',
                         'pc_type': 'lu',
                         'pc_factor_mat_solver_type': 'mumps',
                         'mat_mumps_icntl_14': 50, #Increase of the MUMPS workspace in percent
                         'snes_rtol': 1e-50,
                         'snes_atol': p.tol,
                         'snes_stol': 0,
                         'snes_linesearch_type': 'basic',
                         'snes_max_it': 100}

    #Discrete antiderivative W = D_x^{-1} D_y U
    def antiderivative(uh):
        Z = MixedFunctionSpace((U_,Lam))
        z = Function(Z)
        w, lam = split(z)
        chi, beta = TestFunctions(Z)
        F = g_x(w,chi) - g_y(uh,chi) + lam*chi*dx + w*beta*dx
        solve(F==0,z,solver_parameters=solver_parameters)
        return z.subfunctions[0]

    z = Function(U)
    phi, psi, chi, beta = TestFunctions(U)

    u1, v1, w1, lam1 = z.subfunctions

    #Initial condition
    coordinates.set_from_numpy(u1,p.initial_condition)
    w1.assign(antiderivative(u1))

    u, v, w, lam = split(z)

    #Forms
    F1 = Dt(u) * phi * dx + g_x(v,phi) - 3 * p.sigma2 * g_y(phi,w)
    F2 = (v - 3*u**2) * psi * dx + a_x(u,psi)
    F3 = g_x(w,chi) - g_y(u,chi) + lam * chi * dx
    F4 = w * beta * dx

    F = F1 + F2 + F3 + F4

    #Set up Irksome solver, with v and the multiplier in the test space in
    #time and w in the trial space to conserve energy
    t = Constant(0)
    scheme = ContinuousPetrovGalerkinScheme(p.time_deg,quadrature_degree=3*p.time_deg+2,
                                            max_quadrature_degree=3*p.time_deg+2)
    stepper = TimeStepper(F,scheme,t,p.dt,z,aux_indices=[1,3],
                          solver_parameters=solver_parameters,
                          sample_points=p.sample_points)

    #Energy
    def energy():
        return assemble(0.5*a_x(u1,u1) - 1.5*p.sigma2*w1**2*dx - u1**3*dx)

    #Save plots in (x,y)
    if p.plots:
        pvd = coordinates.untensor(U_,p.plots_file)
        pvd.write(u1,w1,0)

    if p.monitor is not None:
        p.monitor(0.,u1,v1,w1)

    #Invariants at t = 0 and after each step
    M = [assemble(u1*dx)]
    Mo = [assemble(0.5*u1**2*dx)]
    E = [energy()]

    #Solve over time
    zs = Function(U)
    counter = 0
    while (counter < p.N):
        counter += 1
        stepper.advance()
        t.assign(float(t)+float(p.dt))

        M.append(assemble(u1*dx))
        Mo.append(assemble(0.5*u1**2*dx))
        E.append(energy())

        if p.verbose:
            print('t =', float(t), 'energy dev =', max(abs(E[:]-np.ones_like(E)*E[0])))

        if p.plots and counter % p.plots_every==0:
            pvd.write(u1,w1,float(t))

        if p.monitor is not None:
            #Only u and w can be used inside a step, as v is in the test space in time
            if p.sample_points is not None:
                for s, value in zip(p.sample_points,stepper.sample_values):
                    zs.interpolate(value)
                    us, vs, ws, _ = zs.subfunctions
                    p.monitor(float(t)+(s-1)*float(p.dt),us,vs,ws)
            if p.monitor(float(t),u1,v1,w1):
                break

    print('mass dev =', max(abs(M[:]-np.ones_like(M)*M[0])))
    print('momentum dev =', max(abs(Mo[:]-np.ones_like(Mo)*Mo[0])))
    print('energy dev =', max(abs(E[:]-np.ones_like(E)*E[0])))
    print('mass =', M[0])
    print('momentum =', Mo[0])
    print('energy =', E[0])

    return {'mass': M, 'momentum': Mo, 'energy': E}



if __name__=="__main__":
    kp(default_parameters())
