'''
Convert between the coordinates (y,x) of the mesh and (x,y)
'''
from firedrake import *

#Coordinates (x,y) of the dofs of V
def dof_coordinates(V):
    mesh = V.mesh()
    X = Function(VectorFunctionSpace(mesh,V.ufl_element())).interpolate(mesh.coordinates)
    return X.dat.data_ro[:,1].copy(), X.dat.data_ro[:,0].copy()

#Set a Lagrange Function from a numpy function f(x,y,t) at the dofs
def set_from_numpy(fn,f,t=0):
    x, y = dof_coordinates(fn.function_space())
    fn.dat.data[:] = f(x,y,t)
    return fn

#Remap TensorProduct Firedrake function to make it plottable
class untensor:
    def __init__(self,V,filename='plots/kp.pvd'):
        #Build the same mesh with the coordinates swapped
        c = V.mesh().coordinates
        cxy = Function(c.function_space())
        cxy.dat.data[:,0] = c.dat.data_ro[:,1]
        cxy.dat.data[:,1] = c.dat.data_ro[:,0]
        U = FunctionSpace(Mesh(cxy),V.ufl_element())
        self.u = Function(U,name='u')
        self.w = Function(U,name='w')
        self.file = VTKFile(filename)

    def write(self,u,w,t):
        self.u.dat.data[:] = u.dat.data_ro
        self.w.dat.data[:] = w.dat.data_ro
        self.file.write(self.u,self.w,time=t)
