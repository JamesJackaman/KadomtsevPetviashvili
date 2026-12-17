# Hamiltonian space-time finite elements for the Kadomtsev-Petviashvili equation

[![DOI](https://zenodo.org/badge/github/1490140125.svg)](https://doi.org/10.5281/zenodo.25339523)

This repository is a supplement to the paper *Hamiltonian space-time finite element discretisations of the Kadomtsev-Petviashvili equation*, and contains the implementation required to reproduce the numerical experiments presented within.

## Installation

This repository depends on:

### [Firedrake](https://www.firedrakeproject.org/)

The Firedrake installation process is outlined [here](https://www.firedrakeproject.org/install.html). The results in the paper were computed with Firedrake 2026.10.0. This version, and the versions of PETSc and Irksome used with it, can be found at the DOI [10.5281/zenodo.25294830](https://doi.org/10.5281/zenodo.25294830). To install the used version of Firedrake, run the following commands **in a virtual environment** with Python 3.11 to 3.14.

1. Use your package manager to install the system packages listed by

   ```bash
   curl -O https://raw.githubusercontent.com/firedrakeproject/firedrake/Zenodo_20261216.0/scripts/firedrake-configure
   python3 firedrake-configure --show-system-packages
   ```

2. Install PETSc with

   ```bash
   git clone --depth 1 --branch Zenodo_20261216.0 https://github.com/firedrakeproject/petsc.git
   cd petsc
   python3 ../firedrake-configure --show-petsc-configure-options | xargs -L1 ./configure
   make
   make check
   cd ..
   ```

3. Install Firedrake with

   ```bash
   export $(python3 firedrake-configure --show-env)
   pip cache purge
   pip install --no-binary h5py 'firedrake[check,vtk] @ git+https://github.com/firedrakeproject/firedrake.git@Zenodo_20261216.0'
   firedrake-check
   ```

### [Irksome](https://www.firedrakeproject.org/Irksome/)

Irksome is used for the temporal discretisation. The version used in the paper can be installed into the Firedrake virtual environment with

```bash
pip install git+https://github.com/firedrakeproject/Irksome.git@Zenodo_20261216.0
```

All scripts should be run inside the virtual environment from the root of this repository. Output is saved to the subfolders `data/`, `tmp/` and `plots/`, which are created by `setup.py`.

## Code structure

We solve the KP equation

```math
(u_t + 6 u u_x + u_{xxx})_x + 3 \sigma^2 u_{yy} = 0
```

on a periodic box, where $\sigma^2 = 1$ gives KP-II and $\sigma^2 = -1$ gives KP-I. The equation is written as a system in $u$, $v = u_{xx} + 3 u^2$ and the antiderivative $w = \partial_x^{-1} u_y$, where $w$ is given by a constraint with a Lagrange multiplier. In space we use tensor product continuous finite elements of degree $p$ in $x$ and $r$ in $y$, and in time the continuous Petrov-Galerkin method of degree $q$. The scheme conserves mass and energy.

We note that the mesh is extruded in $x$ with $y$ as the base mesh, since the multiplier is constant in $x$. As such, coordinate 0 of the mesh is $y$ and coordinate 1 is $x$. The number of degrees of freedom in $x$, $p M_x$, must be odd.

### Function breakdown

#### `kp.py`

The solver. Runs a line soliton with the parameters fixed by the `default_parameters` class at the top of the file, and saves the solution to `plots/kp.pvd`, which may be visualised in ParaView. By default continuous elements are used, although by setting `family = 'DG'` discontinuous elements may also be used, which adds the flux terms to the scheme. The number of degrees of freedom in $x$ is then $(p + 1) M_x$, so $p$ must be even. The other scripts change these parameters, and record the solution through the function `monitor`, which is called at $t = 0$, after each time step and at the points `sample_points` inside each time step. A run stops if the monitor returns `True`. The mass, momentum and energy are returned at $t = 0$ and after each time step.

#### `solutions.py` and `riemann_theta.py`

Initial conditions and exact solutions, as numpy functions of $(x, y, t)$. The genus two solution is computed in `riemann_theta.py`, which prints its parameters when run.

#### `coordinates.py`

Sets functions on the mesh to the values of numpy functions of $(x, y, t)$, and saves the solution in the $(x, y)$ orientation.

#### `linear_stability.py`

The linear stability of the scheme under KP-II, using numpy and scipy only. The eigenvalues of the linearisation about zero are computed from a $p \times p$ matrix for each Fourier mode in $x$ and each eigenvalue of the derivative in $y$, and the linearisation is unstable if one of them has non-zero real part. When run, prints whether the linearisation is stable on the meshes of the tests, and saves the maps of `stability.pdf`, which show where it is unstable, to `data/`.

### Numerical experiments

The experiments of each test are run as follows, where the generators run up to `MaxProcesses` jobs in parallel. The data is saved to `data/`, and the output of each run to a log in `tmp/`. `benchmark.py`, `error_dump.py` and the scripts ending in `_solver.py` can also be run on their own. Their parameters are optional flags, which `--help` lists with their default values.

#### Test 1 - Convergence

- `benchmark_generator.py` runs `benchmark.py` for each direction and degree in the tables. Each of these refines the scheme in one direction, and calls `error_dump.py` on each level to compute the errors against the exact solution. A single benchmark can also be run, see the top of `benchmark.py`.
- The cases `cnoidal_q1`, `cnoidal_q2` and `cnoidal_q3` of `dynamics_solver.py` are the long time runs of the cnoidal wave in `invariants.pdf`.

#### Test 2 - Transverse instability of the line soliton

- `transverse_generator.py` runs `transverse_solver.py` for the line soliton perturbed by its growing mode, under KP-I and KP-II. These are the runs in the first panel of `growth.pdf`.
- The cases `roundoff`, `roundoff_stable` and `roundoff_p1` of `dynamics_solver.py` are the runs in the second panel of `growth.pdf`. For `roundoff` the norm of the discrete $w$ grows from round-off, so its size will differ between computers.
- `linear_stability.py` computes the maps of `stability.pdf`, and `stability_generator.py` runs `stability_solver.py` on both sides of the edge of the unstable region for some $M_x$, to check the maps against the scheme.

#### Test 3 - Dynamics of two-dimensional solutions

The cases of `dynamics_solver.py` for this test are

- `bent_kp1` and `bent_kp2`: The bent line soliton under KP-I and KP-II in `bent.pdf`.
- `trig`: The trigonometric waves under KP-I in `trig.pdf`.
- `resonant_kp1` and `resonant_kp2`: The resonant waves under KP-I and KP-II in `resonant.pdf`.

`dynamics_generator.py` runs each case of `dynamics_solver.py`. A single case is run with, for example, `python dynamics_solver.py --case trig`. Adding `--plots` also saves snapshots of the solution to `plots/dynamics_trig.pvd`, which may be visualised in ParaView.

### Tables and figures

Once the data is generated, `paper_tables.py` saves the tables of the paper to `plots/` and prints the largest deviation in the mass and energy of each run, and `paper_plots.py` saves the figures and compares the maps of `stability.pdf` with the runs of `stability_generator.py`. In the order of the paper the tables are `order.tex`, `ordert.tex`, `orderx.tex`, `ordery.tex` and `exact.tex`, and the figures are `invariants.pdf`, `growth.pdf`, `stability.pdf`, `bent.pdf`, `trig.pdf` and `resonant.pdf`.

The figures of `paper_plots.py` are drawn with matplotlib. 

### Generating every result

To run all of the above in order, run

```bash
python paper_generator.py
```

Some of the runs take a long time (expect around three hours on a laptop with `MaxProcesses = 2` to generate every result). 
