# MPF Steinbach to Nestler formulation
Nestler: https://www.sciencedirect.com/science/article/pii/S0927025622007066?via%3Dihub

Steinbach: https://www.sciencedirect.com/science/article/pii/S0927025624000752?dgcid=rss_sd_all

$$
\frac{∂φ_{\alpha}}{∂t} = \sum_{\beta\neq\alpha}^{N}M_{\alpha\beta}\left[-\frac{σ_{\alpha\beta}}{N}\left(\frac{1}{2}(∇^2φ_{\beta}-∇^2φ_{\alpha})+\frac{π^2}{2η^2}(φ_{\beta}-φ_{\alpha})\right)+\sum_{\gamma\neq\alpha,\beta}^{N}\frac{1}{2N}(σ_{\beta\gamma}-σ_{\alpha\gamma})\left(\frac{π^2}{η^2}φ_{\gamma}+∇^2φ_{\gamma}\right)+\frac{π}{η}\sqrt{φ_{\alpha} φ_{\beta}}ΔG_{\alpha\beta}\right]= \\
 = \sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}}{2N}\left[σ_{\alpha\beta}\left((∇^2φ_{\beta}-∇^2φ_{\alpha})+\frac{π^2}{η^2}(φ_{\beta}-φ_{\alpha})\right)+\sum_{\gamma\neq\alpha,\beta}^{N}(σ_{\alpha\gamma}-σ_{\beta\gamma})\left(\frac{π^2}{η^2}φ_{\gamma}+∇^2φ_{\gamma}\right)-\frac{2Nπ}{η}\sqrt{φ_{\alpha} φ_{\beta}}ΔG_{\alpha\beta}\right]
$$
#### Width factors relationship
$$
\eta = \epsilon\frac{\pi^2}{4}
$$
$$
 \frac{∂φ_{\alpha}}{∂t} = \sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}}{2N}\left[σ_{\alpha\beta}\left((∇^2φ_{\beta}-∇^2φ_{\alpha})+\frac{16}{\epsilon^2 π^2}(φ_{\beta}-φ_{\alpha})\right)+\sum_{\gamma\neq\alpha,\beta}^{N}(σ_{\alpha\gamma}-σ_{\beta\gamma})\left(\frac{16}{\epsilon^2 π^2}φ_{\gamma}+∇^2φ_{\gamma}\right)-\frac{8N}{\epsilon\pi}\sqrt{φ_{\alpha} φ_{\beta}}ΔG_{\alpha\beta}\right]=\\
 =\sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}}{2\epsilon N}\left[\epsilon σ_{\alpha\beta}\left((∇^2φ_{\beta}-∇^2φ_{\alpha})+\frac{16}{\epsilon^2 π^2}(φ_{\beta}-φ_{\alpha})\right)+\sum_{\gamma\neq\alpha,\beta}^{N}\epsilon (σ_{\alpha\gamma}-σ_{\beta\gamma})\left(\frac{16}{\epsilon^2 π^2}φ_{\gamma}+∇^2φ_{\gamma}\right)-\frac{8N}{\pi}\sqrt{φ_{\alpha} φ_{\beta}}ΔG_{\alpha\beta}\right]=\\
 =\sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left[\left(\kappa_{\alpha\beta}(∇^2φ_{\beta}-∇^2φ_{\alpha})+\Omega_{\alpha\beta}(φ_{\beta}-φ_{\alpha})\right)+\sum_{\gamma\neq\alpha,\beta}^{N}\left( (\kappa_{\alpha\gamma}-\kappa_{\beta\gamma})∇^2φ_{\gamma}+(\Omega_{\alpha\gamma}-\Omega_{\beta\gamma})\phi_\gamma\right)-\frac{8N}{\pi}\sqrt{φ_{\alpha} φ_{\beta}}ΔG_{\alpha\beta}\right]
$$
$$
\frac{M_{\alpha\beta}}{2}=M_{\alpha\beta}^{nestler}
$$
$$
\kappa_{\alpha\beta}=\epsilon\sigma_{\alpha\beta}=\frac{4\eta}{\pi^2}\sigma_{\alpha\beta}
$$
$$
\Omega_{\alpha\beta}=\frac{16\sigma_{\alpha\beta}}{\epsilon \pi^2}=\frac{4\sigma_{\alpha\beta}}{\eta}
$$

#### Nestler
$$
\frac{\partial\phi_{\alpha}}{\partial t} =\sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left(\frac{\delta F_{nestler}}{\delta \phi_{\alpha}}-\frac{\delta F_{nestler}}{\delta \phi_{\beta}}\right)
$$
#### Steinbach
$$
\frac{\partial\phi_{\alpha}}{\partial t} =\sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}^{Stein}}{ N}\left(\frac{\delta F_{Stein}}{\delta \phi_{\alpha}}-\frac{\delta F_{Stein}}{\delta \phi_{\beta}}\right)
$$
$$
M_{\alpha\beta}^{Stein}= \frac{\pi^2}{8\eta}M_{\alpha\beta} = \frac{M_{\alpha\beta}}{2\epsilon}=\frac{M_{\alpha\beta}^{nestler}}{\epsilon}
$$
The differences in Nestler and Steinbach come form the different formulation of width factor and mobility. Anyway this models are the same thing.
Additional difference is the treatment of coexsiting phases. In Steinbach parts of the equtions are solved and the the number of phases is counted. In Nestler the whole equtions are solved.

# Implemented formulation
Nestler: https://www.sciencedirect.com/science/article/pii/S0927025622007066?via%3Dihub
### 1) Energy functional
$$
F = F_{Bulk}+F_{Int}
$$
#### Interfactial energy
$$
F_{Int} = \int_{V} f_{grad}+f_{ob}
$$
$$
f_{grad} = -\sum_{\alpha}\sum_{\beta>\alpha}\kappa_{\alpha\beta}\nabla\phi_{\alpha}\cdot\nabla\phi_{\beta}
$$
$$
f_{ob}=\sum_{\alpha}\sum_{\beta>\alpha}\Omega_{\alpha\beta}\phi_{\alpha}\phi_{\beta}
$$
$$
\kappa_{\alpha\beta}=\epsilon\sigma_{\alpha\beta}=\frac{4\eta}{\pi^2}\sigma_{\alpha\beta}
$$
$$
\Omega_{\alpha\beta}=\frac{16\sigma_{\alpha\beta}}{\epsilon \pi^2}=\frac{4\sigma_{\alpha\beta}}{\eta}
$$
#### Bulk energy 
$$
F_{Bulk} =  \int_{V} f_{chem}+\cdots
$$
$$
f_{chem} = \sum_{\alpha}\phi_{\alpha}f_{\alpha}
$$
* A constraint for the concentration $(c=\sum_{\gamma}\phi_{\gamma}c_{\gamma})$ is added to the chemical energy with lagrange multiplier which is equal to the diffusion potential.
$$
f_{chem} = \sum_{\alpha}\phi_{\alpha}f_{\alpha} +\mu\left(c-\sum_{\gamma}\phi_{\gamma}c_{\gamma}\right)
$$
Phases chemical energy dilute solution:
$$
f_{liquid} = \frac{RT}{V_m}[c_{l}\ln{(c_l)}+(1-c_{l})\ln{(1-c_l)}]
$$
$$
f_{solid} = \frac{RT}{V_m}\left[c_{s}\ln{(c_s)}+(1-c_{s})\ln{(1-c_s)}+c_{s}\ln{\frac{c_{l}^{eq}}{c_{s}^{eq}}}+(1-c_{s})\ln{\frac{1-c_{l}^{eq}}{1-c_{s}^{eq}}}\right]
$$
$$
c_l^{eq} = \frac{T-T_m^{pure}}{slope_{liquid}}
$$
$$
c_s^{eq} = \frac{T-T_m^{pure}}{slope_{solid}}
$$
Phases chemical energy CALPHAD:
$$
f_{liquid} = \frac{RT}{V_m}[c_{l}\ln{(c_l)}+(1-c_{l})\ln{(1-c_l)}]+\frac{1}{V_m}\left[B_1(1-c_l)+B_2 c_l+B_3 c_l(1-c_l)+B_4c_l(1-c_l)(2c_l-1)\right]
$$
$$
f_{solid} = \frac{RT}{V_m}[c_{s}\ln{(c_s)}+(1-c_{s})\ln{(1-c_s)}]+\frac{1}{V_m}\left[A_1(1-c_s)+A_2 c_s+A_3 c_s(1-c_s)\right]
$$
* The concentration is Bismuth molar fraction.
* The constants are from the mmc4.tdb file form tdbdb.


  
### 2) Allen-Chan
$$
\frac{\partial\phi_{\alpha}}{\partial t} =\sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left(\frac{\delta F}{\delta \phi_{\alpha}}-\frac{\delta F}{\delta \phi_{\beta}}\right)
$$
This formulation insures $\sum_{\alpha}\phi_{\alpha}=1$.
$$
\frac{\partial\phi_{\alpha}}{\partial t} =\sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left(\left(\frac{\partial f_{ob}}{\partial \phi_{\alpha}}-\nabla \cdot\frac{\partial f_{grad}}{\partial\nabla\phi_{\alpha}}\right)-\left(\frac{\partial f_{ob}}{\partial \phi_{\beta}}-\nabla \cdot\frac{\partial f_{grad}}{\partial\nabla\phi_{\beta}}\right)+\Delta G_{\alpha\beta}\right)
$$
$$
\frac{\partial\phi_{\alpha}}{\partial t} =\sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left(\sum_{\gamma\neq\alpha}^{N}\left(\Omega_{\alpha\gamma}\phi_{\gamma}+\kappa_{\alpha\gamma}\nabla^2\phi_{\gamma}\right)-\sum_{\gamma\neq\beta}^{N}\left(\Omega_{\beta\gamma}\phi_{\gamma}+\kappa_{\beta\gamma}\nabla^2\phi_{\gamma}\right)+\Delta G_{\alpha\beta}\right)
$$
Chemical driving force
$$
\Delta G_{\alpha\beta} = \frac{\partial f_{chem}}{\partial \phi_{\alpha}}-\frac{\partial f_{cehm}}{\partial \phi_{\beta}} = f_{\alpha} -\mu c_{\alpha}-(f_{\beta} -\mu c_{\beta})=f_{\alpha} - f_{\beta} -(\mu c_{\alpha} -\mu c_{\beta})=-(f_{\beta}-f_{\alpha}-(\mu c_{\beta}-\mu c_{\alpha}))
$$
* A prefactor is added before the driving force to concentrate the driving force in the midle of the diffuse interface.
$$
prefactor\cdot \Delta G_{\alpha\beta} = \frac{8N}{\pi}(\phi_{\alpha}+\phi_{\beta })\sqrt{φ_{\alpha} φ_{\beta}}\Delta G_{\alpha\beta}
$$
* At high driving forces a correction should be made for the prefactor and for the shape of the diffuse interface in each time step. According to Grose 2022. https://www.sciencedirect.com/science/article/pii/S0927025622003172?via%3Dihub
* A correction for the derivatives to increase the time step and reduce the grid point could be made according to Eiken 2012. https://iopscience.iop.org/article/10.1088/1757-899X/33/1/012105
### 2) Diffusion
$$
\frac{\partial c}{\partial t}=\nabla\cdot\left[\sum_{\alpha }^{N}\phi_{\alpha}D_{\alpha}\nabla c_{\alpha}+j\right]
$$
#### Antitrapping current
$$
j = \sum_{\alpha\neq\beta} j_{\alpha\beta}=\sum_{\alpha\neq\beta}\frac{1}{2}\frac{\pi\epsilon}{4}\sqrt{\phi_{\alpha}\phi_{\beta}}(c_{\alpha}-c_{\beta})\left(\frac{D_{\alpha}-D_{\beta}}{D_{\alpha}+D_{\beta}}\right)\frac{\partial \phi_{\alpha\beta}}{\partial t}\frac{\nabla\phi_{\alpha}}{|\nabla\phi_{\alpha}|}
$$
$$
\frac{\partial \phi_{\alpha\beta}}{\partial t}\ = -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left(\left(\Omega_{\alpha\beta
}\phi_{\beta}+\kappa_{\alpha\beta}\nabla^2\phi_{\beta}\right)-\left(\Omega_{\beta\alpha}\phi_{\alpha}+\kappa_{\beta\alpha}\nabla^2\phi_{\alpha}\right)+\Delta G_{\alpha\beta}\right)
$$
#### Mobility correction for liquid-solid
$$
M_{ls}^* = \frac{M_{ls}^{nestler}}{1+\frac{1}{8}M_{ls}^{nestler}\frac{\epsilon\pi^2}{4}\Delta S_{ls}\frac{slope_{l}}{D_l}(c_s-c_l)}
$$
$$
\Delta S_{ls} = -\frac{\Delta G}{T_m^{pure}+slope_l\cdot c_l-T}
$$

#### Dimentionless formulatiom
Dimentionless factors are selected to make all the parts of the equations in similar order of magnitude that will be not to high and not to low:
$$
x_{factor}=10^{-6}m\qquad t_{factor}=100s\qquad e_{factor}=10^6\frac{J}{m^3}
$$
Time
$$
dt^* =\frac{dt}{t_{factor}} 
$$
Space
$$
dx^* =\frac{dx}{x_{factor}} 
$$
Energy
$$
\sigma_{\alpha\beta}^*=\frac{\sigma_{\alpha\beta}}{e_{factor}\cdot
x_{factor}}
$$
Mobility
$$
M_{\alpha\beta}^*=M_{\alpha\beta}\frac{e_{factor}\cdot
t_{factor}}{x_{factor}}
$$
Diffusion
$$
D_{\alpha}^*= D_{\alpha}\frac{t_{factor}}{x_{factor}^2}
$$
Gas constant
$$
R^*=\frac{R}{e_{factor}\cdot
x_{factor}^3}
$$
Molar volume
$$
V_m^* =\frac{V_m}{x_{factor}^3}
$$

#### Gibbs simplex
Gibbs simplex method is used to insure that $0<=\phi_{\alpha}<=1$
#### Newtons method
Newton method is used to find the phases concentrations by solving the quasiequlibrium assuption equations:(residual form)
$$
R_1 = \sum_{\alpha}\phi_{\alpha}c_{\alpha}-c
$$
$$
R_2 = \mu_a-\mu_b=\frac{\partial f_a}{\partial c_a}-\frac{\partial f_b}{\partial c_b}
$$
$$
R_3 = \mu_b-\mu_c=\frac{\partial f_b}{\partial c_b}-\frac{\partial f_c}{\partial c_c}
$$

# Implemented code structure for 3 phases binary system
## Entry point (`UnifiedSimManager`)
The historical fork had a `Main.py` that built a `grid_3D` and a `MultiphaseKKS` object and called `Execute()`. In the current package there is no such script: a run is driven by `tipf.Sim_managers.UnifiedSimManager`, which reads the validated config, builds the grid (`tipf.grid`), the model (`tipf.Models.kks.KKSModel`), the boundary plan (`tipf.bcs`) and a strategy (`ExplicitFDStrategy` by default); `run()` then calls `strategy.step(i)` for `cfg.time.n_steps` steps and writes the handoff archives. The finite-difference stencils live in `tipf.stencils.*`; the model owns the Taichi kernels and exposes them to the strategy as an `ExplicitFDStepPlan`. Detailed discussion of these pieces is below (the original fork's file names are kept as section headings where the derivation has not changed).

## Multiphase_functions.py
This file contains the collection of functions for the multiphase field model that was disscused above. 
1. **deriv_F_phi** : general variational derivative of the energy functional other one of the phases (which phase is dectated by the input to the function)
$$
\frac{\delta F}{\delta \phi_{1}} =\sum_{\gamma\neq1}^{3}\left(\Omega_{1\gamma}\phi_{\gamma}+\kappa_{1\gamma}\nabla^2\phi_{\gamma}\right) = \Omega_{12}\phi_{2}+\kappa_{12}\nabla^2\phi_{2} + \Omega_{13}\phi_{3}+\kappa_{13}\nabla^2\phi_{3}
$$
2. **p_rate_phi_12**: used for the antitrapping current correction. calculate the partial rate of change of the interface field (without the chemical driving force which is added later).
$$
\left(\frac{\partial \phi_{\alpha\beta}}{\partial t}\right)_{partial} = -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left(\left(\Omega_{\alpha\beta
}\phi_{\beta}+\kappa_{\alpha\beta}\nabla^2\phi_{\beta}\right)-\left(\Omega_{\beta\alpha}\phi_{\alpha}+\kappa_{\beta\alpha}\nabla^2\phi_{\alpha}\right)\right)
$$
3. **antitrapping_12**: used for the antitrapping current correction. extention from the two phase correction. the 0.5 is added because the double interactions were considered twice in the original model
$$
j_{\alpha\beta}=\frac{1}{2}\frac{\pi\epsilon}{4}\sqrt{\phi_{\alpha}\phi_{\beta}}(c_{\alpha}-c_{\beta})\left(\frac{D_{\alpha}-D_{\beta}}{D_{\alpha}+D_{\beta}}\right)\frac{\partial \phi_{\alpha\beta}}{\partial t}\frac{\nabla\phi_{\alpha}}{|\nabla\phi_{\alpha}|}
$$
4. **prefactor**: A prefactor is added before the driving force to concentrate the driving force in the midle of the diffuse interface.
$$
prefactor= \frac{8N}{\pi}(\phi_{\alpha}+\phi_{\beta })\sqrt{φ_{\alpha} φ_{\beta}}
$$
In code, both $\sqrt{\phi_{\alpha}\phi_{\beta}}$ weights (prefactor and antitrapping) evaluate $\sqrt{\max(\phi_{\alpha}\phi_{\beta}, 0)}$, so a phase fraction rounded to $-$ulp gives a zero weight instead of NaN; `KKSModel.initialize` also clamps each initial phase at 0.
5. **Mobility_correction**: mobility correction for the liquid-solid interface
$$
M_{ls}^* = \frac{M_{ls}^{nestler}}{1+\frac{1}{8}M_{ls}^{nestler}\frac{\epsilon\pi^2}{4}\Delta S_{ls}\frac{slope_{l}}{D_l}(c_s-c_l)}
$$
6. **M_weighted_gibbs_simplex_3phases**: Gibbs simplex method that keeps $0<=\phi_{\alpha}<=1$, redistributing a negative fraction in proportion to the pair mobilities

## Derived_chemical_functions.py
This file contains functions that were derived from the chemical energies of the phases by sympy and printed by the "Chemical_energies_to_functions.py" file. "Chemical_energies_to_functions.py" file should be used only when new chemical energies functions are introduced like using CALPHAD. 
The Derived_chemical_functions.py contains the following functions:
1. **Newton**: Newton method is used to find the phases concentrations by solving the quasiequlibrium assuption equations:(residual form)
$$
R_1 = \sum_{\alpha}\phi_{\alpha}c_{\alpha}-c
$$
$$
R_2 = \mu_a-\mu_b=\frac{\partial f_a}{\partial c_a}-\frac{\partial f_b}{\partial c_b}
$$
$$
R_3 = \mu_b-\mu_c=\frac{\partial f_b}{\partial c_b}-\frac{\partial f_c}{\partial c_c}
$$
2. **Driving_force**: calculate the chemical driving force between two phases. 
$$
\Delta G_{\alpha\beta} =-(f_{\beta}-f_{\alpha}-(\mu c_{\beta}-\mu c_{\alpha}))
$$
3. **Energy_density**: calculate the energy density for monitoring
$$
f_{density} = f_{grad}+f_{ob}+f_{chem}
$$
$$
f_{grad} = -\sum_{\alpha}\sum_{\beta>\alpha}\kappa_{\alpha\beta}\nabla\phi_{\alpha}\cdot\nabla\phi_{\beta}
$$
$$
f_{ob}=\sum_{\alpha}\sum_{\beta>\alpha}\Omega_{\alpha\beta}\phi_{\alpha}\phi_{\beta}
$$
$$
f_{chem} = \sum_{\alpha}\phi_{\alpha}f_{\alpha}
$$
## mesh_3D3s.py
This file contains the "grid_3D" class. It contains a lot of different formulations of gradients, divergence and laplacians. I will disscus only the 5 stencil cases that I added and use, and the implemintaion of the boundary conditions through thus functions.
For the implemented phase field equations the laplacian is used for the phase fields and the "face centered laplacian" is used for the concentration. The gradiant is used for the energy density calculation and for the antitrapping correction when needed. 

### why we use 5 stencil?
The reason for using the 5 stencil laplacians is because we want that all the finite derivatives formulations in the code will be consistent. Consequently, when using the central difference gradient (the exemple is for one dimention):
$$
\nabla \phi = \frac{\phi_{+}-\phi_{-}}{2\Delta x}
$$ 
the divergence of this gradiant and the laplacian of $\phi$ should be the same:
$$
\nabla^2 \phi = \nabla\cdot (\nabla \phi) = \frac{\nabla \phi_{+}-\nabla \phi_{-}}{2\Delta x} = \frac{\left(\frac{\phi_{(+2)}-\phi_{0}}{2\Delta x}\right)-\left(\frac{\phi_{0}-\phi_{(-2)}}{2\Delta x}\right)}{2\Delta x} = \frac{(\phi_{(+2)}-\phi_{0})-(\phi_{0}-\phi_{(-2)})}{4\Delta x^2}  
$$
In case of using the 3 stencil formulation for the laplacian the equition will be:
$$
\nabla^2 \phi = \frac{(\phi_{(+1)}-\phi_{0})-(\phi_{0}-\phi_{(-1)})}{\Delta x^2}  
$$
which is not consistent with the mathematical laplacian defention when the central difference gradiant is used as well in the code.

The derivative of the concetration is formulated in a similar way ($A=D_{\alpha}\phi_{\alpha} \quad; B=c_{\alpha}$) :
$$
\nabla\cdot(A\nabla B) = \frac{A_{+}\nabla B_{+}-A_{-}\nabla B_{-}}{2\Delta x} = \frac{A_{+}\left(\frac{B_{(+2)}-B_{0}}{2\Delta x}\right)-A_{-}\left(\frac{B_{0}-B_{(-2)}}{2\Delta x}\right)}{2\Delta x} = \frac{A_{+}\left(B_{(+2)}-B_{0}\right)-A_{-}\left(B_{0}-B_{(-2)}\right)}{4\Delta x^2}
$$

In this case $A$ is calculated on the grid point and not in between points as in the thesis of Peters so the name "face centered" may be changed to some other, to be more accurate with the defenitions?

### Implementation of the 5 stencil in the code
The "set_neighbors" function is used to set for each grid point 3 vectors of size 5 that contains the indexes of the grid point and its neigbors for the x, y and z directions. For exemple lets consider a 1D case with 7 grid points numbered 1,2,3,4,5,6,7. For point 4 the "set_neighbors" will save points 2,3,4,5,6 in "x_neighbors" vector. As for the boundary points 1,2 and 6,7 a pereodic boundary structure will be used. For point 1 "x_neighbors" vector will have the 6,7,1,2,3 points, point 2 "x_neighbors" vector will have the 7,1,2,3,4 points, point 7 will have 5,6,7,1,2 points and point 6 will have 4,5,6,7,1 points. 


#### Periodic boundary condtions

After setting the neighbors for each grid point the "gradient_stencil5" , "laplacian_stencil5" and "face_centered_diff_stencil5" use the the nighbores indexes to calculate the gradient, laplacian and face centered laplacian respectivly. These functions implement the pereodic boundary conditions automatcly because of how the neighbors were defind for the boundary grid points. The functions of the  "gradient_stencil5" and "face_centered_diff_stencil5" ("laplacian_stencil5" will be similar) for the 1D exemple with the **pereodic boundary** condition will be:

**gradient_stencil5**
$$
\nabla \phi_1 = \frac{\phi_{2}-\phi_{7}}{2\Delta x}
$$ 
$$
\nabla \phi_2 = \frac{\phi_{3}-\phi_{1}}{2\Delta x}
$$ 
$$
\nabla \phi_3 = \frac{\phi_{4}-\phi_{2}}{2\Delta x}
$$ 
$$
\nabla \phi_4 = \frac{\phi_{5}-\phi_{3}}{2\Delta x}
$$ 
$$
\nabla \phi_5 = \frac{\phi_{6}-\phi_{4}}{2\Delta x}
$$ 
$$
\nabla \phi_6 = \frac{\phi_{7}-\phi_{5}}{2\Delta x}
$$ 
$$
\nabla \phi_7 = \frac{\phi_{1}-\phi_{6}}{2\Delta x}
$$ 

**face_centered_diff_stencil5**
$$
\nabla\cdot(A\nabla B)_1 = \frac{A_{2}\left(B_{3}-B_{1}\right)-A_{7}\left(B_{1}-B_{6}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_2 = \frac{A_{3}\left(B_{4}-B_{2}\right)-A_{1}\left(B_{2}-B_{7}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_3 = \frac{A_{4}\left(B_{5}-B_{3}\right)-A_{2}\left(B_{3}-B_{1}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_4 = \frac{A_{5}\left(B_{6}-B_{4}\right)-A_{3}\left(B_{4}-B_{2}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_5 = \frac{A_{6}\left(B_{7}-B_{5}\right)-A_{4}\left(B_{5}-B_{3}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_6 = \frac{A_{7}\left(B_{1}-B_{6}\right)-A_{5}\left(B_{6}-B_{4}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_7 = \frac{A_{1}\left(B_{2}-B_{7}\right)-A_{6}\left(B_{7}-B_{5}\right)}{4\Delta x^2}
$$

#### Newman boundary condtions
To implement the newman BC the gradients (the flux) at the boundaries should be zero. In addition the laplacian functions should also zero the boundary gradients contributions in the laplacian formulation. Consequently, the $\phi_2 - \phi_7$ and $\phi_1 -\phi_6$ as well as $B_2 - B_7$ and $B_1 -B_6$ should be 0, which leads to the following formulation of the "gradient_newman" and "face_centered_diff_newman" ("laplacian_newman" is similar) functions for the 1D exemple with **Newman BC**.

**gradient_newman**
$$
\nabla \phi_1 = \frac{\phi_{2}-\phi_{7}}{2\Delta x} \cdot 0 =0
$$ 
$$
\nabla \phi_2 = \frac{\phi_{3}-\phi_{1}}{2\Delta x} \cdot 1
$$ 
$$
\nabla \phi_3 = \frac{\phi_{4}-\phi_{2}}{2\Delta x} \cdot 1
$$ 
$$
\nabla \phi_4 = \frac{\phi_{5}-\phi_{3}}{2\Delta x} \cdot 1
$$ 
$$
\nabla \phi_5 = \frac{\phi_{6}-\phi_{4}}{2\Delta x} \cdot 1
$$ 
$$
\nabla \phi_6 = \frac{\phi_{7}-\phi_{5}}{2\Delta x} \cdot 1
$$ 
$$
\nabla \phi_7 = \frac{\phi_{1}-\phi_{6}}{2\Delta x} \cdot 0= 0
$$

**face_centered_diff_newman**
$$
\nabla\cdot(A\nabla B)_1 = \frac{A_{2}\left(B_{3}-B_{1}\right)\cdot1-A_{7}\left(B_{1}-B_{6}\right)\cdot0}{4\Delta x^2}= \frac{A_{2}\left(B_{3}-B_{1}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_2 = \frac{A_{3}\left(B_{4}-B_{2}\right)\cdot1-A_{1}\left(B_{2}-B_{7}\right)\cdot0}{4\Delta x^2}=\frac{A_{3}\left(B_{4}-B_{2}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_3 = \frac{A_{4}\left(B_{5}-B_{3}\right)\cdot1-A_{2}\left(B_{3}-B_{1}\right)\cdot1}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_4 = \frac{A_{5}\left(B_{6}-B_{4}\right)\cdot1-A_{3}\left(B_{4}-B_{2}\right)\cdot1}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_5 = \frac{A_{6}\left(B_{7}-B_{5}\right)\cdot1-A_{4}\left(B_{5}-B_{3}\right)\cdot1}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_6 = \frac{A_{7}\left(B_{1}-B_{6}\right)\cdot0-A_{5}\left(B_{6}-B_{4}\right)\cdot1}{4\Delta x^2}=\frac{-A_{5}\left(B_{6}-B_{4}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_7 = \frac{A_{1}\left(B_{2}-B_{7}\right)\cdot0-A_{6}\left(B_{7}-B_{5}\right)\cdot1}{4\Delta x^2}= \frac{-A_{6}\left(B_{7}-B_{5}\right)}{4\Delta x^2}
$$

These formulation take the same stracture as for the pereodic BC and build on top of it the newman BC. Consequently, the pereodic boundary points are removed from the formulation leaving only the newman BC. This allows to switch between the implemented BC easily by using only the corresponding derivative functions. For the "gradient_newman" functions we can see that for the boundary points 1 and 7 ,the gradiant were multiplied by 0 to get zero flux while the other grid points gradients were multiplied by 1. In the historical fork this multiplication was introduced by a `set_zero_boundary` mask field; the current code realises the same zero-flux stencil through the boundary-aware neighbor maps built by `tipf.bcs.neighbor_builder` (the mask fields were removed). As for the "face_centered_diff_newman" function thier are two terms in the numerator that came from the nighboring gradients. We can see that for point 1 and 2 the second term were removed while for point 6 and 7 the first term were removed to implement the Newman BC. As for the other point, both on the terms in the numerator were multiplied by 1. In the fork these multiplications came from a `set_zero_boundary_vector` mask; today they are likewise encoded in the `tipf.bcs.neighbor_builder` neighbor maps.

From the disscused formulation for the "face_centered_diff_newman" we see that the laplacians in points 1 and 2 are effectivly forward laplacians while the laplacians in points 6 and 7 are effectivly backward laplacians. All the other grid points laplacians are centered. In addition, we can see that by summing up all the "face_centered_diff_newman" functions of all the grid point we will get 0. This is importent because it insures that the total concentration amount in the simulation domain under Newman BC is conserved. 

#### Drichlet boundary condtions
The implementation of Drichlet BC were used only for the laplacians for now, because the antitrapping correction were not used when this BC were implemented. The addition of this BC to the gradient functions could be made in the same way as for the laplacians if needed in the future. 

To implement the Drichlet BC the pereodic point in the laplacians were replaced by fixed point. These fixed points came from the initial fields that were not changed throughout the simulation. So in the beggining of the simulation a new fields are introduced: 
$$
B^{initial}=B(t=0)
$$
$$
A^{initial}= A(t=0)
$$
remark: the acctual new filed that are introduced in the simulation are: $\phi_{\alpha}^{initial}, c_{\alpha}^{initial}$ (3 initial phases fields and 3 concentraion fields)

Then these fields are projected to the pereodic points which leads to the following formulation for the face_centered_diff (and the same for the laplacian):
$$
\nabla\cdot(A\nabla B)_1 = \frac{A_{2}\left(B_{3}-B_{1}\right)-A_{1}^{initial}\left(B_{1}-B_{1}^{initial}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_2 = \frac{A_{3}\left(B_{4}-B_{2}\right)-A_{2}^{initial}\left(B_{2}-B_{2}^{initial}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_3 = \frac{A_{4}\left(B_{5}-B_{3}\right)-A_{2}\left(B_{3}-B_{1}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_4 = \frac{A_{5}\left(B_{6}-B_{4}\right)-A_{3}\left(B_{4}-B_{2}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_5 = \frac{A_{6}\left(B_{7}-B_{5}\right)-A_{4}\left(B_{5}-B_{3}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_6 = \frac{A_{6}^{initial}\left(B_{6}^{initial}-B_{6}\right)-A_{5}\left(B_{6}-B_{4}\right)}{4\Delta x^2}
$$
$$
\nabla\cdot(A\nabla B)_7 = \frac{A_{7}^{initial}\left(B_{7}^{initial}-B_{7}\right)-A_{6}\left(B_{7}-B_{5}\right)}{4\Delta x^2}
$$

several different functions for the different directions of the Drichlet BC are present in the code. there are Drichlet BC in x direction, y direction and the combination of x and y. 

## Model kernels (`tipf.Models.kks.KKSModel`)
The historical fork kept these kernels in a `Phase_Field.py` / `MultiphaseKKS` class whose `Execute()` method also owned the time loop. Today the kernels live in `tipf.Models.kks.KKSModel` and the loop lives outside the model: `UnifiedSimManager.run()` calls `ExplicitFDStrategy.step()` once per step, and the strategy executes the model's `explicit_fd_step_plan()` — pre-advance stages `compute_primary_terms()` → `compute_phi_rate()`, the advance stage `advance_phi()`, then the post-advance stage `compute_c()` (the fork's separate `compute_c_rate` / `advance_cT` kernels are folded into it), with a `ti.sync()` after each stage and an optional Dirichlet write-back after the advance and post-advance stages. The model receives the config dictionary at construction to build its constants, and `initialize()` sets the initial fields. The kernels are described below under the fork's original names:

"compute_primary_terms()"

"compute_phi_rate()"

"compute_c_rate()"

"advance_phi()"

"advance_cT()"

### "compute_primary_terms"
In this kernel the terms that are required for the phase field equations are calculated like the gradients, laplacians, $D_{\alpha}c_{\alpha}$ and so on, for all the grid point. This terms should not be updated at the same loop as the rate calculation, so they got a seperate kernel.

### "compute_phi_rate"
This kernel computes the rates of the 3 phase fields by calculating the right side of this equation for each grid point:
$$
\frac{\partial\phi_{\alpha}}{\partial t} =\sum_{\beta\neq\alpha}^{N} -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left(\sum_{\gamma\neq\alpha}^{N}\left(\Omega_{\alpha\gamma}\phi_{\gamma}+\kappa_{\alpha\gamma}\nabla^2\phi_{\gamma}\right)-\sum_{\gamma\neq\beta}^{N}\left(\Omega_{\beta\gamma}\phi_{\gamma}+\kappa_{\beta\gamma}\nabla^2\phi_{\gamma}\right)+prefactor\cdot\Delta G_{\alpha\beta}\right)
$$
$$
prefactor\cdot \Delta G_{\alpha\beta} = \frac{8N}{\pi}(\phi_{\alpha}+\phi_{\beta })\sqrt{φ_{\alpha} φ_{\beta}}(-(f_{\beta}-f_{\alpha}-(\mu c_{\beta}-\mu c_{\alpha})))
$$

In addition if needed a calculation of the antitrapping current correction is made to be used in the concentration rate calculation: 
$$
j = \sum_{\alpha\neq\beta} j_{\alpha\beta}=\sum_{\alpha\neq\beta}\frac{1}{2}\frac{\pi\epsilon}{4}\sqrt{\phi_{\alpha}\phi_{\beta}}(c_{\alpha}-c_{\beta})\left(\frac{D_{\alpha}-D_{\beta}}{D_{\alpha}+D_{\beta}}\right)\frac{\partial \phi_{\alpha\beta}}{\partial t}\frac{\nabla\phi_{\alpha}}{|\nabla\phi_{\alpha}|}
$$
$$
\frac{\partial \phi_{\alpha\beta}}{\partial t}\ = -\frac{M_{\alpha\beta}^{nestler}}{\epsilon N}\left(\left(\Omega_{\alpha\beta
}\phi_{\beta}+\kappa_{\alpha\beta}\nabla^2\phi_{\beta}\right)-\left(\Omega_{\beta\alpha}\phi_{\alpha}+\kappa_{\beta\alpha}\nabla^2\phi_{\alpha}\right)+\Delta G_{\alpha\beta}\right)
$$

The sum over the pair terms is evaluated only in *active* cells: a cell whose phases are all exactly 0 or 1 and whose Laplacians all vanish is pure bulk and gets a zero rate (the multi-obstacle derivative at a pure phase is $-\Omega_{\alpha\beta}$, not zero, so this gate and the Gibbs simplex projection, not the potential, keep the bulk at rest). Inside the backward-Euler residual of `implicit_fd` the gate is frozen at the step start and the prefactor $\sqrt{\phi_\alpha\phi_\beta}$ is read from $\phi^n$ (`KKSModel.freeze_phi_gate`, `compute_phi_rate_implicit`): the live gate would make the residual discontinuous at every pure bulk cell and the live prefactor's unbounded derivative at a vanishing phase makes the Jacobian singular inside a large step (issue #977).

### "compute_c_rate"
This kernel calculates the concentration rate from the right side of this equation:
$$
\frac{\partial c}{\partial t}=\nabla\cdot\left[\sum_{\alpha }^{N}\phi_{\alpha}D_{\alpha}\nabla c_{\alpha}+j\right]
$$
The antitrapping correction can be added or removed by spesifing the case in the dictionary in the Main.py

### "advance_phi"
This kernel calculated the phase fields from the phase fields rates by this equation:
$$
\phi_{\alpha}=\phi_{\alpha}+\Delta t \frac{\partial\phi_{\alpha}}{\partial t}
$$

Then the phase field are corrected by the mobility weighted gibbs simplex, which insures that all the phase fields values are in between 0 and 1.

Under `implicit_fd` with `solver.implicit.concentration_update: subcycled`, the concentration advance runs $n_{sub} = \lceil \Delta t / \Delta t_c \rceil$ times at $\Delta t / n_{sub}$ (with $\Delta t_c = \Delta x^2 / (2\,d\,D_{max})$ the explicit diffusion limit), re-solving the per-cell KKS partition before every sub-step but the first and keeping the antitrapping current at its value from the φ step; each sub-step is the same conservative face-flux update, so the species sums are preserved to round-off (issue #977). With `concentration_update: linearly_implicit` (experimental) the advance is instead one linear solve, $(1 - \Delta t\,\nabla\cdot D_{\mathrm{eff}}\nabla)\,\delta c = \Delta t\,\partial c/\partial t|_{n}$ with $D_{\mathrm{eff}} = \sum_\alpha \phi_\alpha D_\alpha\, \partial c_\alpha/\partial c$ (the partition slopes $\partial c_\alpha/\partial c = c_\alpha(1-c_\alpha)/\sum_\beta \phi_\beta c_\beta(1-c_\beta)$ of the dilute solution, which sum to one against $\phi$), discretised with the same face-flux stencil and solved by conjugate gradients; the diffusion is then unconditionally stable and the species sum is still preserved to round-off, but the explicit remainder (the full rate at $c^n$, whose Jacobian in interface cells is not the frozen $\nabla\cdot D_{\mathrm{eff}}\nabla$) limits the step in practice. Under every strategy a step that leaves $c$ non-finite or outside $[0, 1]$ (where no phase concentrations in $(0, 1)$ can satisfy $c = \sum_\alpha \phi_\alpha c_\alpha$) is refused. $\Delta t_c$ is a sufficient bound: the compact 2-D and 19-point 3-D stencils have spectral radius $16 D / (3 \Delta x^2)$, so forward Euler on a pure phase is stable up to $1.5\,\Delta t_c$ (2-D) and $2.25\,\Delta t_c$ (3-D).

### "advance_cT"
This kernel calculated the concentration from the concentraion rate by this equation:
$$
c=c+\Delta t \frac{\partial c}{\partial t}
$$
The concentrations in the phases are then calculated by the newton method as discribed above.