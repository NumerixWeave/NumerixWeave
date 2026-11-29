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
\Delta S_{ls} = \frac{\Delta G}{T_m^{pure}+slope_l\cdot c_l-T}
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