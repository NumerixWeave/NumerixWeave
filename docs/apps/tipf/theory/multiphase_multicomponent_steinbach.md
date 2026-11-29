# Multi-Phase Multi-Component Steinbach
### 1) Allen Cahn:
$$
\frac{∂φ_{α}}{∂t} = ∑_{β=1}^{\widetilde{ν}}\frac{M_{αβ}}{\widetilde{ν}}\left( \sum_{γ=1}^{\widetilde{ν}}(σ_{βγ}-σ_{αγ})I_{γ}+\frac{π^2}{8η}ΔG_{αβ}\right)
$$
$$
M_{αβ} =\widetilde{M}_{αβ}\frac{8η}{π^2}
$$
$$
I_{γ} = ∇^2φ_{γ}+\frac{π^2}{η^2}φ_{γ}
$$
$$
ΔG_{αβ} = \frac{1}{V_m}[g_{β}(\vec{c}_{β})-g_{α}(\vec{c}_{α})-\vec{\widetilde{μ}}(\vec{c}_{β}-\vec{c}_{α})]
$$
* $\vec{\widetilde{μ}}$ could be $\vec{\widetilde{μ}}_{α}$ or $\vec{\widetilde{μ}}_{β}$ so : $\vec{\widetilde{μ}}(\vec{c}_{β}-\vec{c}_{α}) = \vec{\widetilde{μ}}_{β}\vec{c}_{β}- \vec{\widetilde{μ}}_{α}\vec{c}_{α} $
* Alternatively : $\vec{\widetilde{μ}} = \sum_{γ=1}^{ν}φ_{γ}\vec{\widetilde{μ}}_{γ}$ 
* Cutoff for $φ_α<0$ and  $φ_α>1$ should be used in the code du to double obstacle potential
### 2) Cahn Hilliard / Diffusion
$$
\frac{∂\vec{c}}{∂t} = ∇\sum_{α=1}^{ν}φ_{α}D_{α}∇\vec{c}_{α}
$$
$$
D_{α}=V_m M_{α}^{ch} T_{α}
$$
$$
T_{α}^{ij}=\frac{∂^2 g_{α}}{∂c_{α}^{i}∂c_{α}^{j}}
$$
### 3) Concentration conservation constrain
$$
c^i=\sum_{α=1}^{ν}φ_α c_α^i = c_1^i\left(φ_1 + \sum_{α=2}^{ν}φ_α \frac{c_α^i}{c_1^i}\right) =  c_1^i\left(φ_1 + \sum_{α=2}^{ν}φ_α k_α^i\right)
$$
$$
=> \quad c_1^i = \frac{c^i}{φ_1 + \sum_{α=2}^{ν}φ_α k_α^i}
$$
### 4) Chemical potential constrains
$$
\widetilde{μ}_{α}^{i} = \left(\frac{∂g_{α}}{∂c_{α}^{i}}\right)_{c_{α}^{j≠i},T}
$$
$$
\widetilde{μ}_2^i=\widetilde{μ}_1^i(c_α^i=c_1^i)\\
\widetilde{μ}_3^i=\widetilde{μ}_2^i(c_α^i=c_2^i)
\\ 
⋮
$$
Alternatively:
$$
\widetilde{μ}_2^i=\widetilde{μ}_1^i(c_α^i=c_1^i)\\
\widetilde{μ}_3^i=\widetilde{μ}_1^i(c_α^i=c_1^i)
\\ 
⋮
$$
! To think how to seperate $c_α$. maybe to start with the dilute approximation somehow:
$$
\frac{c_α^e c_1}{c_1^e c_α}=\frac{(1-c_α^e)(1-c_1)}{(1-c_1^e)(1-c_α)} \quad => \quad c_α = \frac{1}{1+\frac{c_1^e(1-c_α^e)(1-c_1)}{(1-c_1^e)c_α^e c_1}}
$$
