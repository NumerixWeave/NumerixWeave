# KKS for dilute binary alloy
### 1) Allen Cahn:
\[
\frac{1}{M_{φ}}\frac{∂φ}{∂t} = ∇⋅ε^2∇φ + ε_0^2 \begin{bmatrix}
|∇φ|^2 η \frac{∂η}{∂φ_x} \\\\
|∇φ|^2 η \frac{∂η}{∂φ_y} \\\\
|∇φ|^2 η \frac{∂η}{∂φ_z}
\end{bmatrix} - wg' + nh'\frac{RT}{V_m}\ln{\frac{(1-c_s^e)(1-c_l)}{(1-c_l^e)(1-c_s)}}
\]
### 2) Cahn Hilliard
$$
\frac{∂c}{∂t} = ∇\left[D(φ)H(φ,c_s,c_l) ∇\ln{\frac{c_l}{1-c_l}} + j\frac{∂φ}{∂t}\frac{∇φ}{|∇φ|} \right] = 
$$
$$
=∇\frac{D ⋅H}{c_l(1-c_l)}∇c_l+∇\left[j\frac{∂φ}{∂t}\frac{∇φ}{|∇φ|}\right]
$$
### 3) Concentration conservation constrain
$$
c=h_c(φ)c_s+[1-h_c(φ)]c_l \quad => \quad c_l = \frac{c}{1+h_c(φ)(k-1)}
$$
The partition coefficient $(k = c_s/c_l)$ is used so we will not devide by $(1-h)$ which could be zero in the solid phase.
### 4) Chemical potential constrain
$$
\frac{c_s^e c_l}{c_l^e c_s}=\frac{(1-c_s^e)(1-c_l)}{(1-c_l^e)(1-c_s)} \quad => \quad c_s = \frac{1}{1+\frac{c_l^e(1-c_s^e)(1-c_l)}{(1-c_l^e)c_s^e c_l}}
$$
### 5) Parameters
##### Phase field mobility
For infinite interface mobility in dilute binary alloy:
$$
M_φ = \frac{w}{2ε^2a_2} \frac{V_m D_l c_l^e}{RT(c_l^e-c_s^e)^2}
$$
$$
a_2 = \int_0^1{\frac{h(φ_0)}{φ_0}dφ_0} = \int_0^1{\frac{φ_0^3(6φ_0^2-15φ_0+10)}{φ_0}dφ_0} =0.78
$$

##### Double-well potential height 
$$
w = \frac{6σα}{2λ}
$$
$σ$ - interface energy
$2λ$ - interface width
$α = \ln{(φ_b/φ_a)}$ - where $φ_b$ and $φ_b$ are interface boundaries
##### Gradient energy coefficient
$$
ε=ε_{0}η
$$
$η$ - anisotropy parameter
$$
ε_{0} = \sqrt{\frac{3σ2λ}{α}}
$$
$$
η = 1-3ζ+4ζ\frac{φ_x^4 + φ_y^4 + φ_z^4}{|∇φ|^4} = 1-3ζ+4ζ\frac{φ_x^4 + φ_y^4 + φ_z^4}{(φ_x^2 + φ_y^2 + φ_z^2)^2}
$$
$$
\frac{∂η}{∂φ_x} = 4ζ\left[ \frac{4φ_x^3(φ_x^2 + φ_y^2 + φ_z^2)^2-(φ_x^4 + φ_y^4 + φ_z^4)(2(φ_x^2 + φ_y^2 + φ_z^2)2φ_x)}{(φ_x^2 + φ_y^2 + φ_z^2)^4}\right] = 
$$
$$
= 16ζφ_x\left[ \frac{φ_x^2}{(φ_x^2 + φ_y^2 + φ_z^2)^2} - \frac{φ_x^4 + φ_y^4 + φ_z^4}{(φ_x^2 + φ_y^2 + φ_z^2)^3}\right] = 16ζφ_x\left[ \frac{φ_x^2}{|∇φ|^4} - \frac{φ_x^4 + φ_y^4 + φ_z^4}{|∇φ|^6}\right]
$$
##### Double-well potential
$$
g = φ^2(1-φ)^2
$$
$$
g' = \frac{dg}{dφ} = 2φ(1-φ)(1-2φ)
$$
##### Interpolation functions
$$
h=φ^3(6φ^2-15φ+10)
$$
$$
h'=\frac{dh}{dφ} = 30φ^2(φ-1)^2
$$
$$
h_c=φ
$$
##### Equilibrium concentrations
$$
c_l^e = m_l (T-T_m)
$$
$$
c_s^e = m_s (T-T_m)
$$
$T_m$ is the melting point of pure solvent
$m_l$ and $m_s$ are the liquidus and solidus line's slopes
##### Diffusion coefficients
$$
D(φ) = D_sφ+D_l(1-φ)
$$
$$
H(φ,c_s,c_l)=h_{c}c_s(1-c_s)+(1-h_c)c_l(1-c_l)
$$
##### Antitrapping function
$$
j = \frac{ε}{\sqrt{2w}}(c_l-c_s)
$$
##### Noise
$$
n = 1+16n_0 r g
$$
$n_0$ - the strength of the noise
$r$ - random number between -1 and 1
##### Rotation
\[
\begin{bmatrix}
φ_x^* \\\\
φ_y^* \\\\
φ_z^*
\end{bmatrix} =
\begin{bmatrix}
\cos{β}\cos{γ} \quad \sin{α}\sin{β}\cos{γ}-\cos{α}\sin{γ} \quad \cos{α}\sin{β}\cos{γ}+\sin{α}\sin{γ}\\\\
\cos{β}\sin{γ} \quad \sin{α}\sin{β}\sin{γ}+\cos{α}\cos{γ} \quad \cos{α}\sin{β}\sin{γ}+\sin{α}\cos{γ}\\\\
-\sin{β} \quad\quad\quad\quad\quad\quad\quad\quad \sin{α}\cos{β} \quad\quad\quad\quad\quad\quad\quad\quad \cos{α}\cos{β}
\end{bmatrix}⋅\begin{bmatrix}
φ_x \\\\
φ_y \\\\
φ_z
\end{bmatrix}
\]

The rotated $φ^*$ are inserted to the $η$ and $
\frac{∂η}{∂φ_x}$