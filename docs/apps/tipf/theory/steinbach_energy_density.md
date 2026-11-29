### Energy density and diffusion potentials
$$
f_l = \frac{RT}{V_m}(c_l\ln{(c_l)}+(1-c_l)\ln{(1-c_l)})
$$
$$
f_s = \frac{RT}{V_m}\left(c_s\ln\left({\frac{c_s c_l^{eq}}{c_s^{eq}}}\right)+(1-c_s)\ln\left({\frac{(1-c_s) (1-c_l^{eq})}{(1-c_s^{eq})}}\right)\right)
$$
$$
μ_l = \frac{∂f_l}{∂c_l} = \frac{RT}{V_m}\ln\left({\frac{c_l}{1-c_l}}\right)
$$
$$
μ_s = \frac{∂f_s}{∂c_s} = \frac{RT}{V_m}\ln\left({\frac{c_s c_l^{eq}(1-c_s^{eq})}{(1-c_s)(1-c_l^{eq})c_s^{eq}}}\right)
$$
$$
c_l^{eq} = \frac{T-T_m}{m_e}
$$
$$
c_s^{eq} = k_e c_l^{eq}
$$
### Order parameter 
$$
\frac{∂φ}{∂t}=K\left[σ\left(∇^2φ+\frac{π^2}{η^2}\left(φ-\frac{1}{2}\right)\right)-\frac{π}{η}\sqrt{φ(1-φ)}Δg\right]
$$
$$
K=\frac{8PηM}{8Pη+Mπ^2(c_s-c_l)^2}
$$
$$
Δg=f_s-f_l+(φμ_s+(1-φ)μ_l)(c_l-c_s)
$$
### Phases concentrations
if $φ=1$:
$$
\frac{∂c_s}{∂t} = ∇(φD_s∇c_s)
$$
$$
\frac{∂c_l}{∂t} = 0
$$
if $φ=0$:
$$
\frac{∂c_s}{∂t} = 0
$$
$$
\frac{∂c_l}{∂t} = ∇((1-φ)D_l∇c_l)
$$
else:
$$
\frac{∂c_s}{∂t} =\frac{1}{φ}\left[∇(φD_s∇c_s) + Pφ(1-φ)(μ_l-μ_s) + φ\frac{∂φ}{∂t}(c_l-c_s) \right]
$$
$$
\frac{∂c_l}{∂t} =\frac{1}{(1-φ)} \\ 
\left[∇((1-φ)D_l∇c_l) + Pφ(1-φ)(μ_s-μ_l) - (1-φ)\frac{∂φ}{∂t}(c_s-c_l) \right]
$$