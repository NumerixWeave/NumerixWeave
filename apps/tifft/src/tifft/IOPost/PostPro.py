# %%
import matplotlib.pyplot as plt
import numpy as np
from solver_io import *

# %%
D = np.load("Tens_XDamage.npy")
S = np.load("Tens_XStress.npy")
E = np.load("Tens_XStrain.npy")
SE = []
Cs = []
for i in range(D.shape[0]):
    if E[i].any():
        s_eq, e_eq = get_mises(S[i], E[i])
        SE.append([s_eq, e_eq])
        if i > 0:
            C = calculate_stiffness_tensor(S[i], E[i])
        else:
            C = calculate_stiffness_tensor(S[i] - S[i - 1], E[i] - E[i - 1])
        Cs.append(C)
# %%
SEX = np.asarray(SE)
Dx = D
# %%


fig, ax1 = plt.subplots()

color = "tab:blue"
ax1.set_xlabel("Equivalent Strain")
ax1.set_ylabel("Equivalent Stress", color=color)
ax1.plot(SEX[:, 0], 1e2 * SEX[:, 1], color=color)
ax1.plot(SEZ[:, 0], 1e2 * SEZ[:, 1], color="green")
ax1.tick_params(axis="y", labelcolor=color)

ax2 = ax1.twinx()
color = "tab:red"
ax2.set_ylabel("Damage", color=color)
ax2.plot(SEX[:, 0], -(Dx[: SEX.shape[0]] - D[0]), color=color)
ax2.plot(SEZ[:, 0], -(Dz[: SEZ.shape[0]] - D[0]), color=color)
ax2.tick_params(axis="y", labelcolor=color)
plt.show()
# %%

# %%
f = "biaxial_t0_1percent_step5.vtk"
create_slice_plots(f, ["stress_xx", "strain_xx", "damage"], output_file="slice_biax.png")
# %%
f = "Tens_X_step"
for i in range(0, 18, 2):
    file = f + str(i) + ".vtk"
    print(f"## File{i} ")
    outfile = f + str(i) + ".png"
    create_slice_plots(file, ["stress_xx", "strain_xx", "damage"], output_file=outfile)

# %%
