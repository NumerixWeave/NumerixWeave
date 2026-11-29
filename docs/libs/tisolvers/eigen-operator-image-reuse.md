# Fixed-operator image reuse

`LOBPCGSolver(..., reuse_operator_images=True, image_refresh_interval=20)`
opts into a Euclidean recurrence that carries `AX` and `AP`. Register its
operator with `set_operator(action, block=..., fixed_linear=True)`: this is
an explicit caller assertion that the action is linear and its coefficients
are unchanged from initialization through the final certificate. Updating a
field's coefficients between separate solves is allowed; each solve starts
with fresh images. Updating them during a solve invalidates the assertion.
The default remains the explicit-application path. Generalized metrics
currently refuse image reuse rather than use inconsistent metric images.

For trial basis `U=[X,W,P]Q`, the cached path computes only `AW`, then forms
`AU=[AX,AW,AP]Q` using guarded compensated f64 sums. `Q` is the orthogonalizer's
complete rank-compression transform. The search image is formed directly as
`AP_new=AW*Cw+AP*Cp`; subtracting `AX_old*Cx` from `AX_new` loses precision when
the search vector is small. This direct update applies on refresh iterations
as well. Every twentieth iteration recomputes the complete basis image and
then applies the operator directly to the new search vector. This bounds
accumulation between refreshes, without claiming a universal error bound.
The projected symmetry gate can reject unsafe carried images. Every returned
result always recomputes `AX` with the original action, and final device and
host residual certificates retain their original authority. Final
reorthogonalization remains compatible because its returned block also gets
fresh `AX`.

`image_refresh_interval=1` runs the explicit recurrence exactly. No additional
fields are allocated in cached mode. Callback counters count scheduled column
actions, including refreshes and final certificates. Without a projector and
with a refresh interval `m>1`, the initialization costs `3b`, each ordinary
iteration `b`, each refresh iteration `5b` (new directions, basis, and search
image), and the final certificate `b`. Masked/terminal columns still count as
scheduled actions, as in the existing path. There are no additional numerical
host reads; optional status polling retains its existing behavior. Projection
may require extra fresh applications and reduces the benefit.

The refresh default of 20 is an experimental choice. The CPU tests in
`libs/tisolvers/tests/integration/eigen/test_operator_image_reuse.py` cover
clustered indefinite spectra, rank-deficient and exact starts, a long iteration
tail, the refresh-only schedule, the fixed-operator contract, the refusal of
generalized metrics, the symmetry gate and the absence of numerical host reads.
No CUDA performance figure is established for this option.
