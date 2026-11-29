"""Taichi IR diagnostics: capture ``print_ir`` dumps and scan them for two compiler defects.

- ``stores``: stores whose value shape differs from the slot (#909; L494, L496), which
  abort the Linux LLVM backend with ``StoreInst::AssertOK``.
- ``offload``: the global-temporary layout of the post-offload IR, with misaligned
  temporaries and the tasks that store and load them (#934; L497), which trap on CUDA with
  ``CUDA_ERROR_MISALIGNED_ADDRESS``.

The parsers are pure stdlib; only ``witnesses`` imports ``taichi`` (inside its functions).
CLI: ``python -m tools.ti_diagnostics {capture,stores,offload,witness}``; see README.md.
"""

__version__ = "0.1.0"
