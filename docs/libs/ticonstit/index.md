# ticonstit Documentation

<img src="assets/logo.webp" alt="tiConstit logo" class="nw-pkg-logo">

This page is the entry point of the ticonstit documentation. The package
manual is [document.md](document.md).

Use these pages as navigation:

- [Package manual](document.md)
- [Constitutive codegen](constitutive_codegen.md) — constitutive bricks, law
  codegen, and the MechDSL consumption seam (runnable demos in
  `examples/constit/`)
- [API reference](api_reference.md)
- [Examples](examples.md)
- [Architecture](architecture.md)
- [Glossary](glossary.md)
- [Validation map](validation.md)
- [Linear composite boxels](composite_boxel.md)

Where a page and the source disagree, the source modules under
`libs/ticonstit/src/ticonstit` are the authority.

## Backends

ticonstit material laws are **not supported on Apple Metal**: several bricks and the generated laws still hard-code f64. Use CPU or CUDA. See [backend and precision support](../backend_support.md).
