# NumerixWeave capability service and Studio

<img src="../assets/logos/nw-capabilities.webp" alt="nw-capabilities logo" class="nw-pkg-logo">

NumerixWeave owns simulation code, the neutral `nw-capabilities` HTTP service,
and the app-owned TiFEM, TiFFT, and TiPF providers. NumerixWeave Studio is a
separate desktop client. It does not import or copy application source.

## Source setup

```bash
git clone https://github.com/NumerixWeave/NumerixWeave.git
cd NumerixWeave
uv sync --all-packages --extra server
uv run python -m nw_capabilities probe --json

cd ..
git clone https://github.com/NumerixWeave/NW_Studio.git
cd NW_Studio
pnpm install
export NUMERIXWEAVE_OPENAPI="$(cd ../NumerixWeave && pwd)/libs/nw-capabilities/src/nw_capabilities/openapi-v1.json"
pnpm ci:research
cargo test --manifest-path src-tauri/Cargo.toml
pnpm tauri dev
```

`NUMERIXWEAVE_OPENAPI` is an explicit local authority. The research command
fails closed when it is absent and verifies generated-client and cross-repo
protocol drift before running the Studio tests and build.

## Release protocol gate

NumerixWeave owns the producer-side release check. Before a release, a
maintainer dispatches `.github/workflows/studio-protocol-release.yml` on the
NumerixWeave revision to be released and provides an immutable public
NW_Studio tag or commit as `studio_ref`. The workflow checks out both
repositories at those exact revisions and runs
`tools/check_studio_separation.py`, which verifies the separation boundaries
and that the OpenAPI artifacts are byte-identical.

The workflow checks out `NumerixWeave/NW_Studio`, so it can only run once that
repository is public; until then GitHub reports the consumer checkout as not
found, which is not a protocol failure.

Studio's reciprocal check compares against a released NumerixWeave revision.
Point it at an immutable `public-beta-*` tag of this repository, never at a
branch.

In Studio, choose the NumerixWeave checkout or its `.venv` when prompted.
Studio verifies that Python, launches `python -m nw_capabilities serve`, waits
for the authenticated `READY` handshake, and then discovers installed provider
metadata. It never starts a TiFEM-specific fallback server.

The only compatibility rule is the capability protocol major version. A major
mismatch stops before document mutation and reports the expected and observed
versions. Unknown additive fields within the same major may be ignored.

## First research run

1. Select TiFEM, TiFFT, or TiPF in Studio.
2. Create from a provider template, or open an existing YAML file.
3. Edit with the provider's guided profile or the complete schema editor.
   Known widgets improve common fields; the schema editor remains the generic
   fallback.
4. Review provider evaluation diagnostics and the canonical YAML preview.
5. Save the document, start a run, and use Cancel when needed.
6. Inspect the run record for stdout/stderr and provider-reported artifacts.

Saved YAML goes to the path selected by the user. Run outputs stay under the
selected run/output directory; the capability service's default run root is
otherwise an application-managed temporary directory.

## Verification commands

NumerixWeave's inexpensive check:

```bash
uv run --with httpx --with jsonschema python tools/run_research_ci.py
```

The real cross-repository CPU smoke is intentionally manual:

```bash
uv run --with httpx --with jsonschema python tools/run_studio_integration.py \
  --studio-root /path/to/NW_Studio
```

It exercises public HTTP only, uses one small fixture per app, verifies
open/render/save/reopen/run/cancel behavior, and checks child-process cleanup.

## Troubleshooting and known limits

- **Python not found:** select the NumerixWeave checkout containing `.venv`, or
  select that environment's Python directly.
- **Provider missing:** run `uv sync --all-packages --extra server` in the
  selected checkout and confirm `probe --json` lists `tifem`, `tifft`, and
  `tipf`.
- **Provider import failure:** the failing provider is reported separately;
  inspect its diagnostic and reinstall that workspace member. Other providers
  remain discoverable.
- **Protocol mismatch:** update one checkout so both use the same protocol
  major. There is no historical compatibility mode.
- **Run failed:** inspect stdout, stderr, exit status, and reported artifacts in
  the run view; reproduce the same YAML through the app's source CLI if needed.

This is trusted, local, first-party research execution. Remote servers,
multi-user service deployment, hostile-provider sandboxing, signed installers,
automatic updates, and source-preserving YAML comments are not supported.
macOS is the primary development platform; other source builds are best effort.
