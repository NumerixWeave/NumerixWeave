# NumerixWeave capability service and Studio

<img src="../assets/logos/nw-capabilities.webp" alt="nw-capabilities logo" class="nw-pkg-logo">

NumerixWeave owns simulation code, the neutral `nw-capabilities` HTTP service,
and the app-owned TiFEM, TiFFT, and TiPF providers. NumerixWeave Studio is a
separate desktop client. It does not import or copy application source.

## Source setup

```bash
git clone https://github.com/NumerixWeave/NumerixWeave.git
cd NumerixWeave
uv sync --all-packages --extra server --extra mcp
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

Studio needs the `server` extra. `mcp` is the server for
[AI assistants](assistant.md), which works on the same cases. Name both extras each time, because
`uv sync` removes the packages of an extra that the command leaves out.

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
metadata. It never starts a TiFEM-specific fallback server. A client should add
`--exit-on-stdin-eof` and hold the other end of the service's standard input: the service then stops
its runs and exits when the client is gone, and a lost event stream does not cancel a run. The option
needs capability protocol 1.1.

A client that opens cases outside the checkout should name their folders with `--allowed-root`, once
per folder:

```bash
uv run python -m nw_capabilities serve --allowed-root ~/cases --allowed-root /data/meshes
```

It can then send the absolute path of a case as `source.path`, and a mesh beside the case is found
there first and in the checkout after that. When an input file is taken from the second place, the
check of the case warns with `input_from_start_folder` and names both places; the demonstration cases
below `examples` are left out. Every folder has to exist, or the service does not start.
`~` is expanded and links are resolved. Beside these folders only the folder in which the service is
started (the checkout) and the folder of the runs (`--run-root`, or the temporary one) stay usable,
so start it in the checkout; it refuses to start in a folder that holds your home folder.
The assistant server finds the same files when it gets this folder as `--start-in`; see
[AI assistants and the case tools](assistant.md#set-up).

A case, a mesh or another input file outside these folders is refused with
`path_outside_allowed_root`, also when a link inside them leads there. The message names the folder
to add; an error also has it in `details.folder`, and a finding of the check in `folder`.
`GET /api/system` lists the folders in `allowed_roots`; the list is empty without the option,
and an older service does not send it. Without the option an absolute `source.path` is refused.

The only compatibility rule is the capability protocol major version. A major
mismatch stops before document mutation and reports the expected and observed
versions. Unknown additive fields within the same major may be ignored.

Protocol 1.2 adds the questions of the guided setup: a page can ask a few questions, and the answers
choose a workflow, which sets the physics and leaves the user's mesh, materials and values as they
are. A client that does not know the questions works as before, and a service without them offers
none. The questions come with `GET /api/apps/{app_id}/presentation`, the answers and what they set with
`GET /api/apps/{app_id}/workflows`, which exists from 1.2 on.

Protocol 1.3 adds `POST /api/apps/{app_id}/documents/check`. It says whether a case can run, with
every finding, and takes the run options of the start to check for. The commands and the assistant
server give the same answer; see [AI assistants and the case tools](assistant.md).

Protocol 1.4 adds `label` to every application in `GET /api/apps`: the name to show, such as "TiFEM".
It is there before the application is loaded and also when loading fails. When it is empty, or the
service is older, a client shows the `app_id`.

## First research run

1. Select TiFEM, TiFFT, or TiPF in Studio.
2. Create from a provider template, or open an existing YAML file.
3. Edit with the provider's guided profile or the complete schema editor.
   Known widgets improve common fields; the schema editor remains the generic
   fallback.
4. Review provider evaluation diagnostics and the canonical YAML preview.
5. Save the document, choose the run options (backend, number of processes, GPUs) that the app
   offers on this machine, start a run, and use Cancel when needed. Without a choice the run is
   one process on the backend in the service's `TI_BACKEND`, or on the CPU. A chosen backend that
   does not start ends the run with an error; without a choice Taichi falls back to the CPU.
   A choice of GPUs that another run of the same service uses is refused. Other programs on a GPU
   are not seen.
6. Inspect the run record for stdout/stderr and provider-reported artifacts.

Saved YAML goes to the path selected by the user. Run outputs stay under the
selected run/output directory; the capability service's default run root is
otherwise an application-managed temporary directory.

The first run of a case compiles its kernels, which can take minutes. They are kept in the user's
cache folder, so a later run of the same application, mesh size and models starts faster. Set
`NW_KEEP_KERNELS=0` in the environment of the service to switch this off. See
[First run and the kernel cache](../performance/kernel_cache.md#runs-of-the-capability-service-and-the-case-tools).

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
- **Provider missing:** run `uv sync --all-packages --extra server --extra mcp` in the
  selected checkout and confirm `probe --json` lists `tifem`, `tifft`, and
  `tipf`.
- **Provider import failure:** the failing provider is reported separately;
  inspect its diagnostic and reinstall that workspace member. Other providers
  remain discoverable.
- **Document refused:** the service names the field at fault. Correct the document; the
  installation is fine.
- **File outside the allowed folders:** add the folder that the message names to the folders of the
  service (`--allowed-root`) and start the service again.
- **Protocol mismatch:** update one checkout so both use the same protocol
  major. There is no historical compatibility mode.
- **Run failed:** inspect stdout, stderr, exit status, and reported artifacts in
  the run view; reproduce the same YAML through the app's source CLI if needed.

This is trusted, local, first-party research execution. Remote servers,
multi-user service deployment, hostile-provider sandboxing, signed installers,
automatic updates, and source-preserving YAML comments are not supported.
macOS is the primary development platform; other source builds are best effort.
