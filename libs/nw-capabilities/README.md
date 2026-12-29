# nw-capabilities

Client-neutral capability contracts for NumerixWeave applications.

The base package is import-light: Pydantic models for the six independent
version domains (protocol, provider, document-schema, authoring-profile,
run-event, widget) and the wire error envelope. Application providers
depend on this base package only.

HTTP serving (FastAPI / Uvicorn) is an optional `server` extra and is
not imported by `nw_capabilities.contracts`. The extra declares those
dependencies so a host can install them later. CLI parsing and help remain
available from the base package; selecting `serve` loads Uvicorn lazily.

## Version domains

The six numbers evolve independently. Compatible minors may ship
separately. Incompatible majors fail closed.

Unknown compatible-minor fields are allowed on contract models
(`extra="allow"`) and survive JSON round-trips.

## Wire languages

| Concern | Contract | Module |
|---|---|---|
| Locations | RFC 6901 JSON Pointer. Dotted paths are rejected. | `contracts.pointers` |
| Edits | RFC 6902 JSON Patch, frozen to `add`/`remove`/`replace`/`test` | `contracts.patches` |
| Findings | diagnostics with authored-document pointers and applicable fixes | `contracts.diagnostics` |
| Documents | authored vs normalized, recognition, evaluation, render | `contracts.documents` |
| Migration | exact from/to versions, declared identity changes, announced loss | `contracts.migrations` |
| Capabilities | namespaced ids, maturity, availability + reason, JSON Schema 2020-12 bundles | `contracts.capabilities` |
| Apps | manifests, provider descriptors, installed-app inventory | `contracts.apps` |
| Authoring | bounded profile: pages, questions, blocks, fields, widget refs, condition AST | `contracts.authoring` |
| Content | revisioned catalogs, templates, workflows with answers and seeds, evidence | `contracts.catalogs` |
| Operations | operation specs and resource facts / tables / references / previews | `contracts.operations` |
| Runs | structured `RunSpec` and ordered run events | `contracts.runs` |
| Run options | backend, processes, launcher and GPUs of one start, and what this machine offers | `contracts.run_options` |

`contracts.pointers` and `contracts.patches` are reference
implementations, not just models: `resolve_pointer` and `apply_patch`
are the behaviour a client is expected to match.

## Guided setup: questions, answers and seed groups

Service protocol 1.2 adds optional fields with which a client can lead a user to a workflow:

- `AuthoringPage.questions` lists questions with their options; `AuthoringPage.questions_unmatched`
  is the text to show when no workflow has the chosen answers.
- `Workflow.answers` maps a question id to the option ids that lead to the workflow. A workflow
  matches when it lists the chosen option of every question it names. One without answers never
  matches, and no choice of answers matches two workflows (`matching_workflows`).
- `Workflow.identity` and `Workflow.starting_values` are JSON Patches of `add` operations that turn
  the user's document into the workflow. `identity` is set whatever the document holds. A starting
  value is added only where the document has nothing. An absent member and a `null` both count as
  nothing, and missing objects on the way to a path are created, which a plain JSON Patch does not
  do. `apply_workflow_seed` is the reference implementation.

Neither group touches the mesh or the materials. If the chosen physics needs a block on a material
card, evaluation reports it. `Workflow.seed` is unchanged and still starts a new document.

A 1.1 client ignores these fields. A 1.2 client of a 1.1 service finds no questions and works as
before. Providers may add a `no_answers_reason` to a workflow that no answers lead to.

## Names for a reader

`GET /api/apps` lists every installed application with its `app_id` and, from service protocol 1.4
on, its `label`: the name to show, such as "TiFEM". The application gives it in its entry point
(`ProviderRegistration.label`), so it is known before the provider is loaded and also when loading
fails. It is empty when the application gives none or its descriptor cannot be read; a client then
shows the `app_id`.

`nw_capabilities.field_titles` puts readable names on the fields of an exported configuration
schema. An application keeps one table, `{"Model.field": "Name"}`; `apply_field_titles` writes the
names into the schema as `title`, and `title_problems` lists missing, unknown, unreadable and
repeated names for a test.

## What the contract refuses

Rules that are validators rather than documentation:

- providers send data, not interfaces — no HTML, CSS, JavaScript, or
  shell strings survive validation, including through unknown fields;
- `RunSpec` has no `command`/`shell` field and rejects one arriving as
  an extra key, and `argv[0]` may not be a shell line;
- an unavailable capability, catalog entry, or document option states a
  user-facing reason;
- schema bundles are self-contained: every `$ref` is a local fragment;
- the authoring condition AST is closed, depth-limited, and compares
  against JSON scalars only.

## How a run is stopped

A cancellation, a limit and the end of the service all stop a run the same way: SIGTERM to its
process group, a grace, then SIGKILL. On Linux and macOS a guard process does this, so a stop also
completes when the service dies. The grace is 1 s unless the run asks for another one with
`ResourceLimits.terminate_grace_seconds` (at most 30 s; about 10 s suits a run with several ranks).
When the service itself is ending, no run gets more than 1 s. A run whose output is still held by
some process after the kill ends as failed with the reason `cleanup_incomplete`.

A launcher that starts its ranks in sessions of their own, such as `torch.distributed.run`, takes
them out of the group. Such a run sets `RunSpec.lifeline` and starts each rank through the rank
guard:

```text
python -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m nw_capabilities.rank_guard -m <app>.parallel config.yaml
```

TiFEM and TiPF do this when run options ask for several processes: such a run gets the
lifeline and a grace of 10 s, and `nw_capabilities.rank_launcher` starts the launcher. A `DELETE` of
the run answers when it has ended, so it can take that long and a few seconds more.

The rank guard kills its rank when the run is over, when the launcher is gone, or when the guard
itself is killed. A process that a rank moves to another process group is out of its reach.

A program that starts this launcher must pass its own standard input on to it, keep the launcher in
its process group, and on SIGTERM keep reading the output until the launcher ends. It must also watch
the exit of the launcher and not only the end of the output, which the ranks hold open: a launcher
that dies while a rank guard is still starting is noticed only when the program ends.
`ProcessSupervisor.tree_stop_supported()` tells whether the platform can end such a run (Linux and
macOS). The service passes the answer on as `machine.tree_stop` of the run options, and offers
`torchrun` only where it is true.

A client that starts the service should use `serve --exit-on-stdin-eof` and keep the write end of
the pipe on the service's standard input open for as long as it lives. The service then ends its runs
and exits when the client is gone, even after a crash, and a lost event stream does not cancel a run.
Without the option, losing the event stream cancels the run. The option exists from service protocol
1.1 on; `probe --json` reports the protocol before the service is started. A host that calls
`create_app` itself makes the same choice with `disconnect_policy`.

## Allowed folders

`serve --allowed-root FOLDER`, given once per folder, fills `ServicePolicy.allowed_roots`. A client may
then name cases and input files there with absolute paths. `create_app` adds the working directory of
the service and the run root, given or temporary, as `own_roots`; no other folder is opened.
`GET /api/system` tells a client the folders of the option.

With allowed folders the service judges every input before a provider call, by where it leads:
`source.path`, the fields for which `services.is_input_key` is true, and what an operation gets as
`path`. Before `prepare_run` and operations, which read the files, it also follows the files that a
mesh names with `INPUT=` and the links in a folder. `input_files.included_files` finds the former by
the rules of TiFEM's Abaqus reader; a test in TiFEM compares the two. An application that adds an
input field under a new name has to add the name to `is_input_key`. An operation on a file outside
the working directory runs in the allowed folder that holds the file, because providers read nothing
outside their directory. The mesh that the configuration of a run names is the exception:
`input_files.usable_folders` tells the provider all folders that it may read in the call.
`render` and `migrate` check `source.path` only; they do not open input files.

## Run options

`GET /api/apps/{app_id}/run-options` describes what an app offers on this
machine: the JSON Schema of its options, the backends and launchers with a
reason for each one that is not available, and the machine facts behind them.
The service keeps the answer; `?refresh=true` asks again. When `nvidia-smi`
gives no answer, the machine facts carry `gpu_error`, CUDA is listed with that
reason, and the next request asks again. `POST /api/runs`
takes the choice as `options`. Without `options` a run starts as it did
before they existed.

A provider opts in with the methods of `RunOptionsProvider`: `run_options()`,
and `prepare_run(document, options=None)`. A provider without them keeps
working and is reported with `supported: false`.

A start that is refused answers 422 with one sentence in `details.reason` and
the findings in `details.diagnostics`. The `scope` of a finding says whether
its pointer addresses the options (`run_options`) or the authored document
(`document`).

| Code | Meaning |
|---|---|
| `run_options_invalid` | a wrong type or bound, an unknown key, or fields that contradict each other |
| `run_options_unsupported` | the app takes no options, or failed to list them |
| `run_option_unavailable` | valid, but not on this machine |
| `run_refused` | the document, or the document with these options, cannot run |

A start with options on CUDA is refused with `run_option_unavailable` while an active run of the same
service holds one of its GPUs. The pointer is `/devices`, or `/processes` when only the number of
processes was given. A run whose GPUs are not known counts as using all of them: a CUDA run without
options in a service without `CUDA_VISIBLE_DEVICES`, or a TiFFT run that leaves its FFTs to Torch on
any GPU. The GPU is free again when the run has its terminal event. A start without options is
never refused for this reason, so that older clients work as before, but it holds its GPU against
starts with options. GPU use by other programs, or by another service, is not seen.

A 504 `provider_timeout` with `details.method: run_options` means that the app
did not list its options in time; the same start can be sent again.

## Experimental configuration options

`nw_capabilities.experimental` is the one implementation of the
experimental-option convention (`INV-EXP-*` in `INVARIANTS.md`) that the
applications share:

- `experimental_field()` / `experimental_values(...)` are the
  `json_schema_extra` markers on an application's config fields, so the
  published JSON Schema carries `"maturity": "experimental"` or
  `"experimental_values": [...]`;
- `require_experimental_opt_in(model, allowed=...)` fails validation, naming
  each option path, when one is set without the top-level
  `allow_experimental: true`;
- `experimental_options_in_use(model)` and `warn_experimental_options(...)`
  give the run's single warning and the list written to its output metadata;
- `hide_experimental_fields(view, schema)` removes marked fields from a
  guided authoring view.

## Refusals and failures

A provider answers for its document in two ways, and clients must be able to tell them
apart:

- **The document is at fault.** `parse` and `evaluate` return diagnostics. `normalize`,
  `render`, `migrate` and `prepare_run` raise `nw_capabilities.provider.DocumentRefusedError`
  with the diagnostics. The service answers 422 `document_refused`, with the pointer of the
  field and every diagnostic in `details`, and the app stays available. The start of a run
  answers `run_refused` instead, in the form that "Run options" describes.
- **The provider is at fault.** Any other exception, a crash or an exceeded budget. The
  service answers 503 `provider_degraded` or 504 `provider_timeout`.

`nw_capabilities.strict_yaml` loads YAML and JSON and refuses a mapping key given twice. It
needs PyYAML, which applications with YAML documents install themselves.

## Provider processes

Provider code never runs in the service process. Each app gets one worker process, started
by the first call that needs the implementation and kept for the next ones; a second one
runs only while calls overlap. A call that exceeds its budget ends its worker, and the next
call starts a new one. Workers take over the service's environment and working directory
when they start, and end with the service, also in the middle of a call. A caller can name another
directory for a call (`ServicePolicy.provider_directory`); the provider then resolves relative paths
there.

A call has a budget of 10 s. `prepare_run` has its own, 120 s, because it reads the mesh
(`ServicePolicy.run_preparation_timeout_seconds`). A call that runs out of time answers 504 for that
call only: the app stays available, and the next call tries again. The routes for manifests, schemas,
catalogs and workflows wait for a provider outside the event loop, so a slow app does not hold up
the others. A start whose client has gone during the preparation is given up: no run is left behind.

## Checking a case

`services.checks.CaseCheckService` answers whether a case can run. `evaluate` alone does not:
its `valid` means that the structure and the values are right, while unimplemented options and missing input
files show up in the support states and in run preparation. The check combines them into
`ready` and a list of findings, each with a level: `block`, `ask`, `warn` or `suggest`. The
HTTP route `POST /api/apps/{app_id}/documents/check` (from protocol 1.3 on), the commands and the
assistant server all use it. They differ only in its `ServicePolicy`: the allowed folders, the
directory of the provider and the time limits.

A check takes the run options of a start as an option, in the form of `POST /api/runs`, and judges
them as a start does. The `scope` of a finding says whether its pointer addresses the document or the
run options.

A provider reports the files that a document names in `resource_resolutions` of its
normalized document, one entry with `pointer`, `authored`, `resolved` and `exists` per file.
An optional `hint` says how to get a file that is missing. A relative name is looked for beside the
case and then in the working directory of the provider: the folder in which the service was started,
or for the case tools the listed folder, or the folder of `mcp --start-in`. The check warns with
`input_from_start_folder` when a saved case gets a file from the second place, except for a case
below `examples` of a checkout.

With allowed folders, a path is judged by where it leads, so a `..` that stays inside them is accepted. An input outside them is one `block`
finding, whose `folder` has to be added to the allowed ones, and the provider is not asked further
about the case. The provider's `prepare_run` can
compare the case with those files; what it reports there, as a refusal or in the `diagnostics` of
the `RunSpec`, becomes a finding.
`input_files.named_input_files` finds them from a list of fields.

`supported_studies.json` lists the studies that the maintainers support. It is edited by hand;
`supported_studies.py` describes an entry. A case outside the list gets a warning. The shipped
list names the verified setups of the current TiFEM, TiFFT and TiPF demonstration cases.

## Case tools and assistants

`tool_list.TOOLS` is the one list of the case tools: name, command, summary, arguments and the
working rule that comes first. The assistant server (`mcp.py`, `mcp` extra) and the command line are
built from it, and so are the tables in `docs/capabilities/assistant.md`. After a change of the list,
run `python -m nw_capabilities.tool_tables` in a checkout to bring the page up to date.
`tool_list.RULES` is the one text of the working rules; the server sends it as its instructions, and
`numerixweave-capabilities guide` prints it.

`cases.CaseTools` has the tools that read, and `cases.CaseEditor` adds the ones that write below one
folder. They hold no knowledge of an application: they call the services that the HTTP routes use.
A new tool is a method there and an entry in the list. The caller never sends the text of a file; the
provider checks and renders it.

`case_workflow` leaves out the workflows that an answer rules out, asks only the questions that can
still decide between the others, and applies the one that is left with `apply_workflow_seed`.
`case_freeze` writes the canonical case and `experiment.lock.json`, with the hash of every input
file and the version and file hash of every installed NumerixWeave package.

A provider takes part in two of these through operations with fixed ids. `resource.run.summarize`
reads a finished run folder and returns facts, tables and notes. An operation whose id starts
with `case.generate.` is listed as a template with parameters: it writes the input files beside
the given path and returns the `authored` case and the names of the `files`.

With `mcp --start-in FOLDER` the providers work in that folder for every case, as in a service started
there, and it counts as one of `ServicePolicy.own_roots`. It is not a listed folder: no tool opens or
writes a file there because of it. `apps_list` names it as `start_folder`. A freeze records it in the
lock file as `start_folder` when the case has input files, and `run` looks in the same place. Without
the option the lock file has no such member.

SIGTERM and SIGHUP end the assistant server with all its provider processes
(`ProviderRegistry.close(for_good=True)`); the exit status is 128 plus the number of the signal.

The tools read only the folders that the user listed. `numerixweave-capabilities run` starts a frozen
case after a person has confirmed it in a terminal, and `numerixweave-capabilities guard` is a Claude
Code hook against runs by an assistant. See `docs/capabilities/assistant.md`.

## Fixtures

`fixtures/` holds the client-neutral JSON corpus the tests validate
against:

- `documents/` — RFC 6901 escaping, typed patch values, rejected patch
  documents, migration negative cases;
- `contracts/mock_app/` — a complete domain-free application: manifest,
  schema bundle, authoring profile, catalogs, templates, one operation,
  and one run;
- `contracts/invalid/` — payloads that must be refused, each with the
  error message it must be refused with.

It is protocol data, not test scaffolding — a non-Python client can use
the same files.

## Install

```bash
# providers and any client that only needs contracts
pip install nw-capabilities

# service host (not required for providers or contract-only clients)
pip install 'nw-capabilities[server]'

# server for AI assistants
pip install 'nw-capabilities[mcp]'

# equivalent entry paths
numerixweave-capabilities --help
python -m nw_capabilities --help
```

Application providers depend on `nw-capabilities`, never
`nw-capabilities[server]`. A service host or workflow bundle installs the
`server` extra alongside the provider distributions it intends to discover.
Simulation-only installs do not pull the HTTP stack implicitly.

For a workspace checkout, install every member with `uv sync --all-packages`.
To exercise the service and the assistant server as well, use
`uv sync --all-packages --extra server --extra mcp`, followed by
`uv run numerixweave-capabilities serve`. Name both extras: `uv sync` removes the packages of an
extra that the command leaves out. Release verification builds the
member wheel and installs that wheel in a clean target; an editable checkout
is not the supported release boundary.
