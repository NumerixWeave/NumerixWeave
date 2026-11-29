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
| Authoring | bounded profile: pages, blocks, fields, widget refs, condition AST | `contracts.authoring` |
| Content | revisioned catalogs, templates, workflow seeds, evidence | `contracts.catalogs` |
| Operations | operation specs and resource facts / tables / references / previews | `contracts.operations` |
| Runs | structured `RunSpec` and ordered run events | `contracts.runs` |

`contracts.pointers` and `contracts.patches` are reference
implementations, not just models: `resolve_pointer` and `apply_patch`
are the behaviour a client is expected to match.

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

# equivalent entry paths
numerixweave-capabilities --help
python -m nw_capabilities --help
```

Application providers depend on `nw-capabilities`, never
`nw-capabilities[server]`. A service host or workflow bundle installs the
`server` extra alongside the provider distributions it intends to discover.
Simulation-only installs do not pull the HTTP stack implicitly.

For a workspace checkout, install every member with `uv sync --all-packages`.
To exercise the service explicitly during development, then run
`uv sync --package nw-capabilities --extra server --inexact`, followed by
`uv run numerixweave-capabilities serve`. Release verification builds the
member wheel and installs that wheel in a clean target; an editable checkout
is not the supported release boundary.
