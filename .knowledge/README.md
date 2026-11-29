# `.knowledge/` — NumerixWeave failure memory

This folder follows the AKMS `.knowledge/` convention. It holds NumerixWeave's failure lessons and the configuration for the
`akms-failure-memory` tool.

| Path | What it is | Tracked |
| --- | --- | --- |
| `failure-memory.toml` | Project configuration, the only config authority | yes |
| `failure-memory-release-pin.json` | The `akms-failure-memory` version range the config works with | yes |
| `lessons/` | The lesson registry, schema 2: one `<ID>.json` per lesson plus `_registry.json` | yes |
| `moved_lessons.json` | Ids of the research lessons that are kept in a separate research repository, not here, and the related links dropped with them | yes |
| `graph/local_state.yaml`, `graph/propagation_config.yaml` | AKMS graph overlay state and its config, when a graph exists | yes, when present |
| `graph/graph.json`, `graph/.qmd_cache/` | Compiled graph and query cache, rebuilt from the lessons and nodes | no, disposable |
| `local-nodes/generated/`, `generated/`, `provider/`, `.failure-memory.lock` | Compiler, route, provider and lock outputs | no, disposable |
| `code-mirror/` | One Markdown mirror per source file, written by the repo-wiki exporter shipped in `akms` (`mirror_provider = "builtin"`) | no, disposable |
| `checkpoints/`, `task_instructions.md`, `sessions/` | `akms orchestrate` run state and run records | no, local |

`lessons/` is canonical. The generated nodes and the route index are rebuilt
from it with `failure-memory compile` and are never edited by hand.

## Lesson ids

Existing ids `L001`–`L509` never change. New lessons get dated ids,
`L<YYYYMMDD>-<4 Crockford base32 chars>` (for example `L20261101-k3f9`), so two
branches never allocate the same id (`validation.id_style = "dated"`). The
legacy range has gaps: the research lessons listed in `moved_lessons.json` are
not part of this registry, and a few other numbers were never allocated here.

Source code cites a lesson by id only: `see lesson L211`.

## Commands

Run the tool from an isolated Python 3.12 environment with an `akms-failure-memory`
in the version range of the pin (`>=0.4,<0.5`), never from NumerixWeave's
`.venv`. The CLI comes from the AKMS repository (`CEmM2/AKMS`); build it from a
0.4 release tag (`v0.4.0` or a later `v0.4.x`), exported so the clone is not
touched. `akms-failure-memory` 0.4 needs `akms` from the same release:

```bash
git -C <akms clone> archive v0.4.0 | tar -x -C <src>
uv venv --python 3.12 <venv>
VIRTUAL_ENV=<venv> uv pip install <src>/packages/akms <src>/packages/akms_failure_memory
<venv>/bin/failure-memory --version   # failure-memory 0.4.0
FM=<venv>/bin/failure-memory
CFG=.knowledge/failure-memory.toml

$FM add --from-json lesson.json --repo . --config $CFG --global-vault /read-only/vault
$FM add --interactive           --repo . --config $CFG --global-vault /read-only/vault
$FM validate --repo . --config $CFG
$FM compile  --repo . --config $CFG --global-vault /read-only/vault
$FM ci-check --repo . --config $CFG
```

`refresh all` rebuilds the lessons, the code mirror and the graph in one pass:

```bash
$FM refresh all --repo . --config $CFG --global-vault /read-only/vault \
  --generated-at "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
<venv>/bin/akms status --repo .   # "Stale Code Mirrors" lists sources newer than their mirror
```

`--generated-at` must be the real refresh time: `akms status` compares it with
each source's last commit and modification time, so a fixed value leaves every
changed file flagged. The mirror never follows symlinks, and a source that does
not parse keeps its previous mirror and is listed in
`provider_metadata.parse_skipped`.

`add` writes one new file under `lessons/`. A maintainer may also add a lesson
file by hand; run `validate` afterwards.

## Amending or superseding a lesson

The registry is append-only: a lesson file is never rewritten, and the CLI has
no amend command. To correct or replace a lesson, record the corrected lesson
as a new one with `add --from-json` (it gets a new dated id; list the old id in
its `related`), then mark the old one in the annotations sidecar
`lessons/_annotations.json`, which `validate`, `compile`, `ci-check` and
`index` check:

```json
{
  "schema_version": "failure-lesson-annotations/v1",
  "categories": {},
  "lessons": {
    "<old id>": {"superseded_by": "<new id>"}
  }
}
```

All three top-level keys are required. Per lesson the sidecar also takes
`categories` (names declared in the top-level `categories`), `contradicts`,
`exceptions` and `applicability`. An id that is not in the registry, a lesson
naming itself or a supersession cycle fails with `annotation_id`. The sidecar
does not change generated nodes or routes: the old lesson is still compiled
and routed, and the supersession shows in `failure-memory index --expand <id>`.

The generated nodes and routes are not tracked and nothing rebuilds them
automatically: after a checkout, pull or rebase that changes `lessons/` or the
config, run `compile`. AKMS 0.4 can do this from git hooks
(`failure-memory hooks install`, per clone); NumerixWeave does not set them up.

Promotion of a lesson into global memory is `manual-human-approved` and is
never done by these commands.
