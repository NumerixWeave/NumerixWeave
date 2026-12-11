# Frozen upstream provenance

`nw-flowtrace` was absorbed into NumerixWeave for the public-beta dependency
boundary.

| Field | Value |
|---|---|
| Former repository | A private predecessor repository of the same project |
| Frozen commit | `1e64d64288750fdacf181570f5b025481a127e03` |
| Commit author | Shmuel Osovski |
| Commit timestamp | 2026-06-12T10:42:33+03:00 |
| Imported assets | Tracked `nw_flowtrace/*.py` package sources |
| Excluded assets | Generated trace reports, demos, locks, caches, and external worktree changes |
| License | NumerixWeave licence, LGPL-3.0-only |

The member is now maintained in this repository. There is no automatic or
implicit synchronization with the predecessor repository. The imported
Python sources were normalized with the repository's Ruff formatter and safe
lint fixes; no behavioral adaptation was made during the import. The two helper scripts under `scripts/`
(`install_jarvis.sh`, `batch_flowtrace.sh`) are maintained here as well.
