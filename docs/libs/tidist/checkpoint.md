# Sharded checkpoints

`tidist.checkpoint.ShardedCheckpoint` stores the state of a distributed run, one file per rank,
and gives it back on the same partition. It knows nothing about fields or grids: every rank
hands over its own block of each named array. A serial run is the one-rank case and uses the
same files.

```python
import tidist
from tidist.checkpoint import CheckpointArray, ShardedCheckpoint

ctx = tidist.init()
store = ShardedCheckpoint(
    ctx, "results/run/checkpoints", identity={"config": digest, "owned_ranges": ranges}
)

# chunks() yields this rank's block in C order, in pieces of any size.
store.save(step, [CheckpointArray("u", shape, "f8", chunks)], {"time": t}, keep_last=3)

reader = store.open([CheckpointArray("u", shape, "f8")])  # or step=...
for first, block in reader.rows("u"):
    ...  # rows [first, first + len(block)) of this rank's block
```

`save` and `open` are collective: every rank calls them for the same step with arrays of the
same names. The shapes may differ between the ranks.

## Files

| File | Written by | Content |
|---|---|---|
| `step_<step:08d>.json` | rank 0, last | the manifest: `format` (`tidist.checkpoint`), `format_version` (1), `step`, `ranks`, `identity`, `controls`, per rank the shard's file name, size, and shape, dtype and SHA-256 of each array, and a checksum of all of that |
| `step_<step:08d>_<token>_rank<r:04d>.npz` | rank `r` | the rank's arrays, uncompressed, readable with `numpy.load` |

A checkpoint exists once its manifest does. The token is new for every write, so writing a step
again does not touch the files of the checkpoint that is already there.

- `identity` holds what must be equal at restart, for example configuration digests and the
  partition. It must be the same on every rank and is compared key by key. Where the ranks
  differ, as in the global numbers of the rows they store, gather a digest per rank and put
  the list in.
- `controls` holds the scalars of the step: time, step size, load position, controller history.
  It is returned as `reader.controls` and compared with nothing.

## Writing

Every rank writes its shard to a temporary file, flushes it to the storage device and renames
it. After one collective check rank 0 publishes the manifest with an atomic rename. If a rank
fails to write its shard, all of them delete their shards and raise the same error. If the
publication fails, the shards stay, because a rank cannot always tell whether the manifest is
in place: after such an error the new checkpoint may exist, and it is then complete. A writer
that is stopped at any point leaves either the new checkpoint or the ones before it; the next
`save` deletes the files that belong to none. `keep_last` deletes older checkpoints, but none
of a later step. A problem while deleting old files is logged and does not fail the run.

A run that restarts from an earlier step leaves later checkpoints behind, of a run that nobody
continues. Call `store.retire_later(step)` (collective) once the restart is accepted, and
`store.retire_later(0)` in a new run whose directory may hold checkpoints. Rank 0 then
renames the manifests of the later steps to `step_<step:08d>.abandoned_<token>.json` and logs each
one. They are no longer the latest, and `keep_last` does not count them. Nothing is deleted: give
a manifest its old name back to use the checkpoint again, or delete it, and the next `save`
deletes its shards.

`settings_digest(values)` gives a digest of a configuration block for `identity`. It does not
see empty objects, so a new optional key does not change it while it is unset.

The directory must be reachable by every rank. Files pass through host memory in pieces.

## Reading

`open` checks the format version, the number of ranks, the identity, the names, shapes and
dtypes of the arrays and the checksum of every array, on every rank, before it returns a reader.
Until then the caller has loaded nothing, so a refused checkpoint leaves the live state as it
was. A problem on one rank raises `CheckpointError` on all of them. The message names the file or the key
and lists the other checkpoints in the directory. An older one is used only when the caller asks
for its step.

Another number of ranks is refused: there is no redistribution of a checkpoint.

`tidist.files` holds the file primitives underneath: atomic writes and streamed NPY members of
an NPZ archive.
