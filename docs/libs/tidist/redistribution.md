# Redistribution

A halo schedule copies a few planes between neighbours. A **redistribution** moves a whole grid
from one box decomposition to another, for example from x slabs to y slabs, which is the
transpose step of a distributed Fourier transform. The normative text is the module docstring of
`tidist.redistribution`.

!!! warning "Experimental"
    Every name on this page is in the Experimental tier ([stability](stability.md)).

## Use

```python
import numpy as np
import tidist
from tidist.redistribution import BoxLayout

ctx = tidist.init()
grid = (nx, ny, nz)
x_slabs = BoxLayout.slabs(grid, ctx.size, axis=0)
y_slabs = BoxLayout.slabs(grid, ctx.size, axis=1, order=(1, 2, 0))  # stored as (y, z, x)

move = ctx.schedules.redistribution(x_slabs, y_slabs, lead=3, trail=2, dtype=np.float64)
a = np.zeros((3, *x_slabs.storage_shape(ctx.rank), 2))
b = np.zeros((3, *y_slabs.storage_shape(ctx.rank), 2))
bound = move.bind(a, b)

bound.forward()        # a -> b, all three channels
bound.inverse(lead=1)  # b -> a, channel 0 only
```

`lead` is a leading axis (channels) and `trail` a trailing one: 2 for complex numbers stored as a
real and an imaginary part, otherwise 1. Storage has the exact extents of the rank's box, without
ghosts or padding: `(lead, *layout.storage_shape(rank), trail)`.

| Storage | Condition |
|---|---|
| NumPy array | C-contiguous and writeable; any number of grid axes; not on `nccl` or `nccl_native`, whose buffers are on the GPU |
| scalar Taichi field | exactly three grid axes; at most `2**31 - 1` elements |
| `None` | only where the rank's box is empty (more ranks than planes) |

## Limits

- `max_staging_elements` bounds each of the two staging buffers. A call that needs more runs in
  several rounds over the leading axis. All ranks run the same rounds. If not even one leading
  entry fits, the build is refused.
- `max_message_bytes` (default 1 GiB) cuts the data for one peer into several messages.
- The points that stay on the rank are copied directly and use no staging. One rank needs no
  buffers and sends nothing.

## What one call copies

With Taichi fields on several ranks, a kernel copies the own block once, and every other element is
packed and unpacked:

| Step | Reads | Writes | Which elements |
|---|---|---|---|
| pack, one kernel per peer | source field | send buffer | all but the own block |
| transfer, one message per peer | send buffer | the peer's receive buffer | the same |
| own block, while the transfer runs | source field | destination field | the own block |
| unpack, one kernel per peer | receive buffer | destination field | all but the own block |

All leading entries of a round travel in one message per peer. The kernels loop in the order of the
memory they write, so when the two storage orders differ only the reads are strided. No block is sent
from the field itself: with several leading entries the block of a peer is contiguous only if the axis
that the other layout cuts comes before the leading axis in memory, which a `BoxLayout` cannot say.

## Failures

Building and binding are collective: a bad argument, a failed allocation or an array of the wrong
shape on one rank raises the same `RedistributionError` on every rank. `forward` and `inverse` run
inside solver products and check nothing collectively. An exception inside them ends the job when
there are several ranks, since the peers may already be waiting. All ranks must make the same
calls in the same order with the same `lead`.

With `check=True` every segment ends with a sequence word, as in a
[halo schedule](schedules.md), and a rank that made different calls raises `SequenceMismatch`.

## Transports

`serial`, `loopback`, `host` (gloo or MPI), `nccl` and `nccl_native`; any other transport is refused
by name. The CPU transports are covered by the test suite. The two GPU transports are covered by
`python -m tidist.selftest`, which has passed with this check on two A100.
