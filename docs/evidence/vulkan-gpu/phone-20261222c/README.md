# Third phone record of 2026-12-22

Runtime: the CI build `0.2.0-dev.474bd7b` of #67, staged below `/tmp`. Its
driver source is the source of release 0.3.0, apart from the version number. The
hashes are in the `.json` files. The installed release 0.1.0 was not used or
changed. The Iced shell ran during all tests, and its process did not restart.

| List | Pass | Fail | Skip | Files |
|---|---|---|---|---|
| Smoke list | 38 | 2 | 9 | `smoke.*` |
| `pipeline.monolithic.multisample`, a selection of 496 | 82 | 10 | 404 | `coverage.*` |
| `suballocation.multisample` | 74 | 0 | 256 | `multisample.*` |
| Multisampled images with immutable samplers | 32 | 0 | 64 | `immutable.*` |
| Render passes with several subpasses | 32 | 0 | 13 | `subpasses.*` |
| Basic subgroup operations | 6 | 0 | 6 | `subgroups.*` |
| Multisampled integer images | 288 | 0 | 0 | `integer-msaa.*` |
| Input attachments | 1344 | 0 | 0 | `inputs.*` |
| `attachment` and `attachment_allocation` | 232 | 0 | 1068 | `attachments.*` |
| Resolves and unused attachments | 165 | 0 | 481 | `resolve.*` |
| `blend.format`, 1 of 20 | 55 | 0 | 150 | `blend.*` |
| Arrays of descriptors | 156 | 0 | 0 | `arrays.*` |
| Other descriptor cases, a selection | 387 | 3 | 402 | `descriptors.*` |
| Border colors in compute shaders | 0 | 3 | 0 | `border.*` |

One case is in the last two lists, so 17 different cases fail:

- 12 cases, #30: device features and limits, and multisampled depth and stencil
  images.
- 3 cases, #65: border colors in compute shaders.
- 2 cases, #66: storage texel buffers in fragment shaders.

`UnexpectedImprovement(Pass)` in a `.csv` is a pass of a case that the
expectation file still had as a failure. The table counts it as a pass.

## GPU read fault

One earlier run of the day, with the build `b52079e` of #62, stopped on two GPU
read faults in `descriptor_copy.compute.sampler_array0`, or directly after it.
The addresses fit a read of border colors from an address that the driver did
not set. Since then compute samplers clamp to the edge. The case still fails,
because the color is wrong, but it causes no fault (#65). The runs in this
record had no GPU fault.

## Not tested

The full must-pass list, the compiler worker, recovery from a GPU fault, a
performance comparison, and the Iced shell with this build.
