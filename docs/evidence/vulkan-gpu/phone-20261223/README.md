# Phone record of 2026-12-23: the conformance list

Runtime: the CI build `0.3.0-dev.5f9d111` of `main`, staged below `/tmp`. The
driver source of release 0.4.0 is the source of this build, apart from the
version number. The hashes are in `run.json`. The installed release 0.1.0 was
not used or changed. The Iced shell ran during all tests, and its process did
not restart.

## Which cases ran

The must-pass list of VK-GL-CTS `bd3cef04` has 3,214,543 cases for this suite.
The full list ran once on 2026-12-22 and 2026-12-23, on several builds of the
driver. In those runs 147,794 cases gave a result
other than a skip. The other cases need a feature or a format that the driver
does not report. They did not run again on this build.

This record has those 147,794 cases, all on one build, in 44 parts.

| Result | Cases |
|---|---|
| Pass | 147,577 |
| Skip | 143 |
| Warn | 50 |
| ExpectedFail | 24 |

Each part matched the expectation files. There was no crash, no time limit, no
GPU fault and no GPU hang.

- `groups.csv`: the number of results for each group.
- `not-passed.csv`: each case with a result other than a pass.
- `run.json`: the hashes, the suite revision and the totals. `cases_sha256` is
  the hash of all case names, sorted in byte order, one on each line. The hash
  of `a5vk-fails.txt` is from before the comment at its start changed. The
  list of cases in it is the same.

The 143 skips are cases that ran on an earlier build. Most of them now have an
entry with a reason in `a5vk-skips.txt`. Of the 50 warnings, 43 are in tests of
a failed memory allocation, 4 in tests of pipeline cache hits, and 3 in tests of
the filter precision of half-float formats.

## The 24 expected failures

- 16 cases, #65: border colors in compute shaders (`descriptor_copy.compute.*`
  and `push_descriptor.compute.*`).
- 2 cases, #30: `info.device_properties` and
  `occlusion_query.no_attachments_single_sample`.
- 6 cases, `output_location.array.b10g11r11-*`: an error in the test. The format
  is not a color attachment here, Vulkan does not require it, and the test does
  not check.

## Not tested

The WSI cases, because they would share the display with the live shell; the
compiler worker; and, on this build, the cases that
an earlier build skipped. This is not a conformance submission.
