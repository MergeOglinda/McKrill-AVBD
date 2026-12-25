# PerfCompare

`compare_perf.py` compares two runs of the performance tests (`Tests/Performance`, Performance Testing API) and writes a CSV with one row per test and sample group (for example `Scenario5_BrickRing110k` / `Step, window`).

```
python3 Tools/PerfCompare/compare_perf.py baseline.xml candidate.xml -o comparison.csv [--threshold 5]
```

Both inputs are the NUnit XML result files that Unity's Test Runner exports (*Export results*). The script reads the `##performancetestresult2:` JSON lines in the output of each test case and matches tests by full name. Python 3, standard library only.

Per row: the median, average, sum, min, max, standard deviation and number of samples of both runs, the change of the median (absolute and in percent of the baseline) and of the average, and a verdict:

- `better` / `worse`: the median moved by more than `--threshold` percent (default 5). The direction follows the group's `IncreaseIsBetter` flag, so for the time groups a lower median is `better`.
- `same`: within the threshold.
- Counters without a unit (bodies, joints, manifold slots, overflow) are `same` or `changed`.
- `only in baseline` / `only in candidate`: the test or group is missing from one run.

The console lists the time groups (except `Build scene` and `Step, first`, which are only in the CSV) whose median moved by more than the threshold, and, on separate `sum` lines, those with more than one sample (in both runs) whose sum of the samples moved by more than the threshold (with the difference in the group's unit). The sum depends on the number of samples, so the console shows the sample counts when they differ.

Units that differ between the runs are converted to the baseline's unit. A group with a single sample (`Build scene`, `Step, first`) is noisy; look at the sampled groups first.

## Several runs per side: `multi_compare_perf.py`

```
python3 Tools/PerfCompare/multi_compare_perf.py baseline_folder candidate_folder -o comparison.csv [--threshold 5]
```

The same comparison, but each side is a **folder** with the result files (`*.xml`, not searched recursively) of several runs of the suite. For every test and sample group, each field (median, average, sum, min, max, standard deviation) is the **median over the runs** of that field, and the sample count is the median count (the lower one for an even number of runs, so it stays whole). The CSV columns, the verdicts, the threshold and the console output are those of `compare_perf.py`, applied to those medians, so one noisy run does not move a result. A folder with one file gives the same CSV as `compare_perf.py`; a single file path is accepted in place of a folder.

- The console starts with the number of runs on each side.
- A test or group that some runs of a folder lack is aggregated over the runs that have it, with a warning on stderr.
- `baseline_status` / `candidate_status` hold the test's status in the runs; if the runs disagree they list all of them (`Failed/Passed`).
- A file that is not a performance result (no test cases or no `##performancetestresult2:` lines) stops the script and is named in the message.
- **Frame time charts.** For every test and every time group with more than one sample (the `Step, ...` groups hold one sample per frame) a PNG is written to `--charts-dir` (default: the CSV's name without `.csv` plus `_charts`; `--no-charts` turns it off). x = frame number (the sample's index in the group), y = frame time in the group's unit. Baseline (blue) and candidate (orange) share the chart; each point is the median over the runs of that frame's sample, and the bar through it runs from the smallest to the largest sample of that frame over the runs. Needs `matplotlib` (imported only for the charts; without it the script says so on stderr and still writes the CSV).
- It imports `compare_perf.py` from the same folder, so keep the two together.

Tests of both: `python3 -I Tools/PerfCompare/test_multi_compare_perf.py` (synthetic result files).

## Tests with rendering: category `PerformanceRendering`

The `*RenderedPerformanceTests` classes are copies of the five performance tests that draw the scene after every step, each with shadows on and off (22 test cases). Every time group of a phase comes three times: `Step, phase`, `Render, phase` (draw calls, camera, shadow pass and the wait for the picture) and `Frame, phase` (both, one after the other; they do not overlap as they can in a game). The picture is 1920 x 1080 with a camera of the test and the project's URP asset, except the shadow distance, which each scene sets. Each test case saves one picture to the temporary cache folder of the project and logs its path: look at it once to see what is timed.

They are not in the category `Performance`, so the default run does not include them. To compare two refs with them:

```
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline ref-a -Candidate ref-b -TestCategory PerformanceRendering -ExpectedTests 22
```

Both refs must contain the rendered tests. In the Test Runner window, select the category `PerformanceRendering` in the Play Mode tab. The GPU is idle for a moment between two samples, so lock the GPU clocks for small differences.

## Automated A/B runs: `run_perf_ab.ps1`

```
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline origin/main -Candidate origin/my-branch [-Runs 8] [-Warmup] [-TestFilter "Scenario5_BrickRing110k"]
```

Windows PowerShell 5.1 or PowerShell 7, with git, Python 3 and the Unity editor version of the project installed (Unity Hub folder, or `-UnityPath`). The script:

1. resolves both refs and checks each out in its own git worktree under `-WorkRoot` (default: `mckrill-avbd-perf` next to the repository), so each side is a separate Unity project with its own `Library`; keep the folder, because the second invocation then skips the long first import. The worktrees are scratch folders: local changes in them are discarded;
2. imports each project once in batch mode (no tests), which stops the script early when a side does not compile;
3. runs the suite `-Runs` times per side (default 8), one Unity process per run, alternating who goes first (A B, B A, ...). `-Warmup` adds a discarded run per side first;
4. runs `multi_compare_perf.py` on the two result folders.

The output goes to `<OutRoot>\<timestamp>\`: `baseline\runNN.xml` and `.log`, `candidate\...`, `meta.json` (refs, commits, GPU, editor) and `comparison.csv`. A run without a result file, a result with a failed test or with another number of test cases than `-ExpectedTests` (default 5) is listed at the end and makes the exit code 1. The tests need a GPU: the script never passes `-nographics`, and the machine should be idle while it runs. Use `origin/<branch>` to take the remote state of a branch (the script fetches first unless `-NoFetch`); a plain name is the local branch.

### A range of commits: `-TargetCommit`

```
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline 2222222 -TargetCommit 5555555 [-Runs 8] [-Warmup]
```

Instead of `-Candidate`, `-TargetCommit` takes the last commit of a range. The baseline stays the same and the candidate becomes every commit after the baseline up to and including the target, oldest first. With the commits `1111111` (oldest), `2222222`, `3333333`, `4444444` and `5555555` (newest), the call above does the same as these three invocations:

```
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline 2222222 -Candidate 3333333
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline 2222222 -Candidate 4444444
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline 2222222 -Candidate 5555555
```

- The commits are those of `git rev-list --reverse --topo-order <baseline>..<target>`, so when the range holds a merge, the commits of the merged branch are in it too. The baseline must be an ancestor of the target. The script fetches once, resolves the range, lists it, and then goes through it.
- Each candidate gets its own `-Runs` runs (and its own `-Warmup`), and the baseline is run again next to each one, so that a drift of the machine between candidates does not move a comparison. The cost is `-Runs` times two suite runs per commit.
- Each candidate's results are in `<OutRoot>\<timestamp>\NN-<commit>\`, laid out as for a single comparison (`baseline`, `candidate`, `meta.json`, `comparison.csv`). `range.json` in `<timestamp>` lists the commits with the status of each (`pending`, `ok`, `problems`) and is updated after every candidate.
- A commit in the middle of a range may not build. That candidate is reported (and makes the exit code 1) and the range goes on with the next commit.

#### Each commit against the one before: `-CompareConsecutive`

```
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline 2222222 -TargetCommit 5555555 -CompareConsecutive [-Runs 8] [-Warmup]
```

With `-CompareConsecutive` (only together with `-TargetCommit`) every commit of the range is compared with the commit before it instead of with the baseline, so each result is the effect of one commit. The call above does the same as:

```
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline 2222222 -Candidate 3333333
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline 3333333 -Candidate 4444444
.\Tools\PerfCompare\run_perf_ab.ps1 -Baseline 4444444 -Candidate 5555555
```

- "The commit before" is the previous commit in the listed range (see above), which in a range with a merge is not always the parent. The first candidate's baseline is `-Baseline`.
- Every comparison runs both sides, so a commit in the middle is run twice (once as a candidate, once as a baseline) and the cost is `-Runs` times two suite runs per commit. `range.json` has `compareConsecutive` and the `baseline` of every commit; `meta.json` of each folder names the baseline commit of that comparison.
- If a commit does not build, the comparison after it has a baseline that does not build either and is reported as well.
