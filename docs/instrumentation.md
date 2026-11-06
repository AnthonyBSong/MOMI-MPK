# Timestamp and event instrumentation design
> This is the independent memory-analysis design proposal. See `docs/week2.md` section 0 and
> `docs/decisions.md` for instrumentation already implemented on the fork and its recorded runs.


This is an implementation specification, not an implemented fork change. Source inspected:
MPK commit `4d09bbadc465b50e9bc014095305c76d804da421`, matching the submodule pin and
`experiments/Qwen3-0.6B_110226/tables/mpk_8tok_guids/run.json`. The static analysis works without
these changes. No timing figures from the new CPU pipeline are measured GPU timelines.

## Goals and compatibility

Join each measured task occurrence to a static task descriptor and inference iteration, profile prefill
and decode without altering their completion behavior, and detect missing or overwritten records.
Implement focused commits on the fork's `limo` branch. All new behavior is opt-in; compiling without the
new flags retains upstream behavior. MPK must not import Limo. Exporters consume versioned generic data.
Keep the existing profiler export workaround for legacy captures; a new layout must be identified by
an explicit format version, not guessed from its contents.

## Commit 1: isolated, bounded profiler streams

Opt-in flag: `MPK_PROFILE_SEPARATE_STREAMS`. Modify profiler initialization and buffer setup in
`include/mirage/persistent_kernel/{profiler.h,persistent_kernel.cuh}`, plus the Python compile/init
path where allocation and pointer wiring require it. Check all struct consumers for rebuild needs;
do not assume a RuntimeConfig change is header-only.

Use separate allocations for worker and scheduler streams. Each allocation has a host-initialized,
versioned descriptor containing stream kind, logical lane count, entries per lane, and flags. Kernels
must not rewrite a shared descriptor with their grid geometry. Packed events remain 64-bit entries.
Each lane has an attempted-entry count and an overflow flag; each write is checked before advancing
the pointer. Overflow suppresses the write without overwriting another lane. A valid-entry count,
capacity, and overflow flags are exported with the raw payload. Do not infer completion from zero words.

Worker lanes are `(worker_id, group_id)`; retain one group per current worker. Scheduler lanes are
`sched_id`, including every active scheduler warp, not just warp zero in each scheduler block.
The current scheduler's profiler predicate logs only warp zero, so merely giving the existing macro
a different pointer is insufficient to guarantee all batch-preparation events are visible.
Support split and unified worker/scheduler launches. The selected logical lane ID and lane count must
be explicit arguments to the layout code, rather than derived from `blockIdx` and `gridDim`.

Export CSV with stream kind, lane, raw stream position, event kind/type, raw event number and raw
timestamp; preserve raw ordering. Report unmatched BEGIN/END events and overflow counts. Exact analysis
rejects incomplete captures instead of silently dropping events.

## Commit 2: task identity sidecar

Opt-in flag: `MPK_TASK_ID_LOG=<occurrences_per_worker>`; require profiling and the isolated layout.
At the worker task START/END sites around `_execute_task`, log the full `task_ids[queue_pos]` through the
same predicate thread. Low 32 bits are the static task index; high 32 bits are the inference iteration.
Do not interpret the task ID's high bits as a GPU ID. Store the sidecar alongside the raw profiler data.

The current `task_counter` also increments for `TASK_SCHD_EVENTS` in the worker's completion path.
It is therefore a profiler occurrence counter, not a pure task count. Allocate one uint64 sidecar slot
per **profiler occurrence**, write a task ID at task occurrences, and write `TASK_INVALID_ID` for
worker-side bookkeeping events. Use explicit valid counts and bounds checks. Log BEGIN_TASK_GRAPH too;
TERMINATE has no task timing pair and must not consume a sidecar occurrence.

Join on `(stream_kind, worker_id, group_id, unwrapped_occurrence_ordinal)`. The packed 13-bit event number
is only a modulo-8192 consistency check. Reconstruct ordinals by walking stream positions and pairing
events before sorting by time. Unmatched pairs, counter discontinuities, or overflow invalidate the
exact join; never shift subsequent task identities to hide missing records. Require each task index to
exist, the recorded task type to match its descriptor, and all occurrences to agree on iteration labels.

Storage estimate: `8 * workers * occurrence_capacity` bytes plus counts/flags. This is a sizing formula,
not a measured overhead. Size for per-worker skew, including completion bookkeeping, rather than using
only total tasks divided by workers.

## Commit 3: multiple-step profiling

Opt-in flag: `MPK_PROFILE_ALL_STEPS`. In `prepare_next_batch`, retain the ordinary EOS/context completion
conditions when this flag and profiling are both enabled. Preserve `MPK_TEST_MODE`'s deliberate single-step
behavior independently. Cover MODE_OFFLINE's `if (true)`, MODE_ONLINE's unconditional `return false`, and
the MODE_ONLINE_PINNED `done = true` branch. The latter is an additional site present in the pinned source.
The offline path is the first runtime acceptance target; document validation of the other modes separately.

Resize both streams and the identity sidecar before launch. Capacity is per lane and includes all
bookkeeping and terminal batch-preparation records. Record actual counts after execution. An overflow
must not corrupt computation; mark the capture unusable and rerun with larger capacity.

## Commit 4: timestamp interpretation and exact long captures

Legacy `%globaltimer_lo` timestamps wrap modulo `2**32` ns. Walk each lane in original buffer order,
including BEGIN, END and INSTANT records, before time sorting. Add one epoch on a raw decrease and pair
using stream occurrence identity. This is exact only with an independently justified gap bound shorter
than one timer period and an unambiguous cross-lane epoch anchor. Legacy captures lacking those guarantees
must be labeled ambiguous; modulo subtraction alone cannot recover missing epochs.

For future exact captures spanning arbitrary idle periods, opt-in `MPK_PROFILE_TIME64` stores a parallel
uint64 `%globaltimer` timestamp for **every** packed profiler entry, across both stream kinds. Keep packed
records for compatibility; use the full-width sidecar as the authoritative clock. Validate that its low
32 bits match the packed sample by deriving both representations from the same timer read. Add
`8 * total_entry_capacity` bytes, a sizing estimate. Kernel launch timing does not supply per-lane epochs
by itself. Do not claim a 32-bit-only exporter can resolve arbitrarily long gaps.

## Step and KV correlation

Offline `prepare_next_batch` writes ITER at function entry, before freeing/completing the old batch and
admitting/allocating the next. `TASK_SCHD_PREPARE_BATCH` brackets that call. The existing KV format is
`count` followed by four-int records `(type, group, slot, page)`; types are ALLOC, FREE, ITER and MOVE.
MOVE changes slot ownership and is not a new request. Preserve that mapping during replay.

Proposed join: the nth ITER corresponds to the nth preparation call in **iteration order**, across all
scheduler lanes. Use explicit scheduler iteration labels in the new capture metadata; global timestamp
sorting alone is not enough to establish exact identity. Initial preparation has no preceding computation;
a successful preparation dispatches the next BEGIN task, while the final unsuccessful preparation frees
the last requests and dispatches no new graph. Treat these as separate boundary cases.

Until validated, page counts are exact in KV-log event/iteration coordinates but wall-clock boundaries
are bounded by the preparation START/END window. Attaching every allocation/free to START is an estimate,
not an exact event timestamp. Admission and completion are not the original request arrival time.
A request's last FREE is only completion after checking the completion condition; windowed caches can
free pages mid-request. Never infer external arrival times from allocator events.

Validation must compare ITER counts with successful/terminal preparation calls, check task-iteration
transitions, replay allocator invariants and MOVE ownership, and include requests completing while another
is admitted. If exact per-event wall times are needed, add a separate opt-in full-width KV timestamp
sidecar; do not modify the four-int legacy format silently. That extension remains deferred until the
join experiment establishes whether bounded preparation windows satisfy the report.

## Runtime acceptance and overhead experiment (future work)

1. Compare saved token IDs for an ordinary unprofiled run and each enabled flag combination. Compare
   all-steps profiling with the ordinary completion behavior; upstream's deliberately truncated profiling
   mode is not a full-output baseline.
2. For every complete step, match observed static task/type coverage to the graph, distinguish BEGIN
   from computation, and account for bookkeeping separately. Check both prompt and decode steps.
3. Force the 13-bit occurrence counter to wrap and test captures crossing timestamp wrap, including idle
   lanes. Test TIME64 captures with a gap longer than one legacy period. Legacy ambiguous cases must fail
   exact analysis explicitly.
4. Force each stream and sidecar to overflow independently. Check canaries, flags and valid counts;
   incomplete data must not be accepted as a complete trace.
5. Exercise split/unified layouts and multiple scheduler warps. No header or entry address may be shared
   between stream kinds. Verify preparation-event completeness on every scheduler lane.
6. Record the command, model, tokens per step, request count, source commit, compiler flags and capacities.
   Warm the compiled kernel, then run 10 timed repetitions per flag combination in alternating baseline/
   instrumented order. Report median and range, token identity, bytes reserved, valid record counts and
   overflow status. Measure plain execution, existing profiling, isolated profiling, identity logging,
   all-steps capture, and TIME64 separately. These are experiment instructions, not claimed measurements.

CPU exporter tests should cover damaged headers, counter wrap, missing pairs, unmatched sidecars,
unknown task IDs, inconsistent types, ambiguous legacy epochs, full-width timestamps, and initial/final
KV boundaries before the first runtime experiment. None of these fork changes or GPU tests is implemented
by this static-analysis change.
