Your table supports a design with three parts. It is based only on what the table shows.

1. Compile-time arena for intermediates

Evidence: the pool is within 0.47 MiB of the ASAP peak in every row, so a safe reuse plan loses almost nothing.
Design: run the lifetime analysis once on MPK’s task graph, give each intermediate buffer an offset in one shared block, and allocate that block instead of one cudaMalloc per tensor.
Payoff: about 14% to 34% of intermediate memory, or up to roughly 78 MiB for 8B at T=512.

2. Change what the biggest buffer stores

Evidence: at T=512, argmax_in is 150 MiB of a 151–154 MiB peak, and reuse can’t shrink a buffer that must exist whole.
Design: the last-token logits gather. Keep only the last token’s scores per request (150 MiB → about 2.3 MiB).
Payoff: this lowers the peak itself. Recompute the table after the change, since the new peak will be set by the next-largest values and I can’t give you that number.

3. Pair it with the larger savings

Evidence: at T=8, the whole intermediate budget is 2.4 to 3.6 MiB, out of 9.8 to 35.6 GiB total.
Design: the arena and gather matter most at larger step sizes. The big wins at the sizes you can run are right-sized KV pages (128 tokens, sized from the workload) and releasing duplicated weights.

Poster-sized version:

Plan buffer reuse at compile time from the task-graph DAG: pooled lands within 0.5 MiB of peak live.
Shrink the largest buffer: last-token logits gather (150 → ~2.3 MiB at T=512).
Right-size the KV pool with small pages, and release duplicated weights.

Caveats: parts 1 and 2 pay off mostly at T=64 and T=512, which are static analysis only until the A100 attention limit is fixed. Mark every part “planned” until you’ve measured it, and check the 2.3 MiB estimate before printing.

what is the method to find scheudling of different items to be reused together. note we only have 2-3 weeks to implement this

The method you already built for the table is the one to use. It has four steps.

1. Find each value’s lifetime. For every value (one write plus its readers), record which tasks write it and which read it. This is your producer/consumer parse of the task graph.

2. Decide which pairs may share space. Two values can share bytes only if every task touching one is guaranteed to finish before any task touching the other starts. In the DAG, that means every writer and reader of one reaches every writer and reader of the other. Compute reachability once as bitsets over tasks (about 7 MB for 0.6B, about 26 MB for 8B, per your estimate), then fill in a “may overlap” table for all value pairs.

3. Pack with a greedy plan. Sort values by size, largest first. For each one, take the lowest offset (256-byte aligned) that doesn’t collide with any already-placed value that it is allowed to share with. The arena size is the highest end offset. This is your first-fit “pooled” number.

4. Check the plan. Verify that no two values placed on overlapping bytes fail the reachability rule, and compare the arena size to ASAP peak live. Any pair that fails the check is a bug.

How to fit it into 2–3 weeks:

Week 1: emit the plan. Write the planner as a script that outputs a table of buffer name → offset, plus the arena size. Steps 1 to 4 should already mostly exist, since you computed the pooled column.
Week 2: use the plan in the driver. Allocate one tensor of the arena size and create each intermediate buffer as a view at its offset, in place of separate allocations. Whether MPK accepts externally provided tensors for intermediates is something I haven’t verified in its code, so check this first, since it is the main risk.
Week 3: validate and measure. Compare outputs with and without the plan (same tokens), then measure real GPU memory against the pooled prediction.

Ways to cut scope if time runs short:

Reuse only the largest buffers (argmax_in and the few buffers near the peak). Your table shows they set the peak, so most of the benefit comes from few buffers.
Skip the full reachability matrix and reuse only buffers whose operator-level order is clear (for example, buffers from different layers that are separated by a barrier event).
Do the last-token logits gather first, because it lowers the peak the most at large T.

Caution on expectations. At T=8 the intermediate savings are only about 0.4 to 1.2 MiB, so a working planner will not change GPU memory visibly there. The effect shows at T=64 and T=512, which don’t run on an A100 yet. Without that fix, you can show the planner’s result statically but not as a measured memory drop. The idle KV pages and duplicated weights give much larger measurable savings and are simpler to implement, so consider doing those first.

how do we determine which tasks finish before another task in MPK?

You get it from MPK’s events. A task finishes before another starts only if there is a chain of events connecting them. Your week 2 doc already describes the pieces.

How MPK orders tasks

Each task has a dependent_event (what it waits on) and a trigger_event (what it signals when done).
Each event has num_triggers, first_task_id and last_task_id. When a task finishes, it counts one trigger on its trigger_event. When all num_triggers have arrived, the event launches every task from first_task_id to last_task_id.

Turning that into a rule

Draw the edges. For each task T, add an edge from T to every task launched by T’s trigger_event. These direct edges are your task DAG.
Task A finishes before task B starts if B is reachable from A. Reachable means a path of edges exists from A to B. Each edge means “the event only fires after this task is done, and the next task only starts after the event fires.” Chaining edges chains that guarantee.
Compute it once, in topological order. For each task, keep a bitset of the tasks it can reach. Process tasks from last to first, and OR in the bitsets of its successors. That gives the full reachability table for the pairs you need.

What it does not say: if neither task reaches the other, nothing guarantees an order. They can run at the same time or in either order, so their buffers must not share space. Also, two tasks launched by the same event are unordered with respect to each other.

For two values (the reuse rule from before): value P may share bytes with value Q only if every task touching P reaches every task touching Q (or the reverse). Checking all pairs of tasks can be large, so a shortcut is to compare each value’s last-reader set against the other value’s first-writer set, since the earliest and latest touches are what matter.

Checks and caveats

Verify the DAG first. Your plan already includes checking against MPK’s own walk (the verification function next to print_task_graph in runtime.cc): same task count reached and no cycle.
Steps are separate. Every step starts from first_tasks, so each step’s graph is replayed. Check that the end-of-step event really orders step n before step n+1, since your analysis covers one graph. I haven’t verified this in the code.
Event semantics are an assumption to confirm. I’m relying on your doc’s description of triggers. Confirm in persistent_kernel.cuh that a task cannot start before its event fires, because the whole safety argument depends on it.