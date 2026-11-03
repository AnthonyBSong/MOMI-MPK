otherwise, the k slot idea seems relatively fun too, we can try that if the CUDA-mem Graph idea doesn't work out.
Yes—keep the memory graph as the main direction and K-slot execution as a smaller, concrete experiment. They also fit together: the graph identifies safe reuse points, while K slots provide one way to enforce a memory budget.

I’d approach it in this order:

Inspect existing allocation and reuse. Confirm which MPK buffers actually occupy separate storage.
Build a memory-lifetime representation for one fixed Qwen3 workload, linking buffers to producer and consumer tasks.
Try static buffer sharing where existing dependencies already guarantee safety.
Try K-slot attention scratch if broader planning becomes too complex—or as a comparison. Sweep K and measure scratch allocation versus inference latency.
The K-slot experiment has a clear hypothesis: can we substantially reduce attention scratch while keeping enough work in flight to preserve performance? First measure how large that scratch is relative to total memory; otherwise, even a large percentage reduction might have little practical impact.

That gives you a useful result even if the broader memory planner proves too ambitious.

like can we not use the tGraph to figure out when things are used and when things are not used to generate better sizes for memory allocations?
Yes—that is exactly the right use of tGraph. We can analyze its producer–consumer dependencies to determine when storage is no longer needed, then assign that storage to another intermediate.

The distinction is tensor size versus total allocation size:

A tensor’s shape and datatype determine its required bytes. Lifetime analysis alone cannot shrink those bytes.
tGraph can reveal that multiple tensors need storage at different times, allowing them to share one allocation and reduce the total memory pool.
For example, suppose three intermediates require:

Buffer	Size	Lifetime relationship
Attention scratch A	8 MB	All readers finish before B starts writing
MLP scratch B	12 MB	Can reuse A’s storage
Residual R	2 MB	Must remain live throughout both
Separate allocations require 22 MB. A shared region for A and B requires 12 MB, plus 2 MB for R: 14 MB total.

A tGraph-based planner would:

Associate each tensor or region with its producer and all readers.
Use graph reachability to establish whether all readers of A finish before any producer of B writes.
Group compatible buffers into shared storage, respecting size and alignment.
Generate pointers as offsets into a preallocated pool.
You do not need exact execution times for reuse already guaranteed by dependencies. That makes this simpler than predicting a runtime timeline.

If the graph allows A and B to overlap, you have a choice: keep separate storage, or add ordering edges to permit sharing at a possible performance cost. The latter becomes joint memory and scheduling optimization.

So yes: start by extracting a memory plan from the existing tGraph, preserving its execution dependencies. K slots or dynamic scheduling are later extensions if the safe reuse already available is insufficient. We still need to verify how much of this MPK’s current allocator already implements.

But does the paper already do that. I feel like this idea is relatively simple enough that MPK should already do this no?
Your skepticism is justified. Basic lifetime-based buffer reuse is a standard compiler technique, so we should not assume it is missing—or novel. I was too quick to develop it as a project direction before verifying MPK’s allocator.

In the MPK paper version I checked, the distinction is:

Mechanism	Described in the paper?
Task dependencies derived from overlapping tensor regions	Yes, §4.1
Acquiring/releasing shared-memory pages across tasks	Yes, §5.3
In-kernel KV-cache page allocation	Yes, §6
Global intermediate-buffer lifetime analysis and HBM storage reuse	Not explicitly described
Scheduling under an intermediate-HBM budget	Not explicitly described
The paper therefore does not establish that it implements our proposed HBM planner, but its silence does not establish that the code lacks one. 

There could also be manual reuse in model definitions, even without a compiler pass. Reusing a scratch tensor across layers can already capture much of the obvious savings.

The decisive check is to trace new_tensor() through code generation to physical allocation:

Does each logical tensor receive a separate allocation?
Are multiple tensors assigned the same pointer or pool offsets?
Does the model already reuse tensor objects across layers?
Are remaining separate buffers actually allowed to overlap?
Until that check, “MPK misses basic buffer reuse” is an unverified hypothesis. If basic reuse already exists, the stronger extension would be tile-level reuse or deliberately changing scheduling to reduce peak memory, rather than simply constructing another lifetime graph.

is this already on mpk: The distinction is tensor size versus total allocation size:

A tensor’s shape and datatype determine its required bytes. Lifetime analysis alone cannot shrink those bytes.
tGraph can reveal that multiple tensors need storage at different times, allowing them to share one allocation and reduce the total memory pool.
For example, suppose three intermediates require:

Buffer	Size	Lifetime relationship
Attention scratch A	8 MB	All readers finish before B starts writing
MLP scratch B	12 MB	Can reuse A’s storage
Residual R	2 MB	Must remain live throughout both
Separate allocations require 22 MB. A shared region for A and B requires 12 MB, plus 2 MB for R: 14 MB total.

A tGraph-based planner would:

Associate each tensor or region with its producer and all readers.
Use graph reachability to establish whether all readers of A finish before any producer of B writes.
Group compatible buffers into shared storage, respecting size and alignment.
Generate pointers as offsets into a preallocated pool.
You do not need exact execution times for reuse already guaranteed by dependencies. That makes this simpler than predicting a runtime timeline.

If the graph allows A and B to overlap, you have a choice: keep separate storage, or add ordering edges to permit sharing at a possible performance cost. The latter becomes joint memory and scheduling optimization.

…
For the allocation path used by the Qwen3 demo: no—the automatic tGraph-based buffer planner you described is not present in the code I inspected. I traced the current mpk branch at commit 4d09bbad.

The evidence is concrete:

new_tensor() creates a tensor and registers it as a CUDA or NVSHMEM allocation.
runtime.cc loops over those registered tensors. For each CUDA tensor, it computes datatype_size × product(dimensions) and emits a separate cudaMalloc. NVSHMEM tensors similarly receive separate allocations.
That allocation loop does not consult tGraph lifetimes or assign different intermediates to shared pool offsets.
MPK does already reuse memory in other ways, which matters:

Existing mechanism	How it differs from your proposal
Qwen3 scratch tensors are declared before the layer loop and reused across layers	Explicit reuse in the model definition
Tensor views share their input’s storage	Aliasing the same underlying data
Shared-memory paging	Manages on-chip storage, rather than global intermediate HBM buffers
So, in your example, distinct A and B tensors registered through this path get separate allocations even if their lifetimes would permit sharing. Automatically discovering that opportunity and assigning a shared region would be an additional optimization.

Your idea is therefore a plausible implementation improvement here. It is still a standard memory-planning technique, rather than inherently novel research. The first useful result would be measuring how much additional reuse remains after MPK’s existing manual reuse across layers. That determines whether tile-level planning or memory-constrained scheduling is worth pursuing.

My earlier answers should have established this allocation behavior before proposing the extension.

what is jit aot (ahead of time), the MPK says it uses a hybrid task launch that takes from both of these
In MPK, JIT and AOT describe when a task is assigned to a GPU worker—not when its code is compiled. Both execute already compiled task code.

JIT: just-in-time launch	AOT: ahead-of-time launch
Assignment	Assign a task after its dependencies finish	Place a task in a worker’s queue before its dependencies finish
Before execution	Task is already ready	Worker checks that dependencies are satisfied
Main advantage	Adapts to uneven task durations	Avoids some scheduler communication
Main cost	More dispatch overhead	Preassignment can create imbalance
JIT example: attention tasks process requests with different context lengths. Some finish earlier. Once a downstream task becomes ready, the scheduler can assign it to an available worker. This helps workers keep doing useful work despite uneven attention durations.

AOT example: predictable matrix-multiplication tasks can be distributed among workers beforehand. When a task’s dependency event activates, its assigned worker can execute it without waiting for the scheduler to send it.

The coordination paths are approximately:

JIT: producer finishes → notifies scheduler → scheduler assigns consumer → worker executes.
AOT: consumer is already queued → producer signals readiness → assigned worker executes.
MPK’s hybrid policy uses JIT for operators with data-dependent durations, such as attention, and downstream tasks until a global barrier removes the imbalance. It uses AOT for the remaining operators to reduce dispatch overhead. Workers prioritize ready JIT work; otherwise, they check whether their next AOT task is ready. 

For your memory idea, neither policy alone establishes when a buffer can be reused. Reuse still requires all readers to finish. JIT also means you should derive safety from dependency ordering, rather than assuming a fixed task completion order.

what do you mean by preassignments can cause imbalance?
Preassignment means a task can be stuck waiting on one worker while another worker is available.

Suppose two attention tasks take different amounts of time, and each has a downstream projection task:

Worker	Preassigned queue
Worker 0	Long attention A → projection A
Worker 1	Short attention B → projection B
Worker 1 finishes its queue quickly. Worker 0 is still processing attention A.

While A is running, projection A cannot run anywhere, because its input is not ready. That wait is unavoidable.

But once A finishes, AOT keeps projection A assigned to Worker 0. With JIT, the scheduler could dispatch projection A to another available worker, allowing Worker 0 to execute other ready work. Across many tasks, this flexibility can distribute the remaining work more evenly.

If you guys haven't don't anything yet, I will also add some stuff that I might want the people running experiments to run for me like I need the mpk tgraphs for all the experiments.
Image
I am thinking we can consider something like this for a design on how to better schedule + utilize the memory but I need the experiments to verify if this design is feasible
The mpk compiler goes through several passes eventually lowering to a SM-level graph called the tgraph where some further optimization is done. I am thinking we can in tandem create a resource usage graph, use-free graph, and some form of garbage collection for the megakernel runtime to free memory.
Anthony — 8:52 PM
Perhaps from the graph, we can also identify places where memory can be reused.
