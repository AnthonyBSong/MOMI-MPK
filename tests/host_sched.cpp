// MPK's offline scheduler (prepare_next_batch) built for the host, for tests/test_kv_admission.py.
// sched.inc is that function, cut out of mirage's persistent_kernel.cuh by the test.
// usage: host_sched BLOCK_SIZE NUM_REQUESTS < "prompt stop" lines
// prints "unfinished N" and the KV event log (type,group,slot,page), or TRAP when the pool runs out.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
using std::max;
using std::min;
#define __device__
#define __forceinline__ inline
static void __trap() { throw std::runtime_error("trap"); }
#define MODE_OFFLINE
#define MPK_NUM_KV_GROUPS 1
#define MPK_KV_WINDOW_TILE 64
#define MPK_REQUEST_MAX_LENGTHS
#define MPK_KV_EVENT_LOG (1 << 24)
#define MPK_MAX_TOKENS_PER_REQUEST MPK_MAX_NUM_BATCHED_TOKENS
#define MPK_TOKEN_ROOM(n) min(MPK_MAX_TOKENS_PER_REQUEST, MPK_MAX_NUM_BATCHED_TOKENS - (n))
struct RuntimeConfig {  // the fields prepare_next_batch touches
  int *step;
  long long *tokens, *input_tokens, *output_tokens, eos_token_id;
  int max_seq_length, *new_token_nums, *qo_indptr_buffer;
  int *paged_kv_indptr_buffer[1], *paged_kv_indices_buffer[1], *paged_kv_indices_snapshot[1];
  int *paged_kv_last_page_len_buffer[1], kv_group_block_sizes[1], kv_group_window_sizes[1];
  int *kv_event_log, *request_max_lengths, *prompt_length, *request_ids;
  int *page_queue, *page_queue_head, *page_queue_tail, total_num_requests, *next_request_id;
};
#include "sched.inc"

int main(int, char **argv) {
  const int bs = atoi(argv[1]), n = atoi(argv[2]), C = MPK_MAX_NUM_BATCHED_REQUESTS;
  const int S = MPK_MAX_SEQ_LENGTH, T = MPK_MAX_NUM_BATCHED_TOKENS, P = MPK_MAX_NUM_PAGES;
  std::vector<int> prompt(n), stop(n), step(n, 0), ids(C, -1), qo(C + 1, 0), indptr(C + 1, 0), last(C, 0);
  for (int i = 0; i < n; i++) {
    if (scanf("%d %d", &prompt[i], &stop[i]) != 2) return 2;
  }
  const int span = max(P, C * ((S + bs - 1) / bs));
  std::vector<int> indices(span, 0), snapshot(span, 0), queue(P), log(MPK_KV_EVENT_LOG, 0);
  std::vector<long long> tokens((size_t)n * S, 0), in(T, 0), out(T, 0);
  for (int i = 0; i < P; i++) queue[i] = i;  // as init_kernel fills it
  int head = 0, tail = P, next = 0;
  RuntimeConfig c{};
  c.step = step.data(), c.tokens = tokens.data(), c.input_tokens = in.data(), c.output_tokens = out.data();
  c.eos_token_id = -1, c.max_seq_length = S, c.qo_indptr_buffer = qo.data();
  c.paged_kv_indptr_buffer[0] = indptr.data(), c.paged_kv_indices_buffer[0] = indices.data();
  c.paged_kv_indices_snapshot[0] = snapshot.data(), c.paged_kv_last_page_len_buffer[0] = last.data();
  c.kv_group_block_sizes[0] = bs, c.kv_group_window_sizes[0] = 0, c.kv_event_log = log.data();
  c.request_max_lengths = stop.data(), c.prompt_length = prompt.data(), c.request_ids = ids.data();
  c.page_queue = queue.data(), c.page_queue_head = &head, c.page_queue_tail = &tail;
  c.total_num_requests = n, c.next_request_id = &next;
  try {
    while (prepare_next_batch(c)) {}
  } catch (std::exception &) {
    printf("TRAP\n");
    return 0;
  }
  int unfinished = 0;
  for (int i = 0; i < n; i++) unfinished += step[i] + 1 < min(stop[i], S);
  printf("unfinished %d\n", unfinished);
  for (int i = 0; i < log[0]; i++) {
    printf("%d,%d,%d,%d\n", log[4 * i + 1], log[4 * i + 2], log[4 * i + 3], log[4 * i + 4]);
  }
  return 0;
}
