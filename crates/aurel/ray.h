#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// One caller per handle. Inputs and weights copied before return. CUDA status or 0.
int ray_create(void **out, const float *weights, int count, int width, int loops);
int ray_submit(void *handle, const uint64_t *boards, int n); // [n,2] own, opp
int ray_finish(void *handle, int n, float *out);           // [n,65] logits, discs
int ray_finish_dual(void *handle, int n, float *out, float *margin_out); // [n,65] + [n] d_hat
int ray_occupancy(void *handle, int *sms, int *blocks);
void ray_free(void *handle);

// GPU-Resident Unified Single-Tree MCTS API (Carbon models width 22 / 122 / 222)
int ray_mcts_init(void *handle, void **ctrl_out);
int ray_mcts_new_game(void *handle);
int ray_mcts_locate(void *handle, int has_prev, uint64_t prev_own, uint64_t prev_opp, uint64_t new_own, uint64_t new_opp);
int ray_mcts_seed_cache(void *handle, const uint64_t *boards, const float *evals65, int n);
int ray_mcts_burst(void *handle, uint64_t root_own, uint64_t root_opp, int n_waves);
int ray_mcts_burst_submit(void *handle, uint64_t root_own, uint64_t root_opp, int n_waves);
int ray_mcts_burst_finish(void *handle);
#ifdef __cplusplus
}
#endif
