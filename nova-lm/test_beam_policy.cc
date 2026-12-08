#include "beam_policy.h"

#include <cassert>
#include <cstdio>
#include <vector>

namespace {

struct BeamItem {
  int id;
  float score;
};

void TestCapacityTiers() {
  const int cap = 1024;
  // Normal / short sentences (< 768): full beam=20
  assert(nova_lm::effective_beam_width(20, true, 0, cap) == 20);
  assert(nova_lm::effective_beam_width(20, true, 767, cap) == 20);
  // Tier 1: rem <= 256 (size >= 768) -> 12
  assert(nova_lm::effective_beam_width(20, true, 768, cap) == 12);
  assert(nova_lm::effective_beam_width(20, true, 895, cap) == 12);
  // Tier 2: rem <= 128 (size >= 896) -> 8
  assert(nova_lm::effective_beam_width(20, true, 896, cap) == 8);
  assert(nova_lm::effective_beam_width(20, true, 959, cap) == 8);
  // Tier 3: rem <= 64 (size >= 960) -> 4
  assert(nova_lm::effective_beam_width(20, true, 960, cap) == 4);
  assert(nova_lm::effective_beam_width(20, true, 991, cap) == 4);
  // Tier 4: rem <= 32 (size >= 992) -> 2
  assert(nova_lm::effective_beam_width(20, true, 992, cap) == 2);
  assert(nova_lm::effective_beam_width(20, true, 1007, cap) == 2);
  // Tier 5: rem <= 16 (size >= 1008) -> 1
  assert(nova_lm::effective_beam_width(20, true, 1008, cap) == 1);
  assert(nova_lm::effective_beam_width(20, true, 1024, cap) == 1);
  assert(nova_lm::effective_beam_width(20, true, 1030, cap) == 1);
}

void TestSmallConfiguredBeam() {
  const int cap = 1024;
  assert(nova_lm::effective_beam_width(5, true, 768, cap) == 5);
  assert(nova_lm::effective_beam_width(5, true, 896, cap) == 5);
  assert(nova_lm::effective_beam_width(5, true, 960, cap) == 4);
  assert(nova_lm::effective_beam_width(5, true, 992, cap) == 2);
  assert(nova_lm::effective_beam_width(5, true, 1008, cap) == 1);
  assert(nova_lm::effective_beam_width(1, true, 1008, cap) == 1);
  assert(nova_lm::effective_beam_width(1, true, 0, cap) == 1);
}

void TestCpuDisabled() {
  const int cap = 1024;
  for (int sz : {0, 768, 896, 960, 992, 1008, 1024}) {
    assert(nova_lm::effective_beam_width(20, false, sz, cap) == 20);
    assert(nova_lm::effective_beam_width(5, false, sz, cap) == 5);
  }
}

void TestCacheTrimAndRetrySemantics() {
  // Trim keeps top-scoring prefix entries and never mutates configured beam.
  std::vector<BeamItem> cached;
  for (int i = 0; i < 20; i++) cached.push_back({i, -0.1f * i});
  const int configured_beam = 20;
  int width = nova_lm::effective_beam_width(configured_beam, true, 960, 1024);
  assert(width == 4);
  nova_lm::trim_beam_step(cached, width);
  assert(cached.size() == 4);
  assert(cached[0].id == 0 && cached[3].id == 3);
  assert(configured_beam == 20);

  // Two-attempt retry semantics: attempt 0 fails when full, truncate+reset recovers on attempt 1;
  // if attempt 1 also exceeds cap, returns false without swallowing failure.
  auto run_two_attempt = [&](int cap, int ctx_size, int prefill_size, int steps, int sentence_nodes) -> bool {
    int size = prefill_size;
    int resets = 0;
    for (int attempt = 0;; attempt++) {
      bool ok = true;
      if (size + sentence_nodes > cap) {
        ok = false;
      } else {
        size += sentence_nodes;
        for (int s = 0; s < steps; s++) {
          int w = nova_lm::effective_beam_width(20, true, size, cap);
          if (size + w > cap) {
            ok = false;
            break;
          }
          size += w;
        }
      }
      if (ok) return true;
      if (attempt) return false;
      resets++;
      size = ctx_size;  // truncate(context_.size()) + reset_tree()
    }
  };

  // Case A: prefill=990 causes attempt 0 to fail, reset to ctx=31 allows 55-step rebuild to succeed.
  assert(run_two_attempt(1024, 31, 990, 55, 80) == true);
  // Case B: impossible capacity (cap=40, sentence_nodes=50) fails on both attempts -> returns false.
  assert(run_two_attempt(40, 10, 10, 5, 50) == false);
  // Case C: 65-step incremental typing from ctx=31 with 120 sentence nodes fits under 1024 with 0 resets.
  int size = 31 + 120;
  for (int s = 0; s < 65; s++) {
    int w = nova_lm::effective_beam_width(20, true, size, 1024);
    assert(size + w <= 1024);
    size += w;
  }
  assert(size <= 1024);
}

}  // namespace

int main() {
  TestCapacityTiers();
  TestSmallConfiguredBeam();
  TestCpuDisabled();
  TestCacheTrimAndRetrySemantics();
  printf("beam_policy_test: PASS\n");
  return 0;
}
