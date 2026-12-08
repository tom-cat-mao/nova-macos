#include "ane_tree_lm.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

bool Check(bool condition, const char *message) {
  if (!condition) fprintf(stderr, "FAIL: %s\n", message);
  return condition;
}

double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

bool CheckProbabilities(nova_lm::AneTreeLM &lm, const std::vector<int> &chain, bool entity) {
  std::vector<float> probabilities;
  bool ok = entity ? lm.ent_probs(chain, &probabilities) : lm.seg_probs(chain, &probabilities);
  const int classes = entity ? 5 : 2;
  if (!Check(ok, entity ? "ent_probs" : "seg_probs")) return false;
  if (!Check(probabilities.size() == chain.size() * (size_t)classes, "probability output size")) return false;
  for (size_t i = 0; i < chain.size(); i++) {
    float sum = 0.0f;
    for (int t = 0; t < classes; t++) {
      const float p = probabilities[i * classes + t];
      if (!Check(std::isfinite(p) && p >= 0.0f && p <= 1.0f, "finite probability")) return false;
      sum += p;
    }
    if (!Check(std::fabs(sum - 1.0f) < 1e-4f, "softmax normalization")) return false;
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s /path/to/gpt2_ane.mlmodelc [logp_iterations]\n", argv[0]);
    return 0;
  }
  long iterations = 100000;
  if (argc > 2) {
    char *end = nullptr;
    iterations = strtol(argv[2], &end, 10);
    if (!end || *end || iterations <= 0) {
      fprintf(stderr, "invalid logp_iterations\n");
      return 2;
    }
  }

  nova_lm::AneTreeLM lm;
  auto start = Clock::now();
  if (!Check(lm.load(argv[1], 0, 600, "", true, true), "load")) return 1;
  printf("load: %.3f ms\n", Milliseconds(start));
  if (!Check(lm.n_layers() == 12 && lm.dim() == 768, "model dimensions") ||
      !Check(lm.cap() == 512 && lm.max_pos() >= 512, "capacity") ||
      !Check(lm.size() == 0 && !lm.vocab().empty(), "initial state") ||
      !Check(&lm.tokens() == &lm.vocab(), "vocabulary aliases"))
    return 1;
  printf("model: layers=%d dim=%d vocab=%zu max_pos=%d cap=%d ent=%d seg=%d\n", lm.n_layers(), lm.dim(),
         lm.vocab().size(), lm.max_pos(), lm.cap(), lm.has_ent(), lm.has_seg());

  std::vector<int> nodes;
  nodes.reserve(512);
  auto append = [&](int count) {
    for (int i = 0; i < count; i++) {
      const int parent = nodes.empty() ? -1 : nodes.back();
      const int token = (int)((nodes.size() * 37 + 100) % lm.vocab().size());
      const int node = lm.add(parent, token);
      if (!Check(node == (int)nodes.size(), "add node")) return false;
      nodes.push_back(node);
    }
    return true;
  };
  auto flush = [&]() {
    start = Clock::now();
    lm.flush();
    printf("flush: size=%d elapsed=%.3f ms\n", lm.size(), Milliseconds(start));
    return Check(lm.size() == (int)nodes.size(), "flush size");
  };

  if (!append(1) || !flush() || !append(150) || !flush() || !append(105) || !flush() || !append(256) || !flush())
    return 1;
  if (!Check(nodes.size() == 512 && lm.add(nodes.back(), 0) == -1, "full tree")) return 1;
  start = Clock::now();
  lm.flush();
  if (!Check(Milliseconds(start) >= 0.0, "empty flush")) return 1;

  for (size_t i = 1; i < nodes.size(); i++) {
    const int token = (int)((i * 37 + 100) % lm.vocab().size());
    if (!Check(std::isfinite(lm.logp(nodes[i - 1], token)), "finite logp")) return 1;
  }

  std::vector<int> chain(nodes.begin(), nodes.begin() + 16);
  if (lm.has_ent() && !CheckProbabilities(lm, chain, true)) return 1;
  if (lm.has_seg() && !CheckProbabilities(lm, chain, false)) return 1;

  const int score_node = nodes[510];
  const int score_token = 100;
  volatile float sink = 0.0f;
  start = Clock::now();
  for (long i = 0; i < iterations; i++) sink += lm.logp(score_node, score_token);
  const double logp_ms = Milliseconds(start);
  printf("logp: %ld calls in %.3f ms (%.3f us/call, checksum=%g)\n", iterations, logp_ms,
         logp_ms * 1000.0 / iterations, (double)sink);

  if (lm.has_ent()) {
    std::vector<float> probabilities;
    start = Clock::now();
    for (int i = 0; i < 1000; i++)
      if (!lm.ent_probs(chain, &probabilities)) return 1;
    printf("ent_probs: 1000 cached calls in %.3f ms\n", Milliseconds(start));
  }
  if (lm.has_seg()) {
    std::vector<float> probabilities;
    start = Clock::now();
    for (int i = 0; i < 1000; i++)
      if (!lm.seg_probs(chain, &probabilities)) return 1;
    printf("seg_probs: 1000 cached calls in %.3f ms\n", Milliseconds(start));
  }

  lm.truncate(256);
  nodes.resize(256);
  if (!Check(lm.size() == 256, "truncate") || !append(32) || !flush() ||
      !Check(std::isfinite(lm.logp(nodes[nodes.size() - 2], 100)), "logp after truncate"))
    return 1;
  printf("PASS\n");
  return 0;
}
