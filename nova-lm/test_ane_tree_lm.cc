#include "ane_tree_lm.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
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

  const char *env_trace = getenv("NOVA_ANE_TRACE");
  std::string trace_path = env_trace && *env_trace
                               ? std::string(env_trace)
                               : ("/tmp/nova_ane_test_trace_" + std::to_string((long)getpid()) + ".csv");
  const bool own_trace = !(env_trace && *env_trace);
  if (own_trace) setenv("NOVA_ANE_TRACE", trace_path.c_str(), 1);

  {
    nova_lm::AneTreeLM lm;
    auto start = Clock::now();
    if (!Check(lm.load(argv[1], 0, 600, "", true, true), "load")) return 1;
    printf("load: %.3f ms\n", Milliseconds(start));
    if (!Check(lm.n_layers() == 12 && lm.dim() == 768, "model dimensions") ||
        !Check(lm.cap() == 600 && lm.max_pos() >= 600, "capacity") ||
        !Check(lm.size() == 0 && lm.computed() == 0 && !lm.vocab().empty(), "initial state") ||
        !Check(&lm.tokens() == &lm.vocab(), "vocabulary aliases"))
      return 1;
    printf("model: layers=%d dim=%d vocab=%zu max_pos=%d cap=%d ent=%d seg=%d\n", lm.n_layers(), lm.dim(),
           lm.vocab().size(), lm.max_pos(), lm.cap(), lm.has_ent(), lm.has_seg());

    std::vector<int> nodes;
    nodes.reserve(600);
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
      printf("flush: size=%d computed=%d elapsed=%.3f ms\n", lm.size(), lm.computed(), Milliseconds(start));
      return Check(lm.size() == (int)nodes.size() && lm.computed() == lm.size(), "flush size and computed");
    };

    if (!append(1) || !flush() || !append(150) || !flush() || !append(105) || !flush() ||
        !append(256) || !flush() || !append(88) || !flush())
      return 1;
    if (!Check(nodes.size() == 600 && lm.size() == 600 && lm.computed() == 600 &&
                   lm.add(nodes.back(), 0) == -1 && lm.size() == 600 && lm.computed() == 600,
               "full tree"))
      return 1;
    start = Clock::now();
    lm.flush();
    if (!Check(Milliseconds(start) >= 0.0 && lm.size() == 600 && lm.computed() == 600, "empty flush")) return 1;

    for (size_t i = 1; i < nodes.size(); i++) {
      const int token = (int)((i * 37 + 100) % lm.vocab().size());
      if (!Check(std::isfinite(lm.logp(nodes[i - 1], token)), "finite logp")) return 1;
    }

    std::vector<int> chain(nodes.begin(), nodes.begin() + 16);
    if (lm.has_ent() && !CheckProbabilities(lm, chain, true)) return 1;
    if (lm.has_seg() && !CheckProbabilities(lm, chain, false)) return 1;
    std::vector<int> cross_512_chain(nodes.begin() + 504, nodes.begin() + 520);
    if (lm.has_ent() && !CheckProbabilities(lm, cross_512_chain, true)) return 1;
    if (lm.has_seg() && !CheckProbabilities(lm, cross_512_chain, false)) return 1;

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

    lm.truncate(550);
    nodes.resize(550);
    if (!Check(lm.size() == 550 && lm.computed() == 550, "truncate above 512")) return 1;
    if (!append(1) || !flush() || !Check(std::isfinite(lm.logp(nodes.back(), 100)), "logp after pending=1 >512"))
      return 1;
    if (!append(16) || !flush() || !Check(std::isfinite(lm.logp(nodes.back(), 100)), "logp after pending=16 >512"))
      return 1;
    if (!append(17) || !flush() || !Check(std::isfinite(lm.logp(nodes.back(), 100)), "logp after pending=17 >512"))
      return 1;
    std::vector<int> tail_chain(nodes.end() - 16, nodes.end());
    if (lm.has_ent() && !CheckProbabilities(lm, tail_chain, true)) return 1;
    if (lm.has_seg() && !CheckProbabilities(lm, tail_chain, false)) return 1;

    lm.truncate(300);
    nodes.resize(300);
    if (!Check(lm.size() == 300 && lm.computed() == 300, "truncate in mid kv512 range") || !append(250) || !flush() ||
        !Check(std::isfinite(lm.logp(nodes[511], 100)), "logp at 511 after mid truncate") ||
        !Check(std::isfinite(lm.logp(nodes.back(), 100)), "logp after crossing 512"))
      return 1;

    lm.truncate(256);
    nodes.resize(256);
    if (!Check(lm.size() == 256 && lm.computed() == 256, "truncate") || !append(32) || !flush() ||
        !Check(std::isfinite(lm.logp(nodes[nodes.size() - 2], 100)), "logp after truncate"))
      return 1;
  }

  std::ifstream trace(trace_path);
  if (!Check(trace.is_open(), "open trace csv")) return 1;
  std::string line;
  std::getline(trace, line);  // header
  bool saw_b0 = false, saw_b4 = false, saw_p1_b2 = false, saw_p16_b2 = false, saw_p17_b2 = false, saw_b5 = false;
  while (std::getline(trace, line)) {
    std::stringstream ss(line);
    std::string f0, f1, f2, f3;
    if (!std::getline(ss, f0, ',') || !std::getline(ss, f1, ',') ||
        !std::getline(ss, f2, ',') || !std::getline(ss, f3, ','))
      continue;
    int done_before = std::stoi(f0), pending = std::stoi(f1), bucket = std::stoi(f2), actual_n = std::stoi(f3);
    if (bucket == 5) saw_b5 = true;
    if (done_before == 0 && pending == 1) saw_b0 = (bucket == 0 && actual_n == 1);
    if (done_before == 320 && pending == 256) saw_b4 = (bucket == 4 && actual_n == 32);
    if (done_before == 550 && pending == 1) saw_p1_b2 = (bucket == 2 && actual_n == 1);
    if (done_before == 551 && pending == 16) saw_p16_b2 = (bucket == 2 && actual_n == 16);
    if (done_before == 567 && pending == 17) saw_p17_b2 = (bucket == 2 && actual_n == 17);
  }
  if (own_trace) std::remove(trace_path.c_str());
  if (!Check(!saw_b5, "no b5 bucket in trace") ||
      !Check(saw_b0, "trace route done=0 pending=1 -> b0") ||
      !Check(saw_b4, "trace route done=320 pending=256 -> b4") ||
      !Check(saw_p1_b2, "trace route done=550 pending=1 -> b2") ||
      !Check(saw_p16_b2, "trace route done=551 pending=16 -> b2") ||
      !Check(saw_p17_b2, "trace route done=567 pending=17 -> b2"))
    return 1;
  printf("PASS\n");
  return 0;
}
