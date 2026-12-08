// GPT-2 prefix-tree scorer backed by Nova's multi-function CoreML ANE model.
//
// The public surface mirrors TreeLM, but the implementation and all Objective-C types are hidden
// behind a PIMPL so this header can be included by ordinary C++17 translation units.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "tree_lm_iface.h"

namespace nova_lm {

class AneTreeLM : public ITreeLM {
 public:
  AneTreeLM();
  ~AneTreeLM() override;

  AneTreeLM(const AneTreeLM &) = delete;
  AneTreeLM &operator=(const AneTreeLM &) = delete;

  // path is gpt2_ane.mlmodelc or gpt2_ane.mlpackage. gpt2_ane_aux.bin must be next to it.
  // threads and backend_dir are accepted for source compatibility with TreeLM and are unused.
  bool load(const std::string &path, int threads, int cap, const std::string &backend_dir = "",
            bool want_ent = false, bool want_seg = false) override;

  const std::vector<std::string> &tokens() const;
  const std::vector<std::string> &vocab() const override;
  bool has_ent() const override;
  bool has_seg() const override;
  bool ent_probs(const std::vector<int> &chain, std::vector<float> *out) override;
  bool seg_probs(const std::vector<int> &chain, std::vector<float> *out) override;

  int size() const override;
  int computed() const;
  int max_pos() const override;
  int cap() const override;
  int dim() const override;
  int n_layers() const override;

  void truncate(int keep) override;
  int add(int parent, int tok) override;
  float logp(int node, int tok) const override;
  void flush() override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace nova_lm
