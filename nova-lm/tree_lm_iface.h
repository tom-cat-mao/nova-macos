// Backend-neutral prefix-tree language model interface.
#pragma once

#include <string>
#include <vector>

namespace nova_lm {

class ITreeLM {
 public:
  virtual ~ITreeLM() = default;

  virtual bool load(const std::string &path, int threads, int cap, const std::string &backend_dir = "",
                    bool want_ent = false, bool want_seg = false) = 0;
  virtual void truncate(int n) = 0;
  virtual int add(int parent, int tok) = 0;
  virtual void flush() = 0;
  virtual float logp(int node, int tok) const = 0;

  virtual bool has_ent() const = 0;
  virtual bool has_seg() const = 0;
  virtual bool ent_probs(const std::vector<int> &chain, std::vector<float> *out) = 0;
  virtual bool seg_probs(const std::vector<int> &chain, std::vector<float> *out) = 0;

  virtual const std::vector<std::string> &vocab() const = 0;
  virtual int max_pos() const = 0;
  virtual int cap() const = 0;
  virtual int size() const = 0;
  virtual int dim() const = 0;
  virtual int n_layers() const = 0;
};

}  // namespace nova_lm
