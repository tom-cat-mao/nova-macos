// ANE-only dynamic beam width policy for prefix-tree capacity management.
#pragma once

#include <algorithm>
#include <vector>

namespace nova_lm {

// Returns the effective beam width for the current key/step.
// Only active for ANE backend; CPU backend always keeps `configured_beam`.
inline int effective_beam_width(int configured_beam, bool is_ane, int tree_size, int tree_cap) {
  if (configured_beam <= 1 || !is_ane || tree_cap <= 0) return configured_beam;
  int rem = std::max(0, tree_cap - tree_size);
  int cap_beam = configured_beam;
  if (rem <= 16) cap_beam = 1;
  else if (rem <= 32) cap_beam = 2;
  else if (rem <= 64) cap_beam = 4;
  else if (rem <= 128) cap_beam = 8;
  else if (rem <= 256) cap_beam = 12;
  return std::min(configured_beam, cap_beam);
}

template <typename BeamVec>
inline void trim_beam_step(BeamVec &step_beams, int width) {
  if (width > 0 && (int)step_beams.size() > width) step_beams.resize((size_t)width);
}

}  // namespace nova_lm
