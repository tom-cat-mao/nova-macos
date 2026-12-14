#import "ane_tree_lm.h"

#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace nova_lm {
namespace {

constexpr int kLayers = 12;
constexpr int kHeads = 12;
constexpr int kDim = 768;
constexpr int kHeadDim = 64;
constexpr int kMaxKV = 1024;
constexpr int kMidKV = 512;
constexpr int kShortKV = 256;
constexpr int kBuckets = 5;
constexpr std::array<int, kBuckets> kBatch = {1, 24, 32, 64, 32};
constexpr std::array<int, kBuckets> kKV = {256, 256, 1024, 256, 512};

using F16 = __fp16;

static const char *ErrorText(NSError *error) {
  const char *text = error.localizedDescription.UTF8String;
  return text ? text : "unknown error";
}

static MLMultiArray *MakeArray(std::initializer_list<NSInteger> dims, MLMultiArrayDataType type) {
  NSMutableArray<NSNumber *> *shape = [NSMutableArray arrayWithCapacity:dims.size()];
  for (NSInteger d : dims) [shape addObject:@(d)];
  NSError *error = nil;
  MLMultiArray *array = [[MLMultiArray alloc] initWithShape:shape dataType:type error:&error];
  if (!array) {
    fprintf(stderr, "AneTreeLM: MLMultiArray allocation failed: %s\n", ErrorText(error));
  }
  return array;
}

static MLMultiArray *MakeStridedView(MLMultiArray *parent, NSInteger kv) {
  NSError *error = nil;
  NSArray<NSNumber *> *shape = @[ @(kLayers), @(kHeads), @(kv), @(kHeadDim) ];
  MLMultiArray *view = [[MLMultiArray alloc] initWithDataPointer:parent.dataPointer
                                                           shape:shape
                                                        dataType:MLMultiArrayDataTypeFloat16
                                                         strides:parent.strides
                                                     deallocator:nil
                                                           error:&error];
  if (!view) {
    fprintf(stderr, "AneTreeLM: MLMultiArray strided view failed: %s\n", ErrorText(error));
  }
  return view;
}

static bool HasShape(MLMultiArray *array, std::initializer_list<NSInteger> dims) {
  if (!array || array.shape.count != dims.size()) return false;
  size_t i = 0;
  for (NSInteger d : dims) {
    if (array.shape[i++].integerValue != d) return false;
  }
  return true;
}

static MLMultiArray *Output(id<MLFeatureProvider> features, NSString *name) {
  return [features featureValueForName:name].multiArrayValue;
}

static uint64_t HashBytes(uint64_t hash, std::string_view bytes) {
  for (unsigned char c : bytes) {
    hash ^= c;
    hash *= 1099511628211ULL;
  }
  return hash;
}

// compileModelAtURL: returns a temporary compiled model. Move it into a source-versioned cache so
// subsequent loads do not compile the package again.
static NSURL *CompileToCache(NSURL *source, NSError **error) {
  NSFileManager *fm = NSFileManager.defaultManager;
  NSDictionary *attrs = [fm attributesOfItemAtPath:source.path error:nil];
  const char *source_path = source.path.UTF8String;
  uint64_t hash = HashBytes(1469598103934665603ULL, source_path ? source_path : "");
  hash = HashBytes(hash, std::to_string((uint64_t)([attrs fileModificationDate].timeIntervalSince1970 * 1000000.0)));
  hash = HashBytes(hash, std::to_string(attrs.fileSize));

  NSString *root = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
  if (!root) root = NSTemporaryDirectory();
  NSString *dir = [root stringByAppendingPathComponent:@"nova-ime/ane"];
  if (![fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:error]) return nil;
  NSString *name = [NSString stringWithFormat:@"%s-%016llx.mlmodelc", source.URLByDeletingPathExtension.lastPathComponent.UTF8String,
                    (unsigned long long)hash];
  NSURL *cached = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:name] isDirectory:YES];
  if ([fm fileExistsAtPath:cached.path]) return cached;

  NSURL *compiled = [MLModel compileModelAtURL:source error:error];
  if (!compiled) return nil;
  if ([fm fileExistsAtPath:cached.path]) {
    [fm removeItemAtURL:compiled error:nil];
    return cached;
  }
  if ([fm moveItemAtURL:compiled toURL:cached error:error]) return cached;
  if ([fm fileExistsAtPath:cached.path]) {
    [fm removeItemAtURL:compiled error:nil];
    return cached;
  }
  return nil;
}

class AuxReader {
 public:
  bool open(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long length = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (length < 0 || (unsigned long)length > std::numeric_limits<size_t>::max()) {
      fclose(f);
      return false;
    }
    data_.resize((size_t)length);
    bool ok = length == 0 || fread(data_.data(), 1, data_.size(), f) == data_.size();
    fclose(f);
    return ok;
  }

  bool u16(uint16_t *value) {
    const uint8_t *p = take(2);
    if (!p) return false;
    *value = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return true;
  }

  bool u32(uint32_t *value) {
    const uint8_t *p = take(4);
    if (!p) return false;
    *value = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return true;
  }

  bool bytes(size_t n, const uint8_t **p) {
    const uint8_t *begin = take(n);
    if (!begin) return false;
    *p = begin;
    return true;
  }

  bool done() const { return offset_ == data_.size(); }

 private:
  const uint8_t *take(size_t n) {
    if (n > data_.size() - std::min(offset_, data_.size())) return nullptr;
    const uint8_t *p = data_.data() + offset_;
    offset_ += n;
    return p;
  }

  std::vector<uint8_t> data_;
  size_t offset_ = 0;
};

static bool Product(size_t a, size_t b, size_t *out) {
  if (b && a > std::numeric_limits<size_t>::max() / b) return false;
  *out = a * b;
  return true;
}

}  // namespace

struct AneTreeLM::Impl {
  void openTrace() {
    const char *path = getenv("NOVA_ANE_TRACE");
    if (!path || !*path) return;
    trace_file_ = fopen(path, "w");
    if (!trace_file_) {
      fprintf(stderr, "AneTreeLM: cannot open trace file %s\n", path);
      return;
    }
    fprintf(trace_file_, "done_before,pending,bucket,actual_n,elapsed_ms\n");
  }

  ~Impl() {
    if (trace_file_) fclose(trace_file_);
  }

  struct Head {
    int h = 0;
    int nout = 0;
    bool ok = false;
    std::vector<float> w1, b1, w2, b2;
  };

  struct Node {
    int parent = -1;
    int pos = 0;
    int tok = 0;
    float lse = 0;
    std::vector<float> h;
    std::vector<float> e;
    std::vector<float> proj[2];
  };

  bool loadAux(const std::string &path, bool want_ent, bool want_seg) {
    AuxReader reader;
    if (!reader.open(path)) {
      fprintf(stderr, "AneTreeLM: cannot read auxiliary file %s\n", path.c_str());
      return false;
    }
    const uint8_t *magic = nullptr;
    uint32_t version = 0;
    if (!reader.bytes(4, &magic) || memcmp(magic, "NVAN", 4) != 0 || !reader.u32(&version) || version != 1) {
      fprintf(stderr, "AneTreeLM: bad NVAN auxiliary header\n");
      return false;
    }
    std::array<uint32_t, 12> fields{};
    for (uint32_t &field : fields)
      if (!reader.u32(&field)) return false;
    L_ = (int)fields[0];
    D_ = (int)fields[1];
    NH_ = (int)fields[2];
    V_ = (int)fields[3];
    npos_ = (int)fields[4];
    int e_layer = (int)fields[5];
    ent_.h = (int)fields[6];
    ent_.nout = (int)fields[7];
    seg_.h = (int)fields[8];
    seg_.nout = (int)fields[9];
    const bool file_ent = fields[10] != 0;
    const bool file_seg = fields[11] != 0;
    if (fields[10] > 1 || fields[11] > 1 || L_ != kLayers || D_ != kDim || NH_ != kHeads || V_ <= 0 ||
        npos_ <= 0 || D_ / NH_ != kHeadDim) {
      fprintf(stderr, "AneTreeLM: unsupported model dimensions in auxiliary file\n");
      return false;
    }
    if ((file_ent && (ent_.h <= 0 || ent_.nout != 5)) || (file_seg && (seg_.h <= 0 || seg_.nout != 2)) ||
        ((file_ent || file_seg) && (e_layer < 1 || e_layer >= L_))) {
      fprintf(stderr, "AneTreeLM: invalid auxiliary head metadata\n");
      return false;
    }

    tokens_.reserve(V_);
    for (int i = 0; i < V_; i++) {
      uint16_t length = 0;
      const uint8_t *utf8 = nullptr;
      if (!reader.u16(&length) || !reader.bytes(length, &utf8)) return false;
      tokens_.emplace_back((const char *)utf8, length);
    }

    size_t count = 0;
    if (!Product((size_t)V_, (size_t)D_, &count)) return false;
    wte_.resize(count);
    for (size_t i = 0; i < count; i++) {
      uint16_t bits = 0;
      if (!reader.u16(&bits)) return false;
      F16 value;
      memcpy(&value, &bits, sizeof(value));
      wte_[i] = (float)value;
    }

    auto read_floats = [&](size_t n, std::vector<float> *out) {
      out->resize(n);
      for (size_t i = 0; i < n; i++) {
        uint32_t bits = 0;
        if (!reader.u32(&bits)) return false;
        memcpy(&(*out)[i], &bits, sizeof(bits));
      }
      return true;
    };
    auto read_head = [&](Head &head, bool present) {
      if (!present) return true;
      size_t nw1 = 0, nw2 = 0;
      const size_t ld = 3 * (size_t)D_ + 2;
      return Product((size_t)head.h, ld, &nw1) && Product((size_t)head.nout, (size_t)head.h, &nw2) &&
             read_floats(nw1, &head.w1) && read_floats((size_t)head.h, &head.b1) &&
             read_floats(nw2, &head.w2) && read_floats((size_t)head.nout, &head.b2);
    };
    if (!read_head(ent_, file_ent) || !read_head(seg_, file_seg) || !reader.done()) {
      fprintf(stderr, "AneTreeLM: truncated or malformed auxiliary weights\n");
      return false;
    }
    ent_.ok = want_ent && file_ent;
    seg_.ok = want_seg && file_seg;
    e_layer_ = ent_.ok || seg_.ok ? e_layer : 0;
    return true;
  }

  bool loadModel(const std::string &path) {
    if (@available(macOS 15.0, *)) {
      NSError *error = nil;
      NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()] isDirectory:YES];
      NSString *extension = url.pathExtension.lowercaseString;
      if ([extension isEqualToString:@"mlpackage"] || [extension isEqualToString:@"mlmodel"]) {
        url = CompileToCache(url, &error);
        if (!url) {
          fprintf(stderr, "AneTreeLM: model compilation failed: %s\n", ErrorText(error));
          return false;
        }
      } else if (![extension isEqualToString:@"mlmodelc"]) {
        fprintf(stderr, "AneTreeLM: expected a .mlmodelc or .mlpackage model\n");
        return false;
      }

      NSArray<NSString *> *names = @[ @"b0_n1_kv256", @"b1_n24_kv256", @"b2_n32_kv1024", @"b3_n64_kv256", @"b4_n32_kv512" ];
      for (int i = 0; i < kBuckets; i++) {
        MLModelConfiguration *configuration = [[MLModelConfiguration alloc] init];
        configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        configuration.functionName = names[i];
        models_[i] = [MLModel modelWithContentsOfURL:url configuration:configuration error:&error];
        if (!models_[i]) {
          fprintf(stderr, "AneTreeLM: cannot load %s: %s\n", names[i].UTF8String, ErrorText(error));
          return false;
        }
      }
      return true;
    }
    fprintf(stderr, "AneTreeLM: multi-function CoreML models require macOS 15 or newer\n");
    return false;
  }

  bool allocateBuffers() {
    k256_ = MakeArray({kLayers, kHeads, kShortKV, kHeadDim}, MLMultiArrayDataTypeFloat16);
    v256_ = MakeArray({kLayers, kHeads, kShortKV, kHeadDim}, MLMultiArrayDataTypeFloat16);
    k512_ = MakeArray({kLayers, kHeads, kMaxKV, kHeadDim}, MLMultiArrayDataTypeFloat16);
    v512_ = MakeArray({kLayers, kHeads, kMaxKV, kHeadDim}, MLMultiArrayDataTypeFloat16);
    if (!k256_ || !v256_ || !k512_ || !v512_) return false;
    for (MLMultiArray *array : {k256_, v256_, k512_, v512_})
      memset(array.dataPointer, 0, (size_t)array.count * sizeof(F16));

    k512_view_ = MakeStridedView(k512_, kMidKV);
    v512_view_ = MakeStridedView(v512_, kMidKV);
    if (!k512_view_ || !v512_view_) return false;

    for (int i = 0; i < kBuckets; i++) {
      const int n = kBatch[i], kv = kKV[i];
      tok_[i] = MakeArray({1, n}, MLMultiArrayDataTypeInt32);
      pos_[i] = MakeArray({1, n}, MLMultiArrayDataTypeInt32);
      mask_[i] = MakeArray({1, 1, n, kv + n}, MLMultiArrayDataTypeFloat16);
      if (!tok_[i] || !pos_[i] || !mask_[i]) return false;
      MLMultiArray *k = i == 2 ? k512_ : (i == 4 ? k512_view_ : k256_);
      MLMultiArray *v = i == 2 ? v512_ : (i == 4 ? v512_view_ : v256_);
      NSDictionary *inputs = @{
        @"tok" : [MLFeatureValue featureValueWithMultiArray:tok_[i]],
        @"pos" : [MLFeatureValue featureValueWithMultiArray:pos_[i]],
        @"k_cache" : [MLFeatureValue featureValueWithMultiArray:k],
        @"v_cache" : [MLFeatureValue featureValueWithMultiArray:v],
        @"attn_mask" : [MLFeatureValue featureValueWithMultiArray:mask_[i]],
      };
      NSError *error = nil;
      providers_[i] = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inputs error:&error];
      if (!providers_[i]) {
        fprintf(stderr, "AneTreeLM: cannot create feature provider: %s\n", ErrorText(error));
        return false;
      }
    }
    return true;
  }

  bool load(const std::string &path, int cap, bool want_ent, bool want_seg) {
    if (cap <= 0) return false;
    std::filesystem::path aux_path = std::filesystem::path(path).parent_path() / "gpt2_ane_aux.bin";
    if (!loadAux(aux_path.string(), want_ent, want_seg) || !loadModel(path) || !allocateBuffers()) return false;
    cap_ = std::min(cap, kMaxKV);
    nodes_.reserve((size_t)cap_);
    openTrace();
    return true;
  }

  int bucket(int pending) const {
    if (done_ <= kShortKV) {
      if (pending == 1) return 0;
      if (pending <= 24) return 1;
      return 3;
    }
    if (done_ <= kMidKV) return 4;
    return 2;
  }

  bool runChunk(int bucket_index, int c0, int pending, int n) {
    const auto trace_start = trace_file_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    @autoreleasepool {
      const int bn = kBatch[bucket_index], kv = kKV[bucket_index], columns = kv + bn;
      int32_t *tok = (int32_t *)tok_[bucket_index].dataPointer;
      int32_t *pos = (int32_t *)pos_[bucket_index].dataPointer;
      F16 *mask = (F16 *)mask_[bucket_index].dataPointer;
      std::fill_n(tok, bn, 0);
      std::fill_n(pos, bn, 0);
      std::fill_n(mask, (size_t)bn * columns, (F16)-10000.0f);
      for (int r = 0; r < n; r++) {
        const int node_index = c0 + r;
        tok[r] = nodes_[node_index].tok;
        pos[r] = nodes_[node_index].pos;
        F16 *row = mask + (size_t)r * columns;
        for (int p = node_index; p >= 0; p = nodes_[p].parent) {
          if (p < c0)
            row[p] = (F16)0.0f;
          else
            row[kv + p - c0] = (F16)0.0f;
        }
      }
      for (int r = n; r < bn; r++) mask[(size_t)r * columns + kv + r] = (F16)0.0f;

      NSError *error = nil;
      id<MLFeatureProvider> result = [models_[bucket_index] predictionFromFeatures:providers_[bucket_index]
                                                                             error:&error];
      if (!result) {
        fprintf(stderr, "AneTreeLM: prediction failed: %s\n", ErrorText(error));
        traceRun(c0, pending, bucket_index, n, trace_start);
        return false;
      }
      MLMultiArray *h_final = Output(result, @"h_final");
      MLMultiArray *ent_x = Output(result, @"ent_x");
      MLMultiArray *lse = Output(result, @"lse");
      MLMultiArray *k_new = Output(result, @"k_new");
      MLMultiArray *v_new = Output(result, @"v_new");
      if (!HasShape(h_final, {1, bn, D_}) || !HasShape(ent_x, {1, bn, D_}) || !HasShape(lse, {1, bn}) ||
          !HasShape(k_new, {L_, NH_, bn, kHeadDim}) || !HasShape(v_new, {L_, NH_, bn, kHeadDim})) {
        fprintf(stderr, "AneTreeLM: model returned unexpected output shapes\n");
        traceRun(c0, pending, bucket_index, n, trace_start);
        return false;
      }

      const F16 *k_src = (const F16 *)k_new.dataPointer;
      const F16 *v_src = (const F16 *)v_new.dataPointer;
      F16 *k_long = (F16 *)k512_.dataPointer;
      F16 *v_long = (F16 *)v512_.dataPointer;
      F16 *k_short = (F16 *)k256_.dataPointer;
      F16 *v_short = (F16 *)v256_.dataPointer;
      for (int l = 0; l < L_; l++) {
        for (int h = 0; h < NH_; h++) {
          for (int r = 0; r < n; r++) {
            const size_t src = (((size_t)l * NH_ + h) * bn + r) * kHeadDim;
            const size_t dst_long = (((size_t)l * NH_ + h) * kMaxKV + c0 + r) * kHeadDim;
            memcpy(k_long + dst_long, k_src + src, kHeadDim * sizeof(F16));
            memcpy(v_long + dst_long, v_src + src, kHeadDim * sizeof(F16));
            if (c0 + r < kShortKV) {
              const size_t dst_short = (((size_t)l * NH_ + h) * kShortKV + c0 + r) * kHeadDim;
              memcpy(k_short + dst_short, k_src + src, kHeadDim * sizeof(F16));
              memcpy(v_short + dst_short, v_src + src, kHeadDim * sizeof(F16));
            }
          }
        }
      }

      const F16 *hidden = (const F16 *)h_final.dataPointer;
      const F16 *entity = (const F16 *)ent_x.dataPointer;
      const F16 *normalizers = (const F16 *)lse.dataPointer;
      for (int r = 0; r < n; r++) {
        Node &node = nodes_[c0 + r];
        node.h.resize(D_);
        for (int d = 0; d < D_; d++) node.h[d] = (float)hidden[(size_t)r * D_ + d];
        if (e_layer_) {
          node.e.resize(D_);
          for (int d = 0; d < D_; d++) node.e[d] = (float)entity[(size_t)r * D_ + d];
        } else {
          node.e.clear();
        }
        node.lse = (float)normalizers[r];
        node.proj[0].clear();
        node.proj[1].clear();
      }
      traceRun(c0, pending, bucket_index, n, trace_start);
      return true;
    }
  }

  void traceRun(int c0, int pending, int bucket_index, int n, std::chrono::steady_clock::time_point start) {
    if (!trace_file_) return;
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    fprintf(trace_file_, "%d,%d,%d,%d,%.3f\n", c0, pending, bucket_index, n, elapsed_ms);
  }

  void flush() {
    const int pending = (int)nodes_.size() - done_;
    while (done_ < (int)nodes_.size()) {
      const int c0 = done_;
      const int remaining = (int)nodes_.size() - c0;
      const int selected = bucket(remaining);
      const int n = std::min(remaining, kBatch[selected]);
      if (!runChunk(selected, c0, pending, n)) return;
      done_ = c0 + n;
    }
  }

  bool probs(Head &head, int slot, const std::vector<int> &chain, std::vector<float> *out) {
    if (!head.ok) return false;
    const int n = (int)chain.size(), H = head.h, ld = 3 * D_ + 2, T = head.nout;
    for (int c : chain) {
      if (c < 0 || c >= done_) return false;
      Node &node = nodes_[c];
      if ((int)node.e.size() != D_) return false;
      std::vector<float> &proj = node.proj[slot];
      if (!proj.empty()) continue;
      proj.resize(3 * H);
      for (int j = 0; j < 3; j++)
        cblas_sgemv(CblasRowMajor, CblasNoTrans, H, D_, 1.0f, head.w1.data() + j * D_, ld, node.e.data(), 1,
                    0.0f, proj.data() + j * H, 1);
    }
    out->assign((size_t)n * T, 0.0f);
    std::vector<float> pre(H);
    float logits[8];
    for (int k = 0; k < n; k++) {
      const float *p0 = nodes_[chain[k]].proj[slot].data();
      const float *p1 = k + 1 < n ? nodes_[chain[k + 1]].proj[slot].data() + H : nullptr;
      const float *p2 = k + 2 < n ? nodes_[chain[k + 2]].proj[slot].data() + 2 * H : nullptr;
      for (int r = 0; r < H; r++) {
        float value = head.b1[r] + p0[r];
        if (p1) value += p1[r] + head.w1[(size_t)r * ld + 3 * D_];
        if (p2) value += p2[r] + head.w1[(size_t)r * ld + 3 * D_ + 1];
        pre[r] = 0.5f * value * (1.0f + std::erf(value * 0.70710678118654752f));
      }
      float maximum = -INFINITY, sum = 0.0f;
      for (int t = 0; t < T; t++) {
        logits[t] = head.b2[t];
        for (int r = 0; r < H; r++) logits[t] += head.w2[(size_t)t * H + r] * pre[r];
        maximum = std::max(maximum, logits[t]);
      }
      for (int t = 0; t < T; t++) sum += (logits[t] = std::exp(logits[t] - maximum));
      for (int t = 0; t < T; t++) (*out)[(size_t)T * k + t] = logits[t] / sum;
    }
    return true;
  }

  int L_ = 0, D_ = 0, NH_ = 0, V_ = 0, npos_ = 0, cap_ = 0, done_ = 0;
  int e_layer_ = 0;
  Head ent_, seg_;
  std::vector<float> wte_;
  std::vector<std::string> tokens_;
  std::vector<Node> nodes_;

  MLModel *models_[kBuckets] = {nil, nil, nil, nil, nil};
  MLMultiArray *k256_ = nil, *v256_ = nil, *k512_ = nil, *v512_ = nil;
  MLMultiArray *k512_view_ = nil, *v512_view_ = nil;
  MLMultiArray *tok_[kBuckets] = {nil, nil, nil, nil, nil};
  MLMultiArray *pos_[kBuckets] = {nil, nil, nil, nil, nil};
  MLMultiArray *mask_[kBuckets] = {nil, nil, nil, nil, nil};
  MLDictionaryFeatureProvider *providers_[kBuckets] = {nil, nil, nil, nil, nil};
  FILE *trace_file_ = nullptr;
};

AneTreeLM::AneTreeLM() : impl_(new Impl) {}
AneTreeLM::~AneTreeLM() = default;

bool AneTreeLM::load(const std::string &path, int threads, int cap, const std::string &backend_dir, bool want_ent,
                     bool want_seg) {
  (void)threads;
  (void)backend_dir;
  auto next = std::unique_ptr<Impl>(new Impl);
  if (!next->load(path, cap, want_ent, want_seg)) return false;
  impl_ = std::move(next);
  return true;
}

const std::vector<std::string> &AneTreeLM::tokens() const { return impl_->tokens_; }
const std::vector<std::string> &AneTreeLM::vocab() const { return impl_->tokens_; }
bool AneTreeLM::has_ent() const { return impl_->ent_.ok; }
bool AneTreeLM::has_seg() const { return impl_->seg_.ok; }
bool AneTreeLM::ent_probs(const std::vector<int> &chain, std::vector<float> *out) {
  return impl_->probs(impl_->ent_, 0, chain, out);
}
bool AneTreeLM::seg_probs(const std::vector<int> &chain, std::vector<float> *out) {
  return impl_->probs(impl_->seg_, 1, chain, out);
}
int AneTreeLM::size() const { return (int)impl_->nodes_.size(); }
int AneTreeLM::computed() const { return impl_->done_; }
int AneTreeLM::max_pos() const { return impl_->npos_; }
int AneTreeLM::cap() const { return impl_->cap_; }
int AneTreeLM::dim() const { return impl_->D_; }
int AneTreeLM::n_layers() const { return impl_->L_; }

void AneTreeLM::truncate(int keep) {
  impl_->nodes_.resize((size_t)keep);
  if (impl_->done_ > keep) impl_->done_ = keep;
}

int AneTreeLM::add(int parent, int tok) {
  if ((int)impl_->nodes_.size() >= impl_->cap_) return -1;
  int pos = parent < 0 ? 0 : impl_->nodes_[parent].pos + 1;
  if (pos >= impl_->npos_) return -1;
  Impl::Node node;
  node.parent = parent;
  node.pos = pos;
  node.tok = tok;
  impl_->nodes_.push_back(std::move(node));
  return (int)impl_->nodes_.size() - 1;
}

float AneTreeLM::logp(int node, int tok) const {
  if (node < 0 || node >= impl_->done_ || tok < 0 || tok >= impl_->V_) {
    throw std::out_of_range("logp node/token");
  }
  const Impl::Node &parent = impl_->nodes_[node];
  if ((int)parent.h.size() < impl_->D_) {
    throw std::out_of_range("logp node/token");
  }
  float score = 0.0f;
  vDSP_dotpr(impl_->wte_.data() + (size_t)tok * impl_->D_, 1, parent.h.data(), 1, &score, impl_->D_);
  return score - parent.lse;
}

void AneTreeLM::flush() { impl_->flush(); }

}  // namespace nova_lm
