# nova-lm：GPT-2 标橙插件

librime 滤镜 `nova_lm_filter`，接在 `lua_filter@*nova_sentences` 后面。每按一个键，用 GPT-2 给
解码器的前 5 句和 GPT-2 按码逐字 beam 出的 20 句打分，按各块的份额决定哪些块标橙、第一备选是什么。
做法和评测数字见 `nova_lm.cc` 开头的注释。

`nova_lm/repick: true` 时，GPT-2 还会直接改首选：某块另一种写法的份额更大，就换成那种写法。
逐字模型（Nova-1、Lite）取整句里分数最高的那句，各块照它改；句末最后一块若是词表真词，仍不让词表外的散字改写它，只有该块份额低于 `tail_release_conf`（0.02）且改写后写法的份额高于 `tail_release_alt`（0.85）时才放开。
`nova_sentences` 冻结的块（树里的 `s` 标记：学到的切分、输入没变时原样保留的树）和用户选过的块不换；打过去但没选的词不冻结，每一键都可以重选。默认开；开了以后剩下的错很少再标橙，
想多看到橙色提示就在 `nova.schema.yaml` 里改成 `false`。

`nova_lm/display_memory: 2`（默认）是显示记忆：往后接着打字时，上一键已经显示的字除了最后 2 个音节都保持不变，
模型对它们的另一种写法只进第一备选，份额更大时标橙，不自动改。记住的那句也一起打分，免得它被剪枝后份额读成 0。
退格、选字、聚焦词块、`[` `]` 调边界时不记忆。设 0 回到每一键都可以改整句。

重选打开时，按 `de` 打出的「的/地/得」也由 GPT-2 来定：这个音节还在最后三个音节之内时，三种写法各算一遍分，分高的显示出来。改成「地/得」只要分更高，改回「的」要高出 2 nats（GPT-2 学的网页文本习惯全写「的」）。`de` 是最后一个音节时不改成「地/得」。再往前的字保持上一键的写法，不再变。

## 构建和安装

1. `nova-lm/build.sh`：编出 `lib/rime-plugins/librime-nova-lm.dylib`。`NOVA_LM_BACKEND` 可选
   `ane`（仅 CoreML ANE）、`dual`（ANE 和 ggml CPU）或 `cpu`（仅 ggml CPU）；未设置时，有 Homebrew ggml
   就用 `dual`，否则用 `ane`。构建需要 Homebrew 的 `boost`；`dual`/`cpu` 另需 `ggml`，并会把 CPU/Metal 后端复制到
   `lib/rime-plugins/nova-lm/`；纯 `ane` 不依赖 ggml。
2. `scripts/build-nova.sh`：按后端把插件及所需依赖放进 app，改成 `@rpath` 引用后签名。
   模型和字表也放进 app 的 `SharedSupport/nova_lm/`；本地没有时先用 `scripts/fetch-model.sh` 从
   [nova-model](https://github.com/nova-ime/nova-model/releases) 的最新 Release 下载并校验。
   插件先找用户目录的 `nova_lm/`，没有就用 app 自带的。

Homebrew 升级 ggml 的主版本后（库名从 `libggml.0` 变成 `libggml.1`），插件链接的旧库就不在了，要重跑第 1 步；
第 2 步发现这种情况会停下并提示。

### ANE 模型转换

ANE 后端要求 macOS 15 或更新版本。先运行 `scripts/fetch-model.sh` 准备 GGUF 和字表，再用安装了
`coremltools`、`torch`、`numpy` 的 Python 转换；默认还会调用 Xcode 命令行工具的 `xcrun coremlcompiler`：

```sh
python3 nova-lm/tools/gguf_to_coreml.py \
  --gguf nova-lm/model/gpt2.gguf --out-dir nova-lm/model
```

转换生成 `gpt2_ane.mlpackage`、`gpt2_ane.mlmodelc` 和 `gpt2_ane_aux.bin`，辅助二进制必须和模型放在同一目录。
`--no-compile` 可跳过 `mlmodelc` 编译。也可以把 `NOVA_COREML_PYTHON` 设为上述 Python 的可执行文件后运行
`scripts/fetch-model.sh`，让它在 ANE 文件缺失时自动转换；`NOVA_LM_BACKEND=cpu` 不转换。

模型是五函数 CoreML Multi-Function：N1/KV256、N24/KV256、N32/KV1024、N64/KV256、N32/KV512，线性权重均为
per-channel INT8。短上下文按批量使用 KV256 的 N1/N24/N64；`256 < done <= 512` 使用 N32/KV512，
`done > 512` 使用 N32/KV1024。KV512 通过 strided view 共享 KV1024 的父 KV 缓存。

仅 ANE 后端会在长句让前缀树接近容量上限时按剩余空间动态收窄有效 beam，并裁掉缓存中的低分候选，避免固定
beam 提前占满前缀树；空间充足时仍使用 `nova_lm/beam` 的配置值，配置本身不被修改。CPU 后端始终使用配置值。

## 模型文件（不进 git）

`nova-lm/model/` 的基础文件约 111 MB，发布在 [nova-model](https://github.com/nova-ime/nova-model/releases)：

- `gpt2.gguf`：[uer/gpt2-chinese-cluecorpussmall](https://huggingface.co/uer/gpt2-chinese-cluecorpussmall)
  用约 22 亿字的多领域中文语料继续训练 13.6 万步。损失是逐字的语言模型损失，加上只在同码字之间比较的同音损失。
  转成 F32 GGUF 后用 llama.cpp 的 `llama-quantize` 量化成 Q8_0。训练代码和数据在本机
  `.scratch/bench/retrain/`，不进 git。
  文件里另带人名地名标注头（`nova.ent.*`、`ent.*`，F32，约 2.4 MB），md5 `3cd523f8f15725e568ba6c52b41708a2`。
  标注头是接在第 6 层后面的小 MLP，冻住 GPT-2 单独训练，标签来自 LTP 对约 300 万字训练语料的人名地名识别。
  GPT-2 部分和不带标注头的那份（md5 `47c0250e0bd78fabc8718004f0b0f21a`）相同，`entity` 关着时两份输出一样。
  未训练的原模型用 `tools/to_gguf.py` 转换，md5 `46c0605f448663f389af6669179c9f4e`。
- `charmap.tsv`：每行 `双拼码 \t 字`，来自万象词库的单字条目，只留 GB2312 内、且在 uer 词表里
  是单个 token 的字。beam 每个音节只在这些字里选。

`nova_lm/entity: true` 把人名、地名合成一个词块（`nova.schema.yaml` 里默认开）。需要带标注头的模型（GGUF 里有 `nova.ent.*` 元数据和 `ent.*` 权重）；模型里没有时自动保持关闭。
`nova_lm/entity_threshold` 是名字里各字标签概率的最小值，默认 0.8。只改分块，不改字；碰到用户选过的块、焦点块、辅助码、简拼、打错键的块，
或 `nova_bounds` 学到的边界时跳过；名字整个落在一个块里时不切出来。改 `entity` 后要重新部署，模型会在后台重新加载一次。开启后每键多跑一次整句最后一个字的前向。

## 开发自测

`test_beam_policy` 只测动态 beam 策略，不需要模型：

```sh
clang++ -std=c++17 nova-lm/test_beam_policy.cc -o /tmp/test_beam_policy
/tmp/test_beam_policy
```

`test_ane_tree_lm` 需要转换后的 ANE 模型，覆盖前缀树、跨 KV 长度、截断、概率头和函数路由；第二个参数是可选的
`logp` 循环次数，做基本检查时可取小值：

```sh
clang++ -std=c++17 -fobjc-arc nova-lm/test_ane_tree_lm.cc nova-lm/ane_tree_lm.mm \
  -framework Foundation -framework CoreML -framework Accelerate -o /tmp/test_ane_tree_lm
/tmp/test_ane_tree_lm nova-lm/model/gpt2_ane.mlmodelc 100
```

## 调试

- ANE trace 默认关闭。启动插件或测试进程前设置 `NOVA_ANE_TRACE=/path/to/trace.csv`，每次 CoreML 调度会记录
  `done_before`、`pending`、`bucket`、`actual_n` 等字段；取消该环境变量即关闭。ANE 自测未指定路径时会自行创建
  临时 trace 来检查路由。
- 完整调试日志默认关闭。在 Rime 用户目录下创建 `nova_lm/debug.on` 即写入同目录的 `debug.log`，删除标记文件即
  关闭，无需重新部署。日志包含输入和候选内容，仅在本机排查时开启。默认会轮换为 `debug.log.1`；在进程启动前设置
  `NOVA_LM_DEBUG_NO_ROTATE=1` 可禁止轮换，但它本身不会开启日志。
