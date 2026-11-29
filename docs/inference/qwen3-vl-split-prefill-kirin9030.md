# 麒麟 9030 的 Qwen3‑VL‑2B 分段预填充

这套配置沿用 Qwen3‑VL‑2B‑Instruct‑Eagle3‑HiAI‑MNN 的视觉输入、DeepStack 和 CPU 解码。离线 NPU 执行视觉编码和语言模型预填充中的投影、归一化、MLP、残差及输出头。MNN CPU Attention 处理掩码、注意力和 KV Cache。分词、词嵌入查表、M‑RoPE 位置数据准备、选择最后一个有效 token 以及 EAGLE 特征拼接也在主机侧完成。

语言模型在 28 个 Attention 边界间切分。相邻层的输出投影和 MLP 与下一层的 Q/K/V 投影合并，减少图之间的往返调用。预填充有 29 张横跨 Attention 边界的计算图和一张单 token 输出头图。跨 256 token 的输入在同一张已加载图中分段执行，CPU Attention 仍处理本层的完整上下文。

## 精度与内存

- 语言主干复用原 MNN 的 W4/group64 权重与量化参数。离线图用 UINT4 LUT 表示已有权重索引，并保留每组对应的非对称偏置项。INT16 激活范围来自真实 MNN 主机输入的校准。
- 第 3 段的 MLP 下投影有超过 18,000 的激活极值，整张张量共用量化范围时，其他 token 的小激活会被大量舍入为零。该投影改为逐 token 缩放，在 W4 乘法及偏置校正之后恢复尺度。
- 原 W8 输出头在 NPU 预填充图中重编码为 W4/group64。后续 CPU decode、EAGLE draft 和 target 验证使用原 MNN 权重和 CPU 计算。CPU Attention 在两阶段共享同一个缓存对象，KV 留在 CPU。
- 视觉使用原 FP16 单图及三路 DeepStack，视觉图执行后卸载。语言 prefill 开始后，每张 `.omc` 和外置权重按需加载。一个后台线程串行调用 NNRT，当前图的最后一块执行完即开始准备下一张图，与主机整理输出及执行 CPU Attention 重叠。最多两张语言图同驻，文件预算为 1 GiB。当前模型相邻两张图及权重合计最大约 223 MB，设备峰值还包括运行时张量和驱动工作区。
- 后台准备失败时尝试以单图策略加载当前段。单图执行也失败时，从该段起继续 CPU 前向。prefill 结束后释放剩余图，CPU KV Cache 供 decode 和 EAGLE 继续使用。

## App 集成

在现有支持 `offline_npu2` 的 App 源码上，使用同一次构建的 ARM64 `libMNN.so`、MNN/LLM 头文件和离线桥接源码。`libMNN.so` 放在 `entry/libs/arm64-v8a/`。头文件放在 `entry/src/main/cpp/include/`。用 [离线桥接同步脚本](../../transformers/llm/export/kirin_hybrid_offline/sync_app.py) 更新 `entry/src/main/cpp/offline_npu2/`，其中包含新增的 `Prefill.hpp`。已有 NNRT/CANN 依赖的 App 可复用原有原生依赖。

在 DevEco Studio 重新构建 App，让新的 `libentry.so` 与 `libMNN.so` 配对。把 [模型目录](../../models.md) 中对应的整个模型包导入设备，保留 `vision/` 和 `prefill/` 子目录。App 选择「离线 NPU」，加载包根目录的 `config.json`。同包 `config_cpu.json` 可作 CPU 基线。

App 支持自定义 ModelScope 模型时，可填写 `fengerhu1/Qwen3-VL-2B-Instruct-Eagle3-Kirin9030-SplitPrefill` 开始下载。完整发布包约 3.69 GB。[ModelScope 模型页](https://modelscope.cn/models/fengerhu1/Qwen3-VL-2B-Instruct-Eagle3-Kirin9030-SplitPrefill)

初版发布包的 `prefill/config.json` 使用了 ONNX 中的输出名。DDK 折叠输出处的 `Identity` 后，28 路 V 和输出头的 logits 使用各自的生产节点名。例如 `stage_0` 的 V 逻辑张量 `/Reshape_3_output_0` 对应 OMC 端口 `tensor_75`。已装配 split prefill 桥接的 App 可以直接替换模型目录下的 `prefill/config.json`。等长补丁和完整修正版的本地路径见[模型目录](../../models.md#麒麟-9030-分段预填充)。

## 语言 prefill 调度与真机对比

180 token 样例在旧单图调度下耗时 17.02 秒，其中加载 9.70 秒，`RunSync` 1.73 秒。约 5.59 秒落在阶段间调度、数据处理及其他未单独计时的步骤。第 0 段回退 CPU 的同输入对照耗时 2.84 秒。新版默认将 256 token 以内的语言 prefill 交给 CPU，视觉仍经 NPU。

用模型根目录的 `config.json` 调整实验参数：

| 实验 | 根配置 |
| --- | --- |
| 自动路由，长输入下一段预加载 | 默认配置，最少 257 个语言输入 token 才启用分段 NPU |
| 强制走分段 NPU，开启预加载 | `"split_prefill_min_tokens": 1` |
| 同输入单图对照 | 同时设置 `"split_prefill_min_tokens": 1` 和 `"split_prefill_prefetch": false` |

使用同一输入对比语言 prefill 总耗时和 `segments_npu`。`prefetch_wait_ms` 记录前台等待加载的时间，`prefetch_load_ms` 是后台工作总时间，可能与前台计时重叠。`input_prepare_ms` 包含读取输入时触发的 CPU 计算，`run_sync_ms` 单独报告 NPU 调用。后台策略的真机收益和 257 token 以后 CPU 与 NPU 的实际交叉点需实测。

## 复现导出与验证

1. 用 `MNNDump2Json` 和 [导出脚本](../../project/harmony/prepare_qwen3_vl_split_prefill.py) 的 `--steps plan` 从原模型生成张量分段计划。此步骤指定 `--base`、`--dump` 和 `--work`。
2. 编译 [主机验证程序](../../project/harmony/tests/validate_split_prefill.cpp)，链接启用了 LLM/Omni 的主机版 `libMNN.so` 和 `FullNpuCache.cpp`，传入原模型的 `config_cpu.json`、生成的 `plan.json`、校准输出目录和一张校准图。先比较 CPU 分段与原模型的多 token 输出、EAGLE 调用及 KV 续写，再保存分段输入用于校准。
3. 使用同一套分段计划，指定 `--ddk`、`--calibration <样本目录> ...` 和 `--output`，执行 `--steps export,compile,package`。需要用麒麟 9030 平台插件。编译只接受纯 NPU 分区及配对的外置权重文件。可用 `--compile-jobs` 并行编译。打包时逐段按 ONNX 原名或明确的 `Identity` 上游名称匹配 OMC `NetOutput`，再检查数据类型与形状。运行配置的 `port` 保存设备名，`tensor` 保留 MNN 的逻辑名。
4. 用 `--steps simulate` 生成 CPU 量化模拟图，然后运行 [回放程序](../../project/harmony/tests/replay_split_prefill.py)。回放先核对部署配置和对应的 OMC 端口，再按逻辑张量名获取模拟图输出并注回 MNN，覆盖长 prompt 分片、图文输入和 CPU EAGLE 接续。设备内核舍入、真实 DMA 与资源峰值仍需在鸿蒙真机验证。

## 本机验证结果

- 30 张语言图均通过麒麟 9030 DDK 编译，每张图只有 NPU 分区。部署包内的图和配对权重通过 SHA256 检查。ARM64 `libMNN.so` 和 App 离线桥接对象通过交叉编译。
- 纯 CPU 分段对照覆盖 6 个用例，全部与原 CPU 模型逐 token 一致。离线视觉输入后注入 prefill 执行失败，回退结果与原 CPU 语言路径的 logits 逐字节一致。
- 量化回放的首个用例中，113 个输出端口通过相对 L2 ≤ 2% 的对照门槛。第 3 段逐 token 缩放将其最大端口误差从约 58.1% 降到约 1.27%。单独给 W4 和 W8 输出头输入相同的六份隐藏状态，六组 top‑1 均一致，logits 的余弦相似度为 0.9944–0.9970。
- 最终量化回放的 6 个用例均走完 30 个分段，2 个与 CPU 基线逐 token 一致。其余用例存在措辞、标点或预算内长度变化。图文样例的两种路径均识别为大象。EAGLE draft 和验证使用 CPU，续写时沿用原有的 EAGLE 启用条件。

真机上打开调试日志，确认 `[NPU_PREFILL]` 汇总完成的图数，记录首 token 时延、每张图 `load_ms` 和 `run_sync_ms`，以及随后 CPU decode 的吞吐。短 prompt 也需要加载多张图，图加载开销可能高于节省的计算时间。
