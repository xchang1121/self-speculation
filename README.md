# self-speculation

`self-speculation` 是一个面向工具调用推理加速的**引擎无关流式自投机与多源 D3 校验 Python 库**：

1. **前缀复用的流式分支预测（`ForkController` / `SnapshotForkRunner`）**：从正在运行的主推理流（权威 `Actor` 流）派生投机续写分支，复用主请求已填充的 KV prefix cache（默认 `cache_policy="required"`）。
2. **CoT 包络对齐与多格式增量解析（`ContinuationPlanner` / `ToolCallProfile`）**：锚定当前生成尾部识别未闭合推理包络并等待闭合，避免在开放思维段内逐 token 空转唤醒，并支持 9 类增量文本解析器与结构化 delta 解码。
3. **多源统一控制面与边界 D3 验证（`SelfSpeculationControlPlane` / `BoundaryDraftStore`）**：将内部 D1 分支与外部候选源（`Drafter`、`PatternAware` 等）合并为同一请求作用域的原子 `DraftBundle`，在保留各源身份归因的前提下送入目标模型完成 suffix 验证。

当与动作侧运行时 [pi-speculative-action](https://github.com/xchang1121/pi-speculative-action) 协同时，`self-speculation` 严格承担推理侧候选生产与 token 级验证职责；沙箱隔离（ThinkFS / OverlayFS / `in_memory`）、eBPF 溯源与跨来源计算复用由动作侧透明计算缓存管理，两者生命周期互不耦合。

> 设计借鉴与扩展说明：D1 流式分叉与 D3 目标验证的基本概念参考自 [SPORK](https://github.com/baihuajun24/spork)（[arXiv:2607.03333](https://arxiv.org/abs/2607.03333)）。在此基础上，本仓库将其重构为引擎无关架构，并重点新增了多引擎通用后端（vLLM RPC/HTTP、SGLang NGRAM、Transformers、`llama-cpp-python`）、多预测源原子捆绑与去重归因控制面、开放思维包络对齐与防误杀终止策略、模型协议 `Profile` 体系、强制 KV prefix cache 命中核验以及独立 Sidecar 网关服务。

更多协议状态机、引擎兼容矩阵与部署细节见 [架构文档](docs/architecture.md)、[引擎兼容指南](docs/engines.md) 与 [vLLM 集成指南](docs/vllm.md)。

---

## 在基础 D1/D3 之上新增的核心能力

### 1. 多源控制面与双身份归因（`SelfSpeculationControlPlane`）

- **统一候选捆绑**：[`SelfSpeculationControlPlane`](src/self_speculation/control_plane.py) 与 `CandidateBundleBuilder` 将内部 `SnapshotForkRunner` 产出的分支与外部预测器提交的工具调用按目标模型分词并合并为单一有序 `DraftBundle`。
- **完整边界去重与不误杀一致分叉**：依据完整 draft 内容与边界去重（而非截断前缀）；合并等价 draft 时保留所有参与来源的 `candidate_ids`、`sources`、`action_identity` 与 logprob。对于正在生成且与主 `Actor` 流保持一致的 tool-call fork，在未出现分歧或闭合边界前不提前 `supersede`。
- **预测身份与执行身份分离**：`action_identity` 显式区分 `predicted_action_id`（用于目标验证计数）与 `execution_action_id`（对应可无损覆盖动作执行），不会把多个独立预测错误折叠成单一执行 ID。

### 2. 思维链包络对齐与自节奏控制（`ContinuationPlanner`）

- **尾部锚定匹配**：[`ContinuationPlanner`](src/self_speculation/continuations.py) 仅锚定当前 assistant 生成尾部识别开放的推理包络并使用匹配的闭合标记，不会被对话历史中引用的同类标签误导，也不会重复输出已经生成的闭合标记；对于缺少文本闭合格式的加密/结构化推理块，直接拒绝文本伪造并要求原生 engine fork。
- **开放思维段静止等待与终止边界**：在开放 thinking 包络内仅等待包络闭合或首轮界限，避免逐 token 空转唤醒；`SnapshotForkRunner` 消费至完整终止边界再构筑 draft，保证跨多个 Transport chunk 的并发工具调用保持完整批量。
- **独立 `Sidecar` 网关（`self-speculation-gateway`）**：通过 `POST /self-speculation/candidates`、`POST /self-speculation/fork` 与 `POST /self-speculation/clear` 提供便携 FastAPI 控制面，围绕高熵 `Actor` 请求 ID 串行隔离并用 `clear` tombstone 阻止迟到 fork 重建已结束状态。

### 3. 模型协议 `Profile` 绑定与多引擎验证闭环

- **协议级 `ToolCallProfile`**：将解析器、格式化器、Prompt 渲染策略（如 `render_qwen_json_tool_prompt`）、探测前缀与分词器派生边界封装为单一配置单元，消除在调用点根据模型名临时猜测线格式的逻辑；`cache_policy="required"` 强制校验发动机返回正数 `num_cached_tokens`。
- **严格可信验证反馈**：`DraftReceipt.accepted_token_count` 仅反映注册握手，`clear()` 返回的 `DraftVerificationOutcome` 才反映目标模型对每个 `candidate_id` 与 `sources` 的真实采纳/拒绝 token 数；清场前未能对齐的提案单列为 `unresolved_proposals`。

---

## 核心数据流

```text
  权威 Actor 推理流                        外部预测器
    (主模型请求)                  (Drafter / PatternAware)
         │                                     │
         ▼                                     ▼
  SnapshotForkRunner                 CandidateBundleBuilder
   · Prefix/KV 缓存核验               · 目标分词对齐
   · CoT 包络尾部匹配                 · 双身份归因保留
   · 分歧前保留一致 fork                        │
         │                                     │
         └──────────────────┬──────────────────┘
                            ▼
              SelfSpeculationControlPlane
               · 请求内原子有序 DraftBundle
               · 完整 draft 去重与归因合并
                            │
                            ▼
                 BoundaryDraftStore (D3)
               · 目标模型后缀 Token 验证
               · clear() 时精确统计步骤采纳
```

---

## 安装与快速验证

需要 Python `>= 3.10`：

```bash
python -m pip install -e ".[test]"
pytest -q tests
python examples/d3_in_memory.py
```

`examples/d3_in_memory.py` 无需外部推理服务即可在内存中跑通完整流程：首输出分叉、流式工具解析、边界注册、D3 候选匹配与状态清理。

可选依赖安装项（定义于 [pyproject.toml](pyproject.toml)）：

| 依赖组 | 安装命令 | 用途 |
| --- | --- | --- |
| 基础库 | `python -m pip install -e .` | 引擎抽象、增量解析器、包络规划 |
| HTTP | `python -m pip install -e ".[http]"` | OpenAI 兼容 SSE 与 HTTP 控制反馈客户端 |
| Server | `python -m pip install -e ".[server]"` | FastAPI 控制面与 vLLM 端点插件路由 |
| Gateway | `python -m pip install -e ".[gateway]"` | 独立 `self-speculation-gateway` 代理进程 |
| Transformers | `python -m pip install -e ".[transformers]"` | 进程内 Transformers 流式与 `num_matches` D3 注入 |
| llama.cpp | `python -m pip install -e ".[llama-cpp]"` | 进程内 `llama-cpp-python` 流式与草稿注入 |
| 开发测试 | `python -m pip install -e ".[test]"` | 全套 `pytest` / `unittest` 单元测试 |

---

## 引擎适配与协议支持

### 推理引擎适配器

| 引擎类型 | 适配器 | 能力说明 |
| --- | --- | --- |
| OpenAI 兼容 SSE | `OpenAICompatibleEngine` | 支持文本与 chat completions；结构化工具 delta |
| vLLM 服务端 | `VLLMEngine` | 透传稳定外部请求 ID；支持 HTTP / Worker RPC D3 反馈 |
| 进程内 vLLM | `VLLMNativeEngine` | 适配 `AsyncLLM` / `AsyncLLMEngine` 异步生成 |
| SGLang | `SGLangEngine` | 透传稳定 `rid`；支持 NGRAM D3 插件路由 |
| Transformers | `TransformersEngine` | 进程内流式推理与原生辅助解码 D3（`num_matches`） |
| `llama-cpp-python` | `LlamaCppPythonEngine` | 进程内流式与草稿模型回调 D3 |
| TGI / llama.cpp 服务端 | `TGIEngine` / `LlamaCppEngine` | 支持流式分叉预测（无外部 D3 token 注入 API） |
| 自定义异步流 | `InferenceEngine` / `CallableEngine` | 实现异步 `stream(request) -> AsyncIterator[StreamChunk]` |

### 解析器分支与内置模型 `Profile`

`default_decoder("auto")` 优先解码结构化工具 delta，否则依次在增量文本解析器间匹配并锁定：`deepseek_dsml`、`deepseek_v3`、`qwen_xml`、`tagged_json`、`mistral_json`、`llama_json`、`pythonic`、`xlam_json` 与 `bare_json`。

内置 `ToolCallProfile` 如下：

| `Profile` ID | 解析/格式化分支 | 适用目标协议 |
| --- | --- | --- |
| `qwen3_tagged_json` | `tagged_json` | Qwen3 标签 JSON 格式 |
| `qwen35_xml` | `qwen_xml` | Qwen3.5 至 Qwen3.9 原生 `tools=` XML |
| `qwen35_tagged_json` | `tagged_json` | Qwen3.5 至 Qwen3.9（配合 `render_qwen_json_tool_prompt`） |
| `deepseek_v4_dsml` | `deepseek_dsml` | DeepSeek V4 DSML（兼容限制见 [问题说明](docs/issues/deepseek-v4-d3-vllm-backport.md)） |
| `tagged_json` | `tagged_json` | 通用 `<tool_call>` JSON 兼容格式 |

> 使用 `qwen35_tagged_json` 时，主请求与所有 fork 均须通过 `render_qwen_json_tool_prompt(...)` 从同一原始 Prompt 渲染且不向原生模板传递 `tools=`，以保证 token 前缀完全一致并触发 KV 缓存复用。

---

## 最小流式分叉示例

```python
import asyncio

from self_speculation import (
    ForkController,
    InferenceRequest,
    PrefixForkBuilder,
    VLLMEngine,
    default_decoder,
)


async def main() -> None:
    async with VLLMEngine(
        "http://127.0.0.1:8000/v1",
        prefix_cache=True,
    ) as engine:
        controller = ForkController(
            engine,
            PrefixForkBuilder(
                forced_prefix="<tool_call>",
                max_tokens=128,
                temperature=0.0,
            ),
            lambda: default_decoder(
                "tagged_json",
                initial_text="<tool_call>",
            ),
        )
        result = await controller.run(
            InferenceRequest(
                prompt="A fully rendered model prompt",
                model="YOUR_MODEL",
                max_tokens=512,
            )
        )

    print(result.main.content)  # 权威主模型输出
    print(result.tool_calls)    # 投机分支预测调用


asyncio.run(main())
```

---

## vLLM 插件与控制面路由部署

在 vLLM 前端与 Worker 环境中安装本包后，通过 `VLLM_PLUGINS=self_speculation` 同时启用端点与 Worker RPC 插件及边界提议器：

```bash
export VLLM_PLUGINS=self_speculation
vllm serve YOUR_MODEL \
  --enable-prefix-caching \
  --speculative-config '{
    "method": "custom_class",
    "model": "self_speculation.integrations.vllm.VLLMBoundaryProposer",
    "num_speculative_tokens": 28
  }'
```

控制面路由（由 `install_self_speculation_routes` 或 `self-speculation-gateway` 暴露，按请求 ID 隔离）：

| 路由 | 职责 |
| --- | --- |
| `POST /self-speculation/candidates` | 原子替换外部候选集合并刷新 D3 提议束 |
| `POST /self-speculation/fork` | 基于捕获的 `Actor` 快照发起前缀复用分叉 |
| `POST /self-speculation/clear` | 隔离迟到更新、返回步骤级验证统计并清理请求状态 |

`/self-speculation/*` 属于影响推理执行的管理端点，请部署在受信任内网或反向代理鉴权保护之后，切勿假定 `/v1` API key 校验覆盖插件自定义路径；完整部署与排障参见 [docs/vllm.md](docs/vllm.md#agent-sidecar-for-unified-candidates-and-self-fork)。

---

## 开发测试与许可

```bash
pytest -q tests
python -m compileall -q src examples tests
python examples/d3_in_memory.py
```

采用 MIT 许可证开源（见 [LICENSE](LICENSE)；上游原始版权与来源说明保留于 [NOTICE.md](NOTICE.md)）。
