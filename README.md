# self-speculation

`self-speculation` 是一个面向工具调用推理加速的**引擎无关流式自投机（D1）与多源边界验证（D3）Python 库**，可独立集成于各推理后端，或作为推理侧控制面与动作侧透明缓存 [pi-speculative-action](https://github.com/xchang1121/pi-speculative-action) 协同运行（推理侧负责前缀分叉与 token 验证，沙箱隔离与跨源执行复用由动作侧管理）。

> 设计起源说明：流式分叉（D1）与边界校验（D3）思想借鉴自 [SPORK](https://github.com/baihuajun24/spork)（[arXiv:2607.03333](https://arxiv.org/abs/2607.03333)）。本仓库在其基础上重构为通用跨引擎控制面。

- 详细文档：[架构设计](docs/architecture.md) · [引擎兼容矩阵](docs/engines.md) · [vLLM 部署指南](docs/vllm.md)

## 架构与核心机制

1. **多源统一控制面与双身份归因**：[`SelfSpeculationControlPlane`](src/self_speculation/control_plane.py) 将内部 D1 分叉与外部候选（`Drafter`、`PatternAware` 等）按目标分词合并为原子有序 `DraftBundle`，按完整边界内容去重并保留多源归因（显式分离 `predicted_action_id` 与 `execution_action_id`），且在分叉与主 `Actor` 流出现真实分歧或闭合边界前不提前 `supersede`。
2. **CoT 尾部包络对齐与自节奏等待**：[`ContinuationPlanner`](src/self_speculation/continuations.py) 仅锚定当前 assistant 生成尾部识别开放推理包络（忽略历史引用与无文本闭合标记的加密推理块），并在开放思维段内等待包络闭合，消除逐 token 空转唤醒；同时支持 9 类增量文本解析器（`deepseek_dsml`、`qwen_xml`、`tagged_json` 等）与结构化 delta。
3. **协议级 `ToolCallProfile` 与强制 KV 前缀核验**：将模板渲染（如 `render_qwen_json_tool_prompt`）、探测前缀、解析器与分词边界封装为 `ToolCallProfile`（内置 `qwen3_tagged_json`、`qwen35_xml`、`qwen35_tagged_json`、`deepseek_v4_dsml`、`tagged_json`）；默认 `cache_policy="required"` 核验发动机实际命中 `num_cached_tokens > 0`，确保真正复用主请求 KV cache。
4. **引擎无关适配器与隔离 Sidecar 网关**：覆盖 `OpenAICompatibleEngine`、`VLLMEngine`（HTTP/RPC 与 `VLLMNativeEngine`）、`SGLangEngine`、`TransformersEngine`、`LlamaCppPythonEngine`、`TGIEngine` 等后端；独立 `self-speculation-gateway` 与 vLLM 插件按请求 ID 隔离控制面，并以 `clear()` tombstone 阻止迟到更新，仅以 `clear()` 返回的 `DraftVerificationOutcome` 计量真实 token 采纳与 `unresolved_proposals`。

```text
  权威 Actor 推理流                        外部预测器
    (主模型请求)                  (Drafter / PatternAware)
         │                                     │
         ▼                                     ▼
  SnapshotForkRunner                 CandidateBundleBuilder
   · KV cache 命中核验                · 目标分词对齐
   · CoT 尾部对齐 / 分歧前保留 fork     · 双身份归因保留
         │                                     │
         └──────────────────┬──────────────────┘
                            ▼
              SelfSpeculationControlPlane
           (原子 DraftBundle · 完整边界去重)
                            │
                            ▼
                 BoundaryDraftStore (D3)
            (后缀 Token 验证 · clear() 精确结算)
```

## 安装与使用

环境要求：Python `>= 3.10`。安装基础及可选依赖组（`http`、`server`、`gateway`、`transformers`、`llama-cpp`、`test`，定义见 [pyproject.toml](pyproject.toml)）：

```bash
python -m pip install -e ".[test]"
pytest -q tests
python examples/d3_in_memory.py
```

### 1. vLLM 插件与控制面部署（协同 Agent）

在 vLLM 环境安装 `.[server]`（或使用独立 `self-speculation-gateway` 进程），通过 `VLLM_PLUGINS=self_speculation` 同时启用端点路由、Worker RPC 与边界提议器：

```bash
export VLLM_PLUGINS=self_speculation
vllm serve YOUR_MODEL \
  --enable-prefix-caching \
  --speculative-config '{"method":"custom_class","model":"self_speculation.integrations.vllm.VLLMBoundaryProposer","num_speculative_tokens":28}'
```

控制面暴露三个按请求 ID 隔离的 HTTP 路由（完整参数及 DeepSeek V4 注意事项见 [vLLM 指南](docs/vllm.md#agent-sidecar-for-unified-candidates-and-self-fork) 与 [DeepSeek 说明](docs/issues/deepseek-v4-d3-vllm-backport.md)）：
- `POST /self-speculation/candidates`：原子替换外部候选集合并刷新 D3 提议束。
- `POST /self-speculation/fork`：基于捕获的 `Actor` 前缀发起复用 KV cache 的流式分叉。
- `POST /self-speculation/clear`：隔离迟到更新，返回步骤级 `DraftVerificationOutcome` 采纳统计并清理状态。

> 安全提示：`/self-speculation/*` 属于内部控制端点，请部署在受信任内网或鉴权反代之后。使用 `qwen35_tagged_json` 时，主请求与所有 fork 须统一通过 `render_qwen_json_tool_prompt(...)` 渲染且不透传原生 `tools=`，以保持 token 前缀一致。

### 2. Python SDK 流式自投机调用

```python
import asyncio
from self_speculation import ForkController, InferenceRequest, PrefixForkBuilder, VLLMEngine, default_decoder

async def main() -> None:
    async with VLLMEngine("http://127.0.0.1:8000/v1", prefix_cache=True) as engine:
        controller = ForkController(
            engine,
            PrefixForkBuilder(forced_prefix="<tool_call>", max_tokens=128, temperature=0.0),
            lambda: default_decoder("tagged_json", initial_text="<tool_call>"),
        )
        result = await controller.run(InferenceRequest(prompt="A fully rendered model prompt", model="YOUR_MODEL", max_tokens=512))
    print(result.main.content, result.tool_calls)

asyncio.run(main())
```

## 验证与许可

```bash
pytest -q tests
python -m compileall -q src examples tests
```

采用 MIT 许可证开源（[LICENSE](LICENSE) · 上游声明见 [NOTICE.md](NOTICE.md)）。
