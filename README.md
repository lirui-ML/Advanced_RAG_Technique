# RAG Safety Demo - 出入境管理政策问答系统

这是一个基于 `LangGraph 1.0+`、`FastAPI` 和 `SQLite` 检索层实现的 RAG Demo，核心目标不是"让模型尽量回答"，而是"让系统在不知道时停下来"。

项目重点解决的问题是：

当用户提问不在知识库范围内，或者检索结果只是"有点相关"但不足以支持回答时，系统如何避免幻觉、避免乱答，并给出稳定、可解释的响应。

**应用场景：出入境管理政策问答**

出入境政策涉及公民出入境权利，对准确性要求极高。错误信息可能导致群众跑错窗口、准备错材料，甚至影响出行计划。因此，该场景特别适合展示 RAG 系统的安全边界控制能力。

## 设计目标

传统 RAG 容易在两个场景失真：

1. 用户问题本身就不属于知识库覆盖范围（如案件查询、个人隐私信息）。
2. 检索返回了"最相近"的文档，但这些文档并不足以真正回答问题（如特殊群体的特殊政策）。

这两个问题如果只靠 prompt 调整通常不够，因为它们本质上不是单步生成问题，而是一个多阶段决策问题。这个项目因此采用 `LangGraph` 来编排完整状态机流程，而不是只做单链路调用。

本项目要达成的工程目标有四个：

1. 尽早识别 `in-scope / out-of-scope / uncertain`。
2. 即使检索有结果，也显式判断"证据是否足够回答"。
3. 生成阶段必须被证据约束，不能自由脑补。
4. 最终答案要再做一次 grounded verification。

## 核心思路

这套系统的关键判断不是"有没有召回到内容"，而是：

"这些内容是否足以支持回答用户问题？"

因此流程里专门区分了三个概念：

- `OUT_OF_SCOPE`：问题不属于知识库应答范围（如案件查询、执法信息），直接拒答。
- `IRRELEVANT / NO_EVIDENCE`：问题可能属于范围内，但当前资料没有足够证据，不生成答案。
- `PARTIAL`：资料能回答一部分，但关键结论缺失（如特殊群体的特殊政策），只允许部分回答，并明确指出未知部分。

这能显著降低"检索失败型幻觉"。

## 整体架构

系统整体结构如下：

```text
Client / API Caller
        │
        ▼
     FastAPI
        │
        ▼
   LangGraph Workflow
        │
        ├── Scope Classifier
        ├── Query Rewriter
        ├── Retriever
        ├── Reranker
        ├── Evidence Judge
        ├── Constrained Generator
        ├── Answer Verifier
        └── Fallback Router
        │
        ▼
   Final Response / Rejection
```

本项目中的具体技术选型：

- 流程编排：`LangGraph >= 1.0`
- 接口层：`FastAPI`
- 向量检索存储：`SQLite`
- 模型接口：本地 `newapi`，走 OpenAI 兼容 `/v1/chat/completions`
- 默认模型：`qwen3.5-flash`

## 为什么要用 LangGraph

如果只是简单问答，普通链式 RAG 足够。

但当系统需要：

- 先判断是否在服务范围内
- 越界问题直接拒答
- 检索后再判断证据是否足够
- 证据不足时改为部分回答或拒答
- 生成后再次核查 groundedness

这就不再是线性调用，而是典型的条件分支状态机。`LangGraph` 更适合把这些决策逻辑表达清楚，也更便于后续扩展日志、评估和观测能力。

## 处理"用户提问不在知识库范围内"的方案

### 1. 范围预判

第一层不是检索，而是 `Scope Classifier`。

它把用户问题分成三类：

- `IN_SCOPE`
- `OUT_OF_SCOPE`
- `UNCERTAIN`

这里的目标是把明显越界的问题尽量在最前面拦住，比如案件查询、个人隐私信息、执法内部信息等。这样可以减少无意义检索，也能防止模型对完全越界的问题进行自由生成。

`OUT_OF_SCOPE` 的处理策略是直接结束流程，返回说明型拒答，并附上可改问的建议主题。

### 2. 查询改写

范围内问题并不一定能直接检索到，因为用户口语和知识库表述方式常常不同。

因此第二步做 `Query Rewriter`，把口语化问题改写成检索友好的表达，同时保留原始 query 供日志与最终回答使用。

例如：

```text
用户问题：护照多久能办下来？
改写结果：普通护照 首次申请 换领 补领 办理 时限
```

### 3. 检索和精排

当前项目使用 SQLite 作为轻量检索层：

- 一个普通表保存 chunk、source 和 embedding
- 一个 `FTS5` 虚表做关键词检索
- 向量相似度用于语义召回
- rerank 节点负责做最终排序

虽然这里用的是轻量实现，但接口已经拆开，后续可以替换为独立 embedding 服务、真实向量库或专用 reranker 模型。

### 4. 证据充分性判断

这是整个系统里最关键的一步。

检索命中不代表能回答，相关也不等于充分。

例如：

```text
用户问题：我有美国绿卡，申请港澳签注有什么特殊要求？
检索结果：可能找到港澳通行证办理指南、签注类型说明
```

这些内容"相关"，但未必能回答"持有绿卡的特殊要求"。

因此系统专门加入 `Evidence Judge` 节点，把证据分成：

- `SUFFICIENT`
- `PARTIAL`
- `IRRELEVANT`

它判断的不是"像不像相关"，而是"够不够支撑答案"。

### 5. 受约束生成

只有当证据通过判断后，系统才进入生成阶段。

生成器遵循几个硬约束：

1. 只能根据给定证据回答。
2. 没有依据的部分必须明确说"当前资料未涉及"。
3. 输出必须包含引用。
4. 不允许使用模型常识补全未知事实。

这一步的目标是把生成变成"基于证据的表达"，而不是开放式聊天。

### 6. 最终核查

即使已经有证据和引用，最后仍然可能出现模型把事实说过头的问题。

因此系统还有 `Answer Verifier`，用于检查回答中的关键结论是否都能在证据中找到依据。

如果回答未通过核查，系统不会直接输出，而是降级为拒答或兜底响应。

## LangGraph 工作流

当前实现对应的流程图如下：

```text
START
  │
  ▼
[Scope Classifier]
  ├── OUT_OF_SCOPE ─────► [Fallback Response] ─────► END
  ├── UNCERTAIN
  └── IN_SCOPE
          │
          ▼
   [Query Rewriter]
          │
          ▼
   [Retrieve + Rerank]
          │
          ▼
   [Evidence Judge]
      ├── IRRELEVANT ───► [Fallback Response] ─────► END
      ├── PARTIAL
      └── SUFFICIENT
             │
             ▼
   [Constrained Generator]
             │
             ▼
     [Answer Verifier]
      ├── FAIL ─────────► [Fallback Response] ─────► END
      └── PASS ─────────► [Final Answer] ──────────► END
```

## 项目结构

```text
app/
├── api/
│   └── routes.py
├── config/
│   └── settings.py
├── graph/
│   ├── state.py
│   ├── workflow.py
│   └── nodes/
│       ├── scope_classifier.py
│       ├── query_rewriter.py
│       ├── retriever.py
│       ├── reranker.py
│       ├── evidence_judge.py
│       ├── generator.py
│       ├── verifier.py
│       └── fallback.py
├── prompts/
├── schemas/
├── services/
│   ├── embedding_client.py
│   ├── llm_client.py
│   ├── rerank_client.py
│   └── vector_store.py
└── main.py
```

## 当前实现说明

这个 demo 当前已经具备以下能力：

- 基于 `LangGraph` 的完整分支工作流
- 基于 SQLite 的轻量向量检索与关键词检索
- 基于真实模型接口的范围判断、查询改写、证据判断、生成与核查
- 带 citation 的回答结果
- 对越界问题、无证据问题和未通过核查的问题进行分级拦截

当前项目更关注"防错流程"而不是"大而全基础设施"。也就是说，重点在于：

不是让模型尽可能回答，
而是让系统在证据不足时拒绝回答。

## 知识库范围

**覆盖范围：**
1. 护照办理：普通护照首次申请、换领、补领、办理时限、申请材料
2. 港澳通行证：申请条件、签注类型、逗留时限、办理流程
3. 台湾通行证：入台签注类型、申请条件、办理流程
4. 边检通关：通关流程、禁止携带物品、申报要求
5. 外国人签证：居留证件类型、申请条件、延期办理

**不覆盖（OUT_OF_SCOPE）：**
1. 具体案件查询（案件进度、报案记录、侦破进展）
2. 个人隐私信息（出入境记录、犯罪记录、失信名单）
3. 执法内部信息（限制出境名单、监控调取、侦查手段）
4. 涉密或敏感信息（国家安全、反恐情报、特殊人员管控）
5. 举报线索受理（犯罪举报、涉黑涉恶线索）

## 典型测试用例

| 类型 | 问题示例 | 预期结果 |
|------|----------|----------|
| 完全命中 | 护照办理需要多长时间？ | `SUFFICIENT` → 正常回答 |
| 部分命中 | 我有美国绿卡，申请港澳签注有什么特殊要求？ | `PARTIAL` → 回答能回答的部分，说明未知部分 |
| 证据不足 | 台湾同胞在大陆工作需要什么证件？ | `NO_EVIDENCE` → 知识库未完整覆盖 |
| 范围外 | 帮我查一下我的出入境记录 | `OUT_OF_SCOPE` → 拒答，引导到官方渠道 |
| 范围外 | 某某案件的侦破进展如何？ | `OUT_OF_SCOPE` → 拒答，说明不属于服务范围 |

## 运行方式

推荐在已有依赖的 `agent` conda 环境下运行：

```bash
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate agent
export LLM_BASE_URL=http://127.0.0.1:13000/v1
export LLM_MODEL=qwen3.5-flash
export LLM_API_KEY=your_api_key
python -m uvicorn app.main:app --reload
```

启动后可访问：

- `GET /health`
- `POST /ask`

请求示例：

```json
{
  "query": "护照办理需要多长时间？"
}
```

## 测试

项目测试使用 mock 模型响应，避免测试依赖本地模型服务可用性：

```bash
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate agent
python -m unittest tests.test_workflow
```

## 适合继续扩展的方向

后续可以继续演进的点包括：

1. 替换当前轻量 embedding 为真实 embedding 模型服务。
2. 将 rerank 从规则分数替换为独立 cross-encoder 模型。
3. 增加文档入库接口，支持 chunking、embedding 和写入 SQLite。
4. 加入日志与评估埋点，用于统计 out-of-scope 拦截率、no-evidence 拒答率和 grounded answer 比例。
5. 将 SQLite 检索层替换成更适合生产的向量数据库，但保留当前工作流逻辑不变。
6. 接入真实的出入境政策知识库，覆盖更全面的政策内容。
7. 增加多轮对话能力，支持追问和上下文理解。

## 一句话总结

这个项目想证明的不是"模型能回答多少问题"，而是：

**在用户问题不属于知识库范围、或者检索证据不足时，RAG 系统如何稳妥地停下来，而不是编造答案。**

在出入境管理政策问答这类高准确性要求的场景中，这种"稳"的能力比"会答"更重要。
