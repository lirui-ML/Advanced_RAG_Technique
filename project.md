下面我先不写 demo，先把“用户提问不在知识库范围内时，RAG 系统如何稳妥处理”这件事，整理成一个适合代码落地的技术方案。

我建议用的框架是：

LangGraph + FastAPI + 向量库（Qdrant / Milvus）+ Reranker + LLM 结构化输出

原因很简单：
这类问题本质上不是“单轮 prompt 调优”，而是一个带分支、带拦截、带回退、带校验的状态机流程。
LangGraph 比传统“链式调用”更适合做这件事，因为它天然适合：
	•	多阶段决策
	•	条件分支
	•	中间状态保存
	•	失败兜底
	•	后续可观测和评估

⸻

一、先把核心问题压缩成 4 个代码级目标

你上面的长文里，真正要落地到代码里，核心其实只有四件事：

1）先判断问题是不是服务范围内

也就是 in-scope / out-of-scope / uncertain。

目的：
把明显越界的问题尽量在最前面拦住，不让它进入后面的检索和生成。

⸻

2）即使检索有结果，也要判断“能不能答”

因为向量检索永远会返回“最相近”的内容，但“最相近”不代表“真的相关”。

目的：
避免把“勉强沾边”的文档，误当成“足够回答问题的证据”。

⸻

3）生成时必须被证据约束

不能让模型拿到几段文档以后，自动脑补一整套答案。

目的：
强制模型“只根据证据说话”。

⸻

4）对最终答案再做一次核查

尤其高风险场景，必须检查“回答里的每条事实是否都能在资料里找到依据”。

目的：
避免最后一步仍然漏出幻觉。

⸻

二、推荐的整体工程架构

我建议拆成下面这套服务：

[Client / Chat UI]
        │
        ▼
   [FastAPI API]
        │
        ▼
 [LangGraph Orchestrator]
        │
        ├── ① Scope Classifier
        ├── ② Query Rewriter
        ├── ③ Retriever
        ├── ④ Reranker
        ├── ⑤ Evidence Judge
        ├── ⑥ Constrained Generator
        ├── ⑦ Answer Verifier
        └── ⑧ Fallback / Suggestion Router
        │
        ▼
 [Observability + Logs + Feedback]
        │
        ├── rejected_queries
        ├── partial_answer_cases
        ├── hallucination_cases
        └── missing_knowledge_candidates


⸻

三、为什么我推荐 LangGraph，而不是只用 LangChain

如果只是普通 RAG，LangChain 链式调用够用。
但你这个需求里存在大量条件分支：
	•	明显越界 → 直接拒答
	•	检索结果弱相关 → 不生成，改为引导用户
	•	检索部分命中 → 部分回答 + 风险提示
	•	生成后发现无依据 → 打回重写或拒答

这已经不是简单链路，而是图结构流程。
LangGraph 的优势是可以直接把这些节点和条件边画出来，对后续代码维护非常友好。

⸻

四、代码层面最核心的状态定义

先别急着写节点，第一步应该先定义整个流程共享的 State。
因为所有节点都在读写它。

可以这样设计：

from typing import List, Optional, Literal, TypedDict

class RetrievedChunk(TypedDict):
    chunk_id: str
    doc_id: str
    content: str
    source: str
    score: float
    rerank_score: Optional[float]

class ScopeResult(TypedDict):
    label: Literal["IN_SCOPE", "OUT_OF_SCOPE", "UNCERTAIN"]
    reason: str

class EvidenceResult(TypedDict):
    label: Literal["SUFFICIENT", "PARTIAL", "IRRELEVANT"]
    reason: str

class VerificationResult(TypedDict):
    grounded: bool
    unsupported_claims: List[str]
    reason: str

class RAGState(TypedDict, total=False):
    user_query: str
    rewritten_query: str

    scope_result: ScopeResult
    retrieved_chunks: List[RetrievedChunk]
    evidence_result: EvidenceResult

    answer: str
    cited_chunk_ids: List[str]

    verification_result: VerificationResult
    final_status: Literal[
        "REJECTED_SCOPE",
        "REJECTED_NO_EVIDENCE",
        "PARTIAL_ANSWER",
        "ANSWERED",
        "REJECTED_UNGROUNDED"
    ]
    final_response: str

这个状态定义非常重要，因为后面所有节点都围绕它工作。

⸻

五、完整流程拆解成 8 个节点

⸻

节点1：Scope Classifier（范围判断）

输入
	•	user_query
	•	knowledge base 的边界描述

输出
	•	scope_result = IN_SCOPE / OUT_OF_SCOPE / UNCERTAIN

技术实现建议

优先采用 规则 + LLM 分类 的双层策略：

第一层：规则快速过滤

例如：
	•	天气、写诗、闲聊、人生意义 → 明显越界
	•	某些固定 FAQ → 直接路由出去
	•	命中黑名单领域 → 直接拒答

第二层：LLM 结构化分类

要求模型输出 JSON：

{
  "label": "IN_SCOPE",
  "reason": "用户问题涉及企业报销制度，属于知识库覆盖范围"
}

关键点

不要让它自由输出自然语言，必须结构化。

示例 prompt 思路

你是知识库问答系统的范围分类器。

知识库覆盖范围：
1. 员工报销制度
2. 差旅流程
3. 采购审批
4. IT服务申请

知识库不覆盖：
1. 天气
2. 诗歌创作
3. 公司战略猜测
4. 个人情感建议

请判断用户问题属于：
- IN_SCOPE
- OUT_OF_SCOPE
- UNCERTAIN

只输出JSON。

判定策略
	•	OUT_OF_SCOPE → 直接结束
	•	UNCERTAIN → 放行，但后面必须提高证据门槛
	•	IN_SCOPE → 正常进入下一步

⸻

节点2：Query Rewriter（查询改写）

作用

把用户口语问题改成更适合检索的表达。

例如：

用户问：

我上周去北京的差旅费怎么搞？

改写成：

员工出差报销流程，北京差旅费用报销标准，差旅报销申请步骤

为什么一定要有这一步

很多“答不上来”并不是真没知识，而是用户表达方式和知识库表述方式不一致。

技术实现

可以用 LLM，也可以简单模板化：

输出结构：

{
  "rewritten_query": "员工出差报销流程 差旅费标准 北京出差报销",
  "intent": "query_knowledge_base"
}

工程建议
	•	尽量保留原 query
	•	rewrite 只用于 retrieval，不要覆盖用户原话
	•	日志里同时保存原 query 和 rewrite 结果

⸻

节点3：Retriever（召回）

技术栈推荐
	•	embedding: bge-m3 / text-embedding-3-large / jina-embeddings
	•	vector db: Qdrant
	•	hybrid search: 向量检索 + BM25

为什么建议 Hybrid Search

因为纯向量检索容易“语义过宽”，纯 BM25 又容易“词不匹配”。
两者结合更稳。

检索输出

[
    {
        "chunk_id": "c1",
        "doc_id": "travel_policy_v2",
        "content": "...员工出差报销须在返回后7个工作日内提交申请...",
        "source": "travel_policy_v2.pdf#p3",
        "score": 0.78
    },
    ...
]

工程建议

先取较大候选集，例如：
	•	向量 Top 20
	•	BM25 Top 20
	•	合并去重
	•	送入 reranker

⸻

节点4：Reranker（精排）

作用

让相关性判断更精细。

为什么它比向量分数更重要

向量分数适合粗召回，不适合做最终“能不能答”的判断。
真正用来卡门槛的，应该是 reranker 分数。

推荐模型
	•	bge-reranker-large
	•	jina-reranker
	•	Cohere rerank
	•	自研 cross-encoder

输出

[
    {
        "chunk_id": "c1",
        "content": "...",
        "score": 0.78,
        "rerank_score": 0.93
    },
    {
        "chunk_id": "c7",
        "content": "...",
        "score": 0.74,
        "rerank_score": 0.61
    }
]

门槛设计

不要只用一个固定阈值，而是结合多个特征：
	•	top1 rerank score
	•	top3 平均分
	•	top1 - top2 分差
	•	chunk 之间的一致性
	•	UNCERTAIN scope 时提高阈值

例如：

if top1 < 0.35:
    likely_irrelevant = True
elif top1 < 0.55 and avg_top3 < 0.45:
    likely_irrelevant = True
else:
    likely_irrelevant = False

但这还不够，还要进下一步证据判断。

⸻

节点5：Evidence Judge（证据充分性判断）

这是整个系统最关键的节点。

它判断的不是“像不像相关”

而是：

这些检索出来的内容，是否足以支持回答用户问题？

输出三分类
	•	SUFFICIENT
	•	PARTIAL
	•	IRRELEVANT

为什么必须有这一步

举例：

用户问：

公司是否支持海外差旅的配偶陪同报销？

检索结果可能找到了：
	•	差旅报销流程
	•	机票报销标准
	•	酒店标准
	•	陪同人员审批说明（但不是配偶报销）

这些内容“有点相关”，但并不足以回答“是否支持配偶陪同报销”。

这种情况 reranker 未必能挡住，但 Evidence Judge 能挡住。

技术实现

这里最适合用 LLM + 结构化输出。

输出格式：

{
  "label": "PARTIAL",
  "reason": "检索内容包含差旅报销的一般规则，但未明确说明配偶陪同是否可报销"
}

建议 prompt 核心约束

让模型判断：
	1.	检索内容是否直接覆盖问题核心实体和关系
	2.	是否存在明确答案，而不是模糊暗示
	3.	如果只能回答部分，缺口在哪里

行为策略
	•	IRRELEVANT → 不进入生成，直接拒答
	•	PARTIAL → 进入生成，但要强制部分回答
	•	SUFFICIENT → 正常进入生成

⸻

节点6：Constrained Generator（受约束生成）

这一步不是普通聊天生成，而是证据绑定生成。

目标

只允许模型基于 chunk 内容回答，不准调用“模型常识”。

Prompt 必须包含的规则

1. 只能根据给定参考内容回答
2. 不允许补充参考内容之外的事实
3. 没有依据的部分必须明确说“当前资料未涉及”
4. 如果只能部分回答，则区分“已知部分”和“未知部分”
5. 输出时附带引用来源

输出格式建议

强制结构化：

{
  "answer": "根据现有制度，员工出差返程后需在7个工作日内提交报销申请。关于配偶陪同报销，当前资料未明确说明，因此无法确认。",
  "cited_chunk_ids": ["c1", "c3"],
  "answer_type": "PARTIAL"
}

为什么要结构化输出

因为你后面还要做 verifier，结构化输出更方便追踪。

⸻

节点7：Answer Verifier（答案核查）

作用

检查生成出来的答案是否每个事实都能在参考资料里找到依据。

高风险场景强制开启

医疗、法律、金融、企业合规类场景建议必须做。

输出格式

{
  "grounded": false,
  "unsupported_claims": [
    "系统声称配偶陪同可报销，但参考资料中未提到"
  ],
  "reason": "回答中包含无法在给定材料中验证的结论"
}

验证结果处理
	•	grounded = True → 正常输出
	•	grounded = False 且可删减 → 删除无依据部分后重写
	•	grounded = False 且核心结论无依据 → 整体拒答

实战建议

为了控制成本，企业场景可以：
	•	只对 PARTIAL
	•	或只对高风险问题
	•	或按流量抽样

⸻

节点8：Fallback / Suggestion Router（兜底与引导）

这是经常被忽略，但用户体验很关键的一环。

当不能回答时，不要只说“不知道”

最好给三类东西：

1）明确拒答原因

例如：
	•	该问题不在当前知识库范围内
	•	当前资料没有找到相关内容
	•	资料只覆盖部分内容

2）给用户改写建议

例如：
	•	你可以改问“员工出差报销流程”
	•	你可以补充“是国内出差还是海外出差”

3）给备选主题

例如：
	•	差旅报销流程
	•	差旅费用标准
	•	发票要求
	•	审批时限

这一步对业务体验很有帮助

因为“不会答”不等于“服务结束”。
正确的做法是把用户往知识库真实覆盖的主题上引导。

⸻

六、最适合落地的流程图

下面这个可以直接映射到 LangGraph：

START
  │
  ▼
[Scope Classifier]
  ├── OUT_OF_SCOPE ───────► [Fallback Response] ───► END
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
      ├── IRRELEVANT ─────► [Fallback Response] ───► END
      ├── PARTIAL
      └── SUFFICIENT
             │
             ▼
   [Constrained Generator]
             │
             ▼
     [Answer Verifier]
      ├── FAIL ───────────► [Fallback / Rewrite] ─► END
      └── PASS ───────────► [Final Answer] ───────► END


⸻

七、一个更贴近代码的模块划分

建议按下面目录拆：

app/
├── api/
│   └── routes.py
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
├── services/
│   ├── llm_client.py
│   ├── embedding_client.py
│   ├── vector_store.py
│   └── rerank_client.py
├── prompts/
│   ├── scope_prompt.py
│   ├── evidence_prompt.py
│   ├── generation_prompt.py
│   └── verification_prompt.py
├── schemas/
│   ├── request.py
│   ├── response.py
│   └── outputs.py
├── config/
│   └── settings.py
└── tests/
    ├── test_scope.py
    ├── test_retrieval.py
    ├── test_evidence.py
    └── test_end_to_end.py


⸻

八、关键技术细节：每一步要注意什么

⸻

1. Scope 判断不要只靠 LLM

建议组合：
	•	规则黑名单
	•	FAQ 路由
	•	LLM 分类
	•	领域关键词先验

这样延迟和精度更稳。

⸻

2. 检索最好用 Hybrid Search

单纯向量检索很容易把“语义沾边”误认为“可回答”。

建议：
	•	BM25 兜底关键词匹配
	•	向量检索做语义覆盖
	•	reranker 做最后排序

⸻

3. Evidence Judge 比 reranker 更重要

很多团队做了 reranker 就结束了，但真正解决“检索失败型幻觉”的关键，是显式判断资料是否足够回答。

也就是：

“相关” ≠ “足够回答”

⸻

4. Generator 必须结构化输出

后续 verifier、日志、评估都依赖这个。

不要让生成器直接吐一段自由文本然后就发给用户。

⸻

5. 输出必须带 citation

哪怕 demo 阶段也建议先把这个机制做进去。

最简单可以这样：

{
  "answer": "...",
  "citations": [
    {"chunk_id": "c1", "source": "travel_policy_v2.pdf#p3"},
    {"chunk_id": "c3", "source": "expense_guide.md#section2"}
  ]
}


⸻

6. 拒答要分级，不是二元判断

建议至少支持：
	•	OUT_OF_SCOPE
	•	NO_EVIDENCE
	•	PARTIAL_ANSWER
	•	UNGROUNDED_ANSWER_BLOCKED

这样日志和运营分析才有意义。

⸻

九、可以编造的数据长什么样

你说可以编造一些数据，那 demo 时我建议模拟一个企业内部差旅报销知识库，因为它天然适合演示“边界内 / 边界外 / 部分命中 / 完全无依据”这几类情况。

例如知识片段：

MOCK_DOCS = [
    {
        "doc_id": "travel_policy_v2",
        "chunk_id": "c1",
        "content": "员工国内出差结束后，应在7个工作日内提交报销申请。",
        "source": "travel_policy_v2.pdf#p3"
    },
    {
        "doc_id": "travel_policy_v2",
        "chunk_id": "c2",
        "content": "国内出差高铁可报销二等座，飞机票需事前审批。",
        "source": "travel_policy_v2.pdf#p4"
    },
    {
        "doc_id": "expense_guide",
        "chunk_id": "c3",
        "content": "住宿报销标准按照城市等级执行，北京属于一线城市，上限为每天800元。",
        "source": "expense_guide.md#2.1"
    },
    {
        "doc_id": "approval_rules",
        "chunk_id": "c4",
        "content": "海外出差需部门负责人和财务双重审批。",
        "source": "approval_rules.md#1.4"
    }
]

对应测试问题可以设计成：

完全命中
	•	北京出差住宿最多报多少？
	•	国内出差后多久内要提交报销？

部分命中
	•	海外出差家属是否可以一同报销？
	•	知识库有“海外出差审批”
	•	但没有“家属陪同报销”

完全越界
	•	今天天气怎么样？
	•	帮我写一首出差主题的诗

表面相关但实际上答不了
	•	海外差旅能不能报销商务舱？
	•	可能检索出“海外出差审批”
	•	但没有“商务舱报销标准”

这类数据特别适合演示整个防线体系。

⸻

十、日志与评估指标也要从一开始设计进去

这个系统如果后面要优化，必须记录下面这些字段：

{
    "query": "...",
    "scope_label": "IN_SCOPE",
    "rewritten_query": "...",
    "retrieved_chunk_ids": ["c1", "c4", "c7"],
    "top1_rerank_score": 0.63,
    "evidence_label": "PARTIAL",
    "answer_type": "PARTIAL",
    "verification_grounded": True,
    "final_status": "PARTIAL_ANSWER"
}

建议重点监控的指标
	•	out-of-scope 拦截率
	•	no-evidence 拒答率
	•	partial 回答率
	•	grounded answer 比例
	•	幻觉率
	•	用户追问率
	•	被拒答问题的高频主题

最后这个很重要，因为它能反推出：

到底是系统该优化，还是知识库该补内容。

⸻

十一、我建议你这次 demo 的实现边界

为了让 demo 既完整又不至于过重，我建议第一版做这些：

第一版必做
	•	LangGraph 工作流
	•	scope classifier
	•	mock retriever
	•	mock reranker
	•	evidence judge
	•	constrained generator
	•	verifier
	•	fallback response
	•	假数据知识库
	•	几组测试 query

第一版先不做
	•	真正的 Qdrant / Milvus 接入
	•	真 embedding 模型服务
	•	真 reranker 模型服务
	•	前端页面
	•	多轮会话记忆
	•	用户反馈闭环后台

也就是说，先把“决策链条”跑通，而不是先把基础设施堆满。

⸻

十二、最终建议：这套方案最适合的实现风格

如果目标是“代码层级可演示、可继续扩展”，我建议：

框架选择
	•	流程编排：LangGraph
	•	接口层：FastAPI
	•	数据结构：Pydantic / TypedDict
	•	检索模拟：先用内存假数据
	•	LLM 调用：统一封装为 LLMClient
	•	输出格式：全链路 JSON 化

为什么这是最合适的

因为你真正要证明的不是“我能调一个模型回答问题”，而是：

我能构建一个在不知道时会停下来的 RAG 系统。

这个能力，关键不在模型本身，而在流程设计、状态管理、门槛控制、证据约束和兜底策略。

⸻

十三、我先把“核心步骤”压缩成一句工程版总结

可以直接概括成下面这 6 步：
	1.	范围预判：先判断问题是不是知识库该回答的
	2.	查询改写：把用户话术转成适合检索的 query
	3.	召回 + 精排：找到最可能相关的证据
	4.	证据充分性判断：判断“是否足够回答”
	5.	受约束生成：只允许基于证据回答
	6.	答案核查：检查是否存在无依据陈述


