# Playbook 知识库 MVP 技术方案：OpenSearch 3.10.1 内网检索服务与 Git-Diff 增量同步架构

> **文档定位**：团队内部架构定稿与上下游接口联调方案（V1 聚焦中英文 BM25 检索 + 内网 `allowDocumentIds` 权限过滤 + 夜间 Git-Diff 增量同步，平滑演进至 V2 向量混合检索与 AI 问答）  
> **目标引擎**：OpenSearch `3.10.1`（Docker 容器化部署，Apache 2.0）  
> **部署环境**：本地开发环境（Docker Compose） / 生产环境（Azure VNet 内网 Linux VM + Managed SSD + Docker Compose）  
> **核心链路**：`浏览器 → 同事门户后端（计算 allowDocumentIds） → Azure 内网调用 Search Web API → OpenSearch 3.10.1`

---

## 1. 背景与核心架构结论（TL;DR）

结合与上游门户团队最新对齐的业务边界、部署环境及数据同步约束，Playbook 知识库搜索服务定位为**仅对上游门户后端开放的 Azure 内网检索微服务**。核心架构确定如下四项设计决策：

1. **引擎选型：采用 OpenSearch 3.10.1**
   - 纯粹的 **Apache 2.0 开源协议**（企业容器化上云零合规风险）、官方同步维护的 `analysis-smartcn` 中英文分词，以及面向 V2 **零付费墙**即可开箱使用的原生 RRF 与 3.10 新增 **Hybrid Search Fusion Mode**。
2. **调用与鉴权拓扑：Azure VNet 内网 S2S（Server-to-Server）调用，砍掉复杂 JWT 体系**
   - 搜索服务不直接暴露给公网浏览器，完整调用链路为：**`浏览器 UI → 同事门户后端（在可信服务端计算当前用户的 allowDocumentIds） → Azure 内网请求 Search Web API → OpenSearch`**。
   - 依托 **Azure VNet / NSG 内网隔离 + 轻量静态 `X-Api-Key` 请求头**完成服务间认证，彻底省去 RS256 公私钥签发、JWKS 轮换、CORS 跨域及短期 Token 吊销（Kill Switch）等繁琐机制。
3. **权限与数据彻底解耦：实时传 `allowDocumentIds[]` + `Status == 1` 双重防线**
   - 门户后端在 `POST` JSON Body 中按请求实时传入 `allowDocumentIds[]`（与上游菜单权限基本一一对应），OpenSearch 直接通过 `terms` BitSet 缓存过滤 `document_id`。
   - **收益**：知识库侧**完全解耦 `MenuItem`、`MenuItem_Document`、`Role`、`Role_MenuItem` 四张权限关系表**，仅需同步 `dbo.Document` 单表；无 HTTP Header 体积限制，无 Token 缓存滞后；同时强制校验 `dbo.Document.Status == 1`（`1`=正常可访问，`0`=禁用不可访问），实现纵深防御。
   - **fail-closed 原则**：`allowDocumentIds` 缺失、为 `null`、非数组或含非法元素时一律返回 `400`，**绝不退化为"不过滤"**；只有显式传空数组才返回空结果。这是本方案唯一一道授权闸门，任何"参数没传就放宽"的默认值都等同于全库泄露。
4. **数据同步与双环境同构：夜间 `SQL Server → Git Snapshot Diff → OpenSearch` + Docker Compose**
   - 每晚定时任务从 SQL Server 只读拉取 `dbo.Document` 落盘为确定性本地 Git 仓库，通过 **`git diff <last_synced_commit>..HEAD`** 精准提取新增、修改、禁用（`Status=0`）与物理删除记录，增量写入 OpenSearch，同时天然沉淀完整的文档变更版本历史。
   - 本地开发（Docker 容器 + 本地 SQL 样本库）与生产环境（内网 Azure Linux VM + Azure Managed SSD + Docker Compose）复用同一套服务镜像与同步代码。

---

## 2. 整体系统拓扑与权限方案论证

### 2.1 生产环境（Azure 内网）与本地开发环境架构图

```mermaid
flowchart TB
  subgraph Portal ["上游门户系统（同事负责 / Azure 云）"]
    Browser["用户浏览器\n(Playbook 门户 UI)"] -->|"1. 搜索请求 (登录态)"| PortalBE["门户后端服务\n(计算当前用户 allowDocumentIds\n+ 拼接最终文档跳转 URL)"]
    SQL[("SQL Server\n(dbo.Document 源表\nStatus: 1=正常, 0=禁用)")]
    PortalBE --- SQL
  end

  subgraph AzureVM ["Playbook 搜索服务主机（Azure VNet 内网 Linux VM + Docker Compose）"]
    API["Search Web API\n(仅向门户后端子网暴露 :8080\n校验 X-Api-Key + 构造查询 DSL)"]
    OS[("OpenSearch 3.10.1\n(仅容器内网 / 127.0.0.1:9200\n挂载 Managed SSD 数据盘)")]
    Sync["Nightly Sync Worker (定时任务)\n1. 只读拉取 dbo.Document\n2. 更新本地 Git 镜像仓并 Commit\n3. git diff last_synced..HEAD\n4. 清洗 HTML/表格 -> Bulk 写 OS"]
    GitRepo[("本地 Git 文档镜像仓\n(/mnt/playbook-data/doc-mirror)\n含 .sync_state.json 游标")]

    API -->|"BM25 + terms(allowDocumentIds)\n+ term(status=1)"| OS
    Sync -->|"落盘 & git diff"| GitRepo
    Sync -->|"_bulk Upsert / Delete"| OS
  end

  PortalBE -->|"2. Azure VNet 内网 POST /api/v1/search\n(Header: X-Api-Key, Body: allowDocumentIds[])"| API
  SQL -.->|"每晚定时只读拉取\nSELECT ... FROM dbo.Document"| Sync
```

> **本地开发环境同构说明**：本地通过同一份 `compose.yaml`（配合 `.env.dev`）启动 `opensearch` + `search-api`。没有远程 SQL Server 时，`Sync Worker` 直接读取本地 `data/playbook-sampledata.sql` 快照走完全相同的 **「落盘 Git 仓 → `git diff` → OpenSearch `_bulk`」** 管道初始化数据，开发与生产核心链路零分叉。

---

### 2.2 为什么在内网 S2S 架构下选用 `allowDocumentIds[]`？

在明确**「仅门户后端经内网 POST 调用 Search Web API」**后，传 `allowDocumentIds[]` 成为上下游耦合最低的最优解：

| 评估维度 | 评估结论与技术依据 |
| :--- | :--- |
| **安全性** | `allowDocumentIds` 由门户后端在服务端内存计算后经 Azure VNet 内网直传，终端浏览器无法接触或篡改该参数；配合 `X-Api-Key` 与 `status == 1` 引擎侧硬过滤，杜绝越权与已禁用文档泄露。 |
| **报文体积与性能** | 参数位于 `POST` JSON Body 而非 HTTP Header（彻底无 `16KB` Header 限制）。当前全库约 `130` 篇文档（JSON 数组仅 `~600 Bytes`）；即便未来扩展至 `10,000` 篇文档，Body 也仅 `~50 KB`。OpenSearch `index.max_terms_count` 默认支持 `65,536` 个 ID，底层采用 Lucene BitSet 过滤，耗时 `< 1ms`。 |
| **上下游解耦度** | 检索与同步服务只需认识 `dbo.Document.Id`，**完全不感知菜单树、角色与业务线权限规则**。未来上游无论如何修改菜单归属或角色授权逻辑，搜索引擎侧 **0 改代码、0 刷索引**。 |
| **边界保护** | 当 `allowDocumentIds` 为空数组 `[]` 时，Search Web API 直接在内存短路返回空分页结果（`total: 0, items: []`），零引擎查询开销；当该字段缺失、为 `null`、非数组或含非正整数时直接返回 `400`，**不允许任何形式的"缺省放行"**。 |

---

## 3. 检索 Web API 接口契约规范（我方主导，兼容上游 Sample）

检索契约以搜索服务侧标准规范为主导，在核心入参/出参结构上完全兼容同事提供的 Sample JSON，并针对多语言回退、纯文本安全摘要与后续扩展预留清晰规则。

### 3.1 核心检索接口：`POST /api/v1/search`

#### （1）请求头（Headers）

| Header | 必填 | 示例值 | 说明 |
| :--- | :---: | :--- | :--- |
| `Content-Type` | 是 | `application/json; charset=utf-8` | JSON 请求体 |
| `X-Api-Key` | 生产必填 | `<azure-internal-shared-key>` | 内网服务间轻量鉴权密钥（通过环境变量注入，支持双 Key 平滑轮换；本地开发可设为开发默认密钥） |

#### （2）请求体（Request JSON）

```json
{
  "allowDocumentIds": [101, 205],
  "keyword": "续订",
  "language": "zh-cn",
  "page": 1,
  "pageSize": 10,
  "businessCategory": null,
  "highlight": false
}
```

| 字段名 | 类型 | 必填 | 默认值 | 校验与检索语义（搜索服务主导规范） |
| :--- | :--- | :---: | :--- | :--- |
| `allowDocumentIds` | `integer[]` | **是** | 无 | 当前用户允许访问的 `Document.Id` 正整数数组，长度上限 `65536`。<ul><li>**必须显式出现且为数组**；字段缺失 / `null` / 非数组 / 含非正整数 / 超过 `65536` → `400 invalid_request`，**绝不退化为不过滤**；</li><li>网关侧去重并按升序排序后传入引擎；</li><li>**显式传 `[]` → 直接短路返回 `total: 0, items: []`（HTTP 200）**，零引擎查询开销。</li></ul> |
| `keyword` | `string` | **是** | 无 | 搜索关键词。字段缺失 / 非字符串 / `strip()` 后长度不在 `1 ~ 500` 字符（含全空白）→ `400 invalid_request` |
| `language` | `string` | 否 | `"zh-cn"` | 大小写不敏感：<ul><li>`"zh-cn"` / `"zh"`：主搜中文字段（`title^3`, `zh.headings^2`, `zh.search_text`），并以 `0.6` 衰减系数兜底匹配英文字段（兼顾中文界面搜英文专有名词）；返回中文标题与摘要</li><li>`"en-us"` / `"en"`：主搜英文字段（`title_en^3`, `en.headings^2`, `en.search_text`），若文档无英文内容则不误召回中文；返回英文标题与摘要（`TitleEn` 为空时回退 `Title`）</li><li>`"both"`：中英等权 `dis_max (tie_breaker: 0.0)` 混搜</li></ul> |
| `page` | `integer` | 否 | `1` | `1`-based 页码（`>= 1`），换算 OpenSearch `from = (page - 1) * pageSize`；`page < 1` 或 `from + size > 10000` → `400 invalid_request` |
| `pageSize` | `integer` | 否 | `10` | 每页条数，取值范围 `1 ~ 50`（保护深分页，要求 `from + size <= 10000`） |
| `businessCategory` | `integer \| null` | 否 | `null` | **可选扩展过滤**：传 `0`（NCE）或 `1`（OSPA）时叠加业务分类过滤；不传或 `null` 则不限；**其他值（含字符串 `"0"`）→ `400 invalid_request`** |
| `highlight` | `boolean` | 否 | `false` | **可选扩展开关（仅作用于 `items[].content`，`items[].title` 始终返回纯文本）**：默认 `false`（返回纯文本摘要，方便门户前端自行高亮渲染）；传 `true` 时对摘要做 HTML 安全转义并在命中词外包裹 `<mark>...</mark>`；**非布尔值 → `400 invalid_request`** |

> **请求校验总则（fail-closed）**
>
> 1. 本接口不存在任何"参数缺失即放宽"的默认值：`allowDocumentIds`、`keyword` 缺失一律 `400`。
> 2. 枚举类参数（`language`、`businessCategory`）传了上表范围之外的值一律 `400`，**不做静默兜底**——静默兜底会造成"为什么搜英文出中文"这类难以排查的问题。
> 3. 空数组 `[]` 是唯一的"合法空权限集合"：**先完成 `keyword`、`language`、`page` 等全部入参 Schema 校验**，全部校验通过且 `allowDocumentIds` 为 `[]` 时直接短路返回 `200 + total: 0`，不是 `400`。
> 4. 请求体大小上限 `1 MB`，超出返回 `413 payload_too_large`。
> 5. 所有错误响应遵循 §3.3 契约，`requestId` 必须回显，便于上游对账。

#### （3）响应体（Response JSON — 200 OK）

```json
{
  "requestId": "req_01J9Z8K3M4",
  "items": [
    {
      "id": 101,
      "title": "续订操作指南",
      "content": "本文介绍如何续订订阅……",
      "businessCategory": 0,
      "TextFormatType": 1,
      "slug": "renewal-guide",
      "url": "https://example.com/documents/renewal-guide"
    }
  ],
  "total": 1,
  "page": 1,
  "pageSize": 10
}
```

| 响应字段 | 类型 | 来源与生成规则说明 |
| :--- | :--- | :--- |
| `requestId` | `string` | 本次请求的唯一追踪 ID（与服务端审计日志及错误响应对齐；上游 C# 反序列化保持默认忽略未知属性或显式接收即可） |
| `items[].id` | `integer` | 对应 `dbo.Document.Id` |
| `items[].title` | `string` | **始终为纯文本**（不受 `highlight` 参数影响）；按入参 `language` 选择 `Title`（中文）或 `TitleEn`（英文，为空时回退 `Title`）；`language: "both"` 时返回 `Title` |
| `items[].content` | `string` | **清洗后的纯文本摘要**（剥离原始 Markdown/HTML/SVG 标签，杜绝截断半截 HTML 标签破坏门户页面 DOM），中文约 `180` 字、英文约 `320` 字符：<ul><li>正文命中关键词时：取最高分命中片段（来自 `highlight`）；</li><li>正文未命中时：回退到入库时预生成的 `teaser_zh` / `teaser_en`（见 §4.1）；</li><li>该语言 teaser 为空时回退另一语言；`language: "both"` 时优先 `teaser_zh`；仍为空则返回 `""`。</li></ul> |
| `items[].businessCategory` | `integer` | 对应 `dbo.Document.BusinessCategory`（`0` = NCE, `1` = OSPA） |
| `items[].TextFormatType` | `integer` | 对应 `dbo.Document.TextFormatType`，原样保留首字母大写命名以对齐上游 C# DTO |
| `items[].slug` | `string` | 对应 `dbo.Document.Slug`，供上游前端拼接文档详情页地址 |
| `items[].url` | `string` | 若环境变量配置了 `PORTAL_DOC_BASE_URL`（如 `https://example.com/documents`），则返回 `{BASE_URL}/{slug}`；未配置时返回相对路径 `/documents/{slug}`（上游也可直接忽略该字段按 `slug` 自行拼接） |
| `total` | `integer` | 满足权限过滤（`allowDocumentIds` + `status == 1`）与关键词匹配的**精确总命中篇数**（开启 `track_total_hits: true`） |
| `page` / `pageSize` | `integer` | 回显当前分页参数 |

### 3.2 运维与健康检查接口

- `GET /healthz`：无需鉴权（仅内网可达），检查 Web API 进程、底层 OpenSearch 连通性、`playbook-docs-read` 别名就绪状态，以及最近一次同步的新鲜度。

```json
{
  "status": "ok",
  "opensearch": "green",
  "readAliasReady": true,
  "syncedCommit": "3f2a9c1",
  "lastSyncAt": "2026-09-29T02:03:11+08:00",
  "syncAgeSeconds": 15021,
  "indexedDocCount": 128,
  "expectedDocCount": 128
}
```

| `status` | HTTP | 判定条件 |
| :--- | :---: | :--- |
| `ok` | `200` | OpenSearch 可达、读别名就绪、`syncAgeSeconds <= 26h`、文档数对账一致 |
| `stale` | `200` | 检索可用，但 `syncAgeSeconds > 26h` 或文档数对账不一致（触发告警，不摘流量） |
| `degraded` | `503` | OpenSearch 不可达 / 集群 red / 读别名缺失（检索不可用，应摘流量） |

> `lastSyncAt` 取自 `.sync_state.json`，`expectedDocCount` 取自 Git 镜像仓中 `status == 1` 的文件数。这两个字段是发现"同步静默失败"的主要手段——只看 `syncedCommit` 是看不出它是不是三天前的。

### 3.3 错误响应契约

除 `200 OK` 外，所有响应统一使用以下结构，HTTP 状态码与 `error.code` 一一对应：

```json
{
  "requestId": "req_01J9Z8K3M4",
  "error": {
    "code": "invalid_request",
    "message": "allowDocumentIds must be an array of positive integers"
  }
}
```

| HTTP | `error.code` | 触发条件 |
| :---: | :--- | :--- |
| `400` | `invalid_request` | JSON 解析失败；`allowDocumentIds` 缺失 / `null` / 非数组 / 含非正整数 / 长度超过 `65536`；`keyword` 缺失或去空白后为空、超过 `500` 字符；`language` 不在枚举内；`businessCategory` 不在 `{null, 0, 1}` 内；`page < 1`；`pageSize` 不在 `1 ~ 50`；`from + size > 10000` |
| `401` | `invalid_api_key` | `X-Api-Key` 缺失或与配置不匹配 |
| `413` | `payload_too_large` | 请求体超过 `1 MB` |
| `429` | `rate_limited` | 仅当启用限流时返回 |
| `500` | `internal_error` | 未预期异常（响应中不暴露堆栈） |
| `503` | `upstream_unavailable` | OpenSearch 不可达 / 集群 red / 读别名缺失 |
| `504` | `search_timeout` | OpenSearch 返回 `timed_out: true`，或客户端侧超时 |

> `timed_out: true` 必须映射为 `504`，不能把部分结果当作正常结果返回——否则上游看到的是"有 30 篇却只回了 3 篇"，排查成本极高。若将来确需降级返回，应显式增加 `partial: true` 字段并单独与上游确认，不能静默。

---

## 4. OpenSearch 3.10.1 索引与查询 DSL 设计（V1）

### 4.1 中英文分词与正文清洗策略

复用项目在 S2 阶段已通过 130 篇真实样本验证的文本处理管线（`documents.py`）：

1. **分词器配置（官方 `analysis-smartcn`）**：
   - 随 OpenSearch `3.10.1` 官方构建固化，零版本兼容风险；
   - 索引分析链：`smartcn_tokenizer` → `lowercase` → `porter_stem`（英文词干归一）→ `smartcn_stop`；
   - 搜索分析链：在上述基础上挂载受控业务同义词图 `synonym_graph`（如 `ri <=> 预留实例`、`savings plan <=> 节省计划`、`cicr <=> contact information change request`）。
2. **结构化清洗（入库前预处理）**：
   - 将 Markdown / HTML 渲染为 DOM 后剥离装饰性 SVG/CSS 与附件占位符；
   - 展开 HTML 表格 `rowspan / colspan` 合并单元格，将表头列名拼入单元格检索文本（如 `列名[1]：单元格值`），保留 `<ol>` 有序操作步骤编号，生成高信噪比纯文本 `search_text` 及章节标题列表 `headings`。
3. **轻量化索引存储**：
   - 由于点击搜索结果后直接跳转同事门户原有详情页（由门户从 SQL Server 读取原文渲染），OpenSearch **无需冗余存储庞大的原始 HTML / 原始大字段（`raw`/`html`）**，仅存储元数据和清洗后的 `headings`、`search_text`，索引内存占用与磁盘体积大幅降低。
4. **摘要预生成（teaser）**：
   - 入库时同时写入 `teaser_zh`（清洗后中文正文前 `180` 字）与 `teaser_en`（前 `320` 字符），仅入 `_source`、不建索引（`"index": false`）。
   - 用途是 highlight 未命中时的确定性兜底。**不要依赖 `no_match_size`**：`unified` 高亮器在默认 `require_field_match: true` 下对未命中字段通常不产出片段，`no_match_size` 的行为随高亮器与配置而变；改成 `require_field_match: false` 又会让 `title` 等字段吐出无关片段。
   - 中英长度分开配：中文 `180` 字是合理摘要，英文 `180` 字符只有 30 来个词，基本看不出内容。

---

### 4.2 V1 索引 Mapping 定义（`playbook-docs-v1`）

采用读写别名解耦：**Search Web API 只读查询别名 `playbook-docs-read`，夜间同步任务写入别名 `playbook-docs-write`**（未来升级分词器或 Mapping 时支持无缝蓝绿切换别名）。

```json
PUT /playbook-docs-v1
{
  "aliases": {
    "playbook-docs-read": {},
    "playbook-docs-write": {}
  },
  "settings": {
    "index": {
      "number_of_shards": 1,
      "number_of_replicas": 0,
      "refresh_interval": "5s",
      "max_terms_count": 65536,
      "analysis": {
        "filter": {
          "playbook_synonyms": {
            "type": "synonym_graph",
            "lenient": false,
            "synonyms": [
              "ri, 预留实例",
              "savings plan, 节省计划",
              "cicr, contact information change request"
            ]
          }
        },
        "analyzer": {
          "playbook_index_analyzer": {
            "type": "custom",
            "tokenizer": "smartcn_tokenizer",
            "filter": ["lowercase", "porter_stem", "smartcn_stop"]
          },
          "playbook_search_analyzer": {
            "type": "custom",
            "tokenizer": "smartcn_tokenizer",
            "filter": ["lowercase", "porter_stem", "smartcn_stop", "playbook_synonyms"]
          }
        }
      }
    }
  },
  "mappings": {
    "_meta": {
      "schema_version": "2.0"
    },
    "dynamic": "strict",
    "properties": {
      "document_id":       { "type": "integer" },
      "status":            { "type": "integer" },
      "business_category": { "type": "integer" },
      "text_format_type":  { "type": "integer" },
      "language_mode":     { "type": "integer" },
      "slug":              { "type": "keyword" },
      "content_sha256":    { "type": "keyword" },
      "updated_time":      { "type": "date", "format": "yyyy-MM-dd'T'HH:mm:ss||yyyy-MM-dd'T'HH:mm:ss.SSS" },
      "synced_commit":     { "type": "keyword" },
      "teaser_zh":         { "type": "text", "index": false },
      "teaser_en":         { "type": "text", "index": false },

      "title": {
        "type": "text",
        "analyzer": "playbook_index_analyzer",
        "search_analyzer": "playbook_search_analyzer",
        "fields": { "exact": { "type": "keyword", "ignore_above": 256 } }
      },
      "title_en": {
        "type": "text",
        "analyzer": "playbook_index_analyzer",
        "search_analyzer": "playbook_search_analyzer",
        "fields": { "exact": { "type": "keyword", "ignore_above": 256 } }
      },

      "languages": {
        "properties": {
          "zh": {
            "properties": {
              "headings":    { "type": "text", "analyzer": "playbook_index_analyzer", "search_analyzer": "playbook_search_analyzer" },
              "search_text": { "type": "text", "analyzer": "playbook_index_analyzer", "search_analyzer": "playbook_search_analyzer" }
            }
          },
          "en": {
            "properties": {
              "headings":    { "type": "text", "analyzer": "playbook_index_analyzer", "search_analyzer": "playbook_search_analyzer" },
              "search_text": { "type": "text", "analyzer": "playbook_index_analyzer", "search_analyzer": "playbook_search_analyzer" }
            }
          }
        }
      }
    }
  }
}
```

> **文档主键约定**：OpenSearch 文档 `_id` 直接使用字符串化的 `str(document_id)`（例如 `"101"`），确保 `_bulk` Upsert 与 Delete 按主键幂等覆盖。
>
> **别名与字段约定**：
> - 读/写别名必须显式创建（随 `aliases` 一并声明，或事后调 `_aliases` API）。只建索引不建别名，§4.3 的查询会直接拿到 `404`——这是最容易在初始化脚本里漏掉的一行。
> - `teaser_zh` / `teaser_en` 设 `"index": false`：只作为 `_source` 字段读取，不参与检索与高亮。
> - `updated_time` 使用 `date` 类型而非 `keyword`，后续想按更新时间排序或做时间范围过滤时无需重建索引。
> - `dynamic: strict` 意味着同步端不得写入任何未在 mapping 中声明的字段；新增字段必须先建新索引再切别名。

---

### 4.3 V1 标准查询 DSL（以 `language = "zh-cn"` 为例）

```json
POST /playbook-docs-read/_search
{
  "from": 0,
  "size": 10,
  "track_total_hits": true,
  "timeout": "3s",
  "_source": [
    "document_id",
    "status",
    "business_category",
    "text_format_type",
    "slug",
    "title",
    "title_en",
    "teaser_zh",
    "teaser_en"
  ],
  "query": {
    "bool": {
      "must": [
        {
          "dis_max": {
            "tie_breaker": 0.0,
            "queries": [
              {
                "multi_match": {
                  "_name": "zh_primary",
                  "query": "续订",
                  "type": "best_fields",
                  "minimum_should_match": "70%",
                  "fields": [
                    "title^3",
                    "languages.zh.headings^2",
                    "languages.zh.search_text^1"
                  ]
                }
              },
              {
                "multi_match": {
                  "_name": "en_fallback",
                  "query": "续订",
                  "type": "best_fields",
                  "boost": 0.6,
                  "minimum_should_match": "70%",
                  "fields": [
                    "title_en^3",
                    "languages.en.headings^2",
                    "languages.en.search_text^1"
                  ]
                }
              }
            ]
          }
        }
      ],
      "filter": [
        { "term":  { "status": 1 } },
        { "terms": { "document_id": [101, 205] } }
      ]
    }
  },
  "sort": [
    { "_score": "desc" },
    { "document_id": "asc" }
  ],
  "highlight": {
    "encoder": "html",
    "pre_tags": ["<mark>"],
    "post_tags": ["</mark>"],
    "number_of_fragments": 1,
    "fragment_size": 180,
    "order": "score",
    "fields": {
      "languages.zh.search_text": {}
    }
  }
}
```

- **`items[].content` 取值顺序**：
  1. 命中字段有 highlight 片段 → 使用该片段（`highlight["languages.zh.search_text"][0]`）；
  2. 无片段 → 使用 `_source.teaser_zh`；
  3. 该语言 teaser 为空 → 回退另一语言 teaser；
  4. 仍为空 → `""`。
- **`highlight: false`（默认）**：
  - 若取自 `highlight` 片段：先剥掉 `<mark>` / `</mark>` 标签，再对整段做一次 HTML unescape（还原 `encoder: "html"` 产生的 `&amp;` `&lt;` `&gt;` `&quot;` `&#39;`）；
  - 若回退自 `_source.teaser_*`：`_source` 中原本即为未转义纯文本，直接原样返回（**不得**对其做 unescape）。
- **`highlight: true`**：统一保证输出为**「原文已 HTML 转义 + 仅保留 `<mark>` 标签」**的安全字符串：
  - 若命中 `highlight` 片段：直接透传。OpenSearch `encoder: "html"` 已先对片段原文完成 HTML 转义再由引擎插入 `<mark>`；API 层**不得**再次转义（会把 `<mark>` 本身转义掉），也**不得**反转义（会引入 XSS）；
  - 若未命中片段而回退到 `_source.teaser_*`：因 `_source` 存的是未转义纯文本，API 层**必须先对其执行一次 `html.escape()`** 再返回，防止正文中的 `<TenantId>` 等尖括号在门户前端按 HTML 渲染时破坏 DOM 或引入 XSS。
- **`language: en-us`** 时高亮字段切换为 `languages.en.search_text`，teaser 回退同样优先 `teaser_en`，其余规则一致。
- **`language: both`** 时中英字段等权混搜，`highlight.fields` 同时声明 `languages.zh.search_text` 与 `languages.en.search_text` 并取得分更高的那一侧；teaser 回退顺序为 `teaser_zh` → `teaser_en`。
- **`fragment_size` 需与 teaser 长度对齐**：`zh` 用 `180`、`en` 用 `320`（上面的 DSL 是 zh 示例）。否则英文命中文档的片段只有 180 字符，未命中文档的 teaser 却有 320，同一字段两种长度，前端看起来会不一致。
- `items[].title` 始终从 `_source` 返回纯文本，因此 `highlight.fields` 不声明 `title` / `title_en`，省去无谓的高亮开销。
- `minimum_should_match` 经 130 篇真实样本 + 32 题中文/英文 Golden Set（`golden_v1.json`）实测校准，默认采用 **`"2<50%"`**（1–2 词短查询全匹配，3 词及以上长问句至少匹配 50%，可通过环境变量 `SEARCH_MIN_SHOULD_MATCH` 覆盖）：实测 5 类代表身份 Hit@5 全部达到 **92.3%–96.3%**（原初始值 `"70%"` 仅 81.2%–88.9%）。

---

## 5. 夜间增量同步架构：SQL Server → Git Snapshot Diff → OpenSearch

针对生产环境原始文档存储在 SQL Server `dbo.Document` 表、每晚定时增量同步的需求，采用**「确定性本地 Git 快照 + 游标式 `git diff` 增量入库」**方案。

### 5.1 为什么用本地 Git 仓库做增量检测？

1. **不依赖可能失真的 `UpdatedTime` 或软删除触发器**：即便数据库侧直接执行手工 SQL 修改正文未更新 `UpdatedTime`，或直接执行物理 `DELETE`，基于全表快照的 `git diff` 也能 100% 捕获 `A`（新增）、`M`（修改）、`D`（物理删行）。
2. **自带可审计的内容变更时光机**：在虚拟机数据盘执行 `git log -p docs/101.json`，即可秒级回溯任意一篇文档在过去每一晚的正文修改与 `Status` 启停记录。
3. **面向 V2 向量化零浪费**：未来演进到 V2 计算 Embedding 时，仅需对 `git diff` 产出的变更文档调用大模型 Embedding 接口。

---

### 5.2 Git 镜像仓目录结构与确定性序列化规范

数据盘挂载路径：`/mnt/playbook-data/doc-mirror/`

```text
/mnt/playbook-data/doc-mirror/
├── .git/                     # 本地 Git 版本库（无需推送远程，纯本地快照）
├── docs/                     # 受 Git 追踪的确定性文档快照目录（按 Document.Id 一文一档）
│   ├── 1.json
│   ├── 2.json
│   ├── 101.json
│   └── ...
└── .sync_state.json          # 【写入 .gitignore】记录已成功写入 OpenSearch 的同步游标
```

#### 单篇快照文件 `docs/{id}.json` 规范（确定性序列化防假阳性 Diff）

```json
{
  "author": "admin",
  "business_category": 0,
  "content": "原始中文正文（统一归一为 \\n 换行符）...",
  "content_en": "Original English content...",
  "created_time": "2026-09-01T10:00:00",
  "id": 101,
  "language_mode": 0,
  "slug": "renewal-guide",
  "status": 1,
  "text_format_type": 1,
  "title": "续订操作指南",
  "title_en": "Renewal Guide",
  "updated_time": "2026-09-28T10:54:58"
}
```

- **序列化铁律**（任一条不满足，Git 每晚都会产出全量伪增量，`git diff` 方案直接退化）：
  1. UTF-8 编码，`json.dumps(..., ensure_ascii=False, sort_keys=True, indent=2)`，文件末尾固定单个 `\n`；
  2. 正文中所有 `\r\n` / `\r` 归一化为 `\n`；
  3. `CreatedTime` / `UpdatedTime` 统一 `isoformat(timespec="seconds")` 后再落盘，禁止直接序列化 `datetime` 对象（不同驱动会在微秒位 `.000` 有无之间抖动）；
  4. 数据库 `NULL` 统一映射为 JSON `null`，与空串 `""` 明确区分，不混用；
  5. 字符串字段统一 `strip()` 首尾空白。
- **保留 `status == 0` 记录进 Git 仓库**：拉取 SQL Server 时查询**全表** `SELECT Id, Title, TitleEn, Slug, Content, ContentEn, TextFormatType, Author, LanguageMode, CreatedTime, UpdatedTime, Status, BusinessCategory FROM dbo.Document ORDER BY Id ASC`。这样当某篇文档被禁用（`Status: 1 -> 0`）时，Git 历史能清晰记录是「状态变为 `0` 禁用」，与「SQL 物理删行（`101.json` 文件被删）」明确区分。

---

### 5.3 游标解耦同步状态机（确保故障重试绝不漏数据）

> **核心防呆原则**：严禁直接用「工作区对比上一次 Commit」决定写库，否则一旦 `git commit` 成功但写 OpenSearch 失败，次日重试时 `diff` 为空会导致更新**永久丢失**。必须通过独立的 `.sync_state.json` 保存 **`last_synced_commit`** 游标，在 OpenSearch `_bulk` 确认成功后才推进游标！

```mermaid
sequenceDiagram
  participant Cron as Nightly Sync Job (每晚定时 / 手工触发)
  participant SQL as Azure SQL Server (只读)
  participant Git as 本地 Git 镜像仓 (/mnt/playbook-data/doc-mirror)
  participant State as .sync_state.json (游标)
  participant OS as OpenSearch (playbook-docs-write)

  Cron->>Cron: 0. 获取 .sync.lock 排他锁 (fcntl.flock 非阻塞)<br/>拿不到则记录 "already running" 并退出
  Cron->>SQL: 1. SELECT 全量 dbo.Document (只读快照)
  Cron->>Git: 2. 确定性覆写 docs/{id}.json，并删除 SQL 中已不存在的 {id}.json
  Cron->>Git: 3. git status --porcelain 检查工作区变更
  alt 工作区有新增 / 修改 / 删除
    Cron->>Git: 4. git add -A docs/ && git commit -m "snapshot: YYYY-MM-DD" (产生新 HEAD)
  end
  Cron->>State: 5. 读取 last_synced_commit 与 target_index
  alt 首次运行 / 新建空索引 / --full-reconcile 模式
    Cron->>Git: 6a. 读取当前 HEAD 下所有 docs/*.json 作为全量待处理集
  else 常规增量模式 (last_synced_commit != HEAD)
    Cron->>Git: 6b. 执行 git diff --name-status <last_synced_commit>..HEAD
  end
  Note over Cron,OS: 7. 按最新文件内容 + Status 分类构造批量操作：<br/>• 文件存在且 status == 1  ==>  清洗 HTML/表格 + 生成 teaser，构造 index (Upsert)<br/>• 文件存在且 status == 0 (禁用)  ==>  构造 delete (从 OS 下架)<br/>• 文件状态为 D (SQL 物理删除)  ==>  构造 delete (从 OS 下架)
  Cron->>OS: 8. 按 ≤500 条 / ≤10 MB 分批 POST /playbook-docs-write/_bulk?refresh=false
  Cron->>OS: 8'. 全部批次结束后 POST /playbook-docs-write/_refresh
  Note over Cron,OS: 逐条校验 items[i][op].status：<br/>• index 必须 2xx<br/>• delete 允许 200 / 404 (result=not_found)<br/>⚠️ delete 未命中会把顶层 errors 置 true，<br/>不能只看顶层 errors 就判整体失败
  alt 所有条目逐条成功
    Cron->>State: 9. 原子更新 last_synced_commit = HEAD + last_sync_at (临时文件 + rename)
  else 任一条目失败
    Cron-->>Cron: 9x. 记录失败明细并告警退出 (不更新游标！次日或下次重试自动重放差集)
  end
```

> **并发保护**：锁用 Python `fcntl.flock(fd, LOCK_EX | LOCK_NB)` 在 `.sync.lock` 上实现，不要依赖 `flock` CLI——`python:*-slim` 类基础镜像默认不带 util-linux。夜间 cron 与手工 `sync_once` 共用同一把锁，保证 git 提交与游标写入不会并发。
>
> **失败判定**：不能以 `_bulk` 顶层 `errors` 字段判断整批成败。删除不存在的文档会返回 `status: 404, result: not_found`，**同时把顶层 `errors` 置为 `true`**；若按顶层判定失败，游标永远不推进，差集每天重放且永远同步不完。必须逐条检查 `items[].<op>.status`。
>
> **分批**：现在 130 篇一次发完没有压力，但代码从一开始就按 `500` 条 / `10 MB` 一批实现——等文档涨到 1 万篇再改，成本和风险都更高。

### 5.4 `Status` 字段（`1`=正常，`0`=禁用）的全链路闭环处理

| 场景变化 | Git 快照表现 | 同步任务对 OpenSearch 的动作 | 查询期兜底行为 |
| :--- | :--- | :--- | :--- |
| 新建且已启用（`Status = 1`） | `A docs/101.json` | 清洗正文后 `_bulk index` 写入索引 | 正常可被 `allowDocumentIds` 检索命中 |
| 新建但处于禁用（`Status = 0`） | `A docs/102.json` | 不写入（或幂等 `_bulk delete`，忽略 `404`） | 索引中不存在该文档，无法搜出 |
| 正常文档被禁用（`Status: 1 -> 0`） | `M docs/101.json` | 执行 `_bulk delete` **立即从 OpenSearch 物理移除** | 即使门户缓存误传 `101`，索引已无该文档（且查询有 `status=1` 双保险） |
| 禁用文档重新启用（`Status: 0 -> 1`） | `M docs/101.json` | 清洗当前最新正文后 `_bulk index` 重新入库 | 恢复正常检索 |
| 数据库行被物理删除 | `D docs/101.json` | 执行 `_bulk delete` 从 OpenSearch 物理移除 | 彻底不可检索 |

### 5.5 每日对账与新鲜度告警

同步成功后追加两步校验，二者任一失败都只告警、不回滚已成功的写入：

1. **数量对账**：`Git 镜像仓中 status == 1 的文件数` 与 `索引 _count` 比较，不一致记 `ERROR`。这能捕获"bulk 部分失败被吞"和"删除漏执行"两类静默故障。
2. **状态对账**：对索引执行 `status != 1` 的 count 查询（当前体量下成本可忽略，不要抽样），命中则按 `_id` 强制 `delete`。用于兜住"某篇文档被禁用但当天没有进入 diff"的异常情况。

`/healthz` 暴露 `lastSyncAt` / `syncAgeSeconds` / `expectedDocCount`（见 §3.2）。超过 `26` 小时未成功同步必须触发告警——检索不会挂，但用户会持续搜到过期内容。

### 5.6 故障恢复：从 Git 镜像仓全量重建

索引可随时由 Git 镜像仓完整重建，不依赖任何索引级备份：

```bash
docker exec playbook-sync-worker python -m playbook_search.sync_once --full-reconcile
```

- `--full-reconcile` 忽略 `last_synced_commit`，以 HEAD 全量快照重建索引内容，完成后原子切换读写别名（§4.2）；
- 重建期间旧索引仍可对外查询；
- 该命令同样受 `.sync.lock` 保护，不会与夜间任务并发。

---

## 6. 部署方案：本地 Docker 与 Azure 内网 Linux VM

### 6.1 双环境配置对比

| 维度 | 本地开发环境（Local Dev） | 生产环境（Azure Production — 形态 A） |
| :--- | :--- | :--- |
| **运行载体** | 开发者本机 Docker Desktop / OrbStack | 单台内网 **Azure Linux VM**（推荐 Ubuntu 24.04 LTS，`Standard_D2s_v5` 2vCPU/8GB 或 `D4s_v5` 4vCPU/16GB） |
| **持久化存储** | Docker Named Volume | 独立挂载 **Azure Managed SSD 数据盘**（如 `64~128 GB` Premium SSD v1/Standard SSD，挂载至 `/mnt/playbook-data`，**严禁使用 SMB 协议的 Azure Files**，防止 Lucene `mmap` / POSIX 文件锁损坏） |
| **网络与端口暴露** | `127.0.0.1:8080`（Web API）、`127.0.0.1:9200`（方便本机调试查询） | **Azure VNet 内网隔离（无公网 IP）**：NSG 仅允许同事门户后端所在子网访问 VM `:8080`（Search Web API）；OpenSearch `:9200` 仅绑定 `127.0.0.1` 与容器内部网络，绝不对外暴露 |
| **同步数据源** | 本地 `data/playbook-sampledata.sql`（通过 `--source sql-dump` 驱动初始化同一套 Git 镜像仓） | 同事的 Azure SQL Server（通过只读连接串 + `--source mssql`，由宿主机 `systemd timer` 或同步容器每晚定时触发，如每日 `02:00`） |
| **OpenSearch 安全配置** | 关闭安全插件（`DISABLE_SECURITY_PLUGIN=true`），`OPENSEARCH_URL=http://opensearch:9200`，秒级拉起联调 | 开启安全插件 + 基础账号认证（`pb_reader` 只读查询 / `pb_sync_writer` 同步写入）。**REST 层为 HTTPS + 内部自签 CA**：`OPENSEARCH_URL=https://opensearch:9200`，CA 证书以只读卷挂入 `search-api` / `sync-worker`，由 `OPENSEARCH_CA_CERT` 指定。**严禁 `verify=False` 或关闭证书校验** |

> **开发/生产最大的部署陷阱**：开发关安全插件走 `http://`，生产开启后 REST 层变为 `https://` 且使用自签 CA。沿用直连会得到连接重置或证书校验失败，此时最诱人的"修复"是 `verify=False`——等于把内网 TLS 降级为明文。正确做法是把 CA 随配置卷分发，客户端显式信任。

---

### 6.2 Azure Linux VM 宿主机初始化必配项

在 Azure Linux VM 首次上线时执行一次性配置：

```bash
# 1. OpenSearch / Lucene mmap 必需的内核参数
echo "vm.max_map_count = 262144" | sudo tee /etc/sysctl.d/99-opensearch.conf
sudo sysctl --system

# 2. 格式化并挂载 Azure Managed SSD 数据盘至 /mnt/playbook-data（确保写入 /etc/fstab）
sudo mkdir -p /mnt/playbook-data/opensearch /mnt/playbook-data/doc-mirror
sudo chown -R 1000:1000 /mnt/playbook-data/opensearch
```

---

### 6.3 自定义 OpenSearch 镜像 `infra/opensearch/Dockerfile`

```dockerfile
FROM opensearchproject/opensearch:3.10.1

# 标准自建镜像默认未预装 analysis-smartcn（属官方可选插件）。
# 先探测再安装，保证在预装与未预装基底镜像上均幂等可构建。
RUN if ! /usr/share/opensearch/bin/opensearch-plugin list | grep -qx 'analysis-smartcn'; then \
      /usr/share/opensearch/bin/opensearch-plugin install --batch analysis-smartcn; \
    fi
```

> **版本与插件基线说明**：
> 1. 官方 `opensearchproject/opensearch:3.10.1`（内置 Lucene 10.6.0 + JDK 25.0.5.1）已发布，CI 首次拉取前可用 `docker manifest inspect opensearchproject/opensearch:3.10.1` 做制品库连通性校验；
> 2. 标准 Docker 发行版默认不包含 `analysis-smartcn`，需通过上述自定义 `Dockerfile` 离线固化到镜像层，禁止在容器启动脚本里运行时联网安装。

---

### 6.4 统一容器编排 `compose.yaml` 与生产 TLS 叠加配置

采用基础 `compose.yaml`（开发直接启动）+ 生产叠加文件 `compose.prod.yaml` 的标准分层，避免「开发态免证书启动」与「生产态开启 Security 插件强制校验 Transport/HTTP TLS 证书」相互冲突：

- **本地开发启动**：`docker compose --env-file .env.dev up -d`（`.env.dev` 中设 `OPENSEARCH_DISABLE_SECURITY=true`、`OPENSEARCH_URL=http://opensearch:9200`）；
- **Azure 生产启动**：`docker compose --env-file .env.prod -f compose.yaml -f compose.prod.yaml up -d`（`.env.prod` 中覆盖 `OPENSEARCH_URL=https://opensearch:9200`、`OPENSEARCH_CA_CERT=/run/secrets/os-certs/root-ca.pem`、`OPENSEARCH_VERIFY_TLS=true`）。

#### （1）基础编排 `compose.yaml`

```yaml
name: playbook-search

services:
  opensearch:
    build:
      context: ./infra/opensearch
    image: playbook-opensearch:3.10.1-zh
    container_name: playbook-opensearch
    environment:
      - cluster.name=playbook-search-cluster
      - node.name=os-node-1
      - discovery.type=single-node
      - bootstrap.memory_lock=true
      - OPENSEARCH_JAVA_OPTS=${OPENSEARCH_JAVA_OPTS:--Xms2g -Xmx2g}
      - DISABLE_INSTALL_DEMO_CONFIG=true
      - DISABLE_SECURITY_PLUGIN=${OPENSEARCH_DISABLE_SECURITY:-false}
      - OPENSEARCH_INITIAL_ADMIN_PASSWORD=${OPENSEARCH_ADMIN_PASSWORD:-}
    ulimits:
      memlock: { soft: -1, hard: -1 }
      nofile:  { soft: 65536, hard: 65536 }
    mem_limit: 4g
    volumes:
      - ${OPENSEARCH_DATA_DIR:-os_dev_data}:/usr/share/opensearch/data
    ports:
      - "127.0.0.1:9200:9200"
    networks:
      - search_internal
    healthcheck:
      test: ["CMD-SHELL", "curl -s -f http://localhost:9200 >/dev/null || test \"$$(curl -s -k -o /dev/null -w '%{http_code}' https://localhost:9200)\" = 401"]
      interval: 10s
      timeout: 5s
      retries: 20
    restart: unless-stopped

  search-api:
    build:
      context: .
      dockerfile: ./infra/api/Dockerfile
    container_name: playbook-search-api
    depends_on:
      opensearch:
        condition: service_healthy
    environment:
      - APP_ENV=${APP_ENV:-production}
      - SEARCH_API_KEY=${SEARCH_API_KEY}
      - OPENSEARCH_URL=${OPENSEARCH_URL:-http://opensearch:9200}
      - OPENSEARCH_CA_CERT=${OPENSEARCH_CA_CERT:-}
      - OPENSEARCH_VERIFY_TLS=${OPENSEARCH_VERIFY_TLS:-true}
      - OPENSEARCH_USER=${OPENSEARCH_READER_USER:-}
      - OPENSEARCH_PASSWORD=${OPENSEARCH_READER_PASSWORD:-}
      - OPENSEARCH_READ_ALIAS=playbook-docs-read
      - PORTAL_DOC_BASE_URL=${PORTAL_DOC_BASE_URL:-}
      - SYNC_STATE_PATH=/data/doc-mirror/.sync_state.json
    volumes:
      - ${DOC_MIRROR_DIR:-./.local/doc-mirror}:/data/doc-mirror:ro
      # 生产必需：挂入 OpenSearch 内部 CA，供 OPENSEARCH_CA_CERT 引用（开发态可为空目录）
      - ${OPENSEARCH_CA_DIR:-./infra/opensearch/certs}:/run/secrets/os-certs:ro
    ports:
      # 本地开发绑定 127.0.0.1:8080；Azure VM 绑定内网网卡 IP:8080 供同事 VNet 访问
      - "${API_BIND_HOST:-0.0.0.0}:8080:8080"
    networks:
      - search_internal
    restart: unless-stopped

  sync-worker:
    build:
      context: .
      dockerfile: ./infra/api/Dockerfile
    container_name: playbook-sync-worker
    depends_on:
      opensearch:
        condition: service_healthy
    command: ["python", "-m", "playbook_search.sync_daemon"]
    environment:
      - SYNC_CRON_SCHEDULE=${SYNC_CRON_SCHEDULE:-0 2 * * *}
      - SYNC_TIMEZONE=${SYNC_TIMEZONE:-Asia/Shanghai}
      - SYNC_SOURCE_MODE=${SYNC_SOURCE_MODE:-mssql}
      - MSSQL_CONN_STR=${MSSQL_CONN_STR:-}
      - LOCAL_SQL_DUMP_PATH=/app/data/playbook-sampledata.sql
      - DOC_MIRROR_DIR=/data/doc-mirror
      - SYNC_LOCK_PATH=/data/doc-mirror/.sync.lock
      - OPENSEARCH_URL=${OPENSEARCH_URL:-http://opensearch:9200}
      - OPENSEARCH_CA_CERT=${OPENSEARCH_CA_CERT:-}
      - OPENSEARCH_VERIFY_TLS=${OPENSEARCH_VERIFY_TLS:-true}
      - OPENSEARCH_USER=${OPENSEARCH_WRITER_USER:-}
      - OPENSEARCH_PASSWORD=${OPENSEARCH_WRITER_PASSWORD:-}
      - OPENSEARCH_WRITE_ALIAS=playbook-docs-write
      # 容器内没有全局 git identity，不配这几项 git commit 会直接失败
      - GIT_AUTHOR_NAME=playbook-sync
      - GIT_AUTHOR_EMAIL=playbook-sync@localhost
      - GIT_COMMITTER_NAME=playbook-sync
      - GIT_COMMITTER_EMAIL=playbook-sync@localhost
    volumes:
      - ${DOC_MIRROR_DIR:-./.local/doc-mirror}:/data/doc-mirror
      - ${OPENSEARCH_CA_DIR:-./infra/opensearch/certs}:/run/secrets/os-certs:ro
    networks:
      - search_internal
    restart: unless-stopped

networks:
  search_internal:
    driver: bridge

volumes:
  os_dev_data:
```

#### （2）生产 TLS 叠加文件 `compose.prod.yaml`（开启 Security 插件必配）

当 `DISABLE_INSTALL_DEMO_CONFIG=true` 且开启安全插件（`DISABLE_SECURITY_PLUGIN=false`）时，OpenSearch 强制要求显式挂载节点 Transport 与 HTTP TLS 证书，否则进程无法启动：

```yaml
services:
  opensearch:
    environment:
      - plugins.security.ssl.http.enabled=true
      - plugins.security.ssl.http.pemcert_filepath=certs/node.pem
      - plugins.security.ssl.http.pemkey_filepath=certs/node-key.pem
      - plugins.security.ssl.http.pemtrustedcas_filepath=certs/root-ca.pem
      - plugins.security.ssl.transport.pemcert_filepath=certs/node.pem
      - plugins.security.ssl.transport.pemkey_filepath=certs/node-key.pem
      - plugins.security.ssl.transport.pemtrustedcas_filepath=certs/root-ca.pem
      - plugins.security.authcz.admin_dn=["CN=admin,O=Playbook"]
      - plugins.security.nodes_dn=["CN=os-node-1,O=Playbook"]
    volumes:
      - ${OPENSEARCH_CA_DIR:-/mnt/playbook-data/certs}:/usr/share/opensearch/config/certs:ro
```

> **手工触发同步命令**：在紧急发布重要文档、无需等到凌晨定时任务时，运维可在 Azure VM 上随时触发一次增量 Git-Diff 同步：  
> `docker exec playbook-sync-worker python -m playbook_search.sync_once`
>
> 该命令与夜间任务共用 `.sync.lock`：若已有同步在跑，它会立即退出并打印 `sync already running`，不会并发写 Git 仓或推进游标。

---

## 7. 面向 V2（向量切片 + 混合检索 + AI 问答）的平滑演进

当前极简 V1 架构为后续 V2 升级预留了无缝扩展点，无需推翻任何既有接口：

1. **权限过滤零改造复用于 Chunk 向量索引**：
   - V2 新增 `playbook-chunks-v1` 向量索引时，每个切片（Chunk）天然携带父文档 `document_id` 与 `status: 1`。
   - 利用 OpenSearch 3.10 原生 **Hybrid Search Fusion Mode**，在 BM25 分支与 `knn` 向量分支同时注入 `{"terms": {"document_id": allowDocumentIds}}` Pre-filter，无需维护任何额外 ACL。
2. **Git-Diff 同步天然赋能增量 Embedding**：
   - 夜间 `Sync Worker` 通过 `git diff <last_synced_commit>..HEAD` 仅挑出当天真正发生文本变更的文档重新切 Chunk 并调用 Azure OpenAI Embedding API，未变更文档零 Token 消耗。
3. **AI 问答接口沿用同一内网通道**：
   - V2 在 Search Web API 新增 `POST /api/v1/ask` 接口，门户后端同样传入 `allowDocumentIds` + `question` + `language` 即可获得严格受权限约束的 RAG 回答与引用出处（`citations`）。

---

## 8. 下一步开发拆分与上下游联调确认清单（Checklist）

### 8.1 我方 MVP 落地开发任务清单

1. **环境与索引初始化模块**：
   - 编写 OpenSearch `3.10.1` 镜像（先确认 tag 与 `analysis-smartcn` 是否内置，见 §6.3）、`playbook-docs-v1` 索引定义；
   - **读/写别名必须显式创建**（随 `aliases` 块声明或事后调 `_aliases`），初始化脚本要对别名就绪做一次断言。
2. **Git-Diff 增量同步模块（双源适配）**：
   - 实现 `SqlDumpSource`（本地开发读 `playbook-sampledata.sql`）与 `MssqlSource`（生产只读连接 SQL Server `dbo.Document`）；
   - 实现确定性 `docs/{id}.json` 落盘（换行符 / 时间格式 / NULL / 空白五项归一）、Git 自动提交、`last_synced_commit..HEAD` 差异提取、`Status`（`1` 入库 / `0` 删除）映射、复用 `documents.py` HTML/表格清洗、生成 `teaser_zh` / `teaser_en`；
   - 同步任务必须包含：`fcntl.flock` 排他锁、分批 `_bulk`、**逐条 status 校验**、成功后原子推进游标、失败不推进游标；
   - 同步成功后执行 §5.5 的数量对账与状态对账。
3. **Search Web API 服务**：
   - 实现 `POST /api/v1/search`：`X-Api-Key` 校验、`allowDocumentIds` **fail-closed 校验 + 空数组短路**、多语言 `zh-cn`/`en-us` 检索与回退、`minimum_should_match`、teaser 兜底、精确分页 `total`、`timed_out` → `504`；
   - 实现 §3.3 错误响应契约与 `requestId` 贯穿；
   - 实现 `GET /healthz` 的 `ok` / `stale` / `degraded` 三态。
4. **端到端回归测试**：
   - 基于本地 130 篇样本验证检索相关性（中英双语 + 中文 Golden Set 定 `minimum_should_match`）；
   - 覆盖 `allowDocumentIds` 缺失 / `null` / 非数组 / 空数组四条分支；
   - 覆盖 `Status=0` 禁用下架、Git 增量修改/删除、`_bulk` 部分失败后游标不推进且次日重放成功。

### 8.2 与上游同事最后对齐的 4 个小项

- [ ] **1. Azure 网络连通性**：确认生产环境 Search Linux VM 所在的 Azure VNet/Subnet：
  - 入向：允许同事门户后端访问 Search VM 的 `TCP 8080`；
  - 出向：允许 Search VM（Nightly Sync）访问 SQL Server `TCP 1433`（并提供仅拥有 `dbo.Document` 表 `SELECT` 权限的只读数据库账号）。
- [ ] **2. 同步时间窗口**：确认每晚定时同步的具体执行时刻（如北京时间凌晨 `02:00`），以及若有紧急文档上线是否需要门户调一个内部触发接口（如 `POST /api/v1/admin/trigger-sync`）或在 VM 手工触发。
- [ ] **3. JSON 字段细节**：确认返回字段 `"TextFormatType"` 保持首字母大写（其余字段 camelCase），以及默认 `content` 返回纯文本摘要（不带 `<mark>` 标签）是否符合其前端渲染预期。
- [ ] **4. 英文空值兜底约定**：当传入 `"language": "en-us"` 但某篇命中文档在库里的 `TitleEn` 为 `NULL` 时，返回中文 `Title` 兜底是否符合门户展示习惯。

---

## 9. 决策记录：本方案取代的既有约束

`playbook-mvp/AGENTS.md` 与前期 S3/S4 验收项中包含以下约束。本方案基于"**门户后端完成授权、搜索服务只做 ID 过滤**"的信任边界显式取代其中的一部分。后续维护者应按本节理解，而不是按旧约束判断"实现缺失"：

| 既有约束 | 本方案的处理 | 理由 |
| :--- | :--- | :--- |
| 所有用户查询绑定对应 ES 身份 | 搜索服务使用单一受限服务账号 | 浏览器不再直连检索层，身份由门户后端持有 |
| DLS 必须包含完整访问条件 | 由 `terms(allowDocumentIds)` + `term(status=1)` 承担 | 同上，信任边界前移到内网 API |
| 禁止服务端读取全量后在应用层过滤 | 授权集合由上游服务端计算，过滤条件下推到引擎 | 不存在"先读全量再裁剪"的路径 |
| `Status=1` 不得等同于已发布 | 保持不变：`Status` 只决定"是否可检索" | 发布状态仍由上游业务判定 |

**残余风险（已知并接受）**：`X-Api-Key` 一旦泄露，等价于可读取全库任意文档——调用方可以自行构造 `allowDocumentIds`，服务端不校验"你应不应该拥有这些 ID"。缓解措施：NSG 仅放行门户后端所在子网、Key 为长随机值并定期轮换、生产强制 TLS。该风险应作为架构评审的输入，而不是默认它不存在。

**对既有验收台账的影响**：S3/S4 中与 DLS、逐用户 ES 身份相关的验收项，对本服务不再适用；相应条目应在 `VALIDATION_STATUS.md` 中标注为"被 §9 取代"，而不是留作未通过项。
