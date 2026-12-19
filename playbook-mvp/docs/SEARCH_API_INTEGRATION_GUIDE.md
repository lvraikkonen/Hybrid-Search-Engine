# Playbook Search Web API 上游联调对接文档（V1）

> **适用对象**：Playbook 门户后端（C# / .NET）开发与测试同学  
> **调用拓扑**：`浏览器 → 门户后端（计算 allowDocumentIds） → 内网调用 Search Web API → OpenSearch 3.10.1`  
> **服务框架**：FastAPI + Uvicorn（内置标准 OpenAPI 3.1 规范）  
> **在线交互文档**：开发/内网环境可访问 `GET /docs`（Swagger UI）与 `GET /openapi.json`（生产环境默认关闭，可通过环境变量 `API_DOCS_ENABLED=true` 在内网按需开启）

---

## 1. 服务地址与接口总览

| 环境 | Base URL | 说明 |
| :--- | :--- | :--- |
| 本地联调 | `http://127.0.0.1:18081` | 本地 Docker OpenSearch + Search Web API |
| 生产 / 测试内网 | `http://<search-vm-private-ip>:8080` | 仅对 Azure VNet 门户后端子网放行（NSG 隔离） |

当前提供以下 2 个接口：

| 方法与路径 | 鉴权要求 | 用途 |
| :--- | :---: | :--- |
| `POST /api/v1/search` | **必填 `X-Api-Key`** | 权限感知的多语言全文检索 |
| `GET /healthz` | 无需鉴权 | 探活、索引别名就绪与同步新鲜度检查 |

---

## 2. 通用请求头（Headers）

| Header | 必填 | 示例值 | 说明 |
| :--- | :---: | :--- | :--- |
| `Content-Type` | 是（POST） | `application/json; charset=utf-8` | 必须为合法 UTF-8 JSON，包体上限 **1 MB** |
| `X-Api-Key` | 是（`/api/v1/search`） | `<shared-internal-api-key>` | 内网服务间共享密钥；支持逗号分隔多 Key 平滑轮换；缺失或错误返回 `401` |
| `X-Request-Id` | 否 | `trace_20261219_001` | 可选链路追踪 ID（匹配 `^[A-Za-z0-9._-]{1,64}$`）；未传或格式非法时服务端自动生成 `req_<12位十六进制>` 并同时回显在响应头 `X-Request-Id` 与响应体 `requestId` |

---

## 3. 核心检索接口：`POST /api/v1/search`

### 3.1 请求体 Schema（严格 Fail-Closed 校验）

> **重要安全约定**：本接口不接受任何隐式类型转换（如把字符串 `"0"` 当作整数 `0`，或把 `1` 当作 `true`），也不存在任何“缺失 `allowDocumentIds` 时放宽权限”的默认行为。任何非法类型或缺失必填项一律返回 `400 invalid_request`；请求体中的未定义额外字段会被忽略以保持向前兼容。

```json
{
  "allowDocumentIds": [25, 42, 47, 99],
  "keyword": "预留实例",
  "language": "zh-cn",
  "page": 1,
  "pageSize": 10,
  "businessCategory": null,
  "highlight": false
}
```

| 字段名 | JSON 类型 | 必填 | 默认值 | 校验与业务语义 |
| :--- | :--- | :---: | :--- | :--- |
| `allowDocumentIds` | `integer[]` | **是** | 无 | 当前登录用户允许访问的 `dbo.Document.Id` 正整数列表（上限 `65536` 个）。<ul><li>缺失 / `null` / 非数组 / 含 `<= 0` 或非整数 / 长度超限 → **`400`**；</li><li>服务端自动去重并升序排列后下推至 OpenSearch `terms` 过滤（同时强制叠加 `status == 1`）；</li><li>**显式传 `[]`**（且其余参数全部校验通过）→ 直接内存短路返回 **`200`** + `total: 0, items: []`（零引擎查询开销）。</li></ul> |
| `keyword` | `string` | **是** | 无 | 检索关键词。去首尾空白后长度须在 `1 ~ 500` 字符之间；全空白、非字符串或含非法 Unicode 代理项 → **`400`**。 |
| `language` | `string` | 否 | `"zh-cn"` | 大小写不敏感，仅允许 5 个枚举值（其他值或 `null` → **`400`**）：<ul><li>`"zh-cn"` / `"zh"`：主搜中文字段（`title^3`, `headings^2`, `search_text^1`），并以 `0.6` 衰减兜底英文字段（便于中文界面搜英文术语/缩写）；</li><li>`"en-us"` / `"en"`：仅搜英文字段（不误召回纯中文文档）；返回英文标题（`TitleEn` 为空时回退中文 `Title`）；</li><li>`"both"`：中英等权 `dis_max` 混搜。</li></ul> |
| `page` | `integer` | 否 | `1` | 1-based 页码（`>= 1`），且满足 `(page - 1) * pageSize + pageSize <= 10000`。 |
| `pageSize` | `integer` | 否 | `10` | 每页条数，取值范围 `1 ~ 50`。 |
| `businessCategory` | `integer \| null` | 否 | `null` | 可选业务线过滤：`0` = NCE（21VCA-E），`1` = OSPA，`null` 或不传 = 不限。**严禁传字符串 `"0"` 或布尔值**（返回 `400`）。 |
| `highlight` | `boolean` | 否 | `false` | 仅控制 `items[].content` 摘要格式（`items[].title` 始终为纯文本）：<ul><li>`false`（默认）：返回清洗后的纯文本摘要（方便门户前端自渲染）；</li><li>`true`：引擎命中片段由 OpenSearch `encoder: "html"` 转义并包裹 `<mark>...</mark>` 后透传，正文未命中回退 `teaser` 时由应用层做 `html.escape` 转义，两条路径均保证 XSS 安全。</li></ul> |

### 3.2 成功响应（`200 OK`）

```json
{
  "requestId": "req_a1b2c3d4e5f6",
  "items": [
    {
      "id": 47,
      "title": "设置RI的续订",
      "content": "若要续订预留，必须满足以下条件：你必须是现有预留的所有者……",
      "businessCategory": 0,
      "TextFormatType": 1,
      "slug": "set-up-ri-renewal",
      "url": "https://example.com/documents/set-up-ri-renewal"
    }
  ],
  "total": 2,
  "page": 1,
  "pageSize": 10
}
```

| 响应字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `requestId` | `string` | 本次请求的唯一追踪 ID，与响应头 `X-Request-Id` 及服务端日志一致 |
| `items[].id` | `integer` | 对应 `dbo.Document.Id` |
| `items[].title` | `string` | **始终为纯文本**（不受 `highlight` 影响）；`en-us` 下 `TitleEn` 为空时回退中文 `Title` |
| `items[].content` | `string` | 清洗剥离 Markdown/HTML/SVG 后的摘要（中文约 `180` 字，英文约 `320` 字符）。正文命中取最高分片段，未命中则回退入库预生成的纯文本 `teaser`；当 `highlight=true` 时所有非 `<mark>` 文本均已 HTML 转义，可直接安全渲染 |
| `items[].businessCategory` | `integer` | `0` = NCE（21VCA-E），`1` = OSPA |
| `items[].TextFormatType` | `integer` | 对应 `dbo.Document.TextFormatType`（**刻意保留首字母大写**以对齐上游 C# DTO） |
| `items[].slug` | `string` | 对应 `dbo.Document.Slug` |
| `items[].url` | `string` | 若配置了 `PORTAL_DOC_BASE_URL` 则返回 `{BASE_URL}/{slug}`，否则返回 `/documents/{slug}`（上游也可直接基于 `slug` 自行拼接） |
| `total` | `integer` | 满足权限过滤（`allowDocumentIds` + `status == 1`）与关键词匹配的精确总条数（`track_total_hits: true`） |
| `page` / `pageSize` | `integer` | 回显当前请求的分页参数 |

---

## 4. 健康检查接口：`GET /healthz`

无需 `X-Api-Key`，供网关健康探针与运维告警使用。返回三态结果：

| HTTP 状态码 | `status` 值 | 含义 | 上游 / 运维动作建议 |
| :---: | :---: | :--- | :--- |
| `200` | `"ok"` | OpenSearch 可达、读别名就绪、同步延迟 `<= 26h`、文档总数与 Git 快照一致 | 正常放行流量 |
| `200` | `"stale"` | 检索服务仍可用，但上次同步超 `26h` 或索引文档数与快照不一致 | **保持流量不摘除**，触发同步运维告警 |
| `503` | `"degraded"` | OpenSearch 不可达 / 集群 `red` / 读别名缺失 | 检索不可用，告警并视策略降级提示 |

响应示例：

```json
{
  "status": "ok",
  "opensearch": "green",
  "readAliasReady": true,
  "syncedCommit": "986d64a4ed92883ce70a1b92a0fd7aed38493b32",
  "lastSyncAt": "2026-12-19T02:01:12+08:00",
  "syncAgeSeconds": 3420,
  "indexedDocCount": 130,
  "expectedDocCount": 130
}
```

---

## 5. 统一错误契约与上游重试规范

所有非 `200` 错误均返回统一 JSON 结构（且必带 `requestId`）：

```json
{
  "requestId": "req_a1b2c3d4e5f6",
  "error": {
    "code": "invalid_request",
    "message": "allowDocumentIds is required and must be an array of positive integers"
  }
}
```

| HTTP | `error.code` | 触发场景 | 上游建议处理策略 |
| :---: | :--- | :--- | :--- |
| `400` | `invalid_request` | JSON 解析失败、缺 `allowDocumentIds` / `keyword`、字段类型不符、枚举越界、深分页超 `10000` | **不重试**；记录 `requestId` 排查门户传参 |
| `401` | `invalid_api_key` | `X-Api-Key` 缺失或不匹配 | **不重试**；核对环境密钥配置 |
| `404` | `not_found` | 请求路径不存在 | **不重试** |
| `405` | `method_not_allowed` | 对 `/api/v1/search` 使用了 `GET` 等非 `POST` 方法 | **不重试** |
| `413` | `payload_too_large` | 请求体超过 `1 MB` | **不重试** |
| `500` | `internal_error` | 服务内部未预期异常（不暴露堆栈） | 记录 `requestId` 并联系搜索服务侧排查 |
| `503` | `upstream_unavailable` | OpenSearch 不可达、集群 `red`、读别名缺失或分片失败 | 最多重试 **1 次**（间隔 `150ms`），仍失败则展示友好降级提示 |
| `504` | `search_timeout` | OpenSearch 查询超 `3s` 返回 `timed_out: true` 或网络超时（**绝不静默返回残缺结果**） | 建议直接提示“搜索超时请稍后重试”，避免放大慢查询 |

> 说明：方案 §3.3 预留的 `429 rate_limited` 在当前 V1 版本中尚未启用限流中间件，故不在当前实际触发状态码之列。

**超时建议**：Search API 内部对 OpenSearch 设定查询超时 `3s`、HTTP 客户端超时 `5s`；建议门户后端 `HttpClient.Timeout` 设为 **`6s`**。

---

## 6. C# / .NET 8 对接参考代码

### 6.1 DTO 定义

```csharp
using System.Text.Json.Serialization;

public sealed record PlaybookSearchRequest
{
    [JsonPropertyName("allowDocumentIds")]
    public required IReadOnlyList<int> AllowDocumentIds { get; init; }

    [JsonPropertyName("keyword")]
    public required string Keyword { get; init; }

    [JsonPropertyName("language")]
    public string Language { get; init; } = "zh-cn";

    [JsonPropertyName("page")]
    public int Page { get; init; } = 1;

    [JsonPropertyName("pageSize")]
    public int PageSize { get; init; } = 10;

    [JsonPropertyName("businessCategory")]
    public int? BusinessCategory { get; init; }

    [JsonPropertyName("highlight")]
    public bool Highlight { get; init; } = false;
}

public sealed record PlaybookSearchResponse
{
    [JsonPropertyName("requestId")]
    public string RequestId { get; init; } = string.Empty;

    [JsonPropertyName("items")]
    public IReadOnlyList<PlaybookSearchItem> Items { get; init; } = Array.Empty<PlaybookSearchItem>();

    [JsonPropertyName("total")]
    public int Total { get; init; }

    [JsonPropertyName("page")]
    public int Page { get; init; }

    [JsonPropertyName("pageSize")]
    public int PageSize { get; init; }
}

public sealed record PlaybookSearchItem
{
    [JsonPropertyName("id")]
    public int Id { get; init; }

    [JsonPropertyName("title")]
    public string Title { get; init; } = string.Empty;

    [JsonPropertyName("content")]
    public string Content { get; init; } = string.Empty;

    [JsonPropertyName("businessCategory")]
    public int BusinessCategory { get; init; }

    // 注意：保留首字母大写以对齐 dbo.Document.TextFormatType
    [JsonPropertyName("TextFormatType")]
    public int TextFormatType { get; init; }

    [JsonPropertyName("slug")]
    public string Slug { get; init; } = string.Empty;

    [JsonPropertyName("url")]
    public string Url { get; init; } = string.Empty;
}

public sealed record PlaybookErrorResponse(
    [property: JsonPropertyName("requestId")] string RequestId,
    [property: JsonPropertyName("error")] PlaybookErrorDetail Error
);

public sealed record PlaybookErrorDetail(
    [property: JsonPropertyName("code")] string Code,
    [property: JsonPropertyName("message")] string Message
);
```

### 6.2 `HttpClient` 调用示例

```csharp
using System.Net.Http.Json;
using System.Text.Json;

public sealed class PlaybookSearchClient(HttpClient httpClient, string apiKey)
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    public async Task<PlaybookSearchResponse> SearchAsync(
        PlaybookSearchRequest request,
        string? traceId = null,
        CancellationToken ct = default)
    {
        using var message = new HttpRequestMessage(HttpMethod.Post, "/api/v1/search")
        {
            Content = JsonContent.Create(request)
        };
        message.Headers.Add("X-Api-Key", apiKey);
        if (!string.IsNullOrWhiteSpace(traceId))
        {
            message.Headers.Add("X-Request-Id", traceId);
        }

        using var response = await httpClient.SendAsync(message, ct);
        if (response.IsSuccessStatusCode)
        {
            return (await response.Content.ReadFromJsonAsync<PlaybookSearchResponse>(JsonOptions, ct))!;
        }

        var errorBody = await response.Content.ReadFromJsonAsync<PlaybookErrorResponse>(JsonOptions, ct);
        throw new InvalidOperationException(
            $"Playbook Search API failed ({(int)response.StatusCode} {errorBody?.Error.Code}): " +
            $"{errorBody?.Error.Message} [requestId={errorBody?.RequestId}]");
    }
}
```

---

## 7. 联调自检命令清单（`curl | jq`）

```bash
BASE_URL="http://127.0.0.1:18081"
API_KEY="dev-local-playbook-search-key"

# 1. 健康检查（预期 200 ok）
curl -s "$BASE_URL/healthz" | jq

# 2. 中文检索 + 同义词扩展（RI <-> 预留实例，默认纯文本摘要）
curl -s -X POST "$BASE_URL/api/v1/search" \
  -H 'Content-Type: application/json' \
  -H "X-Api-Key: $API_KEY" \
  -H 'X-Request-Id: smoke-zh-01' \
  -d '{"allowDocumentIds":[25,42,47,99],"keyword":"预留实例","language":"zh-cn","page":1,"pageSize":10}' | jq

# 3. 英文检索 + 业务过滤 + <mark> 安全高亮
curl -s -X POST "$BASE_URL/api/v1/search" \
  -H 'Content-Type: application/json' \
  -H "X-Api-Key: $API_KEY" \
  -d '{"allowDocumentIds":[25,42,47,99],"keyword":"renewal","language":"en-us","businessCategory":0,"highlight":true}' | jq

# 4. 空权限短路（预期 200, total=0, items=[]）
curl -s -X POST "$BASE_URL/api/v1/search" \
  -H 'Content-Type: application/json' \
  -H "X-Api-Key: $API_KEY" \
  -d '{"allowDocumentIds":[],"keyword":"续订"}' | jq

# 5. Fail-Closed 校验（缺 allowDocumentIds -> 预期 400 invalid_request）
curl -s -X POST "$BASE_URL/api/v1/search" \
  -H 'Content-Type: application/json' \
  -H "X-Api-Key: $API_KEY" \
  -d '{"keyword":"续订"}' | jq
```
