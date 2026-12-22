# Playbook MVP 开发约束

本文件作用于 `playbook-mvp/`。当前有效架构、接口契约与信任边界以 [OPENSEARCH_3_10_MVP_PROPOSAL.md](docs/OPENSEARCH_3_10_MVP_PROPOSAL.md)（重点 §2、§3、§5、§9）为准。`CONTRACTS.md`、`VALIDATION_STATUS.md` 中的 S0–S6 记录及 `reports/S0_*`–`S6_*` 是**已退役**的旧 Elasticsearch 9.5.4 + 逐用户 DLS + `api.py` 实现的历史证据，保留但不再作为当前实现的约束或验收依据。用户明确的新指令优先。

## 执行范围

- 一次只执行用户指定的一个阶段。完成后更新验证台账并停止，不自动进入下一阶段。
- 开始前说明计划修改的文件；结束时记录实际修改、实际命令与测试、已满足退出条件、未验证项、下一阶段入口。
- 不改造 ACN、`functional-demo/` 或仓库其他模块，不重做门户 UI。
- 使用 uv 管理 Python。本目录 `.python-version` 固定解释器；命令通过 `uv run python ...` 执行，子进程沿用 `sys.executable`。不向系统 Python 安装包。
- S0 检查只依赖标准库；已有依赖能解决就复用。新增依赖只在实际需要的阶段通过 uv 管理。
- 仓库根有 `.codegraph/` 时，理解或定位代码先用 CodeGraph；无索引不自行创建。未覆盖的文档、配置或代码再直接读取。

## 来源与身份

- 静态离线 `data/` 目录与 `sql-dump` 同步模式已于 2026-12-22 按用户指示移除；当前统一以真实 SQL Server（`dbo.Document`，只读连接）作为唯一同步源。
- 业务身份测试夹具位于 `fixtures/mock_users.json` 与 `fixtures/expected_access.json`（仅用于离线权限测试与本地演示门户，不得作为线上查询实现）。
- 每个有效身份恰好一个角色：MSFT=1、Partner=2、21V=3。空角色、混合角色、重复角色全部拒绝，不合并或去重后放行。
- 本地业务编号 NCE=0、OSPA=1。MSFT/21V 默认双业务，仍受菜单授权限制；Partner 必须显式拥有一种或两种业务权限。
- 原始业务列表和有效业务列表分别保留，不能直接使用外部系统的反向业务编号。
- 禁止补造 ACL、按标题匹配授权、推断父级继承，或把多菜单默认合并。歧义、缺失、未知状态按契约隔离或拒绝。
- 三个角色当前菜单同权是源数据事实，不制造用户级差异。角色专属反例只能放在独立合成测试中。
- `expected_access.json`、`authorization_cases.jsonl` 是独立权限 oracle，不能作为查询实现、知识正文或前端载荷。禁止为了获得 PASS 修改预期。
- 不沿用旧 Excel 的 42/88 ACL 数量、Document 146 的旧映射或 v1 混合角色身份。

## 授权与开放（OpenSearch 3.10.1 内网 S2S）

- 当前信任边界见方案 §2、§9：**浏览器 → 同事门户后端（在可信服务端计算当前用户的 `allowDocumentIds[]`）→ Azure VNet 内网 `POST /api/v1/search` → OpenSearch**。搜索服务仅对门户后端开放，不直接暴露给浏览器。
- Search Web API 是唯一授权闸门：`allowDocumentIds` 缺失、`null`、非数组、含非正整数或超长一律返回 `400 invalid_request`，**绝不退化为"不过滤"**；显式空数组只能在全部入参 Schema 校验通过后短路返回 `200 + total: 0`。
- 查询引擎侧必须同时执行 `terms(document_id, allowDocumentIds)` 与 `term(status, 1)` 过滤。`Status=1` 只决定"是否可检索"，不等于已发布，禁止把 `Status=1` 改写为已发布或据此宣称正式发布。
- 旧方案的逐用户 ES 身份、DLS、`publication_state`/`lab_release`、会话/角色菜单等 S0–S6 约束随旧实现退役，不再适用于本服务（方案 §9 决策记录）。搜索服务只使用单一受限服务账号。
- **残余风险（已知并接受）**：`X-Api-Key` 一旦泄露，调用方可以自行构造任意 `allowDocumentIds` 读取全库任意文档，等价于全库读权限；服务端不校验调用方"应不应该拥有这些 ID"。必须通过 Azure NSG 仅放行门户后端子网、长随机 Key 定期轮换、生产强制 TLS 与密钥不入 Git 缓解，并作为架构评审的输入；不能把它描述为逐用户授权。
- 管理员/高权限账号仅用于索引初始化与维护。禁止管理员代替业务请求读取文档，禁止在应用或浏览器层做全量读取后再过滤。
- 凭据不入 Git、不打印、不下发前端；不自动销毁 Docker 数据卷；禁止关闭认证、TLS 校验或静默降级。生产 OpenSearch 必须启用 Security 插件并信任自签 CA，禁止 `verify=False`。

## API、页面与验收

- 当前 Search Web API 对外仅提供 `POST /api/v1/search` 与 `GET /healthz`（见方案 §3）。检索授权由 `allowDocumentIds` + `status=1` 在引擎侧完成；旧门户的菜单、详情、原文、下载路由随旧实现退役，不适用于当前服务。
- 在线版只服务专用静态目录。禁止公开 SQL、ZIP、原文目录、fixture、日志、旧全量 HTML 或预渲染全量正文。本地开发演示门户（`tools/local_portal.py`、`tools/portal_ui/`）仅限本机回环与开发演示，不得进入生产镜像，也不得把权限 oracle 当作正式查询实现。
- 禁止全量前端搜索回退。OpenSearch 故障显示错误，不放宽权限补足 Top K，不把超时或部分结果当作正常结果返回。
- 旧 S3/S4 的逐用户 ES 身份与 DLS 验收不适用于当前服务；验收以方案 §8 清单、真实 OpenSearch 3.10.1 索引/同步/API 测试与新的 Golden Set 评测为准。离线 PASS、历史报告或静态配置检查不能代替真实服务验收。
- ASK AI 首版是 BM25 文档检索与原文摘录，不实现 LLM 回答、向量、混合检索、Agent 或多轮上下文。
- 权限 oracle 与相关性 Golden Set 分开。`evaluation/golden_v1.json` 已由用户确认并冻结；不得为通过验收修改标注或 90% 目标，未来扩充使用新的审核版本。未审核的候选问题只用于开发，不宣称搜索质量达标；没有运行的项目明确记为未验证。
- 同步必须先审核完整快照差异，显式批准开放和删除；失败保持门禁，按原计划重试。首次全量落库后，日常 Git-Diff 增量同步只对新增、修改、禁用（`Status=0`）文档执行索引写入或删除，未变更文档不重索引；**物理删除或异常大规模下架必须显式批准**，源端空快照/骤降不得自动清空索引。Mapping、分词器、同义词升级使用蓝绿重建并原子切换读写别名，禁止通过增量路径静默改变 mapping。正文回滚保留最新 ACL、用户授权、撤回及删除，禁止旧索引/文件旁路和旧初始化命令恢复权限。
