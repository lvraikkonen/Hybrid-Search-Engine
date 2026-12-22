# Playbook Search MVP（OpenSearch 3.10.1）

Playbook 知识库内网检索服务：基于 **OpenSearch `3.10.1` + `analysis-smartcn`**，采用**门户后端内网 S2S 调用（`allowDocumentIds[]` + `Status == 1` 双重过滤）**与**夜间 SQL Server → Git Snapshot Diff → OpenSearch 增量同步**架构。

完整架构设计与接口契约见 [OPENSEARCH_3_10_MVP_PROPOSAL.md](docs/OPENSEARCH_3_10_MVP_PROPOSAL.md)；面向门户后端开发的精简接口手册见 [SEARCH_API_INTEGRATION_GUIDE.md](docs/SEARCH_API_INTEGRATION_GUIDE.md)；Azure Ubuntu 虚拟机 UAT/生产部署手册见 [AZURE_UBUNTU_DEPLOYMENT.md](docs/AZURE_UBUNTU_DEPLOYMENT.md)。

## 运行要求

- macOS、Linux 或 Windows（同步排他锁在 POSIX 使用 `fcntl.flock`，在 Windows 使用 `msvcrt.locking`）
- `uv` + `.python-version` 固定的 Python 3.12（依赖由 `pyproject.toml` / `uv.lock` 管理）
- Docker 与 Docker Compose v2
- `git`（用于本地确定性文档镜像仓与增量 Diff）

## 本地开发快速启动（在 `playbook-mvp/` 下执行）

### 1. 配置本地环境变量并启动 OpenSearch 3.10.1

```bash
cd playbook-mvp
cp -n .env.dev.example .env.dev
uv sync --locked

# 构建含 analysis-smartcn 插件的镜像并启动容器
docker compose --env-file .env.dev build opensearch
docker compose --env-file .env.dev up -d --wait --wait-timeout 180 opensearch

# 幂等初始化 playbook-docs-v1 索引及 playbook-docs-read/write 别名并运行自检
uv run python -B tools/os_local.py check
```

默认本地开发配置（`.env.dev`）将 OpenSearch 映射至 `127.0.0.1:29200`（容器内网仍为 `http://opensearch:9200`），关闭安全插件便于本机秒级联调。

### 2. 配置 SQL Server 并执行 Git-Diff 增量同步

在 `.env.dev` 中填入 SQL Server 只读连接配置（`MSSQL_CONN_STR` 或 `MSSQL_SERVER` / `MSSQL_DATABASE` / `MSSQL_USER` / `MSSQL_PASSWORD`，驱动默认使用微软官方 `mssql-python`，内置 ODBC 18 无需系统级安装），先执行只读探查，再同步初始化 OpenSearch：

```bash
# 离线校验连接配置（密码自动脱敏）
uv run python -B -m playbook_search.mssql_probe --config-only

# 实时只读探查：测连接、校验 dbo.Document 13 列 Schema、全表清洗干跑 + 临时目录两轮 Git 幂等性校验
uv run python -B -m playbook_search.mssql_probe --check-idempotent

# 单次增量同步（首次自动初始化索引并 bootstrap 全量灌库，再次执行零写入 noop）
uv run python -B -m playbook_search.sync_once

# 蓝绿全量重建索引并原子切换读写别名（修改 mapping/分词器/同义词后使用）
uv run python -B -m playbook_search.sync_once --full-reconcile

# 同步安全阀（默认拦截空快照、>20% 且 >=3 篇活跃骤降、及未批准物理删除，退出码 2）
# 人工核对源库差异确认无误后，可按提示显式加批准参数放行：
uv run python -B -m playbook_search.sync_once --approve-deletes
uv run python -B -m playbook_search.sync_once --approve-mass-delete
```

同步镜像仓与游标状态保存在 `.local/doc-mirror/`（含 `docs/{id}.json`、`.sync_state.json` 与 `.sync.lock`）。

### 3. 启动 FastAPI Search Web API 并联调

```bash
# 默认监听 http://127.0.0.1:18081（FastAPI + Uvicorn，读取 .env.dev）
# 开发环境自动开启 Swagger UI：http://127.0.0.1:18081/docs 与 /openapi.json
uv run python -B -m playbook_search.server
```

接口验证示例：

```bash
# 健康检查（无需 X-Api-Key，返回 ok / stale / degraded 三态）
curl -s http://127.0.0.1:18081/healthz | python3 -m json.tool

# 检索请求（POST /api/v1/search）
curl -s -X POST http://127.0.0.1:18081/api/v1/search \
  -H 'Content-Type: application/json' \
  -H 'X-Api-Key: dev-local-playbook-search-key' \
  -d '{
    "allowDocumentIds": [25, 47, 99],
    "keyword": "续订",
    "language": "zh-cn",
    "page": 1,
    "pageSize": 10
  }' | python3 -m json.tool --no-ensure-ascii
```

### 4. 启动本地搜索测试门户（仿测试系统 Playbook 风格，开发与演示用）

```bash
# 一键启动本地搜索测试门户（默认 http://127.0.0.1:18088）
# 若 18081 的 Search Web API 尚未单独启动，门户会自动在内嵌线程拉起它并走真实 S2S 链路
uv run python -B tools/local_portal.py
```

浏览器打开 `http://127.0.0.1:18088` 即可进行交互式检索测试与演示：
- 页面视觉对齐 `learn-test.21vbluecloud.com`（44px 半透明固定顶栏 + 顶栏展开搜索、冰蓝色等距横幅、`用户指导手册` 21VCA-E / OSPA 双卡片、Ant Design 搜索页 `全部 / 21VCA-E / OSPA` 标签与 `#ffeb9c` 高亮摘要），同时保留本地测试标识与文档原文抽屉；
- 右上角支持切换模拟测试身份（`MSFT` / `21V` / `Partner 仅 NCE` / `Partner 仅 OSPA` / `空权限 []` / `自定义 allowDocumentIds`），服务端实时解析权限并调用真实 `POST /api/v1/search`；
- 右上角 **API 调试面板** 可查看每次请求的真实 Request/Response JSON、复制等效 `curl | jq` 命令，并一键演练缺 `allowDocumentIds`（400）与错 `X-Api-Key`（401）边界拦截。

## Azure Ubuntu VM 部署（UAT / 生产）

详细宿主机初始化（`vm.max_map_count`、数据盘权限、Azure NSG / SQL 防火墙）、UAT 环境模板（`.env.uat.example`）、自签 CA TLS 启用步骤及运维命令见 [AZURE_UBUNTU_DEPLOYMENT.md](docs/AZURE_UBUNTU_DEPLOYMENT.md)。

快速启动示例：

```bash
# UAT（单机闭环 / Swagger 开启）
cp -n .env.uat.example .env.uat && chmod 600 .env.uat
docker compose --env-file .env.uat --profile app up -d --build

# 生产（叠加 compose.prod.yaml 开启 OpenSearch Security + 自签 CA TLS）
docker compose --env-file .env.prod --profile app -f compose.yaml -f compose.prod.yaml up -d --build
```

手工触发同步：

```bash
docker exec playbook-sync-worker python -B -m playbook_search.sync_once
```

## 验证测试

```bash
uv run python -B -m unittest discover -s tests -p 'test_*.py' -v
uv run python -B tools/os_local.py status

# 运行 OpenSearch 3.10.1 金标集评测与参数/同义词消融，产出管理层评估报告
uv run python -B tools/evaluate_opensearch.py
```

## 目录结构

| 路径 | 用途 |
| :--- | :--- |
| `playbook_search/` | 核心检索服务包（配置、OpenSearch 客户端、SQL/HTML 清洗、Git-Diff 同步引擎、Cron 守护进程、Search Web API） |
| `infra/opensearch/`、`infra/api/` | OpenSearch 3.10.1 分词镜像与 API/Sync 服务镜像 `Dockerfile` |
| `compose.yaml`、`compose.prod.yaml` | 开发与 Azure 生产容器编排文件 |
| `tools/os_local.py` | 本地 OpenSearch 状态查看、索引/别名初始化与分词高亮自检工具 |
| `tools/evaluate_opensearch.py` | OpenSearch 3.10.1 金标集评测、MSM 标定与同义词消融报告生成工具 |
| `tools/local_portal.py`、`tools/portal_ui/` | 仅限本地开发演示的 Playbook 风格搜索测试门户（不打入生产镜像） |
| `config/synonyms.json` | 经审批的中英文业务同义词规则 |
| `evaluation/golden_v1.json`、`fixtures/expected_access.json` | 32 题金标集与代表身份 `allowDocumentIds` 测试基准 |
| `tests/` | Git-Diff 同步、SQL Server 适配与 Search Web API 单元测试 |
| `docs/OPENSEARCH_3_10_MVP_PROPOSAL.md` | 架构方案与内部决策文档 |
| `docs/SEARCH_API_INTEGRATION_GUIDE.md` | 面向门户后端（C#/.NET）的 Search Web API 联调对接手册 |
| `docs/AZURE_UBUNTU_DEPLOYMENT.md` | Azure Ubuntu 虚拟机（UAT / 生产）Docker Compose 部署与运维手册 |
