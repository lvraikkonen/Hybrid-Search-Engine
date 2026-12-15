# Playbook Search MVP（OpenSearch 3.10.1）

Playbook 知识库内网检索服务：基于 **OpenSearch `3.10.1` + `analysis-smartcn`**，采用**门户后端内网 S2S 调用（`allowDocumentIds[]` + `Status == 1` 双重过滤）**与**夜间 SQL Server → Git Snapshot Diff → OpenSearch 增量同步**架构。

完整架构设计与接口契约见 [OPENSEARCH_3_10_MVP_PROPOSAL.md](docs/OPENSEARCH_3_10_MVP_PROPOSAL.md)。

## 运行要求

- macOS 或 Linux（同步排他锁使用 POSIX `fcntl.flock`）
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

### 2. 执行 Git-Diff 增量同步（基于本地 130 篇样本库）

```bash
# 单次增量同步（首次自动 bootstrap 全量灌库，再次执行零写入 noop）
uv run python -B -m playbook_search.sync_once

# 蓝绿全量重建索引并原子切换读写别名
uv run python -B -m playbook_search.sync_once --full-reconcile
```

同步镜像仓与游标状态保存在 `.local/doc-mirror/`（含 `docs/{id}.json`、`.sync_state.json` 与 `.sync.lock`）。

### 3. 启动 Search Web API 并联调

```bash
# 默认监听 http://127.0.0.1:18081（读取 .env.dev）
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
  }' | python3 -m json.tool
```

## 生产环境部署（Azure 内网 Linux VM）

生产环境使用 `compose.yaml` + `compose.prod.yaml` 开启 OpenSearch Security 插件与自签 CA TLS 校验，并将 `SYNC_SOURCE_MODE` 设为 `mssql`：

```bash
docker compose --env-file .env.prod --profile app -f compose.yaml -f compose.prod.yaml up -d --build
```

手工触发生产增量同步：

```bash
docker exec playbook-sync-worker python -B -m playbook_search.sync_once
```

## 验证测试

```bash
uv run python -B -m unittest discover -s tests -p 'test_*.py' -v
uv run python -B tools/os_local.py status
```

## 目录结构

| 路径 | 用途 |
| :--- | :--- |
| `playbook_search/` | 核心检索服务包（配置、OpenSearch 客户端、SQL/HTML 清洗、Git-Diff 同步引擎、Cron 守护进程、Search Web API） |
| `infra/opensearch/`、`infra/api/` | OpenSearch 3.10.1 分词镜像与 API/Sync 服务镜像 `Dockerfile` |
| `compose.yaml`、`compose.prod.yaml` | 开发与 Azure 生产容器编排文件 |
| `tools/os_local.py` | 本地 OpenSearch 状态查看、索引/别名初始化与分词高亮自检工具 |
| `config/synonyms.json` | 经审批的中英文业务同义词规则 |
| `data/playbook-sampledata.sql` | 本地 130 篇静态只读样本源 |
| `evaluation/golden_v1.json`、`fixtures/expected_access.json` | 32 题金标集与代表身份 `allowDocumentIds` 测试基准 |
| `tests/` | Git-Diff 同步与 Search Web API 单元测试 |
| `docs/OPENSEARCH_3_10_MVP_PROPOSAL.md` | 架构方案与上下游联调契约文档 |
