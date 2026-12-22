# Playbook Search — Azure Ubuntu VM（UAT / 生产）部署手册

本手册面向 **Azure Ubuntu 22.04 / 24.04 LTS 虚拟机**，在同一台 VM 上通过 Docker Compose 运行三个容器：

- `playbook-opensearch`：OpenSearch `3.10.1` + `analysis-smartcn`（仅监听 Docker 内网与 VM `127.0.0.1:9200`）
- `playbook-search-api`：FastAPI + Uvicorn 检索 API（监听 `:8080`，仅对门户后端子网开放）
- `playbook-sync-worker`：SQL Server（`dbo.Document`）→ Git Snapshot Diff → OpenSearch 每日增量同步守护进程

---

## 1. Azure 基础设施与网络前置核对

| 项目 | 建议配置 / 要求 |
| :--- | :--- |
| **VM 规格** | Ubuntu 24.04 LTS（或 22.04 LTS），推荐 `Standard_D2s_v5`（2 vCPU / 8 GB）或 `Standard_D4s_v5`（4 vCPU / 16 GB） |
| **持久化数据盘** | 挂载 Azure Managed SSD（64–128 GB）至 `/mnt/playbook-data`（**禁止使用 SMB 协议的 Azure Files**，防止 Lucene `mmap` / 文件锁损坏） |
| **入站 NSG 规则** | 仅允许**上游门户后端子网 / 内网 IP**访问 TCP `8080`；禁止对公网开放 `8080` 或 `9200` |
| **出站与 SQL 防火墙** | 允许 VM 访问 Azure SQL Server TCP `1433`（Azure SQL 防火墙需加入该 VM 出站 IP 或启用 VNet Service Endpoint / Private Endpoint） |
| **SQL 账号最小权限** | UAT 可先用测试只读账号；生产环境务必使用专用只读账号（仅授 `db_datareader` 或 `dbo.Document` 单表 `SELECT`） |

---

## 2. Ubuntu 宿主机一次性初始化

```bash
# 1. 配置 OpenSearch 必需的内核参数（Lucene mmap）
echo "vm.max_map_count = 262144" | sudo tee /etc/sysctl.d/99-opensearch.conf
sudo sysctl --system

# 2. 安装 Docker Engine 与 Docker Compose v2 插件（如尚未安装）
sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
sudo usermod -aG docker "$USER"
# 注：重新登录 SSH 使 docker 组生效

# 3. 准备持久化数据目录（OpenSearch 容器内进程 UID/GID 为 1000:1000）
sudo mkdir -p /mnt/playbook-data/opensearch /mnt/playbook-data/doc-mirror /mnt/playbook-data/certs
sudo chown -R 1000:1000 /mnt/playbook-data/opensearch
sudo chown -R "$USER:$USER" /mnt/playbook-data/doc-mirror
```

> 若暂未挂载独立数据盘，也可直接使用本地目录（例如 `/opt/playbook-data/...`），保持上述 `chown` 权限一致即可。

---

## 3. 拉取代码与配置 `.env.uat`

```bash
git clone <repo-url> /opt/playbook-search
cd /opt/playbook-search/playbook-mvp

cp -n .env.uat.example .env.uat
chmod 600 .env.uat

# 生成高强度 API Key 并按实际信息编辑 .env.uat
openssl rand -hex 32
nano .env.uat
```

重点检查 `.env.uat` 中以下字段：
- `SEARCH_API_KEY`：替换为刚生成的随机密钥，并通过安全渠道提供给门户后端同事
- `MSSQL_SERVER` / `MSSQL_DATABASE` / `MSSQL_USER` / `MSSQL_PASSWORD`：填入 UAT SQL Server 只读凭据
- `OPENSEARCH_DATA_DIR` 与 `DOC_MIRROR_DIR`：与第 2 步创建的目录一致
- UAT 环境可保持 `API_DOCS_ENABLED=true` 以便内网访问 `/docs`（Swagger UI）；正式生产务必改为 `APP_ENV=production` 与 `API_DOCS_ENABLED=false`

---

## 4. 构建镜像并启动容器

### 方式 A：UAT 初期快速启动（OpenSearch 仅容器内网 + `127.0.0.1:9200`）

> 若 Azure 中国区 VM 访问默认 `deb.debian.org` 或 `pypi.org` 较慢/超时，在 `.env.uat` 中取消注释 `APT_MIRROR=mirrors.aliyun.com` 与 `UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/` 即可自动走镜像源构建。

```bash
docker compose --env-file .env.uat --profile app up -d --build
docker compose --env-file .env.uat --profile app ps
```

### 方式 B：开启 OpenSearch Security 插件 + 自签 CA TLS（推荐预演及生产必选）

1. 在 `/mnt/playbook-data/certs` 生成自签 CA 与节点证书（DN 匹配 `compose.prod.yaml` 中的 `CN=os-node-1,O=Playbook` 与 `CN=admin,O=Playbook`）：

```bash
cd /mnt/playbook-data/certs
# Root CA
openssl genrsa -out root-ca-key.pem 4096
openssl req -new -x509 -sha256 -key root-ca-key.pem -subj "/O=Playbook/CN=Playbook-Root-CA" -days 3650 -out root-ca.pem

# OpenSearch Node 证书（SAN 覆盖容器名 opensearch 与 localhost / 127.0.0.1）
openssl genrsa -out node-key-temp.pem 2048
openssl pkcs8 -inform PEM -outform PEM -in node-key-temp.pem -topk8 -nocrypt -v1 PBE-SHA1-3DES -out node-key.pem
rm -f node-key-temp.pem
openssl req -new -key node-key.pem -subj "/O=Playbook/CN=os-node-1" -out node.csr
cat > node.ext <<'EOF'
subjectAltName = DNS:opensearch,DNS:localhost,IP:127.0.0.1
extendedKeyUsage = serverAuth,clientAuth
EOF
openssl x509 -req -in node.csr -CA root-ca.pem -CAkey root-ca-key.pem -CAcreateserial -out node.pem -days 1095 -sha256 -extfile node.ext
rm -f node.csr node.ext

# 权限收紧（OpenSearch UID 1000 可读私钥；API/Sync 容器只读 root-ca.pem）
sudo chown 1000:1000 root-ca.pem node.pem node-key.pem
sudo chmod 600 root-ca-key.pem node-key.pem
sudo chmod 644 root-ca.pem node.pem
```

2. 在 `.env.uat`（或 `.env.prod`）启用“模式 B”变量，叠加 `compose.prod.yaml` 启动：

```bash
cd /opt/playbook-search/playbook-mvp
docker compose --env-file .env.prod --profile app -f compose.yaml -f compose.prod.yaml up -d --build
```

---

## 5. 首次探查、初始化同步与联调验证

容器健康后，依次在 `playbook-sync-worker` 内执行只读探查与两轮同步：

```bash
# 1. 只读探查 SQL Server 连通性、dbo.Document 13 列 Schema、清洗干跑与临时目录两轮 Git 幂等性
docker exec playbook-sync-worker python -B -m playbook_search.mssql_probe --check-idempotent

# 2. 首次初始化同步（自动创建 playbook-docs-v1 索引、读写别名并全量灌库）
docker exec playbook-sync-worker python -B -m playbook_search.sync_once

# 3. 连续执行第 2 轮，确认 mode == "noop"、indexed == 0、reconcile_count_match == true
docker exec playbook-sync-worker python -B -m playbook_search.sync_once
```

验证 Search Web API 与 Swagger：

```bash
# 健康检查（期望 HTTP 200，status == "ok"）
curl -s http://127.0.0.1:8080/healthz | python3 -m json.tool

# 检索联调验证（替换为 .env.uat 中的真实 SEARCH_API_KEY）
curl -s -X POST http://127.0.0.1:8080/api/v1/search \
  -H 'Content-Type: application/json' \
  -H 'X-Api-Key: <YOUR_SEARCH_API_KEY>' \
  -d '{"allowDocumentIds":[25,47,99],"keyword":"续订","language":"zh-cn","page":1,"pageSize":10}' \
  | python3 -m json.tool --no-ensure-ascii
```

UAT 启用 `API_DOCS_ENABLED=true` 时，可通过内网地址访问 `http://<vm-private-ip>:8080/docs` 调试接口。

---

## 6. 日常运维与安全阀处置

```bash
# 查看同步守护进程日志（默认每天 Asia/Shanghai 02:00 自动执行增量同步）
docker logs -f --tail 100 playbook-sync-worker

# 紧急文档发布：手工立即触发一次增量同步（与定时任务共用 .sync.lock，防并发冲突）
docker exec playbook-sync-worker python -B -m playbook_search.sync_once

# 修改 config/synonyms.json 或索引 mapping 后：蓝绿全量重建并原子切换别名（零停机）
docker exec playbook-sync-worker python -B -m playbook_search.sync_once --full-reconcile
```

### 同步安全阀触发（退出码 `2`）处理流程
当源库返回空快照、活跃文档骤降（默认 `>20%` 且 `>=3` 篇）或存在物理删除时，`sync-worker` 会**在修改镜像仓和索引之前拦截**并记录 `ERROR` 日志，线上索引保持不动：
1. 查看日志中打印的 `details`（含 `physical_delete_ids_sample` / `deactivated_ids_sample` / 数量变化）。
2. 与上游业务/数据库确认该次删除或大批量下架是否符合预期。
3. 确认无误后手工带显式批准参数执行：

```bash
# 批准物理删除
docker exec playbook-sync-worker python -B -m playbook_search.sync_once --approve-deletes

# 批准大规模活跃下降（如同时含物理删除则两参数同时传入）
docker exec playbook-sync-worker python -B -m playbook_search.sync_once --approve-mass-delete
```
