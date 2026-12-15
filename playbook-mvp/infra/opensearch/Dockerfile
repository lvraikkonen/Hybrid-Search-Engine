FROM opensearchproject/opensearch:3.10.1

# 标准自建镜像默认未预装 analysis-smartcn（属官方可选插件）。
# 先探测再安装，保证在预装与未预装基底镜像上均幂等可构建。
RUN if ! /usr/share/opensearch/bin/opensearch-plugin list | grep -qx 'analysis-smartcn'; then \
      /usr/share/opensearch/bin/opensearch-plugin install --batch analysis-smartcn; \
    fi
