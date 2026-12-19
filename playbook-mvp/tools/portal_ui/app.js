(() => {
  "use strict";

  const HERO_COPY = {
    home: {
      title: "Playbook 知识库检索门户",
      desc: "此本地测试门户基于由世纪互联运营的微软智能云 Playbook 界面风格构建，实时对接 OpenSearch 3.10.1 Search Web API，支持按模拟身份验证权限过滤、中英文分词与高亮摘要。",
    },
    all: {
      title: "Playbook 知识库搜索",
      desc: "跨 21VCA-E 与 OSPA 业务线的统一内网检索视图，支持按模拟门户登录身份实时下推 allowDocumentIds[] 权限过滤与中英文同义词召回。",
    },
    nce: {
      title: "21VCA-E Playbook",
      desc: "此 Playbook 适用于由世纪互联运营的 Microsoft Azure 新商务模式服务，为需要了解对应服务的商务模式、采购方法及售后支持的客户与合作伙伴提供了相关信息。",
    },
    ospa: {
      title: "OSPA Playbook",
      desc: "此 Playbook 适用于世纪互联在线服务高级协议（OSPA），涵盖 Direct / Indirect 签约流程、信用审核、企业门户订阅管理及变更支持流程。",
    },
  };

  const LANG_LABELS = {
    "zh-cn": "中文/Chinese",
    "en-us": "English",
    both: "中英双语",
  };

  const state = {
    mode: "home", // "home" | "results"
    config: null,
    profiles: [],
    profilesById: new Map(),
    goldenSamples: [],
    profileId: "pb_msft_01",
    customAllowIds: "25, 42, 47, 99",
    keyword: "",
    language: "zh-cn",
    businessCategory: null, // null | 0 | 1
    highlight: true,
    page: 1,
    pageSize: 10,
    simMode: "normal", // "normal" | "missing_ids" | "bad_key"
    inspectorOpen: false,
    inspectorTab: "request", // "request" | "response" | "curl"
    lastSearchEnvelope: null,
    lastHealth: null,
    activeController: null,
    requestSeq: 0,
    currentDoc: null,
    currentDocLang: "zh",
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    siteHeader: $("siteHeader"),
    brandHomeBtn: $("brandHomeBtn"),
    headerSearchToggle: $("headerSearchToggle"),
    headerSearchForm: $("headerSearchForm"),
    headerSearchInput: $("headerSearchInput"),
    headerSearchClose: $("headerSearchClose"),
    langMenuBtn: $("langMenuBtn"),
    langMenu: $("langMenu"),
    headerLangLabel: $("headerLangLabel"),
    heroTitle: $("heroTitle"),
    heroDesc: $("heroDesc"),
    homeView: $("homeView"),
    resultsView: $("resultsView"),
    serpWorkspace: $("serpWorkspace"),
    homeSearchForm: $("homeSearchForm"),
    homeSearchInput: $("homeSearchInput"),
    homeClearBtn: $("homeClearBtn"),
    homeCustomIdsBar: $("homeCustomIdsBar"),
    homeCustomIdsInput: $("homeCustomIdsInput"),
    luckyBtn: $("luckyBtn"),
    quickChips: $("quickChips"),
    serpSearchForm: $("serpSearchForm"),
    serpSearchInput: $("serpSearchInput"),
    serpClearBtn: $("serpClearBtn"),
    serpCustomIdsWrap: $("serpCustomIdsWrap"),
    serpCustomIdsInput: $("serpCustomIdsInput"),
    applyCustomIdsBtn: $("applyCustomIdsBtn"),
    highlightToggle: $("highlightToggle"),
    resultStats: $("resultStats"),
    resultTelemetry: $("resultTelemetry"),
    resultBanner: $("resultBanner"),
    resultsContainer: $("resultsContainer"),
    paginationBar: $("paginationBar"),
    toggleInspectorBtn: $("toggleInspectorBtn"),
    closeInspectorBtn: $("closeInspectorBtn"),
    footerInspectorBtn: $("footerInspectorBtn"),
    inspectorPanel: $("inspectorPanel"),
    inspectorEndpoint: $("inspectorEndpoint"),
    inspectorMeta: $("inspectorMeta"),
    inspectorCode: $("inspectorCode"),
    copyInspectorBtn: $("copyInspectorBtn"),
    profileMenu: $("profileMenu"),
    profileMenuList: $("profileMenuList"),
    docDrawerBackdrop: $("docDrawerBackdrop"),
    docDrawer: $("docDrawer"),
    closeDocDrawerBtn: $("closeDocDrawerBtn"),
    docBadgeBiz: $("docBadgeBiz"),
    docBadgeId: $("docBadgeId"),
    docBadgeSlug: $("docBadgeSlug"),
    docTitle: $("docTitle"),
    docDrawerBody: $("docDrawerBody"),
    healthModalBackdrop: $("healthModalBackdrop"),
    closeHealthModalBtn: $("closeHealthModalBtn"),
    healthModalSummary: $("healthModalSummary"),
    healthModalJson: $("healthModalJson"),
    refreshHealthBtn: $("refreshHealthBtn"),
  };

  // ==================== SAFE DOM HELPERS ====================
  function decodeHtmlEntities(str) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(str, "text/html");
    return doc.documentElement.textContent || "";
  }

  function renderSnippetInto(container, content, highlightEnabled) {
    container.textContent = "";
    const text = String(content || "");
    if (!highlightEnabled) {
      container.textContent = text;
      return;
    }
    const parts = text.split(/(<mark>[\s\S]*?<\/mark>)/g);
    for (const part of parts) {
      if (!part) continue;
      if (part.startsWith("<mark>") && part.endsWith("</mark>")) {
        const mark = document.createElement("mark");
        mark.textContent = decodeHtmlEntities(part.slice(6, -7));
        container.appendChild(mark);
      } else {
        container.appendChild(document.createTextNode(decodeHtmlEntities(part)));
      }
    }
  }

  function avatarLetter(profile) {
    if (!profile) return "?";
    if (profile.role === "MSFT") return "M";
    if (profile.role === "21V") return "21";
    if (profile.role === "Partner") return "P";
    if (profile.role === "Guest") return "0";
    return "ID";
  }

  function formatProfileCount(profile) {
    if (!profile) return "--";
    if (profile.isCustom) {
      const count = state.customAllowIds
        .split(/[\s,，;；]+/)
        .filter((s) => /^\d+$/.test(s)).length;
      return `${count}个ID`;
    }
    return `${profile.allowCount}篇`;
  }

  // ==================== UI SYNC ====================
  function syncHeroAndNav() {
    let copy = HERO_COPY.home;
    let activeNav = "home";
    if (state.mode === "results") {
      if (state.businessCategory === 0) {
        copy = HERO_COPY.nce;
        activeNav = "nce";
      } else if (state.businessCategory === 1) {
        copy = HERO_COPY.ospa;
        activeNav = "ospa";
      } else {
        copy = HERO_COPY.all;
        activeNav = "home";
      }
    }
    els.heroTitle.textContent = copy.title;
    els.heroDesc.textContent = copy.desc;

    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.nav === activeNav);
    });
  }

  function syncProfileDisplays() {
    const profile = state.profilesById.get(state.profileId);
    const letter = avatarLetter(profile);
    const name = profile ? profile.label : state.profileId;
    const countText = formatProfileCount(profile);

    document.querySelectorAll("[data-profile-avatar]").forEach((el) => {
      el.textContent = letter;
    });
    document.querySelectorAll("[data-profile-name]").forEach((el) => {
      el.textContent = name;
    });
    document.querySelectorAll("[data-profile-count]").forEach((el) => {
      el.textContent = countText;
    });

    const isCustom = Boolean(profile && profile.isCustom);
    els.homeCustomIdsBar.classList.toggle("hidden", !isCustom);
    els.serpCustomIdsWrap.classList.toggle("hidden", !isCustom);
    if (document.activeElement !== els.homeCustomIdsInput) {
      els.homeCustomIdsInput.value = state.customAllowIds;
    }
    if (document.activeElement !== els.serpCustomIdsInput) {
      els.serpCustomIdsInput.value = state.customAllowIds;
    }
    renderProfileMenuOptions();
  }

  function syncLanguageControls() {
    els.headerLangLabel.textContent = LANG_LABELS[state.language] || state.language;
    document.querySelectorAll("[data-lang]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === state.language);
    });
  }

  function syncBizControls() {
    const bizKey = state.businessCategory === null ? "all" : String(state.businessCategory);
    document.querySelectorAll("[data-biz]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.biz === bizKey);
    });
    syncHeroAndNav();
  }

  function syncClearButtons() {
    els.homeClearBtn.classList.toggle("hidden", !els.homeSearchInput.value);
    els.serpClearBtn.classList.toggle("hidden", !els.serpSearchInput.value);
  }

  function syncSimButtons() {
    document.querySelectorAll("[data-sim]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sim === state.simMode);
    });
  }

  function openHeaderSearch() {
    els.headerSearchToggle.classList.add("hidden");
    els.headerSearchForm.classList.remove("hidden");
    els.headerSearchInput.value = state.keyword;
    els.headerSearchInput.focus();
    els.headerSearchInput.select();
  }

  function closeHeaderSearch() {
    els.headerSearchForm.classList.add("hidden");
    els.headerSearchToggle.classList.remove("hidden");
  }

  function switchView(mode) {
    state.mode = mode;
    document.body.classList.toggle("mode-home", mode === "home");
    document.body.classList.toggle("mode-results", mode === "results");
    els.homeView.classList.toggle("hidden", mode !== "home");
    els.resultsView.classList.toggle("hidden", mode !== "results");
    if (mode === "home") {
      els.homeSearchInput.value = state.keyword;
      syncClearButtons();
    } else {
      els.serpSearchInput.value = state.keyword;
      syncClearButtons();
    }
    syncHeroAndNav();
  }

  function setInspectorOpen(open) {
    state.inspectorOpen = open;
    els.inspectorPanel.classList.toggle("hidden", !open);
    els.serpWorkspace.classList.toggle("inspector-open", open);
    els.toggleInspectorBtn.classList.toggle("active", open);
    if (open) {
      if (state.mode === "home") {
        switchView("results");
      }
      renderInspector();
    }
  }

  // ==================== HEALTHZ ====================
  async function refreshHealth() {
    try {
      const resp = await fetch("/portal/api/healthz", { cache: "no-store" });
      const data = await resp.json();
      state.lastHealth = data;
      updateHealthBadges(data);
      renderHealthModal();
    } catch (err) {
      const fallback = {
        upstreamStatus: 503,
        elapsedMs: 0,
        payload: { status: "degraded", error: String(err) },
      };
      state.lastHealth = fallback;
      updateHealthBadges(fallback);
      renderHealthModal();
    }
  }

  function updateHealthBadges(data) {
    const payload = (data && data.payload) || {};
    const status = payload.status || (data && data.upstreamStatus === 200 ? "ok" : "degraded");
    let dotClass = "dot-degraded";
    let text = "API 离线";

    if (status === "ok") {
      dotClass = "dot-ok";
      const idx = payload.indexedDocCount ?? "?";
      const exp = payload.expectedDocCount ?? "?";
      text = `OS 正常 ${idx}/${exp}`;
    } else if (status === "stale") {
      dotClass = "dot-stale";
      const idx = payload.indexedDocCount ?? "?";
      const exp = payload.expectedDocCount ?? "?";
      text = `待对账 ${idx}/${exp}`;
    } else if (payload.error && payload.error.code === "search_api_unreachable") {
      text = "API 未连接";
    } else {
      text = `异常 (${payload.opensearch || status})`;
    }

    document.querySelectorAll("[data-health-dot]").forEach((dot) => {
      dot.className = `health-dot ${dotClass}`;
    });
    document.querySelectorAll("[data-health-text]").forEach((span) => {
      span.textContent = text;
    });
  }

  function renderHealthModal() {
    const data = state.lastHealth;
    if (!data) return;
    const p = data.payload || {};
    const kvs = [
      ["健康状态", p.status || `HTTP ${data.upstreamStatus}`],
      ["OpenSearch 集群", p.opensearch || "--"],
      ["文档数对账", `${p.indexedDocCount ?? "--"} / ${p.expectedDocCount ?? "--"}`],
      ["读别名就绪", p.readAliasReady === true ? "true" : p.readAliasReady === false ? "false" : "--"],
      ["同步 Commit", p.syncedCommit ? String(p.syncedCommit).slice(0, 10) : "--"],
      ["同步延迟 (秒)", p.syncAgeSeconds != null ? `${p.syncAgeSeconds}s` : "--"],
    ];

    els.healthModalSummary.innerHTML = "";
    for (const [label, val] of kvs) {
      const box = document.createElement("div");
      box.className = "health-kv";
      const l = document.createElement("div");
      l.className = "health-kv-label";
      l.textContent = label;
      const v = document.createElement("div");
      v.className = "health-kv-val";
      v.textContent = String(val);
      box.append(l, v);
      els.healthModalSummary.appendChild(box);
    }
    els.healthModalJson.textContent = JSON.stringify(data, null, 2);
  }

  // ==================== PROFILE MENU ====================
  function renderProfileMenuOptions() {
    els.profileMenuList.innerHTML = "";
    for (const p of state.profiles) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "profile-option" + (p.id === state.profileId ? " selected" : "");
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(p.id === state.profileId));

      const top = document.createElement("div");
      top.className = "profile-opt-top";
      const name = document.createElement("span");
      name.className = "profile-opt-name";
      name.textContent = p.label;
      const badge = document.createElement("span");
      badge.className = "profile-opt-badge";
      badge.textContent = p.isCustom ? "自定义" : `${p.businessLabel} · ${p.allowCount}篇`;
      top.append(name, badge);

      const desc = document.createElement("div");
      desc.className = "profile-opt-desc";
      desc.textContent = p.description;

      btn.append(top, desc);
      btn.addEventListener("click", () => selectProfile(p.id));
      els.profileMenuList.appendChild(btn);
    }
  }

  function closeProfileMenu() {
    els.profileMenu.classList.add("hidden");
    document.querySelectorAll('[data-action="toggle-profile-menu"]').forEach((btn) => {
      btn.setAttribute("aria-expanded", "false");
    });
  }

  function closeLangMenu() {
    els.langMenu.classList.add("hidden");
    els.langMenuBtn.setAttribute("aria-expanded", "false");
  }

  function toggleProfileMenu(triggerBtn) {
    closeLangMenu();
    const isHidden = els.profileMenu.classList.contains("hidden");
    if (!isHidden) {
      closeProfileMenu();
      return;
    }
    const rect = triggerBtn.getBoundingClientRect();
    const menuWidth = 340;
    const left = Math.max(12, Math.min(window.innerWidth - menuWidth - 12, rect.right - menuWidth));
    const top = rect.bottom + 8;
    els.profileMenu.style.left = `${left}px`;
    els.profileMenu.style.top = `${top}px`;
    els.profileMenu.classList.remove("hidden");
    triggerBtn.setAttribute("aria-expanded", "true");
  }

  function selectProfile(newProfileId) {
    closeProfileMenu();
    if (newProfileId === state.profileId) return;

    if (state.activeController) {
      state.activeController.abort();
      state.activeController = null;
    }
    closeDocDrawer();

    state.profileId = newProfileId;
    state.page = 1;
    state.lastSearchEnvelope = null;
    syncProfileDisplays();

    if (state.mode === "results") {
      els.resultsContainer.innerHTML = "";
      els.resultBanner.classList.add("hidden");
      els.paginationBar.classList.add("hidden");
      els.resultTelemetry.textContent = "";
      if (state.keyword.trim()) {
        runSearch();
      } else {
        els.resultStats.textContent = "已切换测试身份，请输入关键词开始检索。";
      }
    }
  }

  // ==================== SEARCH EXECUTION ====================
  async function runSearch({ resetPage = false } = {}) {
    const keyword = state.keyword.trim();
    if (!keyword && state.simMode === "normal") {
      if (state.mode === "home") {
        els.homeSearchInput.focus();
      } else {
        els.serpSearchInput.focus();
      }
      return;
    }

    if (resetPage) state.page = 1;
    closeHeaderSearch();
    switchView("results");

    if (state.activeController) {
      state.activeController.abort();
    }
    const controller = new AbortController();
    state.activeController = controller;
    const mySeq = ++state.requestSeq;
    const myProfileId = state.profileId;

    els.resultStats.textContent = `正在检索 “${keyword || "(空)"}”...`;
    els.resultTelemetry.textContent = "";
    els.resultBanner.classList.add("hidden");
    els.paginationBar.classList.add("hidden");

    const reqBody = {
      profileId: state.profileId,
      customAllowIds: state.customAllowIds,
      keyword,
      language: state.language,
      page: state.page,
      pageSize: state.pageSize,
      businessCategory: state.businessCategory,
      highlight: state.highlight,
      simulateMissingAllowIds: state.simMode === "missing_ids",
      simulateBadApiKey: state.simMode === "bad_key",
    };

    try {
      const resp = await fetch("/portal/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
        signal: controller.signal,
      });
      const data = await resp.json();

      if (mySeq !== state.requestSeq || myProfileId !== state.profileId) {
        return;
      }

      if (!resp.ok) {
        renderErrorBanner(resp.status, data.error || { code: "portal_error", message: "本地门户参数校验失败" }, null);
        els.resultStats.textContent = "请求参数无效";
        els.resultsContainer.innerHTML = "";
        return;
      }

      state.lastSearchEnvelope = data;
      renderSearchResults(data);
      if (state.inspectorOpen) {
        renderInspector();
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
      renderErrorBanner(503, { code: "network_error", message: String(err) }, null);
      els.resultStats.textContent = "搜索请求失败";
      els.resultsContainer.innerHTML = "";
    } finally {
      if (state.activeController === controller) {
        state.activeController = null;
      }
    }
  }

  function renderErrorBanner(status, errorObj, requestId) {
    const code = (errorObj && errorObj.code) || "unknown_error";
    const msg = (errorObj && errorObj.message) || "发生未知错误";
    els.resultBanner.className = "result-banner banner-error";
    els.resultBanner.textContent = `HTTP ${status} · ${code}：${msg}${requestId ? `（requestId: ${requestId}）` : ""}`;
    els.resultBanner.classList.remove("hidden");
  }

  function renderSearchResults(envelope) {
    const status = envelope.upstreamStatus;
    const elapsedMs = envelope.elapsedMs;
    const profile = envelope.profile || {};
    const resp = envelope.response || {};

    els.resultsContainer.innerHTML = "";
    els.resultBanner.classList.add("hidden");
    els.paginationBar.classList.add("hidden");

    if (status !== 200) {
      els.resultStats.textContent = `“${state.keyword}” 请求被拦截（HTTP ${status}）`;
      els.resultTelemetry.textContent = `${elapsedMs} ms · ${profile.label || state.profileId}`;
      renderErrorBanner(status, resp.error, resp.requestId);
      return;
    }

    const total = Number(resp.total || 0);
    const items = Array.isArray(resp.items) ? resp.items : [];
    const reqId = resp.requestId || "";

    // Exact portal phrasing from learn-test.21vbluecloud.com/zh-cn/search
    els.resultStats.textContent = `“${state.keyword}” 的搜索结果：${total} 条`;
    els.resultTelemetry.textContent =
      `${elapsedMs} ms · ${profile.label} (${profile.allowCount}篇)${reqId ? ` · ${reqId}` : ""}`;

    if (profile.allowCount === 0) {
      els.resultBanner.className = "result-banner banner-info";
      els.resultBanner.textContent =
        "当前测试身份的 allowDocumentIds 为空数组 []：Search Web API 已在内存零开销短路返回 total: 0（未向 OpenSearch 发起查询）。";
      els.resultBanner.classList.remove("hidden");
    }

    if (items.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      const h3 = document.createElement("h3");
      h3.textContent = `未找到与 “${state.keyword}” 匹配的文档`;
      const ul = document.createElement("ul");
      [
        "可切换右上角模拟身份（例如切到 MSFT 内部员工或 Partner 双业务）对比权限差异。",
        "可切换「全部 / 21VCA-E / OSPA」标签页或右上角检索语言（中文 / English / 双语）。",
        "可点右上角「API 调试」检查实际发往 Search Web API 的 JSON 报文。",
      ].forEach((tip) => {
        const li = document.createElement("li");
        li.textContent = tip;
        ul.appendChild(li);
      });
      empty.append(h3, ul);
      els.resultsContainer.appendChild(empty);
      return;
    }

    for (const item of items) {
      const row = document.createElement("article");
      row.className = "result-item";

      const head = document.createElement("div");
      head.className = "result-item-head";

      const titleBtn = document.createElement("button");
      titleBtn.type = "button";
      titleBtn.className = "result-title-btn";
      titleBtn.textContent = item.title || `(无标题 #${item.id})`;
      titleBtn.addEventListener("click", () => openDocumentPreview(item.id));

      const isOspa = item.businessCategory === 1;
      const bizTag = document.createElement("span");
      bizTag.className = "result-biz-tag " + (isOspa ? "tag-ospa" : "tag-nce");
      bizTag.textContent = isOspa ? "OSPA" : "21VCA-E";

      const idMeta = document.createElement("span");
      idMeta.className = "result-id-meta";
      idMeta.textContent = `#${item.id} · ${item.slug || ""}`;

      head.append(titleBtn, bizTag, idMeta);

      const snippet = document.createElement("div");
      snippet.className = "result-snippet";
      renderSnippetInto(snippet, item.content, state.highlight);

      row.append(head, snippet);
      els.resultsContainer.appendChild(row);
    }

    renderPagination(total, resp.page || state.page, resp.pageSize || state.pageSize);
  }

  function renderPagination(total, currentPage, pageSize) {
    const totalPages = Math.ceil(total / pageSize);
    if (totalPages <= 1) return;

    els.paginationBar.innerHTML = "";
    els.paginationBar.classList.remove("hidden");

    const addBtn = (label, targetPage, { active = false, disabled = false } = {}) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "page-btn" + (active ? " active" : "");
      btn.textContent = label;
      btn.disabled = disabled || active;
      if (!disabled && !active) {
        btn.addEventListener("click", () => {
          state.page = targetPage;
          runSearch();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
      }
      els.paginationBar.appendChild(btn);
    };

    addBtn("上一页", currentPage - 1, { disabled: currentPage <= 1 });
    const start = Math.max(1, currentPage - 3);
    const end = Math.min(totalPages, currentPage + 3);
    for (let p = start; p <= end; p += 1) {
      addBtn(String(p), p, { active: p === currentPage });
    }
    addBtn("下一页", currentPage + 1, { disabled: currentPage >= totalPages });
  }

  // ==================== API INSPECTOR ====================
  function buildReproducibleCurl(envelope) {
    const insp = envelope.inspector || {};
    const url = (insp.endpoint || "POST http://127.0.0.1:18081/api/v1/search").replace(/^POST\s+/, "");
    const keyPlaceholder = insp.apiKeyMode === "invalid_simulated"
      ? "invalid-demo-key"
      : "<SEARCH_API_KEY>";
    const jsonBody = JSON.stringify(insp.requestPayload || {}, null, 2).replace(/'/g, "'\\''");
    return [
      `curl -s -X POST ${url} \\`,
      `  -H 'Content-Type: application/json' \\`,
      `  -H 'X-Api-Key: ${keyPlaceholder}' \\`,
      `  -d '${jsonBody}' | jq`,
    ].join("\n");
  }

  function renderInspector() {
    const env = state.lastSearchEnvelope;
    if (!env) {
      els.inspectorEndpoint.textContent = `POST ${(state.config && state.config.searchApiUrl) || "http://127.0.0.1:18081"}/api/v1/search`;
      els.inspectorMeta.innerHTML = "";
      els.inspectorCode.textContent = "执行一次搜索即可实时查看发往 Search Web API 的完整请求、响应与等效 curl 命令。";
      return;
    }

    const status = env.upstreamStatus;
    const statusClass = status >= 500 ? "status-5xx" : status >= 400 ? "status-4xx" : "status-2xx";
    els.inspectorEndpoint.textContent = env.inspector.endpoint;

    els.inspectorMeta.innerHTML = "";
    const statusChip = document.createElement("span");
    statusChip.className = `status-chip ${statusClass}`;
    statusChip.textContent = `HTTP ${status}`;

    const timeSpan = document.createElement("span");
    timeSpan.textContent = `耗时 ${env.elapsedMs} ms`;

    const idsSpan = document.createElement("span");
    idsSpan.textContent = env.inspector.missingAllowIdsSimulated
      ? "allowDocumentIds: 已省略"
      : `allowDocumentIds: ${env.profile.allowCount} 篇`;

    els.inspectorMeta.append(statusChip, timeSpan, idsSpan);

    if (state.inspectorTab === "request") {
      els.inspectorCode.textContent = JSON.stringify(env.inspector.requestPayload, null, 2);
    } else if (state.inspectorTab === "response") {
      els.inspectorCode.textContent = JSON.stringify(env.response, null, 2);
    } else {
      els.inspectorCode.textContent = buildReproducibleCurl(env);
    }
  }

  // ==================== DOCUMENT READER DRAWER ====================
  function closeDocDrawer() {
    els.docDrawer.classList.add("hidden");
    els.docDrawerBackdrop.classList.add("hidden");
    state.currentDoc = null;
  }

  function renderDocDrawerContent() {
    const doc = state.currentDoc;
    if (!doc) return;
    const isEn = state.currentDocLang === "en";
    els.docTitle.textContent = isEn ? (doc.titleEn || doc.title) : (doc.title || doc.titleEn);
    document.querySelectorAll("[data-doc-lang]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.docLang === state.currentDocLang);
    });
    const html = isEn ? doc.htmlEn : doc.htmlZh;
    if (html) {
      els.docDrawerBody.innerHTML = html;
    } else {
      els.docDrawerBody.innerHTML = "";
      const p = document.createElement("p");
      p.style.color = "rgba(56,56,56,0.55)";
      p.textContent = isEn ? "该文档暂无英文正文。" : "该文档暂无中文正文。";
      els.docDrawerBody.appendChild(p);
    }
  }

  async function openDocumentPreview(docId) {
    els.docDrawerBackdrop.classList.remove("hidden");
    els.docDrawer.classList.remove("hidden");
    els.docTitle.textContent = "加载文档中...";
    els.docDrawerBody.textContent = "";
    els.docBadgeId.textContent = `#${docId}`;
    els.docBadgeSlug.textContent = "";

    const qs = new URLSearchParams({ profileId: state.profileId });
    const profile = state.profilesById.get(state.profileId);
    if (profile && profile.isCustom) {
      qs.set("customAllowIds", state.customAllowIds);
    }

    try {
      const resp = await fetch(`/portal/api/documents/${docId}?${qs.toString()}`, { cache: "no-store" });
      const data = await resp.json();
      if (!resp.ok) {
        els.docTitle.textContent = "无法打开文档";
        els.docDrawerBody.textContent = (data.error && data.error.message) || `HTTP ${resp.status}`;
        return;
      }
      state.currentDoc = data;
      state.currentDocLang = state.language === "en-us" && data.htmlEn ? "en" : "zh";
      const isOspa = data.businessCategory === 1;
      els.docBadgeBiz.textContent = isOspa ? "OSPA (1)" : "21VCA-E (0)";
      els.docBadgeBiz.className = "biz-badge " + (isOspa ? "tag-ospa" : "tag-nce");
      els.docBadgeSlug.textContent = data.slug || "";
      renderDocDrawerContent();
    } catch (err) {
      els.docTitle.textContent = "加载失败";
      els.docDrawerBody.textContent = String(err);
    }
  }

  // ==================== EVENT WIRING ====================
  function bindEvents() {
    // Scroll glass -> solid top header transition
    window.addEventListener(
      "scroll",
      () => {
        els.siteHeader.classList.toggle("scrolled", window.scrollY > 12);
      },
      { passive: true },
    );

    // Brand click & primary nav
    els.brandHomeBtn.addEventListener("click", () => {
      state.businessCategory = null;
      syncBizControls();
      switchView("home");
    });

    document.querySelectorAll("[data-nav]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nav = btn.dataset.nav;
        if (nav === "home") {
          state.businessCategory = null;
          syncBizControls();
          switchView("home");
        } else if (nav === "nce") {
          state.businessCategory = 0;
          syncBizControls();
          if (!state.keyword.trim()) state.keyword = "预留实例";
          runSearch({ resetPage: true });
        } else if (nav === "ospa") {
          state.businessCategory = 1;
          syncBizControls();
          if (!state.keyword.trim()) state.keyword = "合同的生成";
          runSearch({ resetPage: true });
        }
      });
    });

    // Top-bar expandable search
    els.headerSearchToggle.addEventListener("click", openHeaderSearch);
    els.headerSearchClose.addEventListener("click", closeHeaderSearch);
    els.headerSearchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      state.keyword = els.headerSearchInput.value;
      state.simMode = "normal";
      syncSimButtons();
      runSearch({ resetPage: true });
    });

    // Home & SERP search forms
    els.homeSearchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      state.keyword = els.homeSearchInput.value;
      state.simMode = "normal";
      syncSimButtons();
      runSearch({ resetPage: true });
    });

    els.serpSearchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      state.keyword = els.serpSearchInput.value;
      runSearch({ resetPage: true });
    });

    els.homeSearchInput.addEventListener("input", () => {
      state.keyword = els.homeSearchInput.value;
      syncClearButtons();
    });
    els.serpSearchInput.addEventListener("input", () => {
      state.keyword = els.serpSearchInput.value;
      syncClearButtons();
    });

    els.homeClearBtn.addEventListener("click", () => {
      els.homeSearchInput.value = "";
      state.keyword = "";
      syncClearButtons();
      els.homeSearchInput.focus();
    });
    els.serpClearBtn.addEventListener("click", () => {
      els.serpSearchInput.value = "";
      state.keyword = "";
      syncClearButtons();
      els.serpSearchInput.focus();
    });

    // Random golden sample test
    els.luckyBtn.addEventListener("click", () => {
      const pool = state.goldenSamples.length > 0
        ? state.goldenSamples
        : (state.config && state.config.quickQueries) || [];
      if (!pool.length) return;
      const pick = pool[Math.floor(Math.random() * pool.length)];
      state.keyword = pick.keyword;
      state.language = pick.language || "zh-cn";
      state.businessCategory = null;
      state.simMode = "normal";
      syncLanguageControls();
      syncBizControls();
      syncSimButtons();
      runSearch({ resetPage: true });
    });

    // Home Playbook card quick-topic chips
    document.querySelectorAll("[data-card-query]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.keyword = btn.dataset.cardQuery;
        state.businessCategory = Number(btn.dataset.cardBizFilter);
        state.language = "zh-cn";
        state.simMode = "normal";
        syncLanguageControls();
        syncBizControls();
        syncSimButtons();
        runSearch({ resetPage: true });
      });
    });

    // Language dropdown
    els.langMenuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeProfileMenu();
      const willOpen = els.langMenu.classList.contains("hidden");
      els.langMenu.classList.toggle("hidden", !willOpen);
      els.langMenuBtn.setAttribute("aria-expanded", String(willOpen));
    });

    document.querySelectorAll("[data-lang]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.language = btn.dataset.lang;
        closeLangMenu();
        syncLanguageControls();
        if (state.mode === "results" && state.keyword.trim()) {
          runSearch({ resetPage: true });
        }
      });
    });

    // Business category tabs (全部 | 21VCA-E | OSPA)
    document.querySelectorAll("[data-biz]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = btn.dataset.biz;
        state.businessCategory = val === "all" ? null : Number(val);
        syncBizControls();
        if (state.mode === "results" && state.keyword.trim()) {
          runSearch({ resetPage: true });
        }
      });
    });

    // Highlight switch
    els.highlightToggle.addEventListener("change", () => {
      state.highlight = els.highlightToggle.checked;
      if (state.mode === "results" && state.keyword.trim()) {
        runSearch();
      }
    });

    // Custom allowDocumentIds inputs
    els.homeCustomIdsInput.addEventListener("input", () => {
      state.customAllowIds = els.homeCustomIdsInput.value;
      els.serpCustomIdsInput.value = state.customAllowIds;
      syncProfileDisplays();
    });
    els.serpCustomIdsInput.addEventListener("input", () => {
      state.customAllowIds = els.serpCustomIdsInput.value;
      els.homeCustomIdsInput.value = state.customAllowIds;
    });
    els.applyCustomIdsBtn.addEventListener("click", () => {
      syncProfileDisplays();
      if (state.keyword.trim()) {
        runSearch({ resetPage: true });
      }
    });

    // Profile menu toggle
    document.querySelectorAll('[data-action="toggle-profile-menu"]').forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleProfileMenu(btn);
      });
    });
    document.addEventListener("click", (e) => {
      if (!els.profileMenu.classList.contains("hidden") && !els.profileMenu.contains(e.target)) {
        closeProfileMenu();
      }
      if (!els.langMenu.classList.contains("hidden") && !els.langMenu.contains(e.target)) {
        closeLangMenu();
      }
    });

    // Inspector toggle & tabs
    els.toggleInspectorBtn.addEventListener("click", () => setInspectorOpen(!state.inspectorOpen));
    els.closeInspectorBtn.addEventListener("click", () => setInspectorOpen(false));
    els.footerInspectorBtn.addEventListener("click", () => setInspectorOpen(true));

    document.querySelectorAll("[data-insp-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.inspectorTab = btn.dataset.inspTab;
        document.querySelectorAll("[data-insp-tab]").forEach((b) => {
          b.classList.toggle("active", b.dataset.inspTab === state.inspectorTab);
        });
        renderInspector();
      });
    });

    // Fail-closed simulation buttons inside inspector
    document.querySelectorAll("[data-sim]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.simMode = btn.dataset.sim;
        syncSimButtons();
        if (!state.keyword.trim()) {
          state.keyword = "续订";
          els.serpSearchInput.value = state.keyword;
          syncClearButtons();
        }
        runSearch({ resetPage: true });
      });
    });

    els.copyInspectorBtn.addEventListener("click", async () => {
      const text = els.inspectorCode.textContent || "";
      try {
        await navigator.clipboard.writeText(text);
        els.copyInspectorBtn.textContent = "已复制";
        setTimeout(() => {
          els.copyInspectorBtn.textContent = "复制";
        }, 1200);
      } catch {
        els.copyInspectorBtn.textContent = "复制失败";
        setTimeout(() => {
          els.copyInspectorBtn.textContent = "复制";
        }, 1200);
      }
    });

    // Document drawer controls
    els.closeDocDrawerBtn.addEventListener("click", closeDocDrawer);
    els.docDrawerBackdrop.addEventListener("click", closeDocDrawer);
    document.querySelectorAll("[data-doc-lang]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.currentDocLang = btn.dataset.docLang;
        renderDocDrawerContent();
      });
    });

    // Health modal controls
    document.querySelectorAll('[data-action="open-health"]').forEach((btn) => {
      btn.addEventListener("click", () => {
        els.healthModalBackdrop.classList.remove("hidden");
        refreshHealth();
      });
    });
    els.closeHealthModalBtn.addEventListener("click", () => {
      els.healthModalBackdrop.classList.add("hidden");
    });
    els.healthModalBackdrop.addEventListener("click", (e) => {
      if (e.target === els.healthModalBackdrop) {
        els.healthModalBackdrop.classList.add("hidden");
      }
    });
    els.refreshHealthBtn.addEventListener("click", refreshHealth);

    // Keyboard shortcuts: "/" focuses search, "Escape" closes overlays
    document.addEventListener("keydown", (e) => {
      if (e.key === "/" && !["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) {
        e.preventDefault();
        const target = state.mode === "home" ? els.homeSearchInput : els.serpSearchInput;
        target.focus();
        target.select();
      } else if (e.key === "Escape") {
        closeProfileMenu();
        closeLangMenu();
        closeHeaderSearch();
        closeDocDrawer();
        els.healthModalBackdrop.classList.add("hidden");
      }
    });
  }

  // ==================== BOOTSTRAP ====================
  async function init() {
    bindEvents();
    try {
      const resp = await fetch("/portal/api/config", { cache: "no-store" });
      const cfg = await resp.json();
      state.config = cfg;
      state.profiles = cfg.profiles || [];
      state.profilesById = new Map(state.profiles.map((p) => [p.id, p]));
      state.goldenSamples = cfg.goldenSamples || [];
      state.profileId = cfg.defaultProfileId || (state.profiles[0] && state.profiles[0].id) || "pb_msft_01";

      syncProfileDisplays();
      syncLanguageControls();
      syncBizControls();

      els.quickChips.innerHTML = "";
      for (const q of cfg.quickQueries || []) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "quick-chip";
        chip.textContent = q.label;
        chip.addEventListener("click", () => {
          state.keyword = q.keyword;
          state.language = q.language || "zh-cn";
          state.businessCategory = null;
          state.simMode = "normal";
          syncLanguageControls();
          syncBizControls();
          syncSimButtons();
          runSearch({ resetPage: true });
        });
        els.quickChips.appendChild(chip);
      }
    } catch (err) {
      els.resultStats.textContent = `初始化配置失败：${err}`;
    }

    refreshHealth();
  }

  init();
})();
