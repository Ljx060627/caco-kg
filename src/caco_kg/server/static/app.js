/* CaCoKG web frontend (vanilla JS, no external dependencies) */

const ALL_METHODS = [
  { id: "bfs", label: "BFS", cls: "" },
  { id: "mcts", label: "MCTS", cls: "" },
  { id: "hand_astar", label: "手工 A*", cls: "" },
  { id: "ga_astar", label: "GA-A*", cls: "" },
  { id: "ga_astar_pool", label: "GA-A* 候选池对照", cls: "" },
  { id: "ga_astar_soft", label: "GA+软引导", cls: "" },
  { id: "ml_astar_pool", label: "ML 候选池对照", cls: "" },
  { id: "naive_fusion_astar", label: "朴素软融合", cls: "" },
  { id: "caco_ablation_no_calib", label: "去校准", cls: "caco" },
  { id: "caco_ablation_no_contrastive", label: "去对比编码", cls: "caco" },
  { id: "caco_ablation_no_factcheck", label: "去事实校验", cls: "caco" },
  { id: "caco_full", label: "CaCoKG 完整", cls: "caco" },
];

const TYPE_COLORS = {
  Paper: "#3b82f6", Author: "#8b5cf6", Institution: "#06b6d4", Country: "#10b981",
  Venue: "#f59e0b", Topic: "#ec4899", Subfield: "#6366f1", Field: "#64748b",
};

const ISSUE_ZH = {
  hop_count_mismatch: "跳数与问题要求不符",
  answer_type_mismatch: "终点实体类型不匹配",
  intent_mismatch: "路径关系与问题语义意图不一致",
  empty_or_singleton_path: "空路径或无证据",
};

let state = {
  selectedMethods: ["ga_astar", "naive_fusion_astar", "caco_full"],
  presets: [],
  currentQueryMeta: null,
  lastResults: [],
  selectedCardIdx: 0,
  loadedDashboard: false,
};

function fmtPct(x) { return (100 * (x || 0)).toFixed(1) + "%"; }

function issueZh(text) {
  for (const k of Object.keys(ISSUE_ZH)) {
    if (text.startsWith(k)) return ISSUE_ZH[k] + (text.includes(":") ? " (" + text.split(":")[1] + ")" : "");
  }
  if (text.startsWith("bridge_grounding_low")) {
    return "桥实体名称未在路径中出现（疑似锚点错链），重合度=" + (text.split(":")[1] || "");
  }
  if (text.startsWith("missing_edge")) return "证据边不存在于知识图谱";
  if (text === "candidate_pool_exhausted_or_budget") return "首轮候选池预算耗尽或全部候选未通过校验";
  return text;
}

// Tab switching
document.querySelectorAll(".nav-tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "dashboard" && !state.loadedDashboard) {
      loadDashboard(false);
    }
  });
});

async function init() {
  renderMethodChips();
  bindControls();
  try {
    const h = await fetch("/api/health").then(r => r.json());
    const ks = h.kg || {};
    document.getElementById("topStats").innerHTML =
      `<span class="pill-stat">实体 ${Number(ks.num_entities || 0).toLocaleString()}</span>` +
      `<span class="pill-stat">关系三元组 ${Number(ks.num_edges || 0).toLocaleString()}</span>` +
      `<span class="pill-stat">OpenAlex 真实图谱</span>` +
      `<span class="pill-stat">${h.artifacts_loaded ? "模型参数已就绪" : "默认参数"}</span>`;

    const p = await fetch("/api/presets").then(r => r.json());
    state.presets = p.presets || [];
    renderPresets();
    if (state.presets.length > 0) {
      applyPreset(state.presets[1] || state.presets[0], false);
    }
  } catch (e) {
    console.error(e);
    document.getElementById("summaryBanner").innerHTML = "初始化失败：" + e.message;
  }
}

function renderMethodChips() {
  const wrap = document.getElementById("methodChips");
  wrap.innerHTML = "";
  ALL_METHODS.forEach(m => {
    const el = document.createElement("span");
    el.className = "chip " + m.cls + (state.selectedMethods.includes(m.id) ? " active" : "");
    el.textContent = m.label;
    el.dataset.mid = m.id;
    el.addEventListener("click", () => {
      const idx = state.selectedMethods.indexOf(m.id);
      if (idx >= 0) {
        if (state.selectedMethods.length <= 1) return;
        state.selectedMethods.splice(idx, 1);
        el.classList.remove("active");
      } else {
        if (state.selectedMethods.length >= 6) {
          alert("最多同时对比 6 个方法（保证演示清晰）");
          return;
        }
        state.selectedMethods.push(m.id);
        el.classList.add("active");
      }
    });
    wrap.appendChild(el);
  });
}

function renderPresets() {
  const row = document.getElementById("presetRow");
  row.innerHTML = "";
  state.presets.forEach((pr, idx) => {
    const card = document.createElement("button");
    card.className = "preset-card";
    card.innerHTML = `<h4>${escapeHtml(pr.title)}</h4><p>${escapeHtml(pr.desc)}</p>`;
    card.addEventListener("click", () => {
      document.querySelectorAll(".preset-card").forEach(c => c.classList.remove("selected"));
      card.classList.add("selected");
      applyPreset(pr, true);
    });
    row.appendChild(card);
  });
}

function applyPreset(pr, autoRun) {
  state.currentQueryMeta = pr;
  document.getElementById("startNameInput").value = pr.start_name + "  (" + pr.start_entity + ")";
  document.getElementById("questionInput").value = pr.question;
  document.getElementById("bridgeInput").value = pr.bridge_text || "";
  document.getElementById("hopSelect").value = String(pr.max_hop || 3);
  document.getElementById("answerTypeSelect").value = pr.answer_type || "Country";
  document.getElementById("noiseSlider").value = Math.round((pr.link_noise_rate || 0) * 100);
  document.getElementById("hallSlider").value = Math.round((pr.sim_hallucination_rate || 0) * 100);
  updateSliderLabels();
  if (pr.methods) {
    state.selectedMethods = pr.methods.slice();
    renderMethodChips();
  }
  if (autoRun) runQuery();
}

function updateSliderLabels() {
  document.getElementById("noiseVal").textContent = document.getElementById("noiseSlider").value + "%";
  document.getElementById("hallVal").textContent = document.getElementById("hallSlider").value + "%";
}

function bindControls() {
  document.getElementById("noiseSlider").addEventListener("input", updateSliderLabels);
  document.getElementById("hallSlider").addEventListener("input", updateSliderLabels);
  document.getElementById("runBtn").addEventListener("click", () => runQuery());
  document.getElementById("randomBtn").addEventListener("click", async () => {
    const it = await fetch("/api/sample").then(r => r.json());
    state.currentQueryMeta = it;
    document.getElementById("startNameInput").value = it.start_name + "  (" + it.start_entity + ")";
    document.getElementById("questionInput").value = it.question;
    document.getElementById("bridgeInput").value = it.bridge_text || "";
    document.getElementById("hopSelect").value = String(it.max_hop || 3);
    document.getElementById("answerTypeSelect").value = it.answer_type || "Country";
    document.querySelectorAll(".preset-card").forEach(c => c.classList.remove("selected"));
    runQuery();
  });
}

function escapeHtml(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

async function runQuery() {
  const btn = document.getElementById("runBtn");
  btn.disabled = true;
  btn.textContent = "⏳ 正在搜索与事实校验…";
  try {
    const meta = state.currentQueryMeta || {};
    const payload = {
      qid: meta.qid || null,
      question: document.getElementById("questionInput").value.trim(),
      start_entity: meta.start_entity || "",
      bridge_text: document.getElementById("bridgeInput").value.trim() || null,
      max_hop: Number(document.getElementById("hopSelect").value),
      answer_type: document.getElementById("answerTypeSelect").value,
      link_noise_rate: Number(document.getElementById("noiseSlider").value) / 100.0,
      sim_hallucination_rate: Number(document.getElementById("hallSlider").value) / 100.0,
      methods: state.selectedMethods,
    };
    const data = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(r => r.json());
    if (data.error) throw new Error(data.error);

    state.lastResults = data.results;
    // Prefer selecting caco_full card by default for graph inspection
    const ci = data.results.findIndex(r => r.method === "caco_full");
    state.selectedCardIdx = ci >= 0 ? ci : 0;
    renderResults(data);
  } catch (e) {
    document.getElementById("summaryBanner").innerHTML =
      `<span style="color:#dc2626;font-weight:600;">运行出错：${escapeHtml(e.message)}</span>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ 开始多方法对比推理";
  }
}

function renderResults(data) {
  const res = data.results || [];
  const grid = document.getElementById("methodCards");
  grid.className = "cards-grid " + (res.length <= 2 ? "cols-2" : res.length <= 3 ? "cols-3" : "cols-4");
  grid.innerHTML = "";

  const cacoR = res.find(r => r.method === "caco_full");
  const baseR = res.find(r => r.method !== "caco_full");
  let verdict = "已完成多方法并行推理对比。";
  if (cacoR && baseR && baseR.has_gold_reference) {
    if (cacoR.hit && !baseR.hit) {
      verdict = `关键对比：基线「${baseR.method_label}」${baseR.abstained ? "未找到答案" : "产生幻觉误答"}，而 CaCoKG ${cacoR.self_corrected ? "经事实校验拦截与自修正后" : "通过事实一致性校验"}输出正确答案。`;
    } else if (!cacoR.hit && cacoR.abstained && !baseR.hit) {
      verdict = `基线「${baseR.method_label}」产生幻觉误答，CaCoKG 拦截不可靠路径并选择安全拒答（未强行编造答案）。`;
    } else if (cacoR.hit && baseR.hit) {
      verdict = `两方法均答对，但 CaCoKG 给出经四重校验与溯源的证据链（扩展 ${cacoR.expansions} 节点 vs ${baseR.expansions}）。`;
    } else {
      verdict = `本题在当前噪声与预算下各方法表现存在差异，可查看下方候选校验日志分析具体原因。`;
    }
  }

  const banner = document.getElementById("summaryBanner");
  banner.innerHTML =
    `<div><div class="verdict-text">${escapeHtml(verdict)}</div>` +
    `<div style="font-size:12px;color:#475569;margin-top:3px;">问题：${escapeHtml(data.question)}</div></div>` +
    `<div style="display:flex;gap:8px;flex-wrap:wrap;">` +
    `<span class="chip active">链接噪声 ${Math.round(data.link_noise_rate * 100)}%</span>` +
    `<span class="chip active">LLM 幻觉率 ${Math.round(data.sim_hallucination_rate * 100)}%</span>` +
    `<span class="chip">跳数 L=${data.max_hop}</span>` +
    `<span class="chip">评分源：${data.guidance_backend === "deepseek" ? "外部 API（显式开启）" : "离线可控模拟器（零外部 API）"}</span>` +
    `</div>`;

  res.forEach((r, idx) => {
    const card = document.createElement("div");
    const isCaco = r.method.startsWith("caco_") || r.method === "caco_full";
    const isAbl = r.method.startsWith("caco_ablation");
    card.className = "method-card" + (idx === state.selectedCardIdx ? " selected" : "") + (isCaco ? " is-caco" : "");

    const badgeCls = isCaco && !isAbl ? "tag-caco" : isAbl ? "tag-abl" : "tag-base";
    const badgeText = isCaco && !isAbl ? "本文完整方法" : isAbl ? "消融变体" : "基线对照";

    let stCls = "status-abstain", stText = "⏸ 拒答 / 未找到可靠答案";
    if (!r.abstained) {
      if (!r.has_gold_reference) { stCls = "status-correct"; stText = "✓ 输出经结构校验的答案"; }
      else if (r.hit) { stCls = "status-correct"; stText = "✓ 推理正确（命中金标）"; }
      else { stCls = "status-wrong"; stText = "✗ 幻觉误答（答案错误）"; }
    }

    const showRef = document.getElementById("showRefCheck").checked && r.has_gold_reference;
    const refHtml = showRef
      ? `<div class="mc-ref">评测参考：${escapeHtml((r.gold_reference_names || []).slice(0, 3).join("；"))}</div>` : "";

    const relChain = (r.best_relations || []).length
      ? `<div style="font-size:11px;color:#475569;margin-bottom:3px;">关系序列：${r.best_relations.map(escapeHtml).join(" → ")}</div>` : "";

    let flagHtml = "";
    if (r.self_corrected) {
      flagHtml = `<div class="corr-flag">⚙ 触发幻觉反馈自修正（去除不可信锚点 + 二次复检）</div>`;
    } else if (isCaco && !isAbl && !r.abstained && r.internal_factcheck_passed) {
      flagHtml = `<div class="corr-flag" style="background:#ecfdf5;color:#047857;">✓ 候选池四重事实校验首轮通过</div>`;
    }

    card.innerHTML = `
      <div class="mc-head">
        <span class="mc-title">${escapeHtml(r.method_label)}</span>
        <span class="mc-badge ${badgeCls}">${badgeText}</span>
      </div>
      <div class="status-pill ${stCls}">${stText}</div>
      <div>
        <div class="mc-answer-label">系统输出答案</div>
        <div class="mc-answer">${r.abstained ? "<span style='color:#b45309;font-size:14px;'>UNKNOWN（安全拒答）</span>" : escapeHtml(r.pred_answer_name || "—")}</div>
      </div>
      ${refHtml}
      <div class="metrics-row">
        <div class="metric-box"><div class="v">${r.expansions}</div><div class="k">扩展/评估数</div></div>
        <div class="metric-box"><div class="v">${r.steps}</div><div class="k">证据跳数</div></div>
        <div class="metric-box"><div class="v">${r.elapsed_ms.toFixed(0)}</div><div class="k">耗时 ms</div></div>
        <div class="metric-box"><div class="v">${r.llm_logical_calls}</div><div class="k">LLM 评分次</div></div>
      </div>
      ${flagHtml}
      <div>
        <div class="mc-answer-label" style="margin-bottom:3px;">证据路径</div>
        <div class="path-box">${relChain}${r.best_path_names.length ? escapeHtml(r.best_path_names.join("  →  ")) : "<span style='color:#94a3b8'>无已验证路径</span>"}</div>
      </div>
      <div class="verb-box">${escapeHtml((r.verbalization && r.verbalization.zh) || "")}</div>
    `;
    card.addEventListener("click", () => {
      state.selectedCardIdx = idx;
      document.querySelectorAll(".method-card").forEach((c, i) => c.classList.toggle("selected", i === idx));
      drawSubgraph(r);
      renderLogs(r);
    });
    grid.appendChild(card);
  });

  const cur = res[state.selectedCardIdx] || res[0];
  if (cur) { drawSubgraph(cur); renderLogs(cur); }
}

function drawSubgraph(r) {
  document.getElementById("graphTitle").textContent = `知识子图：${r.method_label}`;
  const sub = r.subgraph || { nodes: [], links: [] };
  const svg = document.getElementById("graphSvg");

  // Legend
  const typesPresent = [...new Set(sub.nodes.map(n => n.type))];
  document.getElementById("typeLegend").innerHTML = typesPresent.map(t =>
    `<span><i class="dot" style="background:${TYPE_COLORS[t] || "#94a3b8"}"></i>${t}</span>`
  ).join("") + `<span>加粗蓝线 = 选中方法的证据路径</span>`;

  if (!sub.nodes.length) {
    svg.innerHTML = `<text x="490" y="200" text-anchor="middle" fill="#94a3b8" font-size="16">该题未探索到可展示节点</text>`;
    return;
  }

  // Column layout by hop depth relative to path start (fallback to BFS hop on subgraph links)
  const startId = (r.best_path && r.best_path[0]) || sub.nodes[0].id;
  const adj = {};
  sub.nodes.forEach(n => adj[n.id] = []);
  sub.links.forEach(l => { if (adj[l.source]) adj[l.source].push(l.target); });
  const dist = { [startId]: 0 };
  const queue = [startId];
  while (queue.length) {
    const u = queue.shift();
    for (const v of (adj[u] || [])) {
      if (!(v in dist) && dist[u] < 6) { dist[v] = dist[u] + 1; queue.push(v); }
    }
  }
  // Path positions forced to their exact hop index
  (r.best_path || []).forEach((nid, i) => { dist[nid] = i; });

  const layers = {};
  sub.nodes.forEach(n => {
    const d = (n.id in dist) ? dist[n.id] : 0;
    const L = Math.min(4, Math.max(0, d));
    layers[L] = layers[L] || [];
    layers[L].push(n.id);
  });

  const pos = {};
  const maxCols = 5;
  const W = 980, H = 400;
  for (let l = 0; l < maxCols; l++) {
    const ids = (layers[l] || []).slice(0, 10);
    const x = 95 + l * 195;
    ids.forEach((nid, i) => {
      const y = (H / (ids.length + 1)) * (i + 1);
      pos[nid] = { x, y };
    });
  }

  // Only draw nodes positioned & cap clutter to <= 36 nodes
  const placedIds = Object.keys(pos).slice(0, 38);
  const placedSet = new Set(placedIds);
  let svgHtml = `
    <defs>
      <marker id="arrowHl" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
        <path d="M0,0 L8,4 L0,8 z" fill="#4338ca"></path>
      </marker>
      <marker id="arrowDim" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
        <path d="M0,0 L7,3.5 L0,7 z" fill="#cbd5e1"></path>
      </marker>
    </defs>
  `;
  for (let l = 0; l < maxCols; l++) {
    svgHtml += `<text x="${95 + l * 195}" y="20" text-anchor="middle" fill="#94a3b8" font-size="12" font-weight="600">第 ${l} 跳层</text>`;
  }

  // Dim edges first, highlighted after
  const hlLinks = sub.links.filter(l => l.highlight && pos[l.source] && pos[l.target] && placedSet.has(l.source) && placedSet.has(l.target));
  const dimLinks = sub.links.filter(l => !l.highlight && pos[l.source] && pos[l.target] && placedSet.has(l.source) && placedSet.has(l.target)).slice(0, 45);

  dimLinks.forEach(l => {
    const a = pos[l.source], b = pos[l.target];
    svgHtml += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#cbd5e1" stroke-width="1.1" stroke-opacity="0.65" marker-end="url(#arrowDim)"></line>`;
  });
  hlLinks.forEach(l => {
    const a = pos[l.source], b = pos[l.target];
    const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2 - 8;
    svgHtml += `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#4338ca" stroke-width="3.4" marker-end="url(#arrowHl)"></line>`;
    svgHtml += `<rect x="${mx - 34}" y="${my - 11}" width="68" height="17" rx="4" fill="#eef2ff" opacity="0.95"></rect>`;
    svgHtml += `<text x="${mx}" y="${my + 2}" text-anchor="middle" fill="#4338ca" font-size="10.5" font-weight="700">${escapeHtml(l.relation.slice(0, 11))}</text>`;
  });

  placedIds.forEach(nid => {
    const n = sub.nodes.find(x => x.id === nid);
    if (!n || !pos[nid]) return;
    const { x, y } = pos[nid];
    const col = TYPE_COLORS[n.type] || "#94a3b8";
    const label = n.name.length > 19 ? n.name.slice(0, 18) + "…" : n.name;
    const w = Math.max(108, Math.min(172, label.length * 7.2 + 20));
    const fill = n.in_highlight ? "#eef2ff" : "#ffffff";
    const stroke = n.in_highlight ? "#4338ca" : col;
    svgHtml += `<g><title>${escapeHtml(n.name)} [${n.type}]</title>` +
      `<rect x="${x - w / 2}" y="${y - 19}" width="${w}" height="38" rx="9" fill="${fill}" stroke="${stroke}" stroke-width="${n.in_highlight ? 2.2 : 1.4}"></rect>` +
      `<rect x="${x - w / 2}" y="${y - 19}" width="6" height="38" rx="3" fill="${col}"></rect>` +
      `<text x="${x}" y="${y - 2}" text-anchor="middle" fill="#0f172a" font-size="11" font-weight="700">${escapeHtml(label)}</text>` +
      `<text x="${x}" y="${y + 12}" text-anchor="middle" fill="#64748b" font-size="9.5">${escapeHtml(n.type)}</text></g>`;
  });

  svg.innerHTML = svgHtml;
}

function renderLogs(r) {
  document.getElementById("logTitle").textContent = `候选校验与自修正日志（${r.method_label}）`;
  const wrap = document.getElementById("checkLogs");
  let html = "";

  if (r.self_corrected) {
    html += `<div class="log-item fail" style="background:#fffbeb;border-left-color:#f59e0b;">
      <div class="l-title">⚠ 触发幻觉/不一致反馈自修正</div>
      <div style="color:#475569;">第一轮候选池未通过事实一致性校验，反馈原因：</div>
      <div>${(r.feedback_issues || []).map(i => `<span class="issue-tag">${escapeHtml(issueZh(i))}</span>`).join("") || "<span class='issue-tag'>候选预算耗尽</span>"}</div>
      <div style="margin-top:5px;color:#1e3a8a;font-weight:600;">修正动作：解除错误桥锚点依赖 + 下调幻觉评分权重 + 强化对比关系意图 → 二次有预算搜索并用同一严格阈值复检。</div>
    </div>`;
  } else if (!r.abstained && r.internal_factcheck_passed && r.method === "caco_full") {
    html += `<div class="log-item pass" style="background:#f0fdfa;">
      <div class="l-title">✓ 首轮事实一致性校验通过（无需二次重搜）</div>
      <div style="color:#475569;">未盲信上游链接编号，独立验证了路径中确实存在原文提及的桥实体，且关系序列与问题意图一致。</div>
    </div>`;
  }

  if (r.candidate_checks && r.candidate_checks.length) {
    r.candidate_checks.forEach((c, i) => {
      const fc = c.factcheck || {};
      const cls = fc.passed ? "pass" : "fail";
      const issues = (fc.issues || []).map(x => `<span class="issue-tag">${escapeHtml(issueZh(x))}</span>`).join("");
      html += `<div class="log-item ${cls}">
        <div class="l-title">候选 ${i + 1} · 终端答案：${escapeHtml(c.answer_name)} ${fc.passed ? "<span class='ok-tag'>校验通过</span>" : "<span class='issue-tag'>已拦截</span>"}</div>
        <div style="color:#475569;font-size:11.5px;margin-bottom:3px;">路径：${escapeHtml(c.path_names.join(" → "))}</div>
        <div style="color:#64748b;font-size:11px;">关系：${(c.relations || []).map(escapeHtml).join(" → ")} · 启发分 ${c.score}</div>
        <div style="margin-top:3px;">${fc.passed ? `<span class="ok-tag">关系意图=${(fc.checks && fc.checks.intent_sim || 0).toFixed(2)} · 桥名重合=${(fc.checks && fc.checks.anchor_overlap || 0).toFixed(2)}</span>` : issues}</div>
      </div>`;
    });
  } else if (!html) {
    html += `<div class="empty-note" style="font-size:12px;">该方法不启用候选池事实校验分支（属于基线或消融对照），搜索直接按启发分返回首个/最高分终端候选。</div>`;
    if (r.expanded_trace && r.expanded_trace.length) {
      html += `<div style="margin-top:6px;font-size:12px;font-weight:700;color:#334155;">前 12 个扩展状态（按弹出顺序）：</div>`;
      r.expanded_trace.slice(0, 12).forEach((s, i) => {
        html += `<div class="log-item"><div class="l-title">#${i + 1} 节点深度 d=${s.depth}（f=${(s.f || 0).toFixed ? s.f.toFixed(2) : s.f}）</div><div style="font-size:11px;color:#64748b;word-break:break-all;">${escapeHtml(s.node)}</div></div>`;
      });
    }
  }
  wrap.innerHTML = html;
}

/* ---------------- Dashboard ---------------- */

async function loadDashboard(force) {
  const box = document.getElementById("dashboardContent");
  try {
    const data = await fetch("/api/experiments").then(r => r.json());
    state.loadedDashboard = true;
    let html = "";

    const renderTable = (title, rowsObj, mode) => {
      if (!rowsObj) return "";
      const keys = Object.keys(rowsObj).filter(k => typeof rowsObj[k] === "object" && rowsObj[k] && ("Acc" in rowsObj[k] || "ECE" in rowsObj[k] || "HR" in rowsObj[k]));
      if (!keys.length) return "";
      const orderKeys = ["caco_full", "ga_astar", "ga_astar_pool", "ga_astar_soft", "hand_astar", "ml_astar_pool", "naive_fusion_astar", "bfs", "mcts", "caco_ablation_no_contrastive", "caco_ablation_no_calib", "caco_ablation_no_factcheck"];
      keys.sort((a, b) => {
        const ia = orderKeys.indexOf(a), ib = orderKeys.indexOf(b);
        return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib);
      });
      const isAblation = mode === "ablation";
      let t = `<h3 class="section-title">${escapeHtml(title)}</h3><div class="table-wrap"><table>` +
        `<thead><tr><th class="left">方法</th><th>准确率 Acc</th><th>幻觉率 HR ↓</th><th>拒答率 ↓</th><th>非拒答准确率</th><th>评估/扩展计数（口径见正文）</th><th>冗余占比</th><th>有效分支因子 b*</th></tr></thead><tbody>`;
      keys.forEach(k => {
        const m = rowsObj[k];
        const hl = k === "caco_full" && isAblation || (!isAblation && k === "caco_full");
        t += `<tr class="${hl ? "highlight-row" : ""}"><td class="left">${escapeHtml(methodLabelZh(k))}</td>` +
          `<td>${fmtPct(m.Acc)}</td><td>${fmtPct(m.HR)}</td><td>${fmtPct(m.AbstainRate)}</td>` +
          `<td>${fmtPct(m.SelectiveAcc)}</td><td>${(m.Ext || 0).toFixed(1)}</td><td>${fmtPct(m.Redundancy)}</td><td>${(m.b_star || 0).toFixed(2)}</td></tr>`;
      });
      t += `</tbody></table></div>`;
      return t;
    };

    // Main comparison nested by condition
    if (data.main_comparison) {
      const mc = data.main_comparison;
      ["main", "clean", "link_noise"].forEach(cond => {
        if (mc[cond] && mc[cond].caco_full) {
          html += renderTable(condLabel(cond), mc[cond], "main");
        }
      });
      if (!mc.main && mc.caco_full) html += renderTable("主对比实验", mc, "main");
    }
    if (data.ablation) {
      const ab = data.ablation.main || data.ablation.main_condition || data.ablation;
      html += renderTable("消融实验（逐一移除校准 / 对比编码 / 事实校验模块）", ab, "ablation");
    }

    // Curves
    let charts = `<div class="chart-grid">`;
    if (data.hallucination_curve) charts += lineChartCard("大模型模拟幻觉率压力曲线（链接噪声固定 0.2，离线可控模拟）", data.hallucination_curve, ["ga_astar_soft", "naive_fusion_astar", "caco_full"], "x_p_hall");
    if (data.link_noise_curve) charts += lineChartCard("实体链接噪声压力曲线（横轴为错链/丢失概率）", data.link_noise_curve, ["bfs", "ga_astar", "ml_astar_pool", "caco_full"], "x_noise");
    if (data.fewshot_calibration) charts += fewShotCard(data.fewshot_calibration);
    charts += `</div>`;
    html += charts;

    if (data.offline_rag_results) {
      html += offlineRagSection(data.offline_rag_results);
    }

    if (!html.trim()) {
      html = `<div class="empty-note">实验结果 JSON 尚未生成或尚未拷入 results/ 目录。后台批量实验完成后运行汇总脚本并刷新即可展示。</div>`;
    }
    box.innerHTML = html;
    drawAllCharts(data);
  } catch (e) {
    box.innerHTML = `<div class="empty-note">加载失败：${escapeHtml(e.message)}</div>`;
  }
}

function methodLabelZh(id) {
  const map = {
    bfs: "广度优先搜索 BFS", mcts: "蒙特卡洛树搜索 MCTS", hand_astar: "手工启发 A*",
    ga_astar: "GA 优化 A*", ga_astar_pool: "GA-A*（候选池公平对照）", ga_astar_soft: "GA-A* + LLM 软融合",
    ml_astar_pool: "未校准 ML（候选池公平对照）", naive_fusion_astar: "朴素固定权重软融合",
    caco_ablation_no_calib: "CaCoKG w/o 特征/分数校准",
    caco_ablation_no_contrastive: "CaCoKG w/o 对比编码",
    caco_ablation_no_factcheck: "CaCoKG w/o 事实校验",
    caco_full: "CaCoKG（本文完整方法）",
  };
  return map[id] || id;
}

function condLabel(c) {
  const map = { clean: "干净条件（无链接噪声、无幻觉注入）", link_noise: "纯实体链接噪声条件（链接噪声 40%）", main: "主压力条件（链接噪声 30% + 大模型幻觉率 35%）" };
  return map[c] || c;
}

const LINE_COLORS = ["#94a3b8", "#f59e0b", "#ef4444", "#10b981", "#3b82f6", "#4338ca"];

function lineChartCard(title, curveObj, preferredKeys, modeKey) {
  return `<div class="chart-card" id="chart_${modeKey}"><h4>${escapeHtml(title)}</h4><div class="chart-holder"></div></div>`;
}

function drawAllCharts(data) {
  const drawLine = (holderId, obj, methods, xField, yMetric, yLabel, formatPctY) => {
    const el = document.querySelector(`#${holderId} .chart-holder`);
    if (!el || !obj) return;
    const entries = Object.entries(obj).filter(([k, v]) => v && typeof v === "object" && !Array.isArray(v));
    if (!entries.length) return;
    // Sort by numeric key
    entries.sort((a, b) => parseFloat(a[0]) - parseFloat(b[0]));
    const xs = entries.map(([k]) => parseFloat(k));
    const W = 560, H = 260, ml = 52, mr = 18, mt = 20, mb = 42;
    const pw = W - ml - mr, ph = H - mt - mb;
    const allVals = [];
    methods.forEach(m => entries.forEach(([, row]) => {
      if (row && row[m] && typeof row[m][yMetric] === "number") allVals.push(row[m][yMetric]);
    }));
    if (!allVals.length) return;
    const ymin = 0, ymax = formatPctY ? Math.min(1, Math.max(0.4, Math.max(...allVals) * 1.15)) : Math.max(...allVals) * 1.2 + 1;
    const X = v => ml + (xs.length === 1 ? pw / 2 : (v - xs[0]) / ((xs[xs.length - 1] - xs[0]) || 1) * pw);
    const Y = v => mt + ph - (v - ymin) / ((ymax - ymin) || 1) * ph;

    let s = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;">`;
    for (let i = 0; i <= 4; i++) {
      const val = ymin + (ymax - ymin) * (i / 4);
      const yy = Y(val);
      s += `<line x1="${ml}" y1="${yy}" x2="${W - mr}" y2="${yy}" stroke="#e2e8f0"/>`;
      s += `<text x="${ml - 6}" y="${yy + 4}" text-anchor="end" font-size="10" fill="#64748b">${formatPctY ? Math.round(val * 100) + "%" : val.toFixed(1)}</text>`;
    }
    xs.forEach(x => s += `<text x="${X(x)}" y="${H - mb + 16}" text-anchor="middle" font-size="11" fill="#475569">${x}</text>`);
    s += `<text x="${W / 2}" y="${H - 4}" text-anchor="middle" font-size="11" fill="#334155" font-weight="600">${xField}</text>`;
    s += `<text x="14" y="${mt + ph / 2}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 14 ${mt + ph / 2})">${yLabel}</text>`;

    methods.forEach((m, idx) => {
      const pts = [];
      entries.forEach(([k, row]) => {
        if (row && row[m] && typeof row[m][yMetric] === "number") {
          pts.push([X(parseFloat(k)), Y(row[m][yMetric]), row[m][yMetric]]);
        }
      });
      if (!pts.length) return;
      const col = m === "caco_full" ? "#4338ca" : LINE_COLORS[idx % LINE_COLORS.length];
      const d = pts.map((p, i) => (i === 0 ? "M" : "L") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" ");
      s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${m === "caco_full" ? 3 : 2}"/>`;
      pts.forEach(p => s += `<circle cx="${p[0]}" cy="${p[1]}" r="4" fill="${col}"/>`);
    });
    s += `</svg><div class="legend">`;
    methods.forEach((m, idx) => {
      if (!entries.some(([, r]) => r[m])) return;
      const col = m === "caco_full" ? "#4338ca" : LINE_COLORS[idx % LINE_COLORS.length];
      s += `<span><i class="dot" style="background:${col}"></i>${escapeHtml(methodLabelZh(m))}</span>`;
    });
    s += `</div>`;
    el.innerHTML = s;
  };

  if (data.hallucination_curve) {
    drawLine("chart_x_p_hall", data.hallucination_curve, ["ga_astar_soft", "naive_fusion_astar", "caco_full"], "大模型幻觉率 p_hall", "Acc", "答案准确率 Acc", true);
  }
  if (data.link_noise_curve) {
    drawLine("chart_x_noise", data.link_noise_curve, ["bfs", "ga_astar", "ml_astar_pool", "caco_full"], "实体链接噪声率", "Acc", "答案准确率 Acc", true);
  }
}

function fewShotCard(fs) {
  let html = `<div class="chart-card"><h4>小样本目标模式迁移：校准策略与 ECE</h4><div style="max-height:250px;overflow:auto;">`;
  html += `<table style="font-size:12px;"><thead><tr><th>策略</th>`;
  const shots = Object.keys(fs).sort((a, b) => parseFloat(a) - parseFloat(b));
  shots.forEach(s => html += `<th>${s}-shot ECE</th>`);
  html += `</tr></thead><tbody>`;
  const strategies = ["none", "support_bn", "sample_cov", "shrink", "caco_full"];
  const sNames = { none: "不校准（源分布先验）", support_bn: "朴素支持集均值方差 BN", sample_cov: "小样本全协方差白化", shrink: "收缩 FMC + DAR（无温度）", caco_full: "本文交叉验证门控校准组合" };
  strategies.forEach(st => {
    if (!shots.some(s => fs[s] && fs[s][st])) return;
    html += `<tr class="${st === "caco_full" ? "highlight-row" : ""}"><td class="left">${sNames[st]}</td>`;
    shots.forEach(s => {
      const v = fs[s] && fs[s][st] ? (typeof fs[s][st] === "number" ? fs[s][st] : fs[s][st].ECE) : null;
      html += `<td>${v == null ? "—" : (v).toFixed(3)}</td>`;
    });
    html += `</tr>`;
  });
  html += `</tbody></table></div></div>`;
  return html;
}

function offlineRagSection(rag) {
  const ov = rag.overall || {};
  const retr = rag.retrieval_overall || {};
  const byLang = rag.by_language || {};
  const names = {
    B0: "B0 闭卷（无检索模拟基线）",
    B1: "B1 单语基础向量 RAG（未微调）",
    B3: "B3 双语池 + 冻结未训练对比编码",
    M1: "M1 训练后对比编码检索",
    M2: "M2 对比编码 + 重排过滤（仅初稿）",
    M3: "M3 CaCoKG-RAG 完整闭环（校验+一轮修正）",
  };
  const order = ["B0", "B1", "B3", "M1", "M2", "M3"].filter(m => ov[m]);
  let html = `<div class="summary-banner" style="margin-top:6px;"><span><b>XQuAD 低资源文本问答验证（离线受控模拟生成 · 零外部 API）</b>：检索指标为真实索引实测；生成端注入参数公开的模拟客户端（初稿臆造率 0.32），未修改 RAGPipeline 检索/重排/校验/修正代码。</span></div>`;
  html += `<h3 class="section-title">端到端问答表现（四种语言合并，HR 与拒答率联合报告）</h3>`;
  html += `<div class="table-wrap"><table><thead><tr><th class="left">系统</th><th>样本数 n</th><th>F1</th><th>EM</th><th>误答率 HR ↓</th><th>拒答率 ↓</th><th>Selective F1</th><th>召回 HitRate@5</th><th>触发修正率</th><th>净改善/过度修正题数</th></tr></thead><tbody>`;
  order.forEach(m => {
    const d = ov[m];
    html += `<tr class="${m === "M3" ? "highlight-row" : ""}"><td class="left">${names[m]}</td>` +
      `<td>${d.n}</td><td>${(d.F1 || 0).toFixed(3)}</td><td>${(d.EM || 0).toFixed(3)}</td>` +
      `<td>${fmtPct(d.HR)}</td><td>${fmtPct(d.AbstainRate)}</td><td>${(d.SelectiveF1 || 0).toFixed(3)}</td>` +
      `<td>${fmtPct(d["Recall@5"] || 0)}</td><td>${fmtPct(d.RevisionTriggerRate || 0)}</td>` +
      `<td>${d.RevisedBetterCount || 0} / ${d.OverCorrectedWorseCount || 0}</td></tr>`;
  });
  html += `</tbody></table></div>`;

  const rOrder = ["B1", "B3", "M1", "M2"].filter(m => retr[m]);
  if (rOrder.length) {
    html += `<h3 class="section-title">真实检索层指标（平行英文证据命中率与噪声占比）</h3>`;
    html += `<div class="table-wrap"><table><thead><tr><th class="left">检索方案</th><th>HitRate@5</th><th>Recall@5（金标集）</th><th>Recall@20（金标集）</th><th>MRR@10</th><th>平行英文证据 P_hit@5</th><th>Noise@5 ↓</th></tr></thead><tbody>`;
    rOrder.forEach(m => {
      const d = retr[m];
      html += `<tr class="${m === "M2" ? "highlight-row" : ""}"><td class="left">${names[m] || m}</td>` +
        `<td>${fmtPct(d["HitRate@5"])}</td><td>${fmtPct(d["Recall@5_set"])}</td><td>${fmtPct(d["Recall@20_set"])}</td>` +
        `<td>${(d["MRR@10"] || 0).toFixed(3)}</td><td>${fmtPct(d["P_hit@5"])}</td><td>${fmtPct(d["Noise@5"])}</td></tr>`;
    });
    html += `</tbody></table></div>`;
  }

  const langs = Object.keys(byLang);
  if (langs.length && order.length) {
    const lNames = { zh: "中文 ZH", th: "泰语 TH", vi: "越南语 VI", ar: "阿拉伯语 AR" };
    html += `<h3 class="section-title">分语言 F1 / 误答率 HR</h3>`;
    html += `<div class="table-wrap"><table><thead><tr><th class="left">系统</th>`;
    langs.forEach(l => { html += `<th colspan="2">${lNames[l] || l.toUpperCase()}</th>`; });
    html += `</tr><tr>`;
    langs.forEach(() => { html += `<th>F1</th><th>HR ↓</th>`; });
    html += `</tr></thead><tbody>`;
    order.forEach(m => {
      html += `<tr class="${m === "M3" ? "highlight-row" : ""}"><td class="left">${names[m]}</td>`;
      langs.forEach(l => {
        const r = byLang[l] && byLang[l][m];
        html += `<td>${r ? (r.F1 || 0).toFixed(3) : "—"}</td><td>${r ? fmtPct(r.HR) : "—"}</td>`;
      });
      html += `</tr>`;
    });
    html += `</tbody></table></div>`;
  }
  return html;
}

document.addEventListener("DOMContentLoaded", init);
