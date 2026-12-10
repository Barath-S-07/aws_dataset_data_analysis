/* Amazon AI-Powered Business Intelligence Dashboard Frontend */
let STATE = {
  records: [],
  recommendations: [],
  nlpSummary: {},
  outliers: [],
  cleaningSummary: [],
  missingTable: [],
  cleaningActions: [],
  hypothesisTests: [],
  priceTiers: [],
  ovSortCol: null,
  ovSortDir: "desc",
  ovPage: 1,
  pageSize: 12,
};

const CHARTS = {};
const fmtINR = (v) => (v == null ? "-" : "₹" + Math.round(v).toLocaleString("en-IN"));
const fmtInt = (v) => (v == null ? "-" : Math.round(v).toLocaleString("en-IN"));
const ratingCls = (r) => (r >= 4.2 ? "rating-good" : r >= 3.8 ? "rating-mid" : "rating-low");
const escapeHtml = (s) =>
  String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

function destroyChart(id) {
  if (CHARTS[id]) {
    CHARTS[id].destroy();
    delete CHARTS[id];
  }
}

function getFilterParams() {
  return {
    category: document.getElementById("catFilter").value,
    minRating: parseFloat(document.getElementById("ratingFilter").value),
    minDiscount: parseFloat(document.getElementById("discountFilter").value),
    q: document.getElementById("searchFilter").value.trim(),
  };
}

function getFilteredRecords() {
  const { category, minRating, minDiscount, q } = getFilterParams();
  const ql = q.toLowerCase();
  return STATE.records.filter((r) => {
    if (category !== "ALL" && r.main_category !== category) return false;
    if (minRating > 2.0 && (r.rating == null || r.rating < minRating)) return false;
    if ((r.discount_percentage ?? 0) < minDiscount) return false;
    if (
      ql &&
      !(r.product_name || "").toLowerCase().includes(ql) &&
      !(r.product_id || "").toLowerCase().includes(ql)
    ) {
      return false;
    }
    return true;
  });
}

function deduplicateByProductId(rows) {
  const seen = new Set();
  const out = [];
  for (const r of rows) {
    if (!seen.has(r.product_id)) {
      seen.add(r.product_id);
      out.push(r);
    }
  }
  return out;
}

function downloadExport(endpoint) {
  const { category, minRating, minDiscount, q } = getFilterParams();
  const qs = new URLSearchParams({
    category,
    min_rating: String(minRating),
    min_discount: String(minDiscount),
    q,
  });
  window.location.href = `${endpoint}?${qs.toString()}`;
}

function toggleOvSort(col) {
  if (STATE.ovSortCol === col) {
    STATE.ovSortDir = STATE.ovSortDir === "desc" ? "asc" : "desc";
  } else {
    STATE.ovSortCol = col;
    STATE.ovSortDir = "desc";
  }
  STATE.ovPage = 1;
  renderExecutiveOverview(getFilteredRecords());
}

function openProductModal(productId) {
  const r = STATE.records.find((x) => x.product_id === productId);
  if (!r) return;
  const rec = STATE.recommendations.find((x) => x.product_id === productId);
  document.getElementById("modalTitle").textContent = `${r.product_id} — ${r.main_category}`;
  document.getElementById("modalBody").innerHTML = `
    <div style="display:flex; gap:14px; align-items:flex-start;">
      <img src="${escapeHtml(r.img_link || "")}" onerror="this.style.display='none'" style="width:76px;height:76px;object-fit:contain;border:1px solid var(--border);border-radius:8px;padding:4px;" />
      <div>
        <div style="font-weight:700; font-size:14.5px; color:var(--navy);">${escapeHtml(r.product_name)}</div>
        <div style="color:var(--muted); font-size:12px; margin-top:4px;">${escapeHtml(r.category)}</div>
        <div style="margin-top:8px; display:flex; gap:12px; flex-wrap:wrap;">
          <span><strong>Selling:</strong> ${fmtINR(r.discounted_price)}</span>
          <span><strong>MRP:</strong> ${fmtINR(r.actual_price)}</span>
          <span><strong>Discount:</strong> ${r.discount_percentage}%</span>
          <span><strong>Peer Median:</strong> ${fmtINR(r.peer_median_price)}</span>
          <span class="${ratingCls(r.rating || 0)}">★ ${r.rating ?? "-"} (${fmtInt(r.rating_count)} ratings)</span>
        </div>
      </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <span class="pill">Sentiment: ${escapeHtml(r.sentiment_label)} (${r.sentiment_compound})</span>
      <span class="pill ${r.investigation_priority === "High" ? "pill-high" : r.investigation_priority === "Medium" ? "pill-med" : "pill-opp"}">
        Investigation Priority: ${escapeHtml(r.investigation_priority)}
      </span>
      <span class="pill pill-neu">Complaints: ${escapeHtml(r.complaint_themes)}</span>
    </div>
    ${rec ? `<div class="notice"><strong>AI Recommendation (${escapeHtml(rec.rule_triggered)}):</strong> ${escapeHtml(rec.reason)}<br/><strong>Suggested Action:</strong> ${escapeHtml(rec.suggested_action)}</div>` : ""}
    <div>
      <div style="font-weight:700; margin-bottom:4px;">Actual Customer Review Bundle:</div>
      <div class="rec-quote" style="max-height:160px; overflow-y:auto;">${escapeHtml(r.review_content || "No review content.")}</div>
    </div>
  `;
  document.getElementById("productModal").classList.remove("hidden");
}

function renderExecutiveOverview(rows) {
  const uniqueRows = deduplicateByProductId(rows);
  const rated = rows.filter((r) => r.rating != null);
  const avgRating = rated.length ? rated.reduce((s, r) => s + r.rating, 0) / rated.length : 0;
  const totalVotes = rows.reduce((s, r) => s + (r.rating_count || 0), 0);
  const prices = rows.map((r) => r.discounted_price).filter((v) => v != null).sort((a, b) => a - b);
  const avgPrice = prices.length ? prices.reduce((s, v) => s + v, 0) / prices.length : 0;
  const medPrice = prices.length ? prices[Math.floor(prices.length / 2)] : 0;
  const avgDisc = rows.length ? rows.reduce((s, r) => s + (r.discount_percentage || 0), 0) / rows.length : 0;
  const lowRated = uniqueRows.filter((r) => r.rating != null && r.rating < 3.8).length;
  const highEngage = uniqueRows.filter((r) => (r.rating_count || 0) >= 10000).length;

  const kpis = [
    { title: "Product Listings", val: fmtInt(rows.length), sub: `${fmtInt(uniqueRows.length)} unique product IDs`, accent: true },
    { title: "Avg Customer Rating", val: `${avgRating.toFixed(2)} / 5`, sub: `${(totalVotes / 1e6).toFixed(2)}M total ratings` },
    { title: "Avg Selling Price", val: fmtINR(avgPrice), sub: `Median: ${fmtINR(medPrice)}` },
    { title: "Avg Discount %", val: `${avgDisc.toFixed(1)}%`, sub: `${fmtInt(highEngage)} high-engagement (≥10K) · ${fmtInt(lowRated)} low-rated (<3.8★)` },
  ];
  document.getElementById("execKpiGrid").innerHTML = kpis
    .map(
      (k) => `<div class="kpi-card ${k.accent ? "accent" : ""}">
        <div class="kpi-title">${k.title}</div>
        <div class="kpi-value">${k.val}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>`
    )
    .join("");

  // Category count chart
  const catCounts = {};
  rows.forEach((r) => { catCounts[r.main_category] = (catCounts[r.main_category] || 0) + 1; });
  const topCats = Object.entries(catCounts).sort((a, b) => b[1] - a[1]).slice(0, 6);
  destroyChart("ovCatChart");
  CHARTS.ovCatChart = new Chart(document.getElementById("ovCatChart"), {
    type: "bar",
    data: {
      labels: topCats.map((c) => c[0]),
      datasets: [{ data: topCats.map((c) => c[1]), backgroundColor: "#7c3aed", borderRadius: 5 }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  // Rating tier chart
  const buckets = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 };
  rated.forEach((r) => { buckets[Math.min(5, Math.max(1, Math.round(r.rating)))]++; });
  destroyChart("ovRatingChart");
  CHARTS.ovRatingChart = new Chart(document.getElementById("ovRatingChart"), {
    type: "bar",
    data: {
      labels: ["1★", "2★", "3★", "4★", "5★"],
      datasets: [{ data: [1, 2, 3, 4, 5].map((k) => buckets[k]), backgroundColor: "#9b7bf7", borderRadius: 5 }],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  // Category performance comparison (Avg Rating)
  const catStats = {};
  rows.forEach((r) => {
    if (!catStats[r.main_category]) catStats[r.main_category] = { rSum: 0, rCnt: 0, dSum: 0, cnt: 0 };
    catStats[r.main_category].dSum += r.discount_percentage || 0;
    catStats[r.main_category].cnt++;
    if (r.rating != null) {
      catStats[r.main_category].rSum += r.rating;
      catStats[r.main_category].rCnt++;
    }
  });
  const perfCats = Object.entries(catStats).sort((a, b) => b[1].cnt - a[1].cnt).slice(0, 5);
  destroyChart("ovPerfChart");
  CHARTS.ovPerfChart = new Chart(document.getElementById("ovPerfChart"), {
    type: "bar",
    data: {
      labels: perfCats.map((c) => c[0].slice(0, 14)),
      datasets: [
        { label: "Avg Rating", data: perfCats.map((c) => +(c[1].rSum / Math.max(1, c[1].rCnt)).toFixed(2)), backgroundColor: "#7c3aed", yAxisID: "y" },
        { label: "Avg Disc %", data: perfCats.map((c) => +(c[1].dSum / c[1].cnt).toFixed(1)), backgroundColor: "#cbd5e1", yAxisID: "y1" },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: { y: { min: 3, max: 5, position: "left" }, y1: { min: 0, max: 100, position: "right", grid: { drawOnChartArea: false } } },
    },
  });

  // Deduplicated Rankings Table with Pagination
  const mode = document.getElementById("ovListMode").value;
  let ranked = [...uniqueRows];
  if (mode === "most_reviewed") ranked.sort((a, b) => (b.rating_count || 0) - (a.rating_count || 0));
  else if (mode === "top_rated") ranked.sort((a, b) => (b.rating || 0) - (a.rating || 0) || (b.rating_count || 0) - (a.rating_count || 0));
  else if (mode === "highest_discount") ranked.sort((a, b) => (b.discount_percentage || 0) - (a.discount_percentage || 0));
  else if (mode === "attention") {
    ranked = ranked
      .filter((r) => (r.rating != null && r.rating < 3.8) || r.has_complaint)
      .sort((a, b) => (b.complaint_count || 0) - (a.complaint_count || 0) || (a.rating || 5) - (b.rating || 5));
  }
  if (STATE.ovSortCol) {
    const col = STATE.ovSortCol;
    const dir = STATE.ovSortDir === "asc" ? 1 : -1;
    ranked.sort((a, b) => ((a[col] ?? -1) - (b[col] ?? -1)) * dir);
  }

  const totalPages = Math.max(1, Math.ceil(ranked.length / STATE.pageSize));
  STATE.ovPage = Math.min(STATE.ovPage, totalPages);
  const slice = ranked.slice((STATE.ovPage - 1) * STATE.pageSize, STATE.ovPage * STATE.pageSize);

  document.getElementById("ovPageInfo").textContent = `Page ${STATE.ovPage} of ${totalPages} (${fmtInt(ranked.length)} unique products)`;
  document.getElementById("ovTableBody").innerHTML = slice
    .map(
      (r) => `<tr class="clickable" onclick="openProductModal('${r.product_id}')">
        <td><img class="thumb" src="${escapeHtml(r.img_link || "")}" onerror="this.style.display='none'" /><span class="prod-name" title="${escapeHtml(r.product_name)}">${escapeHtml(r.product_name)}</span></td>
        <td>${escapeHtml(r.main_category)}</td>
        <td>${fmtINR(r.discounted_price)}</td>
        <td>${r.discount_percentage}%</td>
        <td class="${ratingCls(r.rating || 0)}">${r.rating != null ? r.rating.toFixed(1) : "-"}</td>
        <td>${fmtInt(r.rating_count)}</td>
        <td><span class="pill ${r.investigation_priority === "High" ? "pill-high" : r.investigation_priority === "Medium" ? "pill-med" : "pill-opp"}">${escapeHtml(r.investigation_priority)}</span></td>
      </tr>`
    )
    .join("");
}

function renderSentimentTab(rows) {
  const pos = rows.filter((r) => r.sentiment_label === "Positive").length;
  const neu = rows.filter((r) => r.sentiment_label === "Neutral").length;
  const neg = rows.filter((r) => r.sentiment_label === "Negative").length;
  const avgComp = rows.length ? rows.reduce((s, r) => s + (r.sentiment_compound || 0), 0) / rows.length : 0;

  document.getElementById("sentKpiGrid").innerHTML = [
    { title: "Positive Bundles", val: `${((pos / Math.max(1, rows.length)) * 100).toFixed(1)}%`, sub: `${fmtInt(pos)} listings`, accent: true },
    { title: "Negative Bundles", val: `${((neg / Math.max(1, rows.length)) * 100).toFixed(1)}%`, sub: `${fmtInt(neg)} listings` },
    { title: "Neutral Bundles", val: `${((neu / Math.max(1, rows.length)) * 100).toFixed(1)}%`, sub: `${fmtInt(neu)} listings` },
    { title: "Avg Compound Score", val: avgComp.toFixed(3), sub: "Scale: -1.0 to +1.0 (lexicon NLP)" },
  ].map((k) => `<div class="kpi-card ${k.accent ? "accent" : ""}"><div class="kpi-title">${k.title}</div><div class="kpi-value">${k.val}</div><div class="kpi-sub">${k.sub}</div></div>`).join("");

  destroyChart("sentDonutChart");
  CHARTS.sentDonutChart = new Chart(document.getElementById("sentDonutChart"), {
    type: "doughnut",
    data: {
      labels: [`Positive (${pos})`, `Neutral (${neu})`, `Negative (${neg})`],
      datasets: [{ data: [pos, neu, neg], backgroundColor: ["#7c3aed", "#94a3b8", "#dc2626"] }],
    },
    options: { responsive: true, maintainAspectRatio: false, cutout: "60%" },
  });

  const catSent = {};
  rows.forEach((r) => {
    if (!catSent[r.main_category]) catSent[r.main_category] = { pos: 0, tot: 0 };
    catSent[r.main_category].tot++;
    if (r.sentiment_label === "Positive") catSent[r.main_category].pos++;
  });
  const cEntries = Object.entries(catSent).sort((a, b) => b[1].tot - a[1].tot);
  destroyChart("sentCatChart");
  CHARTS.sentCatChart = new Chart(document.getElementById("sentCatChart"), {
    type: "bar",
    data: {
      labels: cEntries.map((e) => e[0]),
      datasets: [{ label: "Positive %", data: cEntries.map((e) => +((e[1].pos / e[1].tot) * 100).toFixed(1)), backgroundColor: "#9b7bf7", borderRadius: 5 }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, scales: { x: { min: 0, max: 100 } }, plugins: { legend: { display: false } } },
  });

  const posKw = STATE.nlpSummary.positive_keywords || [];
  const negKw = STATE.nlpSummary.negative_keywords || [];
  document.getElementById("posKeywords").innerHTML = posKw.map((k) => `<span class="kw-tag" style="background:var(--green-soft);color:var(--green);">${escapeHtml(k.keyword)}</span>`).join("");
  document.getElementById("negKeywords").innerHTML = negKw.map((k) => `<span class="kw-tag" style="background:var(--red-soft);color:var(--red);">${escapeHtml(k.keyword)}</span>`).join("");

  const rq = document.getElementById("revSearchInput").value.trim().toLowerCase();
  const revRows = rows.filter((r) => !rq || (r.review_content || "").toLowerCase().includes(rq)).slice(0, 40);
  document.getElementById("revTableBody").innerHTML = revRows
    .map(
      (r) => `<tr class="clickable" onclick="openProductModal('${r.product_id}')">
        <td><span class="prod-name" style="max-width:190px;">${escapeHtml(r.product_name)}</span></td>
        <td><span class="pill ${r.sentiment_label === "Positive" ? "pill-opp" : r.sentiment_label === "Negative" ? "pill-high" : "pill-neu"}">${escapeHtml(r.sentiment_label)}</span></td>
        <td>${r.sentiment_compound}</td>
        <td class="${ratingCls(r.rating || 0)}">${r.rating ?? "-"}</td>
        <td style="font-size:11.5px; color:var(--muted); max-width:340px;">${escapeHtml((r.review_content || "").slice(0, 140))}...</td>
      </tr>`
    )
    .join("");
}

function renderQualityIntelTab(rows) {
  const themeCounts = {};
  rows.forEach((r) => {
    if (!r.complaint_themes || r.complaint_themes === "None") return;
    r.complaint_themes.split(",").map((s) => s.trim()).forEach((t) => {
      themeCounts[t] = (themeCounts[t] || 0) + 1;
    });
  });
  const tEntries = Object.entries(themeCounts).sort((a, b) => b[1] - a[1]);
  destroyChart("complaintThemeChart");
  CHARTS.complaintThemeChart = new Chart(document.getElementById("complaintThemeChart"), {
    type: "bar",
    data: {
      labels: tEntries.map((e) => e[0]),
      datasets: [{ data: tEntries.map((e) => e[1]), backgroundColor: "#dc2626", borderRadius: 5 }],
    },
    options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });

  const prioCounts = { High: 0, Medium: 0, Low: 0 };
  rows.forEach((r) => { prioCounts[r.investigation_priority] = (prioCounts[r.investigation_priority] || 0) + 1; });
  destroyChart("priorityChart");
  CHARTS.priorityChart = new Chart(document.getElementById("priorityChart"), {
    type: "doughnut",
    data: {
      labels: [`High (${prioCounts.High})`, `Medium (${prioCounts.Medium})`, `Low (${prioCounts.Low})`],
      datasets: [{ data: [prioCounts.High, prioCounts.Medium, prioCounts.Low], backgroundColor: ["#dc2626", "#d97706", "#16a34a"] }],
    },
    options: { responsive: true, maintainAspectRatio: false, cutout: "58%" },
  });

  const flagged = deduplicateByProductId(rows)
    .filter((r) => r.has_complaint || (r.rating != null && r.rating < 3.8))
    .sort((a, b) => (b.complaint_count || 0) - (a.complaint_count || 0) || (a.rating || 5) - (b.rating || 5))
    .slice(0, 40);

  document.getElementById("qualityIntelBody").innerHTML = flagged
    .map((r) => {
      const action = r.complaint_count > 0
        ? `Investigate ${r.complaint_themes} reports; audit QA & listing specs.`
        : "Review recent negative feedback for rating drop drivers.";
      return `<tr class="clickable" onclick="openProductModal('${r.product_id}')">
        <td><span class="prod-name" style="max-width:200px;">${escapeHtml(r.product_name)}</span></td>
        <td>${escapeHtml(r.main_category)}</td>
        <td class="${ratingCls(r.rating || 0)}">${r.rating ?? "-"}</td>
        <td><span class="pill ${r.investigation_priority === "High" ? "pill-high" : "pill-med"}">${escapeHtml(r.investigation_priority)}</span></td>
        <td>${escapeHtml(r.complaint_themes)}</td>
        <td style="font-size:11.5px;">${escapeHtml(action)}</td>
      </tr>`;
    })
    .join("");
}

function renderPricingTab(rows) {
  const groups = {};
  rows.forEach((r) => {
    if (!groups[r.main_category]) groups[r.main_category] = [];
    groups[r.main_category].push(r.discount_percentage || 0);
  });
  const catDisc = Object.entries(groups).map(([k, arr]) => {
    const s = [...arr].sort((a, b) => a - b);
    const mean = s.reduce((a, b) => a + b, 0) / s.length;
    const med = s[Math.floor(s.length / 2)];
    return { cat: k, mean, med };
  }).sort((a, b) => b.mean - a.mean);

  destroyChart("pricingCatChart");
  CHARTS.pricingCatChart = new Chart(document.getElementById("pricingCatChart"), {
    type: "bar",
    data: {
      labels: catDisc.map((c) => c.cat),
      datasets: [
        { label: "Mean Disc %", data: catDisc.map((c) => +c.mean.toFixed(1)), backgroundColor: "#7c3aed" },
        { label: "Median Disc %", data: catDisc.map((c) => +c.med.toFixed(1)), backgroundColor: "#94a3b8" },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });

  const pts = rows.filter((r) => r.rating != null).slice(0, 450).map((r) => ({ x: r.discount_percentage, y: r.rating }));
  destroyChart("pricingScatterChart");
  CHARTS.pricingScatterChart = new Chart(document.getElementById("pricingScatterChart"), {
    type: "scatter",
    data: { datasets: [{ label: "Products", data: pts, backgroundColor: "rgba(124,58,237,0.5)", pointRadius: 3.5 }] },
    options: { responsive: true, maintainAspectRatio: false, scales: { x: { min: 0, max: 100 }, y: { min: 2, max: 5 } }, plugins: { legend: { display: false } } },
  });

  const peerRows = deduplicateByProductId(rows).filter((r) => r.peer_median_price != null).slice(0, 30);
  document.getElementById("peerPriceBody").innerHTML = peerRows
    .map((r) => {
      const diff = r.price_vs_peers_pct ?? 0;
      const cls = diff > 30 ? "rating-low" : diff < -20 ? "rating-good" : "";
      return `<tr class="clickable" onclick="openProductModal('${r.product_id}')">
        <td><span class="prod-name" style="max-width:170px;">${escapeHtml(r.product_name)}</span></td>
        <td>${fmtINR(r.discounted_price)}</td>
        <td>${fmtINR(r.peer_median_price)}</td>
        <td class="${cls}">${diff > 0 ? "+" : ""}${diff}%</td>
        <td class="${ratingCls(r.rating || 0)}">${r.rating ?? "-"}</td>
      </tr>`;
    })
    .join("");

  document.getElementById("outliersBody").innerHTML = (STATE.outliers || [])
    .map((o) => `<tr>
      <td><strong>${escapeHtml(o.feature)}</strong></td>
      <td>${o.q1}</td><td>${o.q3}</td><td>${o.upper_fence}</td>
      <td>${o.outlier_count} (${o.outlier_pct}%)</td>
      <td style="font-size:11.5px;">${escapeHtml(o.classification)}</td>
    </tr>`)
    .join("");

  document.getElementById("priceTiersBody").innerHTML = (STATE.priceTiers || [])
    .map((t) => `<tr>
      <td><strong>${escapeHtml(t.price_tier)}</strong></td>
      <td>${fmtInt(t.product_count)}</td>
      <td class="${ratingCls(t.avg_rating || 0)}">${t.avg_rating ?? "-"}</td>
      <td>${t.avg_discount_pct}%</td>
      <td>${fmtInt(t.median_rating_count)}</td>
    </tr>`)
    .join("");

  document.getElementById("hypothesisBody").innerHTML = (STATE.hypothesisTests || [])
    .map((h) => `<tr>
      <td><strong>${escapeHtml(h.pair)}</strong><br/><span style="font-size:11px;color:var(--muted);">${escapeHtml(h.hypothesis_context)}</span></td>
      <td>${fmtInt(h.n)}</td>
      <td><strong>${h.spearman_rho}</strong></td>
      <td style="font-family:monospace;font-size:11.5px;">${h.p_value}</td>
      <td><span class="pill ${h.significant_at_0_05 ? "pill-opp" : "pill-neu"}">${h.significant_at_0_05 ? "Yes (p<0.05)" : "No"}</span></td>
    </tr>`)
    .join("");
}

function renderCategoriesTab(rows) {
  const groups = {};
  rows.forEach((r) => {
    const k = r.main_category;
    if (!groups[k]) groups[k] = [];
    groups[k].push(r);
  });
  const summary = Object.entries(groups).map(([cat, list]) => {
    const ratings = list.map((x) => x.rating).filter((v) => v != null).sort((a, b) => a - b);
    const avgR = ratings.length ? ratings.reduce((a, b) => a + b, 0) / ratings.length : 0;
    const medR = ratings.length ? ratings[Math.floor(ratings.length / 2)] : 0;
    const avgP = list.reduce((a, x) => a + (x.discounted_price || 0), 0) / list.length;
    const avgD = list.reduce((a, x) => a + (x.discount_percentage || 0), 0) / list.length;
    const posPct = (list.filter((x) => x.sentiment_label === "Positive").length / list.length) * 100;
    const compPct = (list.filter((x) => x.has_complaint).length / list.length) * 100;
    return { cat, count: list.length, avgR, medR, avgP, avgD, posPct, compPct };
  }).sort((a, b) => b.count - a.count);

  document.getElementById("catSummaryBody").innerHTML = summary
    .map((c) => `<tr>
      <td><strong>${escapeHtml(c.cat)}</strong></td>
      <td>${fmtInt(c.count)}</td>
      <td class="${ratingCls(c.avgR)}">${c.avgR.toFixed(2)}</td>
      <td>${c.medR.toFixed(2)}</td>
      <td>${fmtINR(c.avgP)}</td>
      <td>${c.avgD.toFixed(1)}%</td>
      <td>${c.posPct.toFixed(1)}%</td>
      <td>${c.compPct.toFixed(1)}%</td>
    </tr>`)
    .join("");

  const sel = document.getElementById("catExplorerSelect");
  const current = sel.value;
  sel.innerHTML = summary.map((c) => `<option value="${escapeHtml(c.cat)}">${escapeHtml(c.cat)} (${c.count})</option>`).join("");
  if (current && summary.some((c) => c.cat === current)) sel.value = current;

  const chosen = sel.value;
  const catProds = deduplicateByProductId(rows.filter((r) => r.main_category === chosen)).slice(0, 35);
  document.getElementById("catExplorerBody").innerHTML = catProds
    .map((r) => `<tr class="clickable" onclick="openProductModal('${r.product_id}')">
      <td><span class="prod-name" style="max-width:220px;">${escapeHtml(r.product_name)}</span></td>
      <td>${escapeHtml(r.sub_category)}</td>
      <td>${fmtINR(r.discounted_price)}</td>
      <td>${r.discount_percentage}%</td>
      <td class="${ratingCls(r.rating || 0)}">${r.rating ?? "-"}</td>
      <td>${escapeHtml(r.sentiment_label)}</td>
    </tr>`)
    .join("");
}

function renderRecommendationsTab(rows) {
  const validPids = new Set(rows.map((r) => r.product_id));
  const prioF = document.getElementById("recPriorityFilter").value;
  const ruleF = document.getElementById("recRuleFilter").value;

  const filteredRecs = STATE.recommendations.filter((rec) => {
    if (!validPids.has(rec.product_id)) return false;
    if (prioF !== "ALL" && rec.priority !== prioF) return false;
    if (ruleF !== "ALL" && rec.rule_triggered !== ruleF) return false;
    return true;
  });

  document.getElementById("recCountSub").textContent = `Showing ${fmtInt(filteredRecs.length)} evidence-backed recommendations (unique products)`;
  document.getElementById("recCardsGrid").innerHTML = filteredRecs.slice(0, 36).map((rec) => {
    const pCls = rec.priority === "High" ? "pill-high" : rec.priority === "Medium" ? "pill-med" : "pill-opp";
    return `<div class="rec-card">
      <div class="card-header">
        <span class="pill ${pCls}">${escapeHtml(rec.priority)} · ${escapeHtml(rec.rule_triggered)}</span>
        <span class="pill pill-neu">Evidence: ${escapeHtml(rec.evidence_strength)}</span>
      </div>
      <div style="font-weight:700; font-size:13.5px; color:var(--navy); cursor:pointer;" onclick="openProductModal('${rec.product_id}')">
        ${escapeHtml(rec.product_name)}
      </div>
      <div style="font-size:12px; color:var(--muted);">
        ${escapeHtml(rec.main_category)} · ★ ${rec.rating ?? "-"} (${fmtInt(rec.rating_count)} ratings) · ${fmtINR(rec.discounted_price)} (${rec.discount_percentage}% off)
      </div>
      <div style="font-size:12.5px;"><strong>Why:</strong> ${escapeHtml(rec.reason)}</div>
      <div style="font-size:12.5px; color:var(--purple);"><strong>Suggested Action:</strong> ${escapeHtml(rec.suggested_action)}</div>
      <div class="rec-quote">"${escapeHtml(rec.supporting_review_excerpt)}"</div>
    </div>`;
  }).join("");
}

function renderDataAuditTab() {
  document.getElementById("auditComparisonBody").innerHTML = (STATE.cleaningSummary || [])
    .map((r) => `<tr><td><strong>${escapeHtml(r.metric)}</strong></td><td>${fmtInt(r.before_cleaning)}</td><td style="color:var(--green);font-weight:700;">${fmtInt(r.after_cleaning)}</td></tr>`)
    .join("");
  document.getElementById("auditActionsBody").innerHTML = (STATE.cleaningActions || [])
    .map((a) => `<tr><td><strong>${escapeHtml(a.step)}</strong></td><td>${escapeHtml(a.action)}</td><td style="color:var(--muted);font-size:11.5px;">${escapeHtml(a.rationale)}</td></tr>`)
    .join("");
  document.getElementById("auditMissingBody").innerHTML = (STATE.missingTable || [])
    .map((m) => `<tr>
      <td><code>${escapeHtml(m.column_name)}</code></td>
      <td>${m.missing_count}</td>
      <td>${m.missing_percentage}%</td>
      <td>${m.whitespace_only_count}</td>
      <td>${m.placeholder_count}</td>
      <td>${escapeHtml(m.dtype)}</td>
      <td style="font-size:11.5px;">${escapeHtml(m.recommended_handling_method)}</td>
    </tr>`)
    .join("");
}

function refreshDashboard() {
  const rows = getFilteredRecords();
  document.getElementById("filteredBadge").textContent = `Showing ${fmtInt(rows.length)} listings`;
  renderExecutiveOverview(rows);
  renderSentimentTab(rows);
  renderQualityIntelTab(rows);
  renderPricingTab(rows);
  renderCategoriesTab(rows);
  renderRecommendationsTab(rows);
}

async function init() {
  const res = await fetch("/api/data");
  const data = await res.json();
  STATE.records = data.records || [];
  STATE.recommendations = data.recommendations || [];
  STATE.nlpSummary = data.nlp_summary || {};
  STATE.outliers = data.outliers_summary || [];
  STATE.cleaningSummary = data.cleaning_summary || [];
  STATE.missingTable = data.missing_table || [];
  STATE.cleaningActions = data.cleaning_actions || [];
  STATE.hypothesisTests = data.hypothesis_tests || [];
  STATE.priceTiers = data.price_tiers || [];

  const cats = [...new Set(STATE.records.map((r) => r.main_category).filter(Boolean))].sort();
  const catSel = document.getElementById("catFilter");
  cats.forEach((c) => {
    const o = document.createElement("option");
    o.value = c; o.textContent = c;
    catSel.appendChild(o);
  });

  const rules = [...new Set(STATE.recommendations.map((r) => r.rule_triggered).filter(Boolean))].sort();
  const ruleSel = document.getElementById("recRuleFilter");
  rules.forEach((ru) => {
    const o = document.createElement("option");
    o.value = ru; o.textContent = ru;
    ruleSel.appendChild(o);
  });

  document.getElementById("sidebarTotal").textContent = fmtInt(STATE.records.length);
  renderDataAuditTab();
  refreshDashboard();
}

// Navigation
const TAB_TITLES = {
  overview: ["Executive Business Overview", "Portfolio KPIs, category performance, top-rated & attention-required products"],
  sentiment: ["Customer Reviews & Sentiment", "NLP sentiment scoring, TF-IDF keywords, and searchable review evidence"],
  quality_intel: ["Product Quality Intelligence", "Complaint theme detection, investigation priority, and seller guidance"],
  pricing: ["Pricing & Discount Intelligence", "Category discount patterns, TF-IDF peer price benchmarking, and IQR outliers"],
  categories: ["Category & Market Analysis", "Category performance metrics and interactive product exploration"],
  recommendations: ["AI Business Recommendation Engine", "Evidence-backed product actions with supporting review excerpts"],
  data_audit: ["Data Quality Audit", "Reproducible cleaning pipeline, duplicate resolution, and review alignment audit"],
  reports: ["Business Reports & Export", "Download filter-aware CSV datasets, Markdown reports, and printable views"],
};

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
    document.getElementById(`tab-${tab}`).classList.remove("hidden");
    document.getElementById("pageTitle").textContent = TAB_TITLES[tab][0];
    document.getElementById("pageSubtitle").textContent = TAB_TITLES[tab][1];
  });
});

// Global filter bindings
document.getElementById("catFilter").addEventListener("change", () => { STATE.ovPage = 1; refreshDashboard(); });
document.getElementById("ratingFilter").addEventListener("input", (e) => {
  document.getElementById("ratingFilterVal").textContent = parseFloat(e.target.value).toFixed(1);
  STATE.ovPage = 1; refreshDashboard();
});
document.getElementById("discountFilter").addEventListener("input", (e) => {
  document.getElementById("discountFilterVal").textContent = `${e.target.value}%`;
  STATE.ovPage = 1; refreshDashboard();
});
document.getElementById("searchFilter").addEventListener("input", () => { STATE.ovPage = 1; refreshDashboard(); });
document.getElementById("resetBtn").addEventListener("click", () => {
  document.getElementById("catFilter").value = "ALL";
  document.getElementById("ratingFilter").value = "2.0";
  document.getElementById("ratingFilterVal").textContent = "2.0";
  document.getElementById("discountFilter").value = "0";
  document.getElementById("discountFilterVal").textContent = "0%";
  document.getElementById("searchFilter").value = "";
  STATE.ovPage = 1; refreshDashboard();
});

// Tab-specific controls
document.getElementById("ovListMode").addEventListener("change", () => { STATE.ovPage = 1; renderExecutiveOverview(getFilteredRecords()); });
document.getElementById("ovPrevBtn").addEventListener("click", () => { if (STATE.ovPage > 1) { STATE.ovPage--; renderExecutiveOverview(getFilteredRecords()); } });
document.getElementById("ovNextBtn").addEventListener("click", () => { STATE.ovPage++; renderExecutiveOverview(getFilteredRecords()); });
document.getElementById("revSearchInput").addEventListener("input", () => renderSentimentTab(getFilteredRecords()));
document.getElementById("catExplorerSelect").addEventListener("change", () => renderCategoriesTab(getFilteredRecords()));
document.getElementById("recPriorityFilter").addEventListener("change", () => renderRecommendationsTab(getFilteredRecords()));
document.getElementById("recRuleFilter").addEventListener("change", () => renderRecommendationsTab(getFilteredRecords()));
document.getElementById("modalCloseBtn").addEventListener("click", () => document.getElementById("productModal").classList.add("hidden"));
document.getElementById("productModal").addEventListener("click", (e) => { if (e.target.id === "productModal") e.target.classList.add("hidden"); });

init();
