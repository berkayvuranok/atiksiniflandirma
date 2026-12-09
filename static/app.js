const state = {
  modelType: "finetune",
  camMode: "overlay",
  camOpacity: 0.65,
  currentFile: null,
  currentImageUrl: null,
  lastResponse: null,
  samples: [],
  sampleFilter: "all",
  history: [],
  metricsData: null,
  chartMetric: "acc",
};

const els = {
  statusPill: document.getElementById("status-pill"),
  deviceLabel: document.getElementById("device-label"),
  navTabs: document.querySelectorAll(".nav-tab"),
  views: {
    classify: document.getElementById("view-classify"),
    metrics: document.getElementById("view-metrics"),
  },
  modelSelector: document.getElementById("model-selector"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  browseBtn: document.getElementById("browse-btn"),
  viewer: document.getElementById("viewer"),
  viewerCanvas: document.getElementById("viewer-canvas"),
  previewImg: document.getElementById("preview-img"),
  previewImgCopy: document.getElementById("preview-img-copy"),
  gradcamOverlay: document.getElementById("gradcam-overlay"),
  gradcamOverlayCopy: document.getElementById("gradcam-overlay-copy"),
  framePrimary: document.getElementById("frame-primary"),
  frameSecondary: document.getElementById("frame-secondary"),
  frameTagPrimary: document.getElementById("frame-tag-primary"),
  loadingScrim: document.getElementById("loading-scrim"),
  camMode: document.getElementById("cam-mode"),
  camOpacity: document.getElementById("cam-opacity"),
  camOpacityVal: document.getElementById("cam-opacity-val"),
  opacityControl: document.getElementById("opacity-control"),
  uploadAnotherBtn: document.getElementById("upload-another-btn"),
  resetBtn: document.getElementById("reset-btn"),
  sampleFilters: document.getElementById("sample-filters"),
  samplesGrid: document.getElementById("samples-grid"),
  addSampleBtn: document.getElementById("add-sample-btn"),
  sampleFileInput: document.getElementById("sample-file-input"),
  imageMeta: document.getElementById("image-meta"),
  resultEmpty: document.getElementById("result-empty"),
  resultContent: document.getElementById("result-content"),
  predDot: document.getElementById("pred-dot"),
  predModelName: document.getElementById("pred-model-name"),
  predLatency: document.getElementById("pred-latency"),
  predTr: document.getElementById("pred-tr"),
  predEn: document.getElementById("pred-en"),
  predConf: document.getElementById("pred-conf"),
  predBin: document.getElementById("pred-bin"),
  predNote: document.getElementById("pred-note"),
  abCard: document.getElementById("ab-card"),
  abAgreement: document.getElementById("ab-agreement"),
  abGrid: document.getElementById("ab-grid"),
  probsList: document.getElementById("probs-list"),
  historyCard: document.getElementById("history-card"),
  historyStrip: document.getElementById("history-strip"),
  clearHistoryBtn: document.getElementById("clear-history-btn"),
  kpiFinetune: document.getElementById("kpi-finetune"),
  kpiFeature: document.getElementById("kpi-feature"),
  chartMetricToggle: document.getElementById("chart-metric-toggle"),
  chartWrap: document.getElementById("chart-wrap"),
  reportsGrid: document.getElementById("reports-grid"),
  lightbox: document.getElementById("lightbox"),
  lightboxBackdrop: document.getElementById("lightbox-backdrop"),
  lightboxClose: document.getElementById("lightbox-close"),
  lightboxTitle: document.getElementById("lightbox-title"),
  lightboxImg: document.getElementById("lightbox-img"),
};

async function init() {
  bindEvents();
  await Promise.all([checkHealth(), loadSamples(), loadMetrics()]);
}

function bindEvents() {
  els.navTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.view;
      els.navTabs.forEach((t) => t.classList.toggle("is-active", t === tab));
      Object.entries(els.views).forEach(([k, el]) =>
        el.classList.toggle("is-active", k === target)
      );
    });
  });

  els.modelSelector.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.modelType = btn.dataset.model;
    els.modelSelector
      .querySelectorAll(".seg-btn")
      .forEach((b) => b.classList.toggle("is-active", b === btn));
    if (state.currentFile) {
      runPrediction(state.currentFile, state.currentImageUrl);
    }
  });

  els.browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    els.fileInput.click();
  });

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.add("is-dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    els.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("is-dragover");
    });
  });
  els.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    els.viewerCanvas.addEventListener(evt, (e) => {
      e.preventDefault();
    });
  });
  els.viewerCanvas.addEventListener("drop", (e) => {
    e.preventDefault();
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  window.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((i) =>
      i.type.startsWith("image/")
    );
    if (item) {
      const file = item.getAsFile();
      if (file) handleFile(file);
    }
  });

  els.camMode.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.camMode = btn.dataset.cam;
    els.camMode
      .querySelectorAll(".seg-btn")
      .forEach((b) => b.classList.toggle("is-active", b === btn));
    applyCamView();
  });

  els.camOpacity.addEventListener("input", (e) => {
    state.camOpacity = Number(e.target.value) / 100;
    els.camOpacityVal.textContent = `%${e.target.value}`;
    els.gradcamOverlay.style.opacity = state.camOpacity;
    els.gradcamOverlayCopy.style.opacity = state.camOpacity;
  });

  els.uploadAnotherBtn.addEventListener("click", () => {
    els.fileInput.click();
  });

  els.addSampleBtn.addEventListener("click", () => {
    els.sampleFileInput.click();
  });

  els.sampleFileInput.addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    await uploadUserSamples(files);
    els.sampleFileInput.value = "";
  });

  els.resetBtn.addEventListener("click", () => {
    state.currentFile = null;
    state.currentImageUrl = null;
    els.fileInput.value = "";
    els.viewer.classList.add("is-hidden");
    els.dropzone.classList.remove("is-hidden");
    els.resultContent.classList.add("is-hidden");
    els.resultEmpty.classList.remove("is-hidden");
    els.imageMeta.textContent = "—";
    document
      .querySelectorAll(".sample-tile.is-selected")
      .forEach((t) => t.classList.remove("is-selected"));
  });

  els.sampleFilters.addEventListener("click", (e) => {
    const pill = e.target.closest(".pill");
    if (!pill) return;
    state.sampleFilter = pill.dataset.filter;
    els.sampleFilters
      .querySelectorAll(".pill")
      .forEach((p) => p.classList.toggle("is-active", p === pill));
    renderSamples();
  });

  els.clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  els.chartMetricToggle.addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    state.chartMetric = btn.dataset.metric;
    els.chartMetricToggle
      .querySelectorAll(".seg-btn")
      .forEach((b) => b.classList.toggle("is-active", b === btn));
    renderMetricsChart();
  });

  els.lightboxBackdrop.addEventListener("click", closeLightbox);
  els.lightboxClose.addEventListener("click", closeLightbox);
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    els.deviceLabel.textContent = `Hazır (${data.device})`;
    els.statusPill.classList.remove("is-error");
  } catch {
    els.deviceLabel.textContent = "Bağlantı yok";
    els.statusPill.classList.add("is-error");
  }
}

async function handleFile(file) {
  const url = URL.createObjectURL(file);
  document
    .querySelectorAll(".sample-tile.is-selected")
    .forEach((t) => t.classList.remove("is-selected"));
  await runPrediction(file, url);
}

async function runPrediction(file, previewUrl) {
  state.currentFile = file;
  state.currentImageUrl = previewUrl;

  els.dropzone.classList.add("is-hidden");
  els.viewer.classList.remove("is-hidden");
  els.previewImg.src = previewUrl;
  els.previewImgCopy.src = previewUrl;
  els.loadingScrim.classList.remove("is-hidden");

  const form = new FormData();
  form.append("file", file);
  form.append("model_type", state.modelType);
  form.append("include_gradcam", "true");

  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    if (!res.ok) throw new Error("Tahmin hatası");
    const data = await res.json();
    state.lastResponse = data;
    renderPrediction(data, previewUrl);
    pushHistory(file, previewUrl, data);
  } catch (err) {
    console.error(err);
    els.imageMeta.textContent = "Hata oluştu";
  } finally {
    els.loadingScrim.classList.add("is-hidden");
  }
}

function renderPrediction(data, previewUrl) {
  const preds = data.predictions;
  const primaryKey = preds.finetune ? "finetune" : "feature";
  const primary = preds[primaryKey];

  els.imageMeta.textContent = `${data.image_size.width}×${data.image_size.height}px · ${data.device}`;
  els.resultEmpty.classList.add("is-hidden");
  els.resultContent.classList.remove("is-hidden");

  els.predDot.style.background = primary.color;
  els.predModelName.textContent =
    primaryKey === "finetune" ? "RESNET-18 FINETUNE" : "RESNET-18 FEATURE EXT.";
  els.predLatency.textContent = `${primary.inference_ms} ms`;
  els.predTr.textContent = primary.predicted_tr;
  els.predEn.textContent = `class: ${primary.predicted_key}`;
  els.predConf.textContent = `%${(primary.confidence * 100).toFixed(1)}`;
  els.predBin.textContent = primary.bin;
  els.predNote.textContent = primary.note;

  if (data.gradcam_png) {
    els.gradcamOverlay.src = data.gradcam_png;
    els.gradcamOverlayCopy.src = data.gradcam_png;
  }
  applyCamView();

  // Probability bars
  els.probsList.innerHTML = primary.probabilities
    .map((item) => {
      const pct = (item.probability * 100).toFixed(1);
      return `
        <div class="prob-row">
          <div class="prob-label">
            <i style="background:${item.color}"></i>
            <span>${item.label_tr}</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill" style="width:${pct}%;background:${item.color}"></div>
          </div>
          <span class="prob-pct mono">%${pct}</span>
        </div>
      `;
    })
    .join("");

  // A/B Comparison
  if (preds.finetune && preds.feature) {
    els.abCard.classList.remove("is-hidden");
    const same = preds.finetune.predicted_key === preds.feature.predicted_key;
    els.abAgreement.textContent = same ? "Aynı sınıf" : "Farklı tahmin";
    els.abGrid.innerHTML = [
      { title: "Fine-Tuned (Deney 2)", p: preds.finetune },
      { title: "Feature Ext. (Deney 1)", p: preds.feature },
    ]
      .map(
        ({ title, p }) => `
        <div class="ab-cell">
          <div class="ab-cell-head">${title}</div>
          <div class="ab-cell-val" style="color:${p.color}">${p.predicted_tr}</div>
          <div class="ab-cell-pct mono">%${(p.confidence * 100).toFixed(1)} · ${p.inference_ms} ms</div>
        </div>
      `
      )
      .join("");
  } else {
    els.abCard.classList.add("is-hidden");
  }
}

function applyCamView() {
  const mode = state.camMode;
  if (mode === "original") {
    els.viewerCanvas.classList.remove("is-side-by-side");
    els.frameSecondary.classList.add("is-hidden");
    els.gradcamOverlay.classList.add("is-hidden");
    els.frameTagPrimary.textContent = "ORİJİNAL";
    els.opacityControl.classList.add("is-hidden");
  } else if (mode === "overlay") {
    els.viewerCanvas.classList.remove("is-side-by-side");
    els.frameSecondary.classList.add("is-hidden");
    els.gradcamOverlay.classList.remove("is-hidden");
    els.gradcamOverlay.style.opacity = state.camOpacity;
    els.frameTagPrimary.textContent = "GRAD-CAM";
    els.opacityControl.classList.remove("is-hidden");
  } else {
    els.viewerCanvas.classList.add("is-side-by-side");
    els.frameSecondary.classList.remove("is-hidden");
    els.gradcamOverlay.classList.add("is-hidden");
    els.gradcamOverlayCopy.classList.remove("is-hidden");
    els.gradcamOverlayCopy.style.opacity = state.camOpacity;
    els.frameTagPrimary.textContent = "ORİJİNAL";
    els.opacityControl.classList.remove("is-hidden");
  }
}

function pushHistory(file, previewUrl, data) {
  const preds = data.predictions;
  const primary = preds.finetune || preds.feature;
  state.history.unshift({
    file,
    previewUrl,
    data,
    label: primary.predicted_tr,
    pct: (primary.confidence * 100).toFixed(0),
  });
  state.history = state.history.slice(0, 8);
  renderHistory();
}

function renderHistory() {
  if (!state.history.length) {
    els.historyCard.classList.add("is-hidden");
    return;
  }
  els.historyCard.classList.remove("is-hidden");
  els.historyStrip.innerHTML = "";
  state.history.forEach((item) => {
    const btn = document.createElement("button");
    btn.className = "history-item";
    btn.type = "button";
    btn.innerHTML = `
      <img src="${item.previewUrl}" alt="${item.label}" />
      <span class="mono">${item.label} %${item.pct}</span>
    `;
    btn.addEventListener("click", () => {
      state.currentFile = item.file;
      state.currentImageUrl = item.previewUrl;
      els.previewImg.src = item.previewUrl;
      els.previewImgCopy.src = item.previewUrl;
      renderPrediction(item.data, item.previewUrl);
    });
    els.historyStrip.appendChild(btn);
  });
}

async function uploadUserSamples(files) {
  const group = state.sampleFilter === "Beyaz Zemin" ? "beyaz" : "ortam";
  const prevText = els.addSampleBtn.textContent;
  els.addSampleBtn.disabled = true;
  els.addSampleBtn.textContent = "Ekleniyor...";

  let lastUploaded = null;
  try {
    for (const file of files) {
      const form = new FormData();
      form.append("file", file);
      form.append("group", group);
      const res = await fetch("/api/samples/upload", { method: "POST", body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Yükleme hatası");
      }
      const data = await res.json();
      lastUploaded = data.sample;
    }
    await loadSamples();
    if (lastUploaded) {
      const tiles = Array.from(els.samplesGrid.querySelectorAll(".sample-tile"));
      const match = tiles.find((t) => t.title.endsWith(`— ${lastUploaded.name}`));
      if (match) match.click();
    }
  } catch (err) {
    console.error("Örnek eklenemedi:", err);
    els.imageMeta.textContent = err.message || "Örnek eklenemedi";
  } finally {
    els.addSampleBtn.disabled = false;
    els.addSampleBtn.textContent = prevText;
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    state.samples = data.samples || [];
    renderSamples();
  } catch (err) {
    console.error("Örnekler yüklenemedi:", err);
  }
}

function renderSamples() {
  const filtered =
    state.sampleFilter === "all"
      ? state.samples
      : state.samples.filter((s) => s.group === state.sampleFilter);

  els.samplesGrid.innerHTML = "";
  filtered.forEach((sample) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-tile";
    btn.title = `${sample.group} — ${sample.name}`;
    btn.innerHTML = `
      <img src="${sample.url}" loading="lazy" alt="${sample.name}" />
      <span>${sample.name}</span>
    `;
    btn.addEventListener("click", async () => {
      document
        .querySelectorAll(".sample-tile.is-selected")
        .forEach((t) => t.classList.remove("is-selected"));
      btn.classList.add("is-selected");
      const resp = await fetch(sample.url);
      const blob = await resp.blob();
      const file = new File([blob], sample.name, { type: blob.type || "image/jpeg" });
      await runPrediction(file, sample.url);
    });
    els.samplesGrid.appendChild(btn);
  });
}

async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    const data = await res.json();
    state.metricsData = data;

    const ft = data.history?.finetune;
    const fe = data.history?.feature;
    if (ft?.val_acc?.length) {
      els.kpiFinetune.textContent = `%${(Math.max(...ft.val_acc) * 100).toFixed(1)}`;
    }
    if (fe?.val_acc?.length) {
      els.kpiFeature.textContent = `%${(Math.max(...fe.val_acc) * 100).toFixed(1)}`;
    }

    renderMetricsChart();
    renderReports(data.reports || []);
  } catch (err) {
    console.error("Metrikler yüklenemedi:", err);
  }
}

function renderMetricsChart() {
  const hist = state.metricsData?.history;
  if (!hist?.finetune || !hist?.feature) return;

  const isAcc = state.chartMetric === "acc";
  const ftVal = isAcc ? hist.finetune.val_acc : hist.finetune.val_loss;
  const ftTr = isAcc ? hist.finetune.train_acc : hist.finetune.train_loss;
  const feVal = isAcc ? hist.feature.val_acc : hist.feature.val_loss;

  const W = 760;
  const H = 260;
  const pad = { top: 20, right: 24, bottom: 32, left: 48 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const allVals = [...ftVal, ...ftTr, ...feVal];
  const minV = isAcc ? Math.max(0.4, Math.floor(Math.min(...allVals) * 10) / 10) : 0;
  const maxV = isAcc ? 1.0 : Math.ceil(Math.max(...allVals) * 10) / 10;

  const x = (i) => pad.left + (i / (ftVal.length - 1)) * pw;
  const y = (v) => pad.top + ph - ((v - minV) / (maxV - minV || 1)) * ph;

  const makePath = (arr) =>
    arr.map((v, i) => `${i === 0 ? "M" : "L"} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");

  const ticks = 4;
  let gridSvg = "";
  for (let i = 0; i <= ticks; i++) {
    const val = minV + ((maxV - minV) * i) / ticks;
    const yy = y(val).toFixed(1);
    const label = isAcc ? `%${(val * 100).toFixed(0)}` : val.toFixed(2);
    gridSvg += `
      <line x1="${pad.left}" y1="${yy}" x2="${W - pad.right}" y2="${yy}" stroke="#E2E0D8" stroke-dasharray="3 3" />
      <text x="${pad.left - 8}" y="${Number(yy) + 4}" text-anchor="end" font-size="11" fill="#8B8980" font-family="JetBrains Mono">${label}</text>
    `;
  }

  let xLabels = "";
  ftVal.forEach((_, i) => {
    xLabels += `<text x="${x(i).toFixed(1)}" y="${H - 8}" text-anchor="middle" font-size="11" fill="#8B8980" font-family="JetBrains Mono">E${i + 1}</text>`;
  });

  const dots = (arr, color) =>
    arr
      .map(
        (v, i) =>
          `<circle cx="${x(i).toFixed(1)}" cy="${y(v).toFixed(1)}" r="3.5" fill="${color}" stroke="#FFFFFF" stroke-width="1.5" />`
      )
      .join("");

  els.chartWrap.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" aria-label="Eğitim grafiği">
      ${gridSvg}
      ${xLabels}
      <path d="${makePath(ftTr)}" fill="none" stroke="#6EE7B7" stroke-width="2" />
      <path d="${makePath(feVal)}" fill="none" stroke="#D97706" stroke-width="2.2" />
      <path d="${makePath(ftVal)}" fill="none" stroke="#165B33" stroke-width="2.6" />
      ${dots(feVal, "#D97706")}
      ${dots(ftVal, "#165B33")}
    </svg>
  `;
}

function renderReports(reports) {
  els.reportsGrid.innerHTML = "";
  reports.forEach((rep) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "report-card";
    btn.innerHTML = `
      <img src="${rep.url}" loading="lazy" alt="${rep.name}" />
      <span class="mono">${rep.name}</span>
    `;
    btn.addEventListener("click", () => openLightbox(rep.name, rep.url));
    els.reportsGrid.appendChild(btn);
  });
}

function openLightbox(title, url) {
  els.lightboxTitle.textContent = title;
  els.lightboxImg.src = url;
  els.lightbox.classList.remove("is-hidden");
}

function closeLightbox() {
  els.lightbox.classList.add("is-hidden");
  els.lightboxImg.src = "";
}

init();
