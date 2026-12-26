(() => {
  'use strict';

  const state = {
    activeDataset: null,
    activeView: 'eda',
    activeSubtab: 'overview',
    edaOverview: null,
    statsMode: 'numeric',
    previewPage: 1,
    previewSelectedCols: null,
    vizMeta: null,
    lastVizConfig: null,
    askMode: 'nl',
    chatMessages: [],
    pendingSqliteSource: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    if (value === null || value === undefined) return '';
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function formatInt(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return '0';
    return Number(n).toLocaleString();
  }

  function showStatus(message, kind = 'info') {
    const bar = $('global-status');
    const text = $('global-status-text');
    bar.className = 'status-bar';
    if (kind === 'error') bar.classList.add('status-bar--error');
    else if (kind === 'success') bar.classList.add('status-bar--success');
    else if (kind === 'warn') bar.classList.add('status-bar--warn');
    text.textContent = message;
    bar.hidden = false;
  }

  function hideStatus() {
    $('global-status').hidden = true;
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    const contentType = res.headers.get('content-type') || '';
    let payload = null;
    if (contentType.includes('application/json')) {
      payload = await res.json();
    } else {
      payload = await res.text();
    }
    if (!res.ok) {
      const err = new Error((payload && payload.error) || `Request failed (${res.status})`);
      err.status = res.status;
      err.payload = payload;
      throw err;
    }
    return payload;
  }

  function renderTable(container, columns, rows, emptyMessage = 'No records to display.') {
    if (!container) return;
    if (!columns || columns.length === 0 || !rows || rows.length === 0) {
      container.innerHTML = `<div class="loading-skeleton">${escapeHtml(emptyMessage)}</div>`;
      return;
    }

    const numericFlags = columns.map((_, idx) => {
      let seenNum = false;
      for (const row of rows.slice(0, 20)) {
        const val = row[idx];
        if (val === null || val === undefined || val === '') continue;
        if (typeof val === 'number') {
          seenNum = true;
        } else {
          return false;
        }
      }
      return seenNum;
    });

    const thead = `<thead><tr>${columns
      .map((col, idx) => `<th class="${numericFlags[idx] ? 'num' : ''}">${escapeHtml(col)}</th>`)
      .join('')}</tr></thead>`;

    const tbody = `<tbody>${rows
      .map(
        (row) =>
          `<tr>${row
            .map((cell, idx) => {
              const display = cell === null || cell === undefined ? '—' : String(cell);
              return `<td class="${numericFlags[idx] ? 'num' : ''}" title="${escapeHtml(display)}">${escapeHtml(display)}</td>`;
            })
            .join('')}</tr>`
      )
      .join('')}</tbody>`;

    container.innerHTML = `<table class="data-table">${thead}${tbody}</table>`;
  }

  function setActiveView(view, updateHash = true) {
    const validViews = ['eda', 'viz', 'ask'];
    const target = validViews.includes(view) ? view : 'eda';
    state.activeView = target;

    document.querySelectorAll('.primary-tab').forEach((btn) => {
      const selected = btn.dataset.view === target;
      btn.setAttribute('aria-selected', selected ? 'true' : 'false');
      btn.tabIndex = selected ? 0 : -1;
    });

    validViews.forEach((v) => {
      const panel = $(`panel-${v}`);
      if (panel) panel.hidden = v !== target;
    });

    if (updateHash) {
      history.replaceState(null, '', `#${target}`);
    }

    if (state.activeDataset && state.activeDataset.loaded) {
      if (target === 'viz') {
        loadVizStudio();
      } else if (target === 'ask') {
        loadAskContext();
      }
    }
  }

  function setActiveSubtab(subtab) {
    const valid = ['overview', 'missing', 'dist', 'corr', 'timeline', 'export'];
    const target = valid.includes(subtab) ? subtab : 'overview';
    state.activeSubtab = target;

    document.querySelectorAll('.subtab').forEach((btn) => {
      const selected = btn.dataset.subtab === target;
      btn.setAttribute('aria-selected', selected ? 'true' : 'false');
      btn.tabIndex = selected ? 0 : -1;
    });

    valid.forEach((s) => {
      const panel = $(`subpanel-${s}`);
      if (panel) panel.hidden = s !== target;
    });

    if (state.activeDataset && state.activeDataset.loaded) {
      if (target === 'corr') loadCorrelations();
      if (target === 'timeline') loadTimeline();
    }
  }

  function renderSourceList(listEl, items, sourceKind) {
    if (!listEl) return;
    if (!items || items.length === 0) {
      listEl.innerHTML = '';
      return;
    }
    listEl.innerHTML = items
      .map(
        (item) => `
      <li class="source-list__item">
        <button type="button" class="source-list__btn" data-source="${escapeHtml(sourceKind)}" data-filename="${escapeHtml(item.filename)}">
          <span class="source-list__name">${escapeHtml(item.filename)}</span>
          <span class="source-list__tag">${escapeHtml(item.tag || sourceKind)}</span>
        </button>
      </li>`
      )
      .join('');

    listEl.querySelectorAll('.source-list__btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        selectDataset(btn.dataset.source, btn.dataset.filename);
      });
    });
  }

  async function refreshDatasetLists() {
    try {
      const data = await apiFetch('/api/datasets');
      state.activeDataset = data.active;

      const emptyLoading = $('empty-sources-loading');
      if (emptyLoading) emptyLoading.hidden = true;

      const sampleItems = (data.samples || []).map((fn) => ({ filename: fn, tag: 'Sample' }));
      const workspaceItems = [
        ...(data.processed || []).map((fn) => ({ filename: fn, tag: 'Processed' })),
        ...(data.uploaded || []).map((fn) => ({ filename: fn, tag: 'Uploaded' })),
      ];

      $('empty-samples-wrap').hidden = sampleItems.length === 0;
      renderSourceList($('empty-sample-list'), sampleItems, 'sample');
      renderSourceList($('modal-sample-list'), sampleItems, 'sample');

      $('empty-workspace-wrap').hidden = workspaceItems.length === 0;
      renderSourceList($('empty-workspace-list'), workspaceItems, 'workspace');

      $('modal-workspace-wrap').hidden = workspaceItems.length === 0;
      renderSourceList($('modal-workspace-list'), workspaceItems, 'workspace');

      syncHeaderControls();
      return data;
    } catch (err) {
      showStatus(err.message || 'Unable to list datasets.', 'error');
      return null;
    }
  }

  function syncHeaderControls() {
    const active = state.activeDataset;
    const loaded = Boolean(active && active.loaded);

    $('view-empty').hidden = loaded;
    $('workspace-views').hidden = !loaded;

    $('active-dataset-pill').hidden = !loaded;
    $('btn-undo').hidden = !loaded;
    $('btn-reset-data').hidden = !loaded;
    $('btn-unload-data').hidden = !loaded;

    if (loaded) {
      $('active-dataset-name').textContent = active.filename;
      $('active-dataset-dims').textContent = `${formatInt(active.rows)} rows, ${active.cols} cols`;
      $('btn-undo').disabled = !active.can_undo;
      $('btn-reset-data').disabled = !active.can_reset;
    }
  }

  async function selectDataset(source, filename, tableName = null) {
    hideStatus();
    $('sqlite-table-picker').hidden = true;
    try {
      const payload = await apiFetch('/api/datasets/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source, filename, table_name: tableName }),
      });
      onDatasetLoaded(payload);
    } catch (err) {
      if (err.status === 409 && err.payload && err.payload.needs_table) {
        state.pendingSqliteSource = { kind: 'select', source, filename };
        showSqlitePicker(err.payload.tables || []);
        return;
      }
      showStatus(err.message || 'Failed to load dataset.', 'error');
    }
  }

  async function uploadDatasetFile(file, tableName = null) {
    if (!file) return;
    hideStatus();
    $('sqlite-table-picker').hidden = true;

    const form = new FormData();
    form.append('file', file);
    if (tableName) form.append('table_name', tableName);

    try {
      const payload = await apiFetch('/api/datasets/upload', {
        method: 'POST',
        body: form,
      });
      onDatasetLoaded(payload, file);
    } catch (err) {
      if (err.status === 409 && err.payload && err.payload.needs_table) {
        state.pendingSqliteSource = { kind: 'upload', file };
        showSqlitePicker(err.payload.tables || []);
        const dialog = $('dataset-dialog');
        if (!dialog.open) dialog.showModal();
        return;
      }
      showStatus(err.message || 'Failed to upload dataset.', 'error');
    }
  }

  function showSqlitePicker(tables) {
    const sel = $('sqlite-table-select');
    sel.innerHTML = tables.map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t)}</option>`).join('');
    $('sqlite-table-picker').hidden = false;
  }

  async function onDatasetLoaded(data) {
    state.activeDataset = data.active;
    state.previewPage = 1;
    state.previewSelectedCols = null;
    state.vizMeta = null;
    state.lastVizConfig = null;
    state.chatMessages = [];
    renderChatMessages();

    const dialog = $('dataset-dialog');
    if (dialog.open) dialog.close();

    await refreshDatasetLists();
    await loadEdaOverview();

    if (state.activeView === 'viz') await loadVizStudio();
    if (state.activeView === 'ask') await loadAskContext();
  }

  async function loadEdaOverview() {
    if (!state.activeDataset || !state.activeDataset.loaded) return;
    try {
      const data = await apiFetch('/api/eda/overview');
      state.edaOverview = data;
      renderHealthAndKpis(data);
      renderDictionary(data.dictionary || []);
      renderMissingAndDuplicates(data);
      renderDistributionsAndOutliers(data);
      await loadPreview();
      if (state.activeSubtab === 'corr') {
        await loadCorrelations();
      }
      if (state.activeSubtab === 'timeline') {
        await loadTimeline();
      }
    } catch (err) {
      showStatus(err.message || 'Failed to compute EDA overview.', 'error');
    }
  }

  function renderHealthAndKpis(data) {
    const health = data.health || {};
    const score = Number(health.health_score || 0);
    const grade = String(health.grade || 'N/A').toUpperCase();
    const badge = $('health-grade-badge');

    badge.textContent = `Grade ${grade}`;
    badge.className = 'grade-stamp';
    if (['A', 'B', 'C', 'D', 'F'].includes(grade)) {
      badge.classList.add(`grade-stamp--${grade.toLowerCase()}`);
    }

    $('health-score-num').textContent = `${score.toFixed(1)} / 100`;
    $('health-summary-text').textContent = health.summary || '';
    $('health-meter-fill').style.transform = `scaleX(${Math.max(0, Math.min(1, score / 100))})`;

    const d = health.deductions || {};
    const fmtDed = (v) => (Number(v) > 0 ? `-${Number(v).toFixed(1)} pts` : '0 pts (Clean)');
    $('ded-missing').textContent = fmtDed(d.missing);
    $('ded-duplicates').textContent = fmtDed(d.duplicates);
    $('ded-outliers').textContent = fmtDed(d.outliers);
    $('ded-constant').textContent = fmtDed(d.constant_cols);

    const kpi = data.kpis || {};
    $('kpi-rows').textContent = formatInt(kpi.rows);
    $('kpi-cols').textContent = formatInt(kpi.columns);
    $('kpi-missing-pct').textContent = `${Number(kpi.missing_pct || 0).toFixed(1)}%`;
    $('kpi-missing-count').textContent = kpi.missing_cells > 0 ? `${formatInt(kpi.missing_cells)} missing cells` : 'Clean';
    $('kpi-dup-pct').textContent = `${Number(kpi.duplicate_pct || 0).toFixed(1)}%`;
    $('kpi-dup-count').textContent = kpi.duplicates > 0 ? `${formatInt(kpi.duplicates)} duplicate rows` : 'Unique rows';
    $('kpi-memory').textContent = kpi.memory || '0 B';

    const warnings = data.warnings || [];
    const alertsDetails = $('eda-alerts-details');
    const alertsList = $('eda-alerts-list');
    $('eda-alerts-count').textContent = String(warnings.length);

    if (warnings.length === 0) {
      $('eda-alerts-title').textContent = 'Diagnostic alerts: no critical hygiene issues detected';
      alertsList.innerHTML = '<li>All missingness, duplication, outlier, and collinearity thresholds look clean.</li>';
    } else {
      $('eda-alerts-title').textContent = `Diagnostic alerts and recommendations (${warnings.length})`;
      alertsList.innerHTML = warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join('');
    }
    alertsDetails.open = false;
  }

  function renderDictionary(dictRows) {
    const cols = ['Column name', 'Analytical type', 'Dtype', 'Non-null', 'Missing', 'Fill rate', 'Unique', 'Sample values'];
    const rows = dictRows.map((r) => [
      r.column,
      r.analytical_type,
      r.dtype,
      r.non_null,
      r.missing,
      r.fill_rate,
      r.unique,
      r.samples,
    ]);
    renderTable($('dictionary-table-wrap'), cols, rows, 'No columns found.');
  }

  async function loadPreview() {
    if (!state.activeDataset || !state.activeDataset.loaded) return;
    const search = $('preview-search').value.trim();
    const pageSize = $('preview-page-size').value;
    const params = new URLSearchParams({
      search,
      page: String(state.previewPage),
      page_size: String(pageSize),
    });
    if (state.previewSelectedCols && state.previewSelectedCols.length > 0) {
      params.set('cols', state.previewSelectedCols.join(','));
    }

    try {
      const data = await apiFetch(`/api/eda/preview?${params.toString()}`);
      renderPreviewChecklist(data.all_columns || [], data.selected_columns || []);
      renderTable($('preview-table-wrap'), data.columns, data.rows, 'No rows match the current filter.');

      const info = data.pagination || {};
      state.previewPage = info.page || 1;
      $('preview-page-label').textContent = `Page ${info.page || 1} of ${info.total_pages || 1}`;
      $('btn-preview-prev').disabled = !info.has_prev;
      $('btn-preview-next').disabled = !info.has_next;
      $('preview-status-text').textContent =
        info.total_rows > 0
          ? `Showing rows ${info.display_start} to ${info.display_end} of ${formatInt(info.total_rows)}`
          : 'No matching rows';
    } catch (err) {
      showStatus(err.message || 'Failed to load data preview.', 'error');
    }
  }

  function renderPreviewChecklist(allCols, selectedCols) {
    const box = $('preview-col-checklist');
    if (box.dataset.colsKey === allCols.join('|')) return;
    box.dataset.colsKey = allCols.join('|');
    const selectedSet = new Set(selectedCols.length ? selectedCols : allCols);
    $('preview-cols-count').textContent = `${selectedSet.size} / ${allCols.length}`;

    box.innerHTML = allCols
      .map(
        (col) => `
      <label class="col-chip">
        <input type="checkbox" value="${escapeHtml(col)}" ${selectedSet.has(col) ? 'checked' : ''}>
        <span>${escapeHtml(col)}</span>
      </label>`
      )
      .join('');

    box.querySelectorAll('input[type="checkbox"]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const checked = Array.from(box.querySelectorAll('input[type="checkbox"]:checked')).map((el) => el.value);
        state.previewSelectedCols = checked.length > 0 ? checked : null;
        $('preview-cols-count').textContent = `${checked.length} / ${allCols.length}`;
        state.previewPage = 1;
        loadPreview();
      });
    });
  }

  function renderMissingAndDuplicates(data) {
    const m = data.missing || {};
    renderTable($('missing-table-wrap'), m.columns, m.rows, 'No missing values detected across any column.');

    const colsWithMissing = m.columns_with_missing || [];
    const allCols = (data.column_types && data.column_types.all) || [];
    const colChoices = colsWithMissing.length > 0 ? colsWithMissing : allCols;
    const colSelect = $('impute-column');
    colSelect.innerHTML = colChoices.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join('');
    syncImputeControls();

    const dup = data.duplicates || {};
    const dupCount = Number(dup.duplicate_count || 0);
    const dupPct = Number(dup.duplicate_pct || 0);
    $('dup-summary-text').textContent =
      dupCount > 0
        ? `Detected ${formatInt(dupCount)} redundant duplicate rows (${dupPct.toFixed(2)}% of dataset).`
        : 'No duplicate rows detected.';

    const dupWrap = $('dup-table-wrap');
    if (dupCount > 0 && dup.sample_rows && dup.sample_rows.rows && dup.sample_rows.rows.length > 0) {
      dupWrap.hidden = false;
      renderTable(dupWrap, dup.sample_rows.columns, dup.sample_rows.rows);
    } else {
      dupWrap.hidden = true;
    }
    $('btn-dedup-submit').disabled = dupCount === 0;
  }

  function syncImputeControls() {
    const scope = $('impute-scope').value;
    $('impute-col-wrap').hidden = scope !== 'column';
    $('impute-strat-wrap').hidden = scope === 'auto';

    const stratSel = $('impute-strategy');
    if (scope === 'numeric') {
      stratSel.innerHTML = '<option value="median">Median</option><option value="mean">Mean</option>';
    } else if (scope === 'column') {
      const col = $('impute-column').value;
      const numCols = (state.edaOverview && state.edaOverview.column_types && state.edaOverview.column_types.numeric) || [];
      const isNum = numCols.includes(col);
      stratSel.innerHTML = isNum
        ? '<option value="median">Median</option><option value="mean">Mean</option><option value="mode">Mode</option><option value="constant">Custom constant</option><option value="drop_rows">Drop rows with missing</option>'
        : '<option value="mode">Mode</option><option value="constant">Custom constant</option><option value="drop_rows">Drop rows with missing</option>';
    }
    $('impute-custom-wrap').hidden = scope !== 'column' || stratSel.value !== 'constant';
  }

  function renderDistributionsAndOutliers(data) {
    renderStatsTable();

    const numCols = (data.column_types && data.column_types.numeric) || [];
    const distSel = $('dist-inspect-col');
    const outlierSel = $('outlier-column');
    const optionsHtml = numCols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join('');
    distSel.innerHTML = optionsHtml;
    outlierSel.innerHTML = optionsHtml;

    if (numCols.length > 0) {
      loadDistributionStats(distSel.value);
    } else {
      $('dist-skew-val').textContent = '—';
      $('dist-skew-interp').textContent = 'No numeric columns';
      $('dist-kurt-val').textContent = '—';
      $('dist-kurt-interp').textContent = 'No numeric columns';
    }

    const out = data.outliers || {};
    renderTable($('outliers-table-wrap'), out.columns, out.rows, 'No numeric features available for outlier detection.');
    syncOutlierControls();
  }

  function renderStatsTable() {
    if (!state.edaOverview) return;
    const stats = state.edaOverview.statistics || {};
    const target = state.statsMode === 'numeric' ? stats.numeric : stats.categorical;
    const emptyMsg =
      state.statsMode === 'numeric' ? 'No numeric features present in this dataset.' : 'No categorical features present in this dataset.';
    renderTable($('stats-table-wrap'), target && target.columns, target && target.rows, emptyMsg);
  }

  async function loadDistributionStats(column) {
    if (!column) return;
    try {
      const data = await apiFetch(`/api/eda/distribution?column=${encodeURIComponent(column)}`);
      $('dist-skew-val').textContent = data.skewness === null || data.skewness === undefined ? 'N/A' : String(data.skewness);
      $('dist-skew-interp').textContent = data.skew_interpretation || '—';
      $('dist-kurt-val').textContent = data.kurtosis === null || data.kurtosis === undefined ? 'N/A' : String(data.kurtosis);
      $('dist-kurt-interp').textContent = data.kurt_interpretation || '—';
    } catch (err) {
      showStatus(err.message || 'Unable to compute distribution metrics.', 'error');
    }
  }

  async function refreshOutliersTable() {
    const method = $('outlier-detect-method').value;
    try {
      const out = await apiFetch(`/api/eda/outliers?method=${encodeURIComponent(method)}`);
      renderTable($('outliers-table-wrap'), out.columns, out.rows, 'No numeric features available for outlier detection.');
    } catch (err) {
      showStatus(err.message || 'Unable to refresh outlier summary.', 'error');
    }
  }

  function syncOutlierControls() {
    const action = $('outlier-action').value;
    $('outlier-col-wrap').hidden = action === 'drop_all';
  }

  async function loadCorrelations() {
    if (!state.activeDataset || !state.activeDataset.loaded) return;
    const method = $('corr-method').value;
    const threshold = $('corr-threshold').value;
    const topN = $('corr-topn').value;
    const targetSel = $('corr-target-col');

    const numCols = (state.edaOverview && state.edaOverview.column_types && state.edaOverview.column_types.numeric) || [];
    if (targetSel.dataset.colsKey !== numCols.join('|')) {
      targetSel.dataset.colsKey = numCols.join('|');
      targetSel.innerHTML = numCols.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join('');
    }
    const target = targetSel.value;

    const params = new URLSearchParams({ method, threshold, top_n: topN });
    if (target) params.set('target', target);

    try {
      const data = await apiFetch(`/api/eda/correlations?${params.toString()}`);
      const overview = data.overview || {};
      $('corr-multicollinearity-text').textContent = overview.has_high_multicollinearity
        ? `Warning: detected ${overview.high_correlation_count || 0} highly correlated pair(s) with |r| >= 0.85.`
        : 'Low collinearity: no numeric pairs exceed |r| >= 0.85.';

      renderTable($('corr-pairs-wrap'), data.top_pairs.columns, data.top_pairs.rows, 'No feature pairs meet the current threshold.');
      renderTable($('corr-target-wrap'), data.target_pairs.columns, data.target_pairs.rows, 'Need at least two numeric columns for target correlation.');

      const mount = $('corr-heatmap-mount');
      if (!data.figure) {
        mount.innerHTML = '<div class="loading-skeleton">At least two numeric columns with variance are required to render a correlation heatmap.</div>';
      } else if (typeof Plotly === 'undefined') {
        mount.innerHTML = '<div class="loading-skeleton">Plotly library failed to load; tabular correlations remain available below.</div>';
      } else {
        Plotly.react(mount, data.figure.data, data.figure.layout, { responsive: true, displaylogo: false });
      }
    } catch (err) {
      showStatus(err.message || 'Unable to compute correlations.', 'error');
    }
  }

  /* Visualizations Tab */
  async function loadVizStudio() {
    if (!state.activeDataset || !state.activeDataset.loaded) return;
    try {
      const meta = await apiFetch('/api/viz/meta');
      state.vizMeta = meta;
      renderVizRecommendations(meta.recommendations || []);
      populateVizControls(meta);
    } catch (err) {
      showStatus(err.message || 'Unable to load visualization studio.', 'error');
    }
  }

  function renderVizRecommendations(recs) {
    const grid = $('viz-rec-grid');
    if (!recs || recs.length === 0) {
      grid.innerHTML = '<div class="loading-skeleton">No automated recommendations available for this schema.</div>';
      return;
    }

    grid.innerHTML = recs
      .map(
        (rec, idx) => `
      <button type="button" class="rec-btn" data-rec-idx="${idx}">
        <div>
          <div class="rec-btn__type">${escapeHtml(rec.chart_type)}</div>
          <div class="rec-btn__title">${escapeHtml(rec.title)}</div>
        </div>
        <div class="rec-btn__reason">${escapeHtml(rec.reason)}</div>
      </button>`
      )
      .join('');

    grid.querySelectorAll('.rec-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const rec = recs[Number(btn.dataset.recIdx)];
        if (rec) applyVizPreset(rec);
      });
    });
  }

  function populateVizControls(meta) {
    const types = meta.available_charts || [];
    const selType = $('viz-chart-type');
    const prevType = selType.value;
    selType.innerHTML = types.map((t) => `<option value="${escapeHtml(t)}">${escapeHtml(t)}</option>`).join('');
    if (prevType && types.includes(prevType)) selType.value = prevType;
    syncVizDimensionOptions();
  }

  function fillSelect(sel, options, includeNone = false, noneLabel = 'None') {
    const items = [];
    if (includeNone) items.push(`<option value="">${escapeHtml(noneLabel)}</option>`);
    options.forEach((opt) => items.push(`<option value="${escapeHtml(opt)}">${escapeHtml(opt)}</option>`));
    const current = sel.value;
    sel.innerHTML = items.join('');
    if (current && options.includes(current)) sel.value = current;
  }

  function syncVizDimensionOptions() {
    if (!state.vizMeta) return;
    const ct = state.vizMeta.column_types || {};
    const numCols = ct.numeric || [];
    const catCols = ct.categorical || [];
    const boolCols = ct.boolean || [];
    const dateCols = ct.datetime || [];
    const allCols = ct.all || [];
    const discreteCols = catCols.concat(boolCols).length ? catCols.concat(boolCols) : allCols;

    const chartType = $('viz-chart-type').value;

    $('viz-x-wrap').hidden = chartType === 'Correlation Heatmap';
    $('viz-y-wrap').hidden = ['Histogram', 'Correlation Heatmap'].includes(chartType);
    $('viz-color-wrap').hidden = ['Pie / Donut Chart', 'Correlation Heatmap'].includes(chartType);
    $('viz-agg-wrap').hidden = chartType !== 'Bar Chart';
    $('viz-bins-wrap').hidden = chartType !== 'Histogram';
    $('viz-heatmap-cols-wrap').hidden = chartType !== 'Correlation Heatmap';

    if (chartType === 'Scatter Plot') {
      fillSelect($('viz-x'), numCols);
      fillSelect($('viz-y'), numCols);
      if (numCols.length > 1) $('viz-y').value = numCols[1];
      fillSelect($('viz-color'), discreteCols.concat(numCols), true, 'None');
    } else if (chartType === 'Line Chart') {
      fillSelect($('viz-x'), dateCols.concat(numCols).length ? dateCols.concat(numCols) : allCols);
      fillSelect($('viz-y'), numCols);
      fillSelect($('viz-color'), discreteCols, true, 'None');
    } else if (chartType === 'Bar Chart') {
      fillSelect($('viz-x'), discreteCols);
      fillSelect($('viz-y'), numCols, true, 'Count rows');
      fillSelect($('viz-color'), discreteCols, true, 'None');
    } else if (chartType === 'Histogram') {
      fillSelect($('viz-x'), numCols);
      fillSelect($('viz-color'), discreteCols, true, 'None');
    } else if (chartType === 'Box Plot') {
      fillSelect($('viz-x'), discreteCols, true, 'None (All rows)');
      fillSelect($('viz-y'), numCols);
      fillSelect($('viz-color'), discreteCols, true, 'None');
    } else if (chartType === 'Pie / Donut Chart') {
      fillSelect($('viz-x'), discreteCols);
      fillSelect($('viz-y'), numCols, true, 'Count rows');
    } else if (chartType === 'Correlation Heatmap') {
      const checklist = $('viz-heatmap-checklist');
      const defaults = new Set(numCols.slice(0, 8));
      checklist.innerHTML = numCols
        .map(
          (col) => `
        <label class="col-chip">
          <input type="checkbox" value="${escapeHtml(col)}" ${defaults.has(col) ? 'checked' : ''}>
          <span>${escapeHtml(col)}</span>
        </label>`
        )
        .join('');
    }
  }

  async function applyVizPreset(rec) {
    if (rec.chart_type) {
      $('viz-chart-type').value = rec.chart_type;
      syncVizDimensionOptions();
    }
    if (rec.x) $('viz-x').value = rec.x;
    if (rec.y) $('viz-y').value = rec.y;
    if (rec.color) $('viz-color').value = rec.color;
    if (rec.agg) $('viz-agg').value = rec.agg;
    if (rec.bins) $('viz-bins').value = rec.bins;
    if (rec.title) $('viz-title').value = rec.title;
    if (rec.chart_type === 'Correlation Heatmap' && Array.isArray(rec.columns)) {
      const set = new Set(rec.columns);
      $('viz-heatmap-checklist')
        .querySelectorAll('input[type="checkbox"]')
        .forEach((cb) => {
          cb.checked = set.has(cb.value);
        });
    }
    await renderVizChart();
  }

  function buildCurrentVizConfig() {
    const chartType = $('viz-chart-type').value;
    const columns = Array.from($('viz-heatmap-checklist').querySelectorAll('input[type="checkbox"]:checked')).map((el) => el.value);
    const binsVal = Number($('viz-bins').value || 30);
    return {
      chart_type: chartType,
      x: $('viz-x').value || null,
      y: $('viz-y').value || null,
      color: $('viz-color').value || null,
      agg: chartType === 'Bar Chart' ? $('viz-agg').value : null,
      bins: chartType === 'Histogram' ? binsVal : null,
      columns,
      title: $('viz-title').value.trim() || null,
    };
  }

  async function renderVizChart() {
    const config = buildCurrentVizConfig();
    state.lastVizConfig = config;
    const mount = $('viz-plotly-mount');
    try {
      const data = await apiFetch('/api/viz/build', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      if (typeof Plotly === 'undefined') {
        mount.innerHTML = '<div class="loading-skeleton">Plotly.js CDN could not load in this browser session.</div>';
      } else {
        Plotly.react(mount, data.figure.data, data.figure.layout, { responsive: true, displaylogo: false });
      }
      const scope = data.scope || {};
      $('viz-scope-strip').hidden = false;
      $('viz-kpi-type').textContent = scope.chart_type || config.chart_type;
      $('viz-kpi-records').textContent = formatInt(scope.plotted_records || 0);
      $('viz-kpi-metric-label').textContent = scope.metric_label || 'Primary metric';
      $('viz-kpi-metric-val').textContent = scope.metric_value || '—';
      $('viz-kpi-nan').textContent = formatInt(scope.excluded_nan || 0);
    } catch (err) {
      $('viz-scope-strip').hidden = true;
      mount.innerHTML = `<div class="loading-skeleton">${escapeHtml(err.message || 'Unable to build chart with these options.')}</div>`;
    }
  }

  /* Ask Your Data / Sandbox */
  async function loadAskContext() {
    if (!state.activeDataset || !state.activeDataset.loaded) return;
    try {
      const data = await apiFetch('/api/agent/context');
      $('ask-schema-preview').textContent = data.context || '';
      $('ask-provider-hint').textContent = data.llm_status || '';

      const startersEl = $('ask-starters');
      const starters = data.starters || [];
      startersEl.innerHTML = starters
        .map(
          (s, i) => `
        <button type="button" class="btn btn--card btn--sm starter-btn" data-starter-idx="${i}">
          ${escapeHtml(s.label)}
        </button>`
        )
        .join('');

      startersEl.querySelectorAll('button').forEach((btn) => {
        btn.addEventListener('click', () => {
          const item = starters[Number(btn.dataset.starterIdx)];
          if (!item) return;
          if (state.askMode === 'code' || !data.has_llm) {
            setAskMode('code');
            $('ask-code-input').value = item.code || '';
          } else {
            $('ask-prompt-input').value = item.prompt || item.label;
          }
          submitAskQuery();
        });
      });

      if (state.chatMessages.length === 0) {
        renderChatMessages();
      }
    } catch (err) {
      showStatus(err.message || 'Unable to load dataset context.', 'error');
    }
  }

  function setAskMode(mode) {
    state.askMode = mode === 'code' ? 'code' : 'nl';
    $('btn-mode-nl').setAttribute('aria-pressed', state.askMode === 'nl' ? 'true' : 'false');
    $('btn-mode-code').setAttribute('aria-pressed', state.askMode === 'code' ? 'true' : 'false');
    $('ask-nl-wrap').hidden = state.askMode !== 'nl';
    $('ask-code-wrap').hidden = state.askMode !== 'code';
  }

  function renderChatMessages() {
    const stream = $('chat-stream');
    if (state.chatMessages.length === 0) {
      stream.innerHTML =
        '<div class="loading-skeleton">No queries yet. Pick a quick prompt on the right, ask a plain-English question, or switch to Python sandbox to execute code directly against <code>df</code>.</div>';
      return;
    }

    stream.innerHTML = state.chatMessages
      .map((msg, idx) => {
        const isUser = msg.role === 'user';
        let parts = `<div class="chat-entry__role">${isUser ? 'You' : 'Analyst'}</div>`;
        if (msg.thought) {
          parts += `<details class="alerts-details"><summary><span>Reasoning trace</span></summary><p class="chat-thought-body">${escapeHtml(msg.thought)}</p></details>`;
        }
        if (msg.content) {
          parts += `<p class="chat-text-body">${escapeHtml(msg.content)}</p>`;
        }
        if (msg.scalar !== undefined && msg.scalar !== null) {
          parts += `<div class="badge badge--good">Scalar result: ${escapeHtml(String(msg.scalar))}</div>`;
        }
        if (msg.code) {
          parts += `<details class="alerts-details"><summary><span>Executed Python code</span></summary><pre class="code-block chat-code-top">${escapeHtml(msg.code)}</pre></details>`;
        }
        if (msg.stdout) {
          parts += `<pre class="code-block">${escapeHtml(msg.stdout)}</pre>`;
        }
        if (msg.result_df && msg.result_df.columns && msg.result_df.rows) {
          parts += `<div class="table-wrap" id="chat-table-${idx}"></div>`;
        }
        if (msg.fig) {
          parts += `<div class="chart-stage"><div class="plotly-mount" id="chat-fig-${idx}"></div></div>`;
        }
        if (msg.error) {
          parts += `<div class="status-bar status-bar--error">${escapeHtml(msg.error)}</div>`;
        }
        return `<article class="chat-entry ${isUser ? 'chat-entry--user' : ''}">${parts}</article>`;
      })
      .join('');

    state.chatMessages.forEach((msg, idx) => {
      if (msg.result_df && msg.result_df.columns && msg.result_df.rows) {
        renderTable($(`chat-table-${idx}`), msg.result_df.columns, msg.result_df.rows);
      }
      if (msg.fig && typeof Plotly !== 'undefined') {
        Plotly.react($(`chat-fig-${idx}`), msg.fig.data, msg.fig.layout, { responsive: true, displaylogo: false });
      }
    });
  }

  async function submitAskQuery() {
    const query = state.askMode === 'nl' ? $('ask-prompt-input').value.trim() : $('ask-code-input').value.trim();
    if (!query) return;

    const btn = $('btn-ask-submit');
    btn.disabled = true;
    btn.setAttribute('aria-busy', 'true');
    btn.textContent = 'Running…';

    state.chatMessages.push({
      role: 'user',
      content: state.askMode === 'nl' ? query : 'Executed Python sandbox query',
      code: state.askMode === 'code' ? query : null,
    });
    renderChatMessages();

    try {
      const res = await apiFetch('/api/agent/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode: state.askMode,
          prompt: state.askMode === 'nl' ? query : '',
          code: state.askMode === 'code' ? query : '',
          history: state.chatMessages.slice(-6).map((m) => ({ role: m.role, content: m.content || '' })),
        }),
      });

      state.chatMessages.push({
        role: 'assistant',
        thought: res.thought,
        content: res.summary || (res.success ? 'Execution finished.' : ''),
        code: res.code,
        stdout: res.stdout,
        scalar: res.result,
        result_df: res.result_df,
        fig: res.fig,
        error: res.error,
      });
      if (state.askMode === 'nl') $('ask-prompt-input').value = '';
      renderChatMessages();
    } catch (err) {
      state.chatMessages.push({
        role: 'assistant',
        error: err.message || 'Query execution failed.',
      });
      renderChatMessages();
    } finally {
      btn.disabled = false;
      btn.removeAttribute('aria-busy');
      btn.textContent = 'Run query';
    }
  }

  function wireEvents() {
    $('btn-dismiss-status').addEventListener('click', hideStatus);
    $('btn-refresh-sources').addEventListener('click', refreshDatasetLists);

    const dialog = $('dataset-dialog');
    $('btn-open-sources').addEventListener('click', () => {
      refreshDatasetLists();
      dialog.showModal();
    });
    $('btn-close-dialog').addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', (e) => {
      if (e.target === dialog) dialog.close();
    });

    $('btn-confirm-sqlite-table').addEventListener('click', () => {
      const tableName = $('sqlite-table-select').value;
      const pending = state.pendingSqliteSource;
      if (!pending) return;
      if (pending.kind === 'select') selectDataset(pending.source, pending.filename, tableName);
      else if (pending.kind === 'upload') uploadDatasetFile(pending.file, tableName);
    });

    [
      ['empty-dropzone', 'empty-file-input'],
      ['modal-dropzone', 'modal-file-input'],
    ].forEach(([zoneId, inputId]) => {
      const zone = $(zoneId);
      const input = $(inputId);
      input.addEventListener('change', () => {
        if (input.files && input.files[0]) {
          uploadDatasetFile(input.files[0]);
          input.value = '';
        }
      });
      zone.addEventListener('dragover', (e) => {
        e.preventDefault();
        zone.classList.add('is-dragover');
      });
      zone.addEventListener('dragleave', () => zone.classList.remove('is-dragover'));
      zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('is-dragover');
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
          uploadDatasetFile(e.dataTransfer.files[0]);
        }
      });
    });

    $('btn-unload-data').addEventListener('click', async () => {
      await apiFetch('/api/datasets/unload', { method: 'POST' });
      state.activeDataset = { loaded: false };
      syncHeaderControls();
      showStatus('Dataset unloaded from active workspace.', 'info');
    });

    $('btn-undo').addEventListener('click', async () => {
      try {
        const res = await apiFetch('/api/datasets/undo', { method: 'POST' });
        state.activeDataset = res.active;
        syncHeaderControls();
        await loadEdaOverview();
        showStatus('Reverted the last data cleaning step.', 'success');
      } catch (err) {
        showStatus(err.message || 'Nothing to undo.', 'warn');
      }
    });

    $('btn-reset-data').addEventListener('click', async () => {
      try {
        const res = await apiFetch('/api/datasets/reset', { method: 'POST' });
        state.activeDataset = res.active;
        syncHeaderControls();
        await loadEdaOverview();
        showStatus('Restored original unmodified dataset.', 'success');
      } catch (err) {
        showStatus(err.message || 'Unable to reset dataset.', 'warn');
      }
    });

    document.querySelectorAll('.primary-tab').forEach((btn) => {
      btn.addEventListener('click', () => setActiveView(btn.dataset.view));
    });

    document.querySelectorAll('.subtab').forEach((btn) => {
      btn.addEventListener('click', () => setActiveSubtab(btn.dataset.subtab));
    });

    let searchTimer = null;
    $('preview-search').addEventListener('input', () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.previewPage = 1;
        loadPreview();
      }, 220);
    });
    $('preview-page-size').addEventListener('change', () => {
      state.previewPage = 1;
      loadPreview();
    });
    $('btn-preview-prev').addEventListener('click', () => {
      if (state.previewPage > 1) {
        state.previewPage -= 1;
        loadPreview();
      }
    });
    $('btn-preview-next').addEventListener('click', () => {
      state.previewPage += 1;
      loadPreview();
    });
    $('btn-preview-csv').addEventListener('click', () => {
      const search = $('preview-search').value.trim();
      const pageSize = $('preview-page-size').value;
      const params = new URLSearchParams({
        search,
        page: String(state.previewPage),
        page_size: String(pageSize),
      });
      if (state.previewSelectedCols && state.previewSelectedCols.length > 0) {
        params.set('cols', state.previewSelectedCols.join(','));
      }
      window.location.href = `/api/eda/preview_csv?${params.toString()}`;
    });

    $('impute-scope').addEventListener('change', syncImputeControls);
    $('impute-column').addEventListener('change', syncImputeControls);
    $('impute-strategy').addEventListener('change', syncImputeControls);

    $('form-impute').addEventListener('submit', async (e) => {
      e.preventDefault();
      try {
        const res = await apiFetch('/api/eda/clean/impute', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            scope: $('impute-scope').value,
            column: $('impute-column').value,
            strategy: $('impute-strategy').value,
            custom_value: $('impute-custom-value').value,
          }),
        });
        state.activeDataset = res.active;
        syncHeaderControls();
        await loadEdaOverview();
        showStatus(res.message || 'Imputation applied.', 'success');
      } catch (err) {
        showStatus(err.message || 'Imputation failed.', 'error');
      }
    });

    $('form-dedup').addEventListener('submit', async (e) => {
      e.preventDefault();
      try {
        const res = await apiFetch('/api/eda/clean/deduplicate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ keep: $('dedup-keep').value }),
        });
        state.activeDataset = res.active;
        syncHeaderControls();
        await loadEdaOverview();
        showStatus(res.message || 'Duplicates removed.', 'success');
      } catch (err) {
        showStatus(err.message || 'Deduplication failed.', 'error');
      }
    });

    $('btn-stat-numeric').addEventListener('click', () => {
      state.statsMode = 'numeric';
      $('btn-stat-numeric').setAttribute('aria-pressed', 'true');
      $('btn-stat-categorical').setAttribute('aria-pressed', 'false');
      renderStatsTable();
    });
    $('btn-stat-categorical').addEventListener('click', () => {
      state.statsMode = 'categorical';
      $('btn-stat-numeric').setAttribute('aria-pressed', 'false');
      $('btn-stat-categorical').setAttribute('aria-pressed', 'true');
      renderStatsTable();
    });

    $('dist-inspect-col').addEventListener('change', (e) => loadDistributionStats(e.target.value));
    $('outlier-detect-method').addEventListener('change', refreshOutliersTable);
    $('outlier-action').addEventListener('change', syncOutlierControls);

    $('form-outliers').addEventListener('submit', async (e) => {
      e.preventDefault();
      try {
        const res = await apiFetch('/api/eda/clean/outliers', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            action: $('outlier-action').value,
            column: $('outlier-column').value,
            factor: Number($('outlier-factor').value || 1.5),
          }),
        });
        state.activeDataset = res.active;
        syncHeaderControls();
        await loadEdaOverview();
        showStatus(res.message || 'Outlier treatment applied.', 'success');
      } catch (err) {
        showStatus(err.message || 'Outlier treatment failed.', 'error');
      }
    });

    ['corr-method', 'corr-threshold', 'corr-topn', 'corr-target-col'].forEach((id) => {
      $(id).addEventListener('change', loadCorrelations);
    });

    $('btn-export-download').addEventListener('click', () => {
      const params = new URLSearchParams({
        format: $('export-format').value,
        include_index: $('export-include-index').checked ? 'true' : 'false',
        filename: $('export-filename').value.trim(),
        table_name: $('export-table-name').value.trim() || 'cleaned_data',
      });
      window.location.href = `/api/export/download?${params.toString()}`;
    });

    const btnRefreshTl = $('btn-refresh-timeline');
    if (btnRefreshTl) btnRefreshTl.addEventListener('click', () => loadTimeline());
    const diffFrom = $('diff-from-select');
    const diffTo = $('diff-to-select');
    const diffCol = $('diff-col-select');
    if (diffFrom) diffFrom.addEventListener('change', () => loadSnapshotDiff());
    if (diffTo) diffTo.addEventListener('change', () => loadSnapshotDiff());
    if (diffCol) diffCol.addEventListener('change', () => loadSnapshotDiff(true));

    $('btn-export-save').addEventListener('click', async () => {
      try {
        const res = await apiFetch('/api/export/save', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            format: $('export-format').value,
            include_index: $('export-include-index').checked,
            filename: $('export-filename').value.trim(),
            table_name: $('export-table-name').value.trim() || 'cleaned_data',
          }),
        });
        await refreshDatasetLists();
        showStatus(`Saved '${res.saved_filename}' to workspace storage.`, 'success');
      } catch (err) {
        showStatus(err.message || 'Failed to save processed dataset.', 'error');
      }
    });

    $('viz-chart-type').addEventListener('change', syncVizDimensionOptions);
    $('form-viz-builder').addEventListener('submit', (e) => {
      e.preventDefault();
      renderVizChart();
    });
    $('btn-viz-html').addEventListener('click', async () => {
      const config = state.lastVizConfig || buildCurrentVizConfig();
      try {
        const res = await fetch('/api/viz/export_html', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(config),
        });
        if (!res.ok) throw new Error('HTML export failed.');
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${(config.title || 'chart').toLowerCase().replace(/\s+/g, '_')}.html`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      } catch (err) {
        showStatus(err.message || 'Unable to export chart HTML.', 'error');
      }
    });

    $('btn-mode-nl').addEventListener('click', () => setAskMode('nl'));
    $('btn-mode-code').addEventListener('click', () => setAskMode('code'));
    $('btn-clear-chat').addEventListener('click', () => {
      state.chatMessages = [];
      renderChatMessages();
    });
    $('form-ask').addEventListener('submit', (e) => {
      e.preventDefault();
      submitAskQuery();
    });
  }

  function formatSigned(n, suffix = '') {
    const num = Number(n || 0);
    const prefix = num > 0 ? '+' : '';
    return `${prefix}${num.toLocaleString()}${suffix}`;
  }

  async function loadTimeline() {
    if (!state.activeDataset || !state.activeDataset.loaded) return;
    try {
      const data = await apiFetch('/api/datasets/timeline');
      const steps = data.steps || [];
      const summaryEl = $('timeline-summary-text');
      if (summaryEl) {
        summaryEl.textContent = `${data.cleaning_steps} cleaning step(s) recorded for ${data.filename}.`;
      }

      const deltaVal = Number(data.overall_health_delta || 0);
      const healthEl = $('tl-health-delta');
      if (healthEl) {
        healthEl.textContent = `${deltaVal > 0 ? '+' : ''}${deltaVal.toFixed(1)} pts`;
        healthEl.classList.toggle('delta--good', deltaVal > 0);
        healthEl.classList.toggle('delta--bad', deltaVal < 0);
      }
      const gradesEl = $('tl-health-grades');
      if (gradesEl) {
        gradesEl.textContent = `${data.original_health_score} (${data.original_health_grade}) → ${data.current_health_score} (${data.current_health_grade})`;
      }

      const listEl = $('timeline-steps-list');
      if (listEl) {
        listEl.innerHTML = steps
          .map((step) => {
            const d = Number(step.health_delta || 0);
            const badgeClass =
              d > 0 ? 'badge badge--good' : d < 0 ? 'badge badge--bad' : 'badge';
            const deltaText =
              step.index === 0 ? 'Baseline' : `${d > 0 ? '+' : ''}${d.toFixed(1)} pts`;
            const ts = step.timestamp ? new Date(step.timestamp).toLocaleTimeString() : '';
            return `
              <li class="timeline-step">
                <div class="timeline-step__marker">${escapeHtml(step.index)}</div>
                <div class="timeline-step__body">
                  <div class="timeline-step__top">
                    <span class="timeline-step__title">${escapeHtml(step.label)}</span>
                    <span class="${badgeClass}">${escapeHtml(deltaText)}</span>
                  </div>
                  <div class="timeline-step__meta">
                    <span>Action: ${escapeHtml(step.action)}</span>
                    <span>Shape: ${formatInt(step.rows)} × ${escapeHtml(step.cols)}</span>
                    <span>Missing: ${formatInt(step.missing_cells)}</span>
                    <span>Duplicates: ${formatInt(step.duplicates)}</span>
                    <span>Score: ${escapeHtml(step.health_score)} (${escapeHtml(step.health_grade)})</span>
                    ${ts ? `<span>${escapeHtml(ts)}</span>` : ''}
                  </div>
                </div>
              </li>`;
          })
          .join('');
      }

      const fromSel = $('diff-from-select');
      const toSel = $('diff-to-select');
      if (fromSel && toSel) {
        const opts = steps
          .map((s) => `<option value="${s.index}">Step ${s.index}: ${escapeHtml(s.action)} (${s.health_score} ${s.health_grade})</option>`)
          .join('');
        fromSel.innerHTML = opts;
        toSel.innerHTML = opts;
        fromSel.value = '0';
        toSel.value = String(steps.length ? steps[steps.length - 1].index : 0);
      }

      await loadSnapshotDiff(false);
    } catch (err) {
      showStatus(err.message || 'Unable to load audit timeline.', 'error');
    }
  }

  async function loadSnapshotDiff(keepColumn = false) {
    if (!state.activeDataset || !state.activeDataset.loaded) return;
    const fromSel = $('diff-from-select');
    const toSel = $('diff-to-select');
    const colSel = $('diff-col-select');
    const fromIdx = fromSel ? fromSel.value || '0' : '0';
    const toIdx = toSel ? toSel.value || '-1' : '-1';
    const reqCol = keepColumn && colSel && colSel.value ? `&column=${encodeURIComponent(colSel.value)}` : '';

    try {
      const diff = await apiFetch(`/api/datasets/diff?from=${encodeURIComponent(fromIdx)}&to=${encodeURIComponent(toIdx)}${reqCol}`);
      const b = diff.before;
      const a = diff.after;
      const d = diff.delta;

      $('tl-rows-delta').textContent = formatSigned(d.rows);
      $('tl-rows-sub').textContent = `${formatInt(b.rows)} → ${formatInt(a.rows)}`;
      $('tl-missing-delta').textContent = formatSigned(d.missing_cells);
      $('tl-missing-sub').textContent = `${formatInt(b.missing_cells)} → ${formatInt(a.missing_cells)}`;
      $('tl-dup-delta').textContent = formatSigned(d.duplicates);
      $('tl-dup-sub').textContent = `${formatInt(b.duplicates)} → ${formatInt(a.duplicates)}`;

      const colDeltas = diff.column_deltas || [];
      if (colSel) {
        const currentVal = keepColumn ? colSel.value : (diff.distribution ? diff.distribution.column : '');
        colSel.innerHTML = colDeltas
          .map((c) => `<option value="${escapeHtml(c.column)}">${escapeHtml(c.column)}${c.changed ? ' (changed)' : ''}</option>`)
          .join('');
        if (currentVal && colDeltas.some((c) => c.column === currentVal)) {
          colSel.value = currentVal;
        }
      }

      const rows = colDeltas.map((c) => [
        c.column,
        c.changed ? 'Changed' : 'Unchanged',
        `${c.missing_before} → ${c.missing_after}`,
        `${c.mean_before ?? '—'} → ${c.mean_after ?? '—'}`,
        `${c.median_before ?? '—'} → ${c.median_after ?? '—'}`,
        `${c.std_before ?? '—'} → ${c.std_after ?? '—'}`,
      ]);
      renderTable(
        $('diff-columns-table-wrap'),
        ['Column', 'Status', 'Missing (B → A)', 'Mean (B → A)', 'Median (B → A)', 'Std (B → A)'],
        rows,
        'No shared numeric columns to compare.'
      );

      const stage = $('diff-chart-stage');
      const mount = $('diff-dist-mount');
      if (diff.distribution && window.Plotly && stage && mount) {
        stage.hidden = false;
        const dist = diff.distribution;
        window.Plotly.react(
          mount,
          [
            {
              x: dist.labels,
              y: dist.before_counts,
              name: `Before (Step ${diff.from_index})`,
              type: 'bar',
              opacity: 0.65,
            },
            {
              x: dist.labels,
              y: dist.after_counts,
              name: `After (Step ${diff.to_index})`,
              type: 'bar',
              opacity: 0.65,
            },
          ],
          {
            barmode: 'overlay',
            title: `Distribution shift: ${dist.column}`,
            margin: { l: 45, r: 24, t: 48, b: 64 },
            paper_bgcolor: 'transparent',
            plot_bgcolor: 'transparent',
            legend: { orientation: 'h', y: 1.12 },
          },
          { responsive: true, displaylogo: false }
        );
      } else if (stage) {
        stage.hidden = true;
      }
    } catch (err) {
      showStatus(err.message || 'Unable to compute snapshot diff.', 'error');
    }
  }

  async function init() {
    wireEvents();
    const initialHash = (window.location.hash || '#eda').replace('#', '');
    setActiveView(initialHash, false);

    const listData = await refreshDatasetLists();
    if (listData && listData.active && listData.active.loaded) {
      await loadEdaOverview();
      if (state.activeView === 'viz') await loadVizStudio();
      if (state.activeView === 'ask') await loadAskContext();
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})();
