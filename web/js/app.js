/* =====================================================================
   Smart Expense Analyzer — front end
   ===================================================================== */
(() => {
  'use strict';

  // ---------------------------------------------------------------- constants
  const CATS = ['Bills & Fees', 'Food & Drinks', 'Transport'];
  const CAT_AR = { 'Bills & Fees': 'فواتير ورسوم', 'Food & Drinks': 'أكل ومشروبات', 'Transport': 'نقل' };
  const CAT_VAR = { 'Bills & Fees': '--s-bills', 'Food & Drinks': '--s-food', 'Transport': '--s-transport' };
  const CAT_ICON = { 'Bills & Fees': '🧾', 'Food & Drinks': '🍽️', 'Transport': '🚌' };
  const PAGES = {
    overview: ['نظرة عامة', 'ملخص صرفك حسب الأصناف والأشهر'],
    add: ['إضافة معاملة', 'دخّل مصروف جديد وخلي الذكاء الاصطناعي يحلله'],
    forecast: ['التوقع', 'شكد راح تصرف الأسبوع الجاي حسب شبكة LSTM'],
    alerts: ['التنبيهات', 'المصاريف غير الطبيعية اللي كشفها الـ Autoencoder'],
    models: ['المودلات والنتائج', 'الشبكات العصبية الأربع ونتائج تقييمها'],
  };
  const ICONS = {
    wallet: '<svg viewBox="0 0 24 24"><rect x="3" y="6" width="18" height="14" rx="2.5"/><path d="M3 10h18M16 15h2"/></svg>',
    calendar: '<svg viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="16" rx="2.5"/><path d="M3 10h18M8 3v4M16 3v4"/></svg>',
    receipt: '<svg viewBox="0 0 24 24"><path d="M6 3h12v18l-3-2-3 2-3-2-3 2z"/><path d="M9 8h6M9 12h6"/></svg>',
    trophy: '<svg viewBox="0 0 24 24"><path d="M8 4h8v5a4 4 0 01-8 0z"/><path d="M8 6H5a3 3 0 003 4M16 6h3a3 3 0 01-3 4M12 13v4M9 21h6"/></svg>',
    spark: '<svg viewBox="0 0 24 24"><path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18M6 18l2.5-2.5M15.5 8.5L18 6"/></svg>',
    alert: '<svg viewBox="0 0 24 24"><path d="M12 3l9 16H3z"/><path d="M12 10v4M12 17h.01"/></svg>',
    cash: '<svg viewBox="0 0 24 24"><rect x="2" y="6" width="20" height="12" rx="2"/><circle cx="12" cy="12" r="2.5"/></svg>',
    search: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>',
    check: '<svg viewBox="0 0 24 24"><path d="M5 12l5 5 9-10"/></svg>',
    trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>',
  };

  // ---------------------------------------------------------------- helpers
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const nf = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
  const moneyTxt = (x) => `₹ ${nf.format(x)}`;
  const money = (x) => `<span class="num">${moneyTxt(x)}</span>`;
  const pct = (x, d = 0) => `<span class="num">${(x * 100).toFixed(d)}%</span>`;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const catColor = (c) => css(CAT_VAR[c] || '--muted-mark');
  const catChip = (c) => `<span class="chip"><span class="dot" style="background:var(${CAT_VAR[c]})"></span>${CAT_AR[c] || esc(c)}</span>`;

  async function api(path, opts = {}) {
    const res = await fetch(`/api/${path}`, { headers: { 'Content-Type': 'application/json' }, ...opts });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
    return res.json();
  }

  function toast(msg, kind = '') {
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    el.innerHTML = `${kind === 'bad' ? ICONS.alert : ICONS.check}<span>${msg}</span>`;
    $('#toasts').appendChild(el);
    setTimeout(() => { el.classList.add('hide'); setTimeout(() => el.remove(), 300); }, 3200);
  }

  function kpiCard({ label, value, foot = '', icon = '', color = '' }) {
    return `<div class="card kpi">
      ${color ? `<span class="cat-bar" style="background:${color}"></span>` : ''}
      <div class="kpi-top"><span class="kpi-label">${label}</span>${icon ? `<span class="kpi-icon">${ICONS[icon]}</span>` : ''}</div>
      <div class="kpi-value">${value}</div>
      <div class="kpi-foot">${foot}</div></div>`;
  }
  const deltaPill = (now, before) => {
    const d = now - before;
    return `<span class="delta ${d > 0 ? 'up' : 'down'}">${d > 0 ? '▲' : '▼'} ${money(Math.abs(d))}</span>`;
  };

  function legendHTML(items) {
    return items.map(([name, color, line]) =>
      `<span class="legend-item"><i class="${line ? 'line' : ''}" style="background:${color}"></i>${name}</span>`).join('');
  }

  // ---------------------------------------------------------------- charts
  const charts = {};
  function chartDefaults() {
    Chart.defaults.font.family = css('--font') || 'sans-serif';
    Chart.defaults.font.size = 12;
    Chart.defaults.color = css('--text-2');
    Chart.defaults.borderColor = css('--grid');
  }
  const tooltip = () => ({
    rtl: true, textDirection: 'rtl', backgroundColor: css('--surface'), titleColor: css('--text-1'), bodyColor: css('--text-2'),
    borderColor: css('--border'), borderWidth: 1, padding: 12, cornerRadius: 10, boxPadding: 6, usePointStyle: true,
    titleFont: { weight: '600' },
  });
  function draw(id, config) {
    charts[id]?.destroy();
    charts[id] = new Chart(document.getElementById(id), config);
  }

  // ---------------------------------------------------------------- state
  const state = { months: '', meta: null, catChoice: '', imageConf: null, alertFilter: 'all', alerts: null, lastResult: null };

  // ---------------------------------------------------------------- overview
  async function loadOverview() {
    const s = await api(`summary${state.months ? `?months=${state.months}` : ''}`);
    const k = s.kpi;
    $('#ov-kpis').innerHTML = [
      kpiCard({ label: 'إجمالي الصرف', value: money(k.total), foot: `<span class="num">${nf.format(k.count)}</span> معاملة`, icon: 'wallet' }),
      kpiCard({ label: 'متوسط الصرف الشهري', value: money(k.monthly_avg), foot: `على <span class="num">${k.months}</span> شهر`, icon: 'calendar' }),
      kpiCard({ label: 'متوسط المعاملة', value: money(k.avg_tx), foot: `الوسيط ${money(k.median_tx)}`, icon: 'receipt' }),
      kpiCard({ label: 'أكثر صنف صرفاً', value: CAT_AR[k.top], foot: `${pct(k.top_share)} من إجمالي الصرف`, icon: 'trophy', color: catColor(k.top) }),
    ].join('');

    // stacked monthly bars — 2px surface gaps between segments
    const surface = css('--surface');
    draw('ch-monthly', {
      type: 'bar',
      data: {
        labels: s.monthly.labels,
        datasets: CATS.map((c) => ({
          label: CAT_AR[c], data: s.monthly.series[c], backgroundColor: catColor(c),
          borderColor: surface, borderWidth: { top: 2 }, borderRadius: 4, borderSkipped: 'bottom', maxBarThickness: 34,
        })),
      },
      options: {
        maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: { ...tooltip(), callbacks: { label: (c) => ` ${c.dataset.label}: ${moneyTxt(c.raw)}`,
            footer: (items) => `المجموع: ${moneyTxt(items.reduce((a, i) => a + i.raw, 0))}` } },
        },
        scales: {
          x: { stacked: true, grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 12 } },
          y: { stacked: true, border: { display: false }, ticks: { callback: (v) => (v >= 1000 ? `${v / 1000}k` : v) } },
        },
      },
    });
    $('#page-overview [data-legend]').innerHTML = legendHTML(CATS.map((c) => [CAT_AR[c], catColor(c)]));

    const total = Object.values(s.totals).reduce((a, b) => a + b, 0);
    const sorted = [...CATS].sort((a, b) => s.totals[b] - s.totals[a]);
    $('#ov-breakdown').innerHTML = sorted.map((c) => `
      <div class="bd-row">
        <div class="bd-top"><span class="bd-name"><span class="dot" style="background:var(${CAT_VAR[c]})"></span>${CAT_ICON[c]} ${CAT_AR[c]}</span>
          <span><span class="bd-val">${money(s.totals[c])}</span><span class="bd-share">${pct(s.totals[c] / total)}</span></span></div>
        <div class="bar"><span style="width:${(s.totals[c] / total) * 100}%;background:var(${CAT_VAR[c]})"></span></div>
      </div>`).join('') + `<div class="bd-total"><span>المجموع</span><b>${money(total)}</b></div>`;

    $('#ov-recent').innerHTML = `<thead><tr><th>التاريخ</th><th>الوصف</th><th>الصنف</th><th>المبلغ</th><th>المصدر</th></tr></thead><tbody>${
      s.recent.map((r) => `<tr><td class="muted"><span class="num">${r.date}</span></td><td>${esc(r.title)}</td><td>${catChip(r.category)}</td>
        <td class="amount">${money(r.amount)}</td><td>${r.source === 'user' ? '<span class="tag">مضافة</span>' : '<span class="tag gray">السجل</span>'}</td></tr>`).join('')
    }</tbody>`;
  }

  // ---------------------------------------------------------------- add
  function buildCatPicker() {
    const box = $('#cat-picker');
    box.innerHTML = `<button type="button" data-cat="" class="active">✨ تلقائي</button>` +
      CATS.map((c) => `<button type="button" data-cat="${c}">${CAT_ICON[c]} ${CAT_AR[c]}</button>`).join('');
    box.addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return;
      setCat(b.dataset.cat);
      state.imageConf = null;   // chosen by hand, not by the photo model
    });
  }
  function setCat(cat) {
    $$('#cat-picker button').forEach((x) => x.classList.toggle('active', x.dataset.cat === cat));
    state.catChoice = cat;
  }

  // ---------------------------------------------------------------- photo -> category (model 4)
  const MAX_SIDE = 640;
  function toDataURL(blob) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const k = Math.min(1, MAX_SIDE / Math.max(img.width, img.height));
        const c = document.createElement('canvas');
        c.width = Math.round(img.width * k); c.height = Math.round(img.height * k);
        c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
        URL.revokeObjectURL(img.src);
        resolve(c.toDataURL('image/jpeg', 0.9));
      };
      img.onerror = () => reject(new Error('ما كدرت أفتح الصورة'));
      img.src = URL.createObjectURL(blob);
    });
  }

  function clearPhoto() {
    $('#photo-filled').hidden = true; $('#photo-empty').hidden = false;
    $('#photo-img').removeAttribute('src');
    if (state.imageConf !== null) setCat('');
    state.imageConf = null;
  }

  async function handlePhoto(blob) {
    if (!blob || !blob.type.startsWith('image/')) { toast('هذا الملف مو صورة', 'bad'); return; }
    let url;
    try { url = await toDataURL(blob); } catch (e) { toast(e.message, 'bad'); return; }
    $('#photo-img').src = url;
    $('#photo-empty').hidden = true; $('#photo-filled').hidden = false;
    const info = $('#photo-info');
    info.innerHTML = '<div class="p-loading"><span class="spinner"></span>المودل دا يتعرّف على الصورة…</div>';
    try {
      const r = await api('classify-image', { method: 'POST', body: JSON.stringify({ image: url }) });
      const top = r.top.map((t) => `${esc(t.label)} ${(t.prob * 100).toFixed(0)}%`).join(' · ');
      if (r.sure) {
        $('#f-title').value = r.title; $('#f-title').classList.remove('invalid');
        $('#suggest').hidden = true;
        setCat(r.category); state.imageConf = r.confidence;
        info.innerHTML = `<div class="p-title">${esc(r.title)}</div>
          <div class="p-row">${catChip(r.category)}<span>ثقة ${pct(r.confidence)}</span></div>
          <div class="p-top">${top}</div>`;
      } else {
        state.imageConf = null;
        info.innerHTML = `<div class="p-warn">المودل مو متأكد شنو هذا الشي، اكتب الوصف أو اختار الصنف بنفسك.</div>
          <div class="p-top">${top}</div>`;
      }
    } catch (e) {
      info.innerHTML = `<div class="p-warn">ما كدرت أحلل الصورة: ${esc(e.message)}</div>`;
    }
  }

  let camStream = null;
  function stopCam() { camStream?.getTracks().forEach((t) => t.stop()); camStream = null; }
  async function openCamera() {
    // Phones: the native camera through the file input. Computers: a live webcam preview.
    if (matchMedia('(pointer: coarse)').matches || !navigator.mediaDevices?.getUserMedia) { $('#cam-in').click(); return; }
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
    } catch { $('#cam-in').click(); return; }
    $('#cam-video').srcObject = camStream;
    $('#cam-dialog').showModal();
  }

  function wirePhoto() {
    const box = $('#photo-box');
    const pick = (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) handlePhoto(f); };
    $('#file-in').addEventListener('change', pick);
    $('#cam-in').addEventListener('change', pick);
    $('#upload-btn').addEventListener('click', () => $('#file-in').click());
    $('#cam-btn').addEventListener('click', openCamera);
    $('#photo-clear').addEventListener('click', clearPhoto);
    $('#cam-cancel').addEventListener('click', () => $('#cam-dialog').close());
    $('#cam-dialog').addEventListener('close', stopCam);
    $('#cam-shot').addEventListener('click', () => {
      const v = $('#cam-video'), c = document.createElement('canvas');
      c.width = v.videoWidth; c.height = v.videoHeight;
      c.getContext('2d').drawImage(v, 0, 0);
      c.toBlob((b) => { $('#cam-dialog').close(); handlePhoto(b); }, 'image/jpeg', 0.92);
    });
    ['dragenter', 'dragover'].forEach((ev) => box.addEventListener(ev, (e) => { e.preventDefault(); box.classList.add('drag'); }));
    ['dragleave', 'drop'].forEach((ev) => box.addEventListener(ev, () => box.classList.remove('drag')));
    box.addEventListener('drop', (e) => {
      e.preventDefault();
      const f = [...e.dataTransfer.files].find((x) => x.type.startsWith('image/'));
      if (f) handlePhoto(f); else toast('ما لكيت صورة. احفظ الصورة أولاً أو انسخها والصقها بـ Ctrl+V', 'bad');
    });
    document.addEventListener('paste', (e) => {
      if (!$('#page-add').classList.contains('active')) return;
      const item = [...(e.clipboardData?.items || [])].find((x) => x.type.startsWith('image/'));
      if (item) { e.preventDefault(); handlePhoto(item.getAsFile()); }
    });
  }

  let suggestTimer;
  function wireSuggest() {
    $('#f-title').addEventListener('input', (e) => {
      clearTimeout(suggestTimer);
      const v = e.target.value.trim();
      if (!v) { $('#suggest').hidden = true; return; }
      suggestTimer = setTimeout(async () => {
        try {
          const r = await api(`classify?title=${encodeURIComponent(v)}`);
          $('#suggest-chip').innerHTML = `<span class="dot" style="background:var(${CAT_VAR[r.category]})"></span>${CAT_AR[r.category]}`;
          $('#suggest-conf').innerHTML = `ثقة ${pct(r.confidence)}`;
          $('#suggest').hidden = false;
        } catch { /* ignore */ }
      }, 300);
    });
  }

  function renderResult(r) {
    const flag = r.is_anomaly;
    const scoreFill = Math.min(r.score / (2 * r.threshold), 1) * 100;
    $('#result').innerHTML = `
      <div class="card-head"><div><h3>نتيجة التحليل</h3><p>«${esc(r.title)}» · ${money(r.amount)}</p></div></div>
      <div class="verdict ${flag ? 'bad' : 'ok'}">
        <span class="v-icon">${flag ? ICONS.alert : ICONS.check}</span>
        <div><h4>${flag ? 'صرف غير طبيعي' : 'المعاملة طبيعية'}</h4>
        <p>${flag
          ? `المبلغ أعلى بحوالي <b>${Math.round(r.ratio)} مرة</b> من المعتاد لصنف ${CAT_AR[r.category]}، اللي هو ${money(r.median)} تقريباً.`
          : `انحفظت بصنف ${CAT_AR[r.category]}، والمبلغ ضمن النطاق المعتاد.`}</p></div>
      </div>
      <div class="metric-list">
        <div class="metric"><div class="metric-top"><span class="k">الصنف</span>${catChip(r.category)}</div></div>
        <div class="metric">
          <div class="metric-top"><span class="k">${r.from_image ? 'ثقة مودل الصور (MobileNetV2)' : 'ثقة المودل الأول (التصنيف)'}</span><span class="v">${pct(r.confidence)}</span></div>
          <div class="meter"><span style="width:${r.confidence * 100}%;background:var(--brand)"></span></div>
        </div>
        <div class="metric">
          <div class="metric-top"><span class="k">درجة الشذوذ (Autoencoder)</span><span class="v num">${r.score.toFixed(3)}</span></div>
          <div class="meter"><span style="width:${scoreFill}%;background:var(${flag ? '--critical' : '--good'})"></span><i class="tick" style="left:50%"></i></div>
          <div class="meter-scale"><span>طبيعي</span><span>العتبة ${r.threshold.toFixed(3)}</span><span>شاذ</span></div>
        </div>
        <div class="metric"><div class="metric-top"><span class="k">المعتاد لهذا الصنف (الوسيط)</span><span class="v">${money(r.median)}</span></div></div>
      </div>
      ${r.manual && r.predicted !== r.category ? `<p class="footnote">اخترت الصنف يدوياً · المودل كان يتوقع ${CAT_AR[r.predicted]}.</p>` : ''}`;
  }

  async function loadUserTable() {
    const rows = await api('transactions');
    $('#user-table').innerHTML = `<thead><tr><th>التاريخ</th><th>الوصف</th><th>الصنف</th><th>المبلغ</th><th>الثقة</th><th>الحالة</th><th></th></tr></thead><tbody>${
      rows.length ? rows.map((r) => `<tr>
        <td class="muted"><span class="num">${r.date}</span></td><td>${esc(r.title)}</td><td>${catChip(r.category)}</td>
        <td class="amount">${money(r.amount)}</td><td>${pct(r.confidence)}</td>
        <td>${r.is_anomaly ? '<span class="status bad">⚠ غير طبيعي</span>' : '<span class="status ok">✓ طبيعي</span>'}</td>
        <td><button class="row-del" data-id="${r.id}" title="حذف">${ICONS.trash}</button></td></tr>`).join('')
        : '<tr><td colspan="7" class="table-empty">بعد ما ضفت أي معاملة.</td></tr>'
    }</tbody>`;
  }

  function wireForm() {
    const form = $('#tx-form');
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const title = $('#f-title').value.trim();
      const amount = parseFloat($('#f-amount').value);
      const err = $('#form-error');
      $('#f-title').classList.toggle('invalid', !title);
      $('#f-amount').classList.toggle('invalid', !(amount > 0));
      if (!title || !(amount > 0)) { err.textContent = 'اكتب وصف للمعاملة ومبلغ أكبر من صفر.'; err.hidden = false; return; }
      err.hidden = true;
      const btn = $('#submit-btn'); btn.classList.add('loading'); btn.disabled = true;
      try {
        const r = await api('transactions', { method: 'POST', body: JSON.stringify({
          title, amount, date: `${$('#f-date').value}T${$('#f-time').value}`, category: state.catChoice || null,
          image_confidence: state.catChoice && state.imageConf !== null ? state.imageConf : null }) });
        renderResult(r);
        toast(r.is_anomaly ? 'انحفظت المعاملة · عليها تنبيه صرف زايد' : 'انحفظت المعاملة بنجاح', r.is_anomaly ? 'bad' : '');
        form.reset(); $('#f-date').value = state.meta.next_date; $('#f-time').value = '12:00'; $('#suggest').hidden = true;
        clearPhoto();
        await Promise.all([loadUserTable(), refreshBadge()]);
      } catch (ex) {
        err.textContent = `صار خطأ: ${ex.message}`; err.hidden = false;
      } finally { btn.classList.remove('loading'); btn.disabled = false; }
    });

    $('#user-table').addEventListener('click', async (e) => {
      const b = e.target.closest('.row-del'); if (!b) return;
      await api(`transactions/${b.dataset.id}`, { method: 'DELETE' });
      toast('انحذفت المعاملة');
      await Promise.all([loadUserTable(), refreshBadge()]);
    });
  }

  // ---------------------------------------------------------------- forecast
  async function loadForecast() {
    const f = await api('forecast');
    const total = CATS.reduce((a, c) => a + f.categories[c].predicted, 0);
    const avg = CATS.reduce((a, c) => a + f.categories[c].avg4, 0);
    $('#fc-kpis').innerHTML = [
      kpiCard({ label: 'المتوقع للأسبوع الجاي', value: money(total), foot: `${deltaPill(total, avg)} عن معدل آخر 4 أسابيع`, icon: 'spark' }),
      ...CATS.map((c) => kpiCard({ label: `${CAT_ICON[c]} ${CAT_AR[c]}`, value: money(f.categories[c].predicted),
        foot: `${deltaPill(f.categories[c].predicted, f.categories[c].avg4)} عن المعدل`, color: catColor(c) })),
    ].join('');
    const warn = $('#fc-warning');
    warn.hidden = f.recent_count >= 10;
    warn.innerHTML = `${ICONS.alert}<span>آخر ${f.window} أسابيع بيها ${f.recent_count} معاملات بس، فالتوقع ممكن يكون غير دقيق.</span>`;
    $('#fc-sub').innerHTML = `آخر 20 أسبوع، والخط المنقط هو توقع LSTM للأسبوع اللي يبدي <span class="num">${f.week_start}</span>`;

    const labels = [...f.history.labels, f.week_start];
    const n = f.history.labels.length;
    const surface = css('--surface');
    const datasets = [];
    CATS.forEach((c) => {
      const col = catColor(c);
      datasets.push({ label: CAT_AR[c], data: [...f.history.series[c], null], borderColor: col, backgroundColor: col,
        borderWidth: 2, pointRadius: 3, pointHoverRadius: 6, pointBackgroundColor: col, pointBorderColor: surface, pointBorderWidth: 1.5, tension: 0.35, cubicInterpolationMode: 'monotone' });
      const fc = Array(n + 1).fill(null);
      fc[n - 1] = f.history.series[c][n - 1]; fc[n] = f.categories[c].predicted;
      datasets.push({ label: `توقع ${CAT_AR[c]}`, data: fc, borderColor: col, borderDash: [5, 5], borderWidth: 2,
        pointRadius: [0, ...Array(n).fill(0)].map((_, i) => (i === n ? 7 : 0)), pointBackgroundColor: surface,
        pointBorderColor: col, pointBorderWidth: 2.5, pointHoverRadius: 8, isForecast: true });
    });
    draw('ch-forecast', {
      type: 'line', data: { labels, datasets },
      options: {
        maintainAspectRatio: false, interaction: { mode: 'index', intersect: false }, spanGaps: false,
        plugins: {
          legend: { display: false },
          tooltip: { ...tooltip(), filter: (i) => i.raw !== null && !(i.dataset.isForecast && i.dataIndex !== n),
            callbacks: { label: (c) => ` ${c.dataset.label}: ${moneyTxt(c.raw)}` } },
        },
        scales: {
          x: { grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 16, callback(v) { const l = this.getLabelForValue(v); return l.slice(5); } } },
          y: { beginAtZero: true, border: { display: false }, ticks: { callback: (v) => (v >= 1000 ? `${v / 1000}k` : v) } },
        },
      },
    });
    $('#page-forecast [data-legend]').innerHTML = legendHTML([...CATS.map((c) => [CAT_AR[c], catColor(c), true]),
      ['توقع (منقط)', css('--text-3'), true]]);

    const m = f.metrics;
    $('#fc-metrics').innerHTML = `<thead><tr><th>الصنف</th><th>خطأ LSTM</th><th>خطأ معدل آخر 4 أسابيع</th><th>التحسّن</th></tr></thead><tbody>${
      CATS.map((c) => { const a = m.lstm[c], b = m.baseline[c]; return `<tr><td>${catChip(c)}</td><td class="amount">${money(a)}</td>
        <td class="muted">${money(b)}</td><td><span class="delta down">▼ ${pct(1 - a / b)}</span></td></tr>`; }).join('')
    }<tr><td><b>المعدل</b></td><td class="amount">${money(m.lstm_mean)}</td><td class="muted">${money(m.baseline_mean)}</td>
      <td><span class="delta down">▼ ${pct(1 - m.lstm_mean / m.baseline_mean)}</span></td></tr></tbody>`;
  }

  // ---------------------------------------------------------------- alerts
  async function refreshBadge() {
    state.alerts = await api('anomalies');
    $('#nav-alerts-count').textContent = state.alerts.kpi.count;
  }

  function renderAlertTable() {
    const rows = state.alerts.flagged.filter((r) => state.alertFilter === 'all' || r.category === state.alertFilter);
    const max = Math.max(...state.alerts.flagged.map((r) => r.score), state.alerts.threshold);
    $('#al-table').innerHTML = `<thead><tr><th>التاريخ</th><th>الوصف</th><th>الصنف</th><th>المبلغ</th><th>شدة الشذوذ</th><th>المصدر</th></tr></thead><tbody>${
      rows.length ? rows.map((r) => `<tr><td class="muted"><span class="num">${r.date}</span></td><td>${esc(r.title)}</td><td>${catChip(r.category)}</td>
        <td class="amount">${money(r.amount)}</td>
        <td><div class="sev"><div class="bar"><span style="width:${(r.score / max) * 100}%"></span></div><span class="num muted">${r.score.toFixed(3)}</span></div></td>
        <td>${r.source === 'user' ? '<span class="tag">مضافة</span>' : '<span class="tag gray">السجل</span>'}</td></tr>`).join('')
        : '<tr><td colspan="6" class="table-empty">ماكو تنبيهات بهذا الصنف.</td></tr>'
    }</tbody>`;
  }

  async function loadAlerts() {
    await refreshBadge();
    const a = state.alerts, k = a.kpi;
    $('#al-kpis').innerHTML = [
      kpiCard({ label: 'عدد التنبيهات', value: `<span class="num">${k.count}</span>`, foot: `من أصل <span class="num">${nf.format(k.total)}</span> معاملة · ${pct(k.count / k.total, 1)}`, icon: 'alert' }),
      kpiCard({ label: 'مجموع الصرف غير الطبيعي', value: money(k.amount), foot: `${pct(k.share)} من كل الصرف`, icon: 'cash' }),
      kpiCard({ label: 'أكبر تنبيه', value: k.biggest ? money(k.biggest.amount) : '—',
        foot: k.biggest ? `${esc(k.biggest.title)} · ${CAT_AR[k.biggest.category]}` : '', icon: 'search' }),
    ].join('');

    const surface = css('--surface');
    const fmtDate = (ms) => new Date(ms).toLocaleDateString('en-GB', { month: 'short', year: 'numeric' });
    draw('ch-alerts', {
      type: 'scatter',
      data: { datasets: [
        { label: 'طبيعي', data: a.points.filter((p) => !p.a), backgroundColor: css('--muted-mark'), pointRadius: 3.5, pointHoverRadius: 6 },
        { label: 'غير طبيعي', data: a.points.filter((p) => p.a), backgroundColor: css('--critical'), borderColor: surface,
          borderWidth: 2, pointRadius: 6.5, pointHoverRadius: 9 },
      ] },
      options: {
        maintainAspectRatio: false,
        plugins: { legend: { display: false }, tooltip: { ...tooltip(), callbacks: {
          title: (items) => items[0].raw.t, label: (c) => ` ${moneyTxt(c.raw.y)} · ${new Date(c.raw.x).toLocaleDateString('en-GB')}` } } },
        scales: {
          x: { type: 'linear', grid: { display: false }, ticks: { callback: fmtDate, maxTicksLimit: 9, maxRotation: 0 } },
          y: { type: 'logarithmic', border: { display: false },
            ticks: { callback: (v) => ([1, 10, 100, 1000, 10000, 100000].includes(v) ? `₹ ${nf.format(v)}` : null) } },
        },
      },
    });

    $('#al-filter').innerHTML = `<button data-f="all" class="${state.alertFilter === 'all' ? 'active' : ''}">الكل</button>` +
      CATS.map((c) => `<button data-f="${c}" class="${state.alertFilter === c ? 'active' : ''}">${CAT_AR[c]}</button>`).join('');
    renderAlertTable();
  }

  // ---------------------------------------------------------------- models
  async function loadModels() {
    const [m, f] = await Promise.all([api('models'), api('forecast')]);
    const c = m.classifier || {}, an = m.anomaly || {};
    const card = (num, title, sub, desc, stats, specs) => `<div class="card model-card">
      <div class="model-head"><span class="model-num">${num}</span><div><h3>${title}</h3><p>${sub}</p></div></div>
      <p class="model-desc">${desc}</p>
      <div class="stat-grid">${stats.map(([k, v, good]) => `<div class="stat"><div class="s-k">${k}</div><div class="s-v ${good ? 'good' : ''}">${v}</div></div>`).join('')}</div>
      <ul class="specs">${specs.map((s) => `<li>${s}</li>`).join('')}</ul></div>`;
    $('#model-cards').innerHTML = [
      card(1, 'تصنيف المعاملة', 'TF-IDF + Dense Neural Network', 'يقرا وصف المعاملة ويحدد صنفها تلقائياً من بين ثلاث أصناف.',
        [['الدقة (Accuracy)', pct(c.nn_accuracy, 1), true], ['Macro-F1', pct(c.nn_macro_f1, 1)],
         ['Logistic Regression', pct(c.baseline_logreg_accuracy, 1)], ['عدد العينات', `<span class="num">${c.n_labelled}</span>`]],
        ['تمثيل الحروف (char n-grams 1–4)', 'طبقة Dense(32) + Dropout + Softmax', 'تقييم بـ 5-fold cross-validation']),
      card(2, 'توقع الصرف', 'LSTM Time-Series Forecasting', 'يتوقع صرف الأسبوع الجاي لكل صنف من آخر 8 أسابيع.',
        [['خطأ LSTM', money(f.metrics.lstm_mean), true], ['خطأ المعدل البسيط', money(f.metrics.baseline_mean)],
         ['التحسّن', pct(1 - f.metrics.lstm_mean / f.metrics.baseline_mean), true], ['فترة الاختبار', '12 أسبوع']],
        ['تجميع أسبوعي + log1p', 'LSTM(32) + Dense(16)', 'تقسيم زمني بدون خلط']),
      card(3, 'كشف الصرف غير الطبيعي', 'Denoising Autoencoder Ensemble', 'ينبهك على المصاريف الأعلى بهواية من المعتاد لصنفها.',
        [['التنبيهات', `<span class="num">${an.flagged} / ${an.n}</span>`], ['كشف الشذوذ الاصطناعي', pct(an.synthetic_recall), true],
         ['العتبة', `<span class="num">${(an.threshold || 0).toFixed(3)}</span>`], ['عدد الشبكات', '5']],
        ['عنق زجاجة 8 ← 2 ← 8', 'خطأ إعادة البناء > percentile 95', 'التنبيه بس للمبالغ الأعلى من الوسيط']),
      card(4, 'التصنيف من الصورة', 'MobileNetV2 CNN · Transfer Learning', 'تصوّر الشي أو ترفع صورته، والمودل يعرف شنو هو ويحدد صنفه بدون ما تكتب الوصف.',
        [['التدريب المسبق', 'ImageNet'], ['أصناف ImageNet', '<span class="num">1000</span>'],
         ['المربوطة بأصنافنا', `<span class="num">${m.image ? m.image.mapped_classes : '–'}</span>`], ['حجم الصورة', '<span class="num">224×224</span>']],
        ['الكاميرا أو رفع صورة أو لصقها من Google', 'مجموع الاحتمالات لكل صنف من أصنافنا', 'إذا ما متأكد يطلب منك تختار بنفسك']),
    ].join('');
  }

  // ---------------------------------------------------------------- router
  const loaders = { overview: loadOverview, add: loadUserTable, forecast: loadForecast, alerts: loadAlerts, models: loadModels };
  async function route() {
    const page = (location.hash || '#overview').slice(1);
    const key = PAGES[page] ? page : 'overview';
    $$('.page').forEach((p) => p.classList.toggle('active', p.id === `page-${key}`));
    $$('.nav-item').forEach((a) => a.classList.toggle('active', a.dataset.page === key));
    $('#page-title').textContent = PAGES[key][0];
    $('#page-sub').textContent = PAGES[key][1];
    document.title = `${PAGES[key][0]} · محلل المصاريف الذكي`;
    closeMenu();
    try { await loaders[key](); } catch (e) { toast(`تعذّر تحميل البيانات: ${e.message}`, 'bad'); }
  }

  // ---------------------------------------------------------------- shell
  const closeMenu = () => { $('#sidebar').classList.remove('open'); $('#scrim').classList.remove('show'); };
  function wireShell() {
    $('#menu-btn').addEventListener('click', () => { $('#sidebar').classList.add('open'); $('#scrim').classList.add('show'); });
    $('#scrim').addEventListener('click', closeMenu);
    $('#theme-btn').addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next;
      localStorage.setItem('theme', next);
      chartDefaults(); route();
    });
    $('#period').addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return;
      $$('#period button').forEach((x) => x.classList.toggle('active', x === b));
      state.months = b.dataset.months; loadOverview();
    });
    $('#al-filter').addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return;
      state.alertFilter = b.dataset.f;
      $$('#al-filter button').forEach((x) => x.classList.toggle('active', x === b));
      renderAlertTable();
    });
    window.addEventListener('hashchange', route);
  }

  async function init() {
    const saved = localStorage.getItem('theme');
    if (saved) document.documentElement.dataset.theme = saved;
    else if (matchMedia('(prefers-color-scheme: dark)').matches) document.documentElement.dataset.theme = 'dark';
    chartDefaults();
    wireShell(); buildCatPicker(); wireSuggest(); wirePhoto(); wireForm();
    state.meta = await api('meta');
    $('#f-date').value = state.meta.next_date;
    $('#data-period').innerHTML = `<span class="num">${state.meta.start}</span> ← <span class="num">${state.meta.end}</span>`;
    $('#data-count').innerHTML = `<span class="num">${nf.format(state.meta.count)}</span> معاملة صرف`;
    refreshBadge();
    route();
  }
  document.addEventListener('DOMContentLoaded', init);
})();
