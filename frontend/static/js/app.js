'use strict';
const $ = id => document.getElementById(id);
const show = el => { if (el) el.classList.remove('hidden'); };
const hide = el => { if (el) el.classList.add('hidden'); };
const TAB_TITLES = {
  keyboard: 'Keyboard',
  train: 'Train',
  personal: 'Personalize',
  audit: 'Privacy Audit',
};
let trainTotalRounds = 25;

async function api(method, path, body) {
  const opts = { method, headers: { 'Content-Type': 'application/json' } };
  if (body !== undefined) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  if (!res.ok && res.status !== 503 && res.status !== 409) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

/* Tab navigation */
document.querySelectorAll('.sidebar-link').forEach(link => {
  link.addEventListener('click', e => {
    e.preventDefault();
    const tab = link.dataset.tab;
    document.querySelectorAll('.sidebar-link').forEach(l => l.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    link.classList.add('active');
    const panel = document.getElementById('tab-' + tab);
    if (panel) panel.classList.add('active');
    const section = $('topbar-section');
    if (section) section.textContent = TAB_TITLES[tab] || tab.charAt(0).toUpperCase() + tab.slice(1);
  });
});

const sidebarToggle = $('sidebar-toggle');
if (sidebarToggle) {
  sidebarToggle.addEventListener('click', () => {
    document.querySelector('.sidebar')?.classList.toggle('collapsed');
  });
}

/* ── Theme switcher ────────────────────────────────────────────────────────── */
document.querySelectorAll('.theme-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.theme-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    document.documentElement.setAttribute('data-theme', btn.dataset.theme);
    applyAccent(activeTone.color, activeTone.rgb);
  });
});

function applyAccent(color, rgb) {
  document.documentElement.style.setProperty('--accent', color);
  document.documentElement.style.setProperty('--accent-rgb', rgb);
}

/* ── Model badge ───────────────────────────────────────────────────────────── */
async function refreshBadge() {
  try {
    const s    = await api('GET', '/api/train/status');
    const el   = $('model-badge');
    const text = $('model-badge-text');
    if (!el || !text) return;
    if (s.model_loaded) {
      el.className     = 'model-badge online';
      text.textContent = 'Model Ready';
    } else {
      el.className     = 'model-badge offline';
      text.textContent = 'Not Loaded';
    }
  } catch (_) {}
}

async function refreshConfig() {
  try {
    const cfg = await api('GET', '/api/config');
    if (!cfg) return;
    const rounds = cfg.num_rounds ?? cfg.rounds ?? 25;
    const epochs = cfg.local_epochs ?? cfg.epochs ?? 4;
    const mu     = cfg.fedprox_mu ?? cfg.mu ?? 0.01;
    const clip   = cfg.dp_clip_norm ?? cfg.clip_norm ?? 1.0;
    const noise  = cfg.dp_noise_mult ?? cfg.noise_mult ?? 0.1;
    const vocab  = cfg.vocab_size;
    const params = cfg.total_params;
    trainTotalRounds = rounds;

    $('cfg-rounds').textContent = rounds;
    $('cfg-epochs').textContent = epochs;
    $('cfg-mu').textContent     = mu;
    $('cfg-clip').textContent   = clip;
    $('cfg-noise').textContent  = noise;

    const vocabCard  = $('cfg-vocab-card');
    const paramsCard = $('cfg-params-card');
    if (vocabCard && paramsCard && vocab && params) {
      vocabCard.style.display  = 'flex';
      paramsCard.style.display = 'flex';
      $('cfg-vocab').textContent   = vocab;
      $('cfg-params').textContent  = params;
    }
  } catch (_) {
    // ignore transient errors while loading the dashboard
  }
}

refreshBadge();
refreshConfig();
setInterval(refreshBadge, 5000);
setInterval(refreshConfig, 10000);

/* ── Tone selector ─────────────────────────────────────────────────────────── */
let activeTone = { client: '', emoji: '🌐', color: '#4f8ef7', rgb: '79,142,247', name: 'Global' };

document.querySelectorAll('.persona-card').forEach(card => {
  card.addEventListener('click', () => {
    document.querySelectorAll('.persona-card').forEach(c => c.classList.remove('active'));
    card.classList.add('active');
    activeTone = {
      client: card.dataset.client,
      emoji : card.dataset.emoji,
      color : card.dataset.color,
      rgb   : card.dataset.rgb,
      name  : card.dataset.name || card.querySelector('.persona-name')?.textContent,
    };
    applyAccent(activeTone.color, activeTone.rgb);
    $('kb-tone-indicator').textContent = activeTone.emoji;
    $('stat-tone').textContent         = activeTone.name;
    const words = getWords();
    if (words.length) runPredict(words);
  });
});

/* ── Training ──────────────────────────────────────────────────────────────── */
let trainPollTimer = null;

$('btn-train').addEventListener('click', async () => {
  try {
    const res = await api('POST', '/api/train');
    if (res.status === 'already_running') {
      setTrainStatus('Already running…');
      return;
    }
    setTrainStatus('Training started…');
    pollTraining();
  } catch (e) {
    setTrainStatus('Error: ' + e.message);
  }
});

function setTrainStatus(msg) {
  $('train-status-text').textContent = msg;
}

function pollTraining() {
  clearInterval(trainPollTimer);
  trainPollTimer = setInterval(async () => {
    try {
      const s = await api('GET', '/api/train/status');
      const totalRounds = s.latest?.total ?? trainTotalRounds;
      const pct = s.rounds_done && s.rounds_done > 0
        ? Math.round((s.rounds_done / totalRounds) * 100) : 0;
      $('train-progress-bar').style.width = pct + '%';
      show($('train-progress-wrap'));

      if (s.latest) {
        setTrainStatus(
          `Round ${s.latest.round}/${totalRounds} · Loss ${s.latest.loss} · Acc ${(s.latest.acc * 100).toFixed(1)}%`
        );
        const pctLabel = $('train-pct-label');
        if (pctLabel) pctLabel.textContent = pct + '%';
        const log = $('train-log');
        show(log);
        log.textContent = `Round ${s.latest.round}/${totalRounds} — loss: ${s.latest.loss}  acc: ${(s.latest.acc * 100).toFixed(1)}%  lr: ${s.latest.lr ?? ''}`;
      }

      if (s.error) {
        setTrainStatus('Error: ' + s.error);
        clearInterval(trainPollTimer);
      }

      if (!s.running && s.model_loaded) {
        setTrainStatus('✔ Training complete!');
        $('train-progress-bar').style.width = '100%';
        const pctLabel = $('train-pct-label');
        if (pctLabel) pctLabel.textContent = '100%';
        clearInterval(trainPollTimer);
        refreshBadge();
      } else if (!s.running && !s.model_loaded && !s.error) {
        clearInterval(trainPollTimer);
      }
    } catch (_) {}
  }, 1500);
}

// Auto-poll if training was already running when page loaded
(async () => {
  try {
    const s = await api('GET', '/api/train/status');
    if (s.running) pollTraining();
  } catch (_) {}
})();

/* ── Keyboard ──────────────────────────────────────────────────────────────── */
let debounceTimer = null;
let predCount     = 0;
let wordCount     = 0;

$('kb-input').addEventListener('input', () => {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => {
    const words = getWords();
    if (words.length >= 1) runPredict(words);
    else clearSuggestions();
  }, 180);
});

$('kb-input').addEventListener('keydown', e => {
  if (e.key === 'Enter') {
    e.preventDefault();
    clearTimeout(debounceTimer);
    const words = getWords();
    if (words.length) runPredict(words);
  }
  if (e.key === 'Tab') {
    e.preventDefault();
    const top = $('sug-bar-inner').querySelector('.sug-pill.top-pill');
    if (top) top.click();
  }
  if (e.key === 'Escape') clearAll();
});

$('kb-clear-btn').addEventListener('click', clearAll);

function clearAll() {
  $('kb-input').value = '';
  $('composed-display').innerHTML = '';
  clearSuggestions();
  hide($('kb-confidence'));
  hide($('kb-error'));
  $('kb-input').focus();
}

function getWords() {
  return $('kb-input').value.trim().split(/\s+/).filter(Boolean);
}

function clearSuggestions() {
  $('sug-bar-inner').innerHTML = '<span class="sug-placeholder">Start typing to see live predictions…</span>';
  $('sug-latency').textContent = '';
}

async function runPredict(words) {
  hide($('kb-error'));
  const t0 = Date.now();
  try {
    const body = { words, top_k: 5 };
    if (activeTone.client) body.client_id = activeTone.client;
    const data = await api('POST', '/api/predict', body);
    const ms   = Date.now() - t0;
    if (data.error) {
      clearSuggestions();
      showError(data.error);
      return;
    }
    predCount++;
    $('stat-predictions').textContent = predCount;
    $('sug-latency').textContent       = ms + 'ms';
    renderSuggestions(data.predictions);
    renderConfidence(data.predictions, data.model_type);
    renderComposed(words);
  } catch (e) {
    showError('Prediction failed: ' + e.message);
  }
}

function renderSuggestions(predictions) {
  const bar = $('sug-bar-inner');
  bar.innerHTML = '';
  predictions.forEach((p, i) => {
    const pill = document.createElement('div');
    pill.className = 'sug-pill' + (i === 0 ? ' top-pill' : '');
    pill.innerHTML =
      `<span class="sug-word">${p.word}</span>` +
      `<span class="sug-pct">${(p.probability * 100).toFixed(1)}%</span>`;
    pill.addEventListener('click', () => {
      const cur = $('kb-input').value.trimEnd();
      $('kb-input').value = (cur ? cur + ' ' : '') + p.word + ' ';
      wordCount++;
      $('stat-words').textContent = wordCount;
      $('kb-input').focus();
      runPredict(getWords());
    });
    bar.appendChild(pill);
  });
}

// Fix: renderComposed only highlights words already typed — no false highlight
function renderComposed(words) {
  $('composed-display').innerHTML = words.map(w =>
    `<span class="cw-normal">${w} </span>`
  ).join('');
}

function renderConfidence(predictions, modelType) {
  const colors = [activeTone.color, '#a78bfa', '#3ecf8e', '#f59e0b', '#fb7185'];
  $('kb-confidence-rows').innerHTML = predictions.map((p, i) => {
    const pct   = (p.probability * 100).toFixed(1);
    const width = Math.max(2, Math.round(p.probability * 100));
    return `<div class="conf-row">
      <span class="conf-rank">${i + 1}</span>
      <span class="conf-word${i === 0 ? ' rank-1' : ''}">${p.word}</span>
      <div class="conf-bar-track">
        <div class="conf-bar-fill" style="width:${width}%;background:${colors[i]}"></div>
      </div>
      <span class="conf-pct-label">${pct}%</span>
    </div>`;
  }).join('');
  $('kb-model-label').textContent = modelType === 'personalized'
    ? `${activeTone.emoji} ${activeTone.name} Model`
    : '🌐 Global Model';
  $('stat-conf').textContent = (predictions[0].probability * 100).toFixed(1) + '%';
  show($('kb-confidence'));
}

/* ── Presets ───────────────────────────────────────────────────────────────── */
const PRESETS = [
  { text: 'i am planning a trip to',          tone: '✈️ Travel' },
  { text: 'please send me the report by',     tone: '💼 Work' },
  { text: 'i need to fix the bug in',         tone: '💻 Tech' },
  { text: 'the weather is really nice today', tone: '💬 Social' },
  { text: 'i love eating healthy food every', tone: '🍳 Food' },
  { text: 'the model is training and the',    tone: '💻 Tech' },
  { text: 'can you review the document and',  tone: '💼 Work' },
  { text: 'i am implementing a federated',    tone: '💻 Tech' },
  { text: 'the project deadline is next',     tone: '💼 Work' },
  { text: 'i want to go to the',              tone: '💬 Social' },
  { text: 'i made homemade bread today and',  tone: '🍳 Food' },
  { text: 'the northern lights in norway',    tone: '✈️ Travel' },
  { text: 'how are you doing today i',        tone: '💬 Social' },
  { text: 'the database query is taking',     tone: '💻 Tech' },
  { text: 'i will be in the meeting',         tone: '💼 Work' },
  { text: 'the coffee shop near my',          tone: '🍳 Food' },
  { text: 'the flight is booked and',         tone: '✈️ Travel' },
  { text: 'let me know if you want',          tone: '💬 Social' },
  { text: 'the neural network model needs',   tone: '💻 Tech' },
  { text: 'please make sure the document',    tone: '💼 Work' },
  { text: 'i want to bake cookies for',       tone: '🍳 Food' },
  { text: 'the best time to visit',           tone: '✈️ Travel' },
  { text: 'did you see the game last',        tone: '💬 Social' },
  { text: 'the api endpoint is returning',    tone: '💻 Tech' },
];

PRESETS.forEach(({ text, tone }) => {
  const btn = document.createElement('button');
  btn.className = 'preset-btn';
  btn.innerHTML = `<span class="preset-tone">${tone}</span>"${text}…"`;
  btn.addEventListener('click', () => {
    $('kb-input').value = text + ' ';
    $('kb-input').focus();
    runPredict(text.split(' ').filter(Boolean));
  });
  $('preset-grid').appendChild(btn);
});

/* ── Personalization ───────────────────────────────────────────────────────── */
let personalizePollTimer = null;

async function startPersonalization(retrain) {
  try {
    const res = await api('POST', '/api/personalize', { retrain });
    if (res.error) { $('personalize-status-text').textContent = res.error; return; }
    $('personalize-status-text').textContent = 'Running…';
    pollPersonalization();
  } catch (e) {
    $('personalize-status-text').textContent = 'Error: ' + e.message;
  }
}

$('btn-personalize').addEventListener('click', () => startPersonalization(false));
$('btn-personalize-retrain').addEventListener('click', () => startPersonalization(true));

function pollPersonalization() {
  clearInterval(personalizePollTimer);
  personalizePollTimer = setInterval(async () => {
    try {
      const s = await api('GET', '/api/personalize/status');
      if (s.error) {
        $('personalize-status-text').textContent = 'Error: ' + s.error;
        clearInterval(personalizePollTimer);
        return;
      }
      if (!s.running && s.results && s.results.length) {
        $('personalize-status-text').textContent = '✔ Done';
        clearInterval(personalizePollTimer);
        renderPersonalizeResults(s.results);
      }
    } catch (_) {}
  }, 2000);
}

function renderPersonalizeResults(results) {
  const el = $('personalize-results');
  el.innerHTML = results.map(r => {
    if (r.skipped) return `<div class="result-card muted">Client ${r.client_id} — skipped (${r.reason})</div>`;
    if (r.cached)  return `<div class="result-card"><strong>Client ${r.client_id}</strong> · ${r.persona} — cached model</div>`;
    return `<div class="result-card">
      <strong>Client ${r.client_id}</strong> · ${r.persona}<br/>
      Base acc: ${(r.base_acc * 100).toFixed(1)}% → Final: ${(r.final_acc * 100).toFixed(1)}%
      <span class="delta ${r.acc_delta >= 0 ? 'pos' : 'neg'}">${r.acc_delta >= 0 ? '+' : ''}${(r.acc_delta * 100).toFixed(1)}%</span>
      · ${r.epochs_run} epochs
    </div>`;
  }).join('');
  show(el);
}

/* ── Privacy Audit ─────────────────────────────────────────────────────────── */
let auditPollTimer = null;

$('btn-audit').addEventListener('click', async () => {
  try {
    const res = await api('POST', '/api/audit');
    if (res.error) { $('audit-status-text').textContent = res.error; return; }
    $('audit-status-text').textContent = 'Running audit…';
    pollAudit();
  } catch (e) {
    $('audit-status-text').textContent = 'Error: ' + e.message;
  }
});

function pollAudit() {
  clearInterval(auditPollTimer);
  auditPollTimer = setInterval(async () => {
    try {
      const s = await api('GET', '/api/audit/result');
      if (s.error) {
        $('audit-status-text').textContent = 'Error: ' + s.error;
        clearInterval(auditPollTimer);
        return;
      }
      if (!s.running && s.result) {
        $('audit-status-text').textContent = '✔ Audit complete';
        clearInterval(auditPollTimer);
        renderAuditResults(s.result);
      }
    } catch (_) {}
  }, 2000);
}

function renderAuditResults(r) {
  const rdp = r.rdp_budget;
  const gl  = r.gradient_leakage;
  const mi  = r.membership_inference;
  const dp  = r.dp_config;

  const miRows = Object.entries(mi)
    .filter(([k]) => k.startsWith('client_'))
    .map(([k, v]) => `<tr><td>${k}</td><td>${v.member_loss}</td><td>${v.nonmember_loss}</td><td>${v.gap}</td></tr>`)
    .join('');

  $('audit-results').innerHTML = `
    <div class="audit-section">
      <div class="audit-label">DP Config</div>
      <div class="audit-kv">Clip norm: <b>${dp.clip_norm}</b> · Noise mult: <b>${dp.noise_mult}</b> · Noise std: <b>${dp.noise_std}</b></div>
    </div>
    <div class="audit-section">
      <div class="audit-label">RDP Privacy Budget</div>
      <div class="audit-kv">ε = <b>${rdp.epsilon}</b> · δ = ${rdp.delta} · Best α = ${rdp.best_alpha} · Steps = ${rdp.steps}</div>
    </div>
    <div class="audit-section">
      <div class="audit-label">Membership Inference (loss gap)</div>
      <table class="audit-table">
        <thead><tr><th>Client</th><th>Member Loss</th><th>Non-member Loss</th><th>Gap</th></tr></thead>
        <tbody>${miRows}</tbody>
      </table>
      <div class="audit-kv">Avg gap: <b>${mi.avg_gap}</b></div>
    </div>
    <div class="audit-section">
      <div class="audit-label">Gradient Leakage (cosine similarity)</div>
      <div class="audit-kv">Avg cosine sim: <b>${gl.avg_cosine_sim}</b>
        ${Object.entries(gl).filter(([k]) => k !== 'avg_cosine_sim').map(([k,v]) => `· ${k}: ${v}`).join(' ')}
      </div>
    </div>`;
  show($('audit-results'));
}

/* ── Helper ────────────────────────────────────────────────────────────────── */
function showError(msg) {
  const el = $('kb-error');
  if (!el) return;
  el.textContent = '⚠ ' + msg;
  show(el);
}
