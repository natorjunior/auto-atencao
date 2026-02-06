const steps = Array.from(document.querySelectorAll('.step'));
const progressLabel = document.getElementById('progressLabel');
const stepIndicator = document.getElementById('stepIndicator');
const prevBtn = document.getElementById('prevBtn');
const nextBtn = document.getElementById('nextBtn');
const xpFill = document.getElementById('xpFill');
const xpLabel = document.getElementById('xpLabel');
const levelLabel = document.getElementById('levelLabel');
const scoreLabel = document.getElementById('scoreLabel');
const mapNodes = Array.from(document.querySelectorAll('.map-node'));

const TOTAL = 6;
let current = 1;

const data = {
  X: [
    [0.8, 0.1, 0.3],
    [0.2, 0.9, 0.4],
    [0.6, 0.3, 0.7]
  ],
  Wq: [
    [0.6, 0.2],
    [0.1, 0.7],
    [0.5, 0.3]
  ],
  Wk: [
    [0.4, 0.3],
    [0.9, 0.2],
    [0.1, 0.6]
  ],
  Wv: [
    [0.7, 0.4],
    [0.2, 0.9],
    [0.5, 0.1]
  ]
};

const d_k = 2;
let qIndex = 0;
let temperature = 1.0;
let mask = false;

const rowLabelsTokens = ['Token A', 'Token B', 'Token C'];
const colLabelsDims = ['d1', 'd2', 'd3'];
const colLabelsQ = ['q1', 'q2'];
const colLabelsKV = ['k1', 'k2'];
const colLabelsV = ['v1', 'v2'];
const colLabelsScores = ['Key A', 'Key B', 'Key C'];
const rowLabelsScores = ['Query A', 'Query B', 'Query C'];
const colLabelsZ = ['z1', 'z2'];

function init() {
  renderAll();
  bindNav();
  bindHero();
  bindMap();
  bindLab();
  updateStep();
}

function renderAll() {
  const Q = matMul(data.X, data.Wq);
  const K = matMul(data.X, data.Wk);
  const V = matMul(data.X, data.Wv);
  const scores = scale(matMul(Q, transpose(K)), 1 / Math.sqrt(d_k));
  const A = softmax2d(scores);
  const Z = matMul(A, V);

  renderMatrix('matX', data.X, { rowLabels: rowLabelsTokens, colLabels: colLabelsDims });
  renderMatrix('matQ', Q, { rowLabels: rowLabelsTokens, colLabels: colLabelsQ });
  renderMatrix('matK', K, { rowLabels: rowLabelsTokens, colLabels: colLabelsKV });
  renderMatrix('matV', V, { rowLabels: rowLabelsTokens, colLabels: colLabelsV });
  renderMatrix('matS', scores, { rowLabels: rowLabelsScores, colLabels: colLabelsScores });
  renderMatrix('matA', A, { rowLabels: rowLabelsScores, colLabels: colLabelsScores });
  renderMatrix('matZ', Z, { rowLabels: rowLabelsTokens, colLabels: colLabelsZ });

  updateLab();
}

function renderMatrix(id, m, opts = {}) {
  const el = document.getElementById(id);
  if (!el) return;
  const { rowLabels = [], colLabels = [] } = opts;
  el.innerHTML = '';

  if (colLabels.length) {
    const head = document.createElement('div');
    head.className = 'matrix-row matrix-head';
    if (rowLabels.length) {
      const corner = document.createElement('div');
      corner.className = 'matrix-label';
      head.appendChild(corner);
    }
    colLabels.forEach(label => {
      const cell = document.createElement('div');
      cell.className = 'matrix-cell matrix-label';
      cell.textContent = label;
      head.appendChild(cell);
    });
    el.appendChild(head);
  }

  m.forEach((row, r) => {
    const rowEl = document.createElement('div');
    rowEl.className = 'matrix-row';
    if (rowLabels.length) {
      const label = document.createElement('div');
      label.className = 'matrix-label';
      label.textContent = rowLabels[r] || '';
      rowEl.appendChild(label);
    }
    row.forEach((v, c) => {
      const cell = document.createElement('div');
      cell.className = 'matrix-cell';
      cell.dataset.row = r;
      cell.dataset.col = c;
      cell.textContent = Number.isFinite(v) ? v.toFixed(2) : '−∞';
      rowEl.appendChild(cell);
    });
    el.appendChild(rowEl);
  });

  if (!el.dataset.bound) {
    bindMatrixInteractions(el);
    el.dataset.bound = '1';
  }
}

function bindMatrixInteractions(el) {
  el.addEventListener('mouseover', (e) => {
    const cell = e.target.closest('.matrix-cell[data-row]');
    if (!cell) return;
    const row = cell.dataset.row;
    const col = cell.dataset.col;
    highlightMatrix(el, row, col);
  });

  el.addEventListener('click', (e) => {
    const cell = e.target.closest('.matrix-cell[data-row]');
    if (!cell) return;
    const row = cell.dataset.row;
    const col = cell.dataset.col;
    highlightMatrix(el, row, col, true);
  });

  el.addEventListener('mouseleave', () => {
    clearHighlights(el);
  });
}

function highlightMatrix(el, row, col, sticky = false) {
  el.querySelectorAll('.matrix-cell').forEach(c => {
    const sameRow = c.dataset.row === row;
    const sameCol = c.dataset.col === col;
    c.classList.toggle('focus', sameRow || sameCol);
    c.classList.toggle('active', sticky && sameRow && sameCol);
  });
}

function clearHighlights(el) {
  el.querySelectorAll('.matrix-cell').forEach(c => {
    c.classList.remove('focus');
    c.classList.remove('active');
  });
}

function bindNav() {
  prevBtn.addEventListener('click', () => {
    current = Math.max(1, current - 1);
    updateStep();
  });
  nextBtn.addEventListener('click', () => {
    current = Math.min(TOTAL, current + 1);
    updateStep();
  });
}

function bindHero() {
  document.querySelectorAll('[data-goto]').forEach(btn => {
    btn.addEventListener('click', () => {
      current = parseInt(btn.dataset.goto, 10);
      updateStep();
      scrollToStep();
    });
  });
}

function bindMap() {
  mapNodes.forEach(node => {
    node.addEventListener('click', () => {
      current = parseInt(node.dataset.goto, 10);
      updateStep();
      scrollToStep();
    });
  });
}

function updateStep() {
  steps.forEach(step => {
    step.style.display = step.dataset.step == current ? 'block' : 'none';
  });

  mapNodes.forEach(node => {
    const val = parseInt(node.dataset.goto, 10);
    node.classList.toggle('active', val === current);
    node.classList.toggle('done', val < current);
  });

  updateHUD();
  stepIndicator.textContent = `Fase ${current} / ${TOTAL}`;
  prevBtn.disabled = current === 1;
  nextBtn.disabled = current === TOTAL;
  scrollToStep();
}

function updateHUD() {
  const xp = (current - 1) * 120;
  const maxXp = TOTAL * 120;
  const pct = Math.min(100, Math.round((xp / maxXp) * 100));
  xpFill.style.width = `${pct}%`;
  xpLabel.textContent = `XP ${xp} / ${maxXp}`;
  levelLabel.textContent = current;
  scoreLabel.textContent = (current - 1) * 250;
}

function scrollToStep() {
  const target = document.querySelector(`.step[data-step="${current}"]`);
  if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function bindLab() {
  const pills = document.getElementById('queryPills');
  const tempRange = document.getElementById('tempRange');
  const tempValue = document.getElementById('tempValue');
  const maskToggle = document.getElementById('maskToggle');

  ['Token A', 'Token B', 'Token C'].forEach((label, idx) => {
    const btn = document.createElement('button');
    btn.className = `pill ${idx === 0 ? 'active' : ''}`;
    btn.textContent = label;
    btn.addEventListener('click', () => {
      qIndex = idx;
      [...pills.children].forEach(c => c.classList.remove('active'));
      btn.classList.add('active');
      updateLab();
    });
    pills.appendChild(btn);
  });

  tempRange.addEventListener('input', () => {
    temperature = parseFloat(tempRange.value);
    tempValue.textContent = temperature.toFixed(1);
    updateLab();
  });

  maskToggle.addEventListener('change', () => {
    mask = maskToggle.checked;
    updateLab();
  });
}

function updateLab() {
  const Q = matMul(data.X, data.Wq);
  const K = matMul(data.X, data.Wk);
  const scoresRow = K.map(row => dot(Q[qIndex], row));
  let scores = scoresRow.map(v => v / (Math.sqrt(d_k) * temperature));
  if (mask) scores = scores.map((v, i) => i > qIndex ? -Infinity : v);
  const weights = softmax1d(scores);

  renderMatrix('labScores', [scores], {
    rowLabels: [`Query ${String.fromCharCode(65 + qIndex)}`],
    colLabels: ['Key A', 'Key B', 'Key C']
  });
  renderMatrix('labWeights', [weights], {
    rowLabels: [`Query ${String.fromCharCode(65 + qIndex)}`],
    colLabels: ['A', 'B', 'C']
  });
}

function matMul(a, b) {
  const rows = a.length;
  const cols = b[0].length;
  const shared = b.length;
  const out = Array.from({ length: rows }, () => Array(cols).fill(0));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      let sum = 0;
      for (let k = 0; k < shared; k++) sum += a[i][k] * b[k][j];
      out[i][j] = sum;
    }
  }
  return out;
}

function transpose(m) {
  return m[0].map((_, i) => m.map(row => row[i]));
}

function scale(m, s) {
  return m.map(row => row.map(v => v * s));
}

function softmax1d(arr) {
  const finite = arr.filter(Number.isFinite);
  const max = finite.length ? Math.max(...finite) : 0;
  const exps = arr.map(v => (v === -Infinity ? 0 : Math.exp(v - max)));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map(v => v / sum);
}

function softmax2d(m) {
  return m.map(row => softmax1d(row));
}

function dot(a, b) {
  return a.reduce((s, v, i) => s + v * b[i], 0);
}

init();
