const steps = Array.from(document.querySelectorAll('.step'));
const progressLabel = document.getElementById('progressLabel');
const stepIndicator = document.getElementById('stepIndicator');
const prevBtn = document.getElementById('prevBtn');
const nextBtn = document.getElementById('nextBtn');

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

function init() {
  renderAll();
  bindNav();
  bindHero();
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

  renderMatrix('matX', data.X);
  renderMatrix('matQ', Q);
  renderMatrix('matK', K);
  renderMatrix('matV', V);
  renderMatrix('matS', scores);
  renderMatrix('matA', A);
  renderMatrix('matZ', Z);

  updateLab();
}

function renderMatrix(id, m, highlightRow = null) {
  const el = document.getElementById(id);
  if (!el) return;
  el.innerHTML = '';
  m.forEach((row, r) => {
    const rowEl = document.createElement('div');
    rowEl.className = 'matrix-row';
    row.forEach((v) => {
      const cell = document.createElement('div');
      cell.className = 'matrix-cell';
      if (highlightRow === r) cell.classList.add('highlight');
      cell.textContent = v.toFixed(2);
      rowEl.appendChild(cell);
    });
    el.appendChild(rowEl);
  });
}

function bindNav() {
  prevBtn.addEventListener('click', () => {
    current = Math.max(1, current - 1);
    updateStep();
  });
  nextBtn.addEventListener('click', () => {
    current = Math.min(6, current + 1);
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

function updateStep() {
  steps.forEach(step => {
    step.style.display = step.dataset.step == current ? 'block' : 'none';
  });
  progressLabel.textContent = `Etapa ${current} / 6`;
  stepIndicator.textContent = `Etapa ${current} / 6`;
  prevBtn.disabled = current === 1;
  nextBtn.disabled = current === 6;
  scrollToStep();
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

  renderMatrix('labScores', [scores], 0);
  renderMatrix('labWeights', [weights], 0);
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
