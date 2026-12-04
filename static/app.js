const statusElements = {
  dot: document.querySelector('#model-dot'),
  label: document.querySelector('#model-status'),
  device: document.querySelector('#device-label'),
  sidebarDot: document.querySelector('#sidebar-dot'),
  sidebarLabel: document.querySelector('#sidebar-status'),
};

const benchmarkResults = {
  musicbench: {
    name: 'MusicBench',
    t2a: [
      ['LAION-CLAP (Music)', 25.38, 'clap'],
      ['MuQ-MuLaN', 20.81, ''],
      ['M2D-CLAP', 25.38, ''],
      ['CLAMP 3', 28.43, ''],
      ['FIGMA', 34.52, 'figma'],
    ],
    a2t: [
      ['LAION-CLAP (Music)', 25.38, 'clap'],
      ['MuQ-MuLaN', 17.76, ''],
      ['M2D-CLAP', 36.55, ''],
      ['CLAMP 3', 5.08, ''],
      ['FIGMA', 39.09, 'figma'],
    ],
  },
  fmacaps: {
    name: 'FMACaps-Eval',
    t2a: [
      ['LAION-CLAP (Music)', 2.60, 'clap'],
      ['MuQ-MuLaN', 4.10, ''],
      ['M2D-CLAP', 1.90, ''],
      ['CLAMP 3', 7.50, ''],
      ['FIGMA', 13.00, 'figma'],
    ],
    a2t: [
      ['LAION-CLAP (Music)', 3.00, 'clap'],
      ['MuQ-MuLaN', 3.90, ''],
      ['M2D-CLAP', 3.30, ''],
      ['CLAMP 3', 1.10, ''],
      ['FIGMA', 13.20, 'figma'],
    ],
  },
};

let currentBenchmark = 'musicbench';
let toastTimer;
let currentAudioFile = null;
let locatorRecord = null;
let textAudioMode = 'collection';

function showToast(message, isError = false) {
  const toast = document.querySelector('#toast');
  toast.textContent = message;
  toast.classList.toggle('error', isError);
  toast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('visible'), 4200);
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status}).`);
  }
  return data;
}

function setModelStatus({ checkpoint_found, model_loaded, device }) {
  const text = model_loaded
    ? 'FIGMA model ready'
    : checkpoint_found
      ? 'Checkpoint ready · model not loaded'
      : 'Checkpoint not found';
  const stateClass = model_loaded ? 'ready' : checkpoint_found ? '' : 'error';
  statusElements.label.textContent = text;
  statusElements.device.textContent = device.toUpperCase();
  statusElements.sidebarLabel.textContent = model_loaded ? `Model ready · ${device}` : checkpoint_found ? 'Model not loaded' : 'Checkpoint missing';
  [statusElements.dot, statusElements.sidebarDot].forEach((dot) => {
    dot.classList.remove('ready', 'error');
    if (stateClass) dot.classList.add(stateClass);
  });
  document.querySelector('#load-model-button').textContent = model_loaded ? 'FIGMA model loaded' : 'Load FIGMA model →';
  document.querySelector('#load-model-button').disabled = model_loaded;
  document.querySelector('#runtime-summary').textContent = `10 s · 24 kHz · 512-d · ${device}`;
}

async function refreshStatus() {
  try {
    const data = await requestJson('/api/status');
    setModelStatus(data);
  } catch (error) {
    statusElements.label.textContent = 'Local API unavailable';
    statusElements.sidebarLabel.textContent = 'Local API unavailable';
    [statusElements.dot, statusElements.sidebarDot].forEach((dot) => dot.classList.add('error'));
  }
}

async function loadModel() {
  const button = document.querySelector('#load-model-button');
  button.disabled = true;
  button.textContent = 'Loading model…';
  statusElements.label.textContent = 'Loading encoders and checkpoint…';
  try {
    const data = await requestJson('/api/load', { method: 'POST' });
    const status = await requestJson('/api/status');
    setModelStatus(status);
    showToast(`Official FIGMA checkpoint loaded on ${data.device}.`);
  } catch (error) {
    button.disabled = false;
    button.textContent = 'Load FIGMA model →';
    statusElements.label.textContent = error.message;
    showToast(error.message, true);
  }
}

function scoreLabel(score) {
  return Number(score).toFixed(4);
}

function formatTimestamp(seconds) {
  const tenths = Math.round(Number(seconds) * 10);
  const minutes = Math.floor(tenths / 600);
  const secondLabel = ((tenths % 600) / 10).toFixed(1).padStart(4, '0');
  return `${String(minutes).padStart(2, '0')}:${secondLabel}`;
}

function renderAudioMatches(data) {
  const results = document.querySelector('#audio-results');
  if (!data.matches.length) {
    results.innerHTML = '';
    return;
  }
  const maximum = Math.max(...data.matches.map((match) => Math.abs(match.score)), 0.0001);
  results.innerHTML = `<div class="results-title"><span>RANKED LOCAL MATCHES</span><span>cosine similarity</span></div>${data.matches.map((match, index) => {
    const width = Math.max(2, Math.min(100, Math.abs(match.score) / maximum * 100));
    return `<div class="result-row">
      <span class="result-rank">${String(index + 1).padStart(2, '0')}</span>
      <div class="result-info"><div class="result-name" title="${escapeHtml(match.name)}">${escapeHtml(match.name)}</div><div class="result-segment">Match window ${formatTimestamp(match.segment_start_seconds)}–${formatTimestamp(match.segment_end_seconds)}</div><div class="score-track"><i style="width:${width}%"></i></div></div>
      <div class="result-actions"><audio controls preload="none" data-start="${match.segment_start_seconds}" data-end="${match.segment_end_seconds}" src="${match.audio_url}"></audio><button class="alignment-link" data-alignment-url="${match.alignment_url}" data-start="${match.segment_start_seconds}" data-text="${escapeHtml(data.query)}">Inspect alignment</button></div>
    </div>`;
  }).join('')}`;
  bindSegmentPlayback(results);
  results.querySelectorAll('.alignment-link').forEach((button) => {
    button.addEventListener('click', () => inspectAudioAlignment(button));
  });
}

function bindSegmentPlayback(container) {
  container.querySelectorAll('audio[data-start]').forEach((player) => {
    player.addEventListener('play', () => {
      const start = Number(player.dataset.start);
      const end = Number(player.dataset.end);
      if (player.currentTime < start || player.currentTime >= end) {
        player.currentTime = start;
      }
    });
    player.addEventListener('timeupdate', () => {
      const start = Number(player.dataset.start);
      const end = Number(player.dataset.end);
      if (player.currentTime >= end) {
        player.pause();
        player.currentTime = start;
      }
    });
  });
}

function renderPromptComparisons(data) {
  const results = document.querySelector('#audio-results');
  results.innerHTML = `<div class="results-title"><span>DESCRIPTION COMPARISON · ${escapeHtml(data.audio_name)}</span><span>cosine similarity</span></div><p class="comparison-note">Each strip shows FIGMA’s score across the track on a shared cosine scale. Click any window to listen there.</p>${data.comparisons.map((comparison, index) => {
    const best = comparison.best_match;
    return `<article class="comparison-card">
      <div class="comparison-heading"><span class="result-rank">${String(index + 1).padStart(2, '0')}</span><div class="result-caption">${escapeHtml(comparison.query)}</div></div>
      <div class="comparison-best">Best window <b>${formatTimestamp(best.segment_start_seconds)}–${formatTimestamp(best.segment_end_seconds)}</b><span>cosine ${scoreLabel(best.score)}</span><button class="alignment-link" data-alignment-url="${best.alignment_url}" data-start="${best.segment_start_seconds}" data-text="${escapeHtml(comparison.query)}">Inspect alignment</button></div>
      <div class="comparison-timeline" style="grid-template-columns:repeat(${comparison.windows.length},minmax(7px,1fr))" role="group" aria-label="Similarity timeline for description ${index + 1}">${comparison.windows.map((window, windowIndex) => `<button class="timeline-window" type="button" style="background:${heatColor(window.score, -1, 1)}" title="${formatTimestamp(window.start_seconds)}–${formatTimestamp(window.end_seconds)} · cosine ${scoreLabel(window.score)}" aria-label="Play window ${formatTimestamp(window.start_seconds)} to ${formatTimestamp(window.end_seconds)}, cosine similarity ${scoreLabel(window.score)}" data-start="${window.start_seconds}" data-end="${window.end_seconds}" data-player="compare-player-${index}"><span>${windowIndex + 1}</span></button>`).join('')}</div>
      <div class="comparison-axis"><span>00:00</span><span>${formatTimestamp(data.duration_seconds)}</span></div>
      <audio id="compare-player-${index}" class="comparison-player" controls preload="none" data-start="${best.segment_start_seconds}" data-end="${best.segment_end_seconds}" src="${best.audio_url}"></audio>
    </article>`;
  }).join('')}`;
  bindSegmentPlayback(results);
  results.querySelectorAll('.timeline-window').forEach((windowButton) => {
    windowButton.addEventListener('click', () => {
      const player = document.getElementById(windowButton.dataset.player);
      player.dataset.start = windowButton.dataset.start;
      player.dataset.end = windowButton.dataset.end;
      const playWindow = () => {
        player.currentTime = Number(windowButton.dataset.start);
        player.play().catch((error) => showToast(`Could not play this window: ${error.message}`, true));
      };
      if (Number.isFinite(player.duration)) {
        playWindow();
      } else {
        player.addEventListener('loadedmetadata', playWindow, { once: true });
        player.load();
      }
    });
  });
  results.querySelectorAll('.alignment-link').forEach((button) => {
    button.addEventListener('click', () => inspectAudioAlignment(button));
  });
}

function renderTextMatches(data) {
  const results = document.querySelector('#text-results');
  if (!data.matches.length) {
    results.innerHTML = '';
    return;
  }
  const maximum = Math.max(...data.matches.map((match) => Math.abs(match.score)), 0.0001);
  results.innerHTML = `<div class="results-title"><span>RANKED CAPTIONS</span><span>cosine similarity</span></div>${data.matches.map((match, index) => {
    const width = Math.max(2, Math.min(100, Math.abs(match.score) / maximum * 100));
    return `<div class="result-row result-row-caption">
      <span class="result-rank">${String(index + 1).padStart(2, '0')}</span>
      <div class="result-info"><div class="result-caption">${escapeHtml(match.text)}</div><div class="score-track"><i style="width:${width}%"></i></div></div>
      <div class="result-score">cosine ${scoreLabel(match.score)}<br><button class="alignment-link" data-text="${escapeHtml(match.text)}">Inspect alignment</button></div>
    </div>`;
  }).join('')}`;
  results.querySelectorAll('.alignment-link').forEach((button) => {
    button.addEventListener('click', () => inspectQueryAlignment(button));
  });
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[char]);
}

async function submitTextSearch(event) {
  event.preventDefault();
  const query = document.querySelector('#text-query').value.trim();
  if (!query) {
    showToast('Enter a musical description to search.', true);
    return;
  }
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  button.textContent = textAudioMode === 'single' ? 'Finding segments…' : 'Searching…';
  try {
    const requestBody = { query, top_k: 5 };
    if (textAudioMode === 'single') {
      if (!locatorRecord) {
        showToast('Choose and index one audio file first.', true);
        return;
      }
      requestBody.audio_id = locatorRecord.id;
    }
    const data = await requestJson(
      textAudioMode === 'single' ? '/api/retrieve/segments' : '/api/retrieve/audio',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(requestBody),
      },
    );
    renderAudioMatches(data);
    document.querySelector('#alignment-panel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = false;
    button.innerHTML = textAudioMode === 'single' ? 'Find segments <span>↗</span>' : 'Search audio <span>↗</span>';
  }
}

async function submitAudioSearch(event) {
  event.preventDefault();
  const file = document.querySelector('#query-audio').files[0];
  if (!file) {
    showToast('Choose an audio clip first.', true);
    return;
  }
  const captions = document.querySelector('#candidate-captions').value.trim();
  if (captions.split(/\r?\n/).filter((line) => line.trim()).length < 2) {
    showToast('Enter at least two candidate captions, one per line.', true);
    return;
  }
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  button.textContent = 'Ranking…';
  const body = new FormData();
  body.append('file', file);
  body.append('captions', captions);
  body.append('top_k', '5');
  try {
    const data = await requestJson('/api/retrieve/text', { method: 'POST', body });
    currentAudioFile = file;
    renderTextMatches(data);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Rank captions <span>↗</span>';
  }
}

async function addToCorpus(files) {
  const selected = Array.from(files);
  if (!selected.length) return;
  const body = new FormData();
  selected.forEach((file) => body.append('files', file));
  try {
    showToast(`Indexing ${selected.length} clip${selected.length === 1 ? '' : 's'} with FIGMA…`);
    const data = await requestJson('/api/corpus', { method: 'POST', body });
    await refreshCorpus();
    showToast(`Indexed ${data.added.length} clip${data.added.length === 1 ? '' : 's'} using FIGMA.`);
  } catch (error) {
    showToast(error.message, true);
  }
}

function setTextAudioMode(mode) {
  textAudioMode = mode;
  const singleClip = mode === 'single';
  document.querySelector('#collection-controls').hidden = singleClip;
  document.querySelector('#locator-controls').hidden = !singleClip;
  document.querySelector('#prompt-comparison').hidden = !singleClip;
  document.querySelectorAll('[data-search-mode]').forEach((button) => {
    const active = button.dataset.searchMode === mode;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  });
  document.querySelector('#text-search-form .form-footer > span').textContent = singleClip
    ? 'Ranks the strongest non-overlapping 10-second windows in this clip.'
    : 'Try specifying tempo, key, time signature or chords.';
  document.querySelector('#text-search-form button[type="submit"]').innerHTML = singleClip
    ? 'Find segments <span>↗</span>'
    : 'Search audio <span>↗</span>';
  document.querySelector('#audio-results').innerHTML = '';
}

async function comparePrompts() {
  if (!locatorRecord) {
    showToast('Choose and index one audio file first.', true);
    return;
  }
  const queries = document.querySelector('#compare-queries').value
    .split(/\r?\n/)
    .map((query) => query.trim())
    .filter(Boolean);
  if (queries.length < 2 || queries.length > 5) {
    showToast('Enter between two and five descriptions, one per line.', true);
    return;
  }
  if (queries.some((query) => query.length > 1000)) {
    showToast('Each description must be no more than 1000 characters.', true);
    return;
  }
  const button = document.querySelector('#compare-prompts');
  button.disabled = true;
  button.textContent = 'Comparing with FIGMA…';
  try {
    const data = await requestJson('/api/retrieve/compare-segments', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ queries, audio_id: locatorRecord.id }),
    });
    renderPromptComparisons(data);
    document.querySelector('#audio-results').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Compare prompts <span>↗</span>';
  }
}

async function indexLocatorFile(file) {
  const status = document.querySelector('#locator-file-status');
  const clearButton = document.querySelector('#clear-locator');
  const fileInput = document.querySelector('#locator-file');
  status.textContent = `Indexing ${file.name} with FIGMA…`;
  clearButton.disabled = true;
  fileInput.disabled = true;
  const body = new FormData();
  body.append('file', file);
  try {
    const record = await requestJson('/api/locate', { method: 'POST', body });
    locatorRecord = record;
    document.querySelector('#locator-file-name').textContent = record.name;
    status.textContent = `${record.segments} windows · ${formatTimestamp(record.duration_seconds)}`;
    document.querySelector('#locator-index-status').textContent = 'Single clip indexed';
    document.querySelector('#locator-dot').classList.add('ready');
    clearButton.disabled = false;
    document.querySelector('#audio-results').innerHTML = '';
    showToast(`Indexed ${record.name} into ${record.segments} overlapping windows.`);
  } catch (error) {
    status.textContent = locatorRecord
      ? `${locatorRecord.segments} windows · ${formatTimestamp(locatorRecord.duration_seconds)}`
      : 'Could not index this file.';
    clearButton.disabled = !locatorRecord;
    showToast(error.message, true);
  } finally {
    fileInput.disabled = false;
  }
}

function clearLocatorResults() {
  document.querySelector('#audio-results').innerHTML = '';
  document.querySelector('#locator-file').value = '';
  showToast(locatorRecord
    ? 'Results cleared. The uploaded audio and its index are retained under data/.'
    : 'Results cleared.');
}

async function refreshCorpus() {
  const data = await requestJson('/api/corpus');
  const count = data.clips.length;
  document.querySelector('#corpus-count').textContent = `${count} clip${count === 1 ? '' : 's'}`;
  document.querySelector('#explorer-count').textContent = `${count} indexed`;
  document.querySelector('#clear-corpus').disabled = count === 0;
  document.querySelector('#corpus-dot').classList.toggle('ready', count > 0);
  document.querySelector('#explorer-empty').hidden = count > 0;
  document.querySelector('#explorer-list').innerHTML = data.clips.map((clip) => `<div class="explorer-row"><span class="explorer-wave">∿</span><span title="${escapeHtml(clip.name)}">${escapeHtml(clip.name)}</span></div>`).join('');
}

async function refreshLocator() {
  const data = await requestJson('/api/locate');
  locatorRecord = data.clip;
  if (!locatorRecord) return;
  document.querySelector('#locator-file-name').textContent = locatorRecord.name;
  document.querySelector('#locator-file-status').textContent = `${locatorRecord.segments} windows · ${formatTimestamp(locatorRecord.duration_seconds)}`;
  document.querySelector('#locator-index-status').textContent = 'Single clip indexed';
  document.querySelector('#locator-dot').classList.add('ready');
  document.querySelector('#clear-locator').disabled = false;
}

async function clearCorpus() {
  try {
    await requestJson('/api/corpus', { method: 'DELETE' });
    document.querySelector('#audio-results').innerHTML = '';
    await refreshCorpus();
    showToast('Local clip index cleared.');
  } catch (error) {
    showToast(error.message, true);
  }
}

async function inspectAudioAlignment(button) {
  button.disabled = true;
  button.textContent = 'Loading…';
  try {
    const body = new FormData();
    body.append('text', button.dataset.text);
    body.append('start_seconds', button.dataset.start);
    const data = await requestJson(button.dataset.alignmentUrl, { method: 'POST', body });
    showAlignment(data);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = 'Inspect alignment';
  }
}

async function inspectQueryAlignment(button) {
  if (!currentAudioFile) {
    showToast('Upload and rank an audio clip first.', true);
    return;
  }
  button.disabled = true;
  button.textContent = 'Loading…';
  const body = new FormData();
  body.append('file', currentAudioFile);
  body.append('text', button.dataset.text);
  try {
    const data = await requestJson('/api/alignment', { method: 'POST', body });
    showAlignment(data);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = 'Inspect alignment';
  }
}

function heatColor(value, minimum, maximum) {
  const ratio = Math.max(0, Math.min(1, (value - minimum) / (maximum - minimum || 1)));
  const stops = [
    [0.00, [22, 38, 48]],
    [0.50, [52, 116, 113]],
    [1.00, [198, 237, 104]],
  ];
  const left = ratio <= .5 ? stops[0] : stops[1];
  const right = ratio <= .5 ? stops[1] : stops[2];
  const local = (ratio - left[0]) / (right[0] - left[0]);
  const rgb = left[1].map((channel, index) => Math.round(channel + (right[1][index] - channel) * local));
  return `rgb(${rgb.join(',')})`;
}

function showAlignment(data) {
  const matrix = data.similarities;
  if (!matrix.length || !data.tokens.length) {
    showToast('The model returned no frame/token features.', true);
    return;
  }
  document.querySelector('#heatmap-empty').hidden = true;
  document.querySelector('#heatmap-loading').hidden = true;
  document.querySelector('#heatmap-wrap').hidden = false;
  document.querySelector('#heatmap-token-label').innerHTML = data.tokens.map((token) => `<span title="${escapeHtml(token)}">${escapeHtml(token)}</span>`).join('');
  const canvas = document.querySelector('#heatmap-canvas');
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(300, canvas.clientWidth);
  const height = 255;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const context = canvas.getContext('2d');
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const values = matrix.flat();
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const frameCount = matrix.length;
  const tokenCount = data.tokens.length;
  const windowStart = Number(data.start_seconds || 0);
  const axis = document.querySelectorAll('.heatmap-axis span');
  axis[0].textContent = `${formatTimestamp(windowStart)} s`;
  axis[1].textContent = `${formatTimestamp(windowStart + data.duration_seconds / 2)} s`;
  axis[2].textContent = `${formatTimestamp(windowStart + data.duration_seconds)} s`;
  const cellWidth = width / frameCount;
  const cellHeight = height / tokenCount;
  for (let frame = 0; frame < frameCount; frame += 1) {
    for (let token = 0; token < tokenCount; token += 1) {
      context.fillStyle = heatColor(matrix[frame][token], minimum, maximum);
      context.fillRect(frame * cellWidth, token * cellHeight, Math.ceil(cellWidth), Math.ceil(cellHeight));
    }
  }
  canvas.onmousemove = (event) => {
    const bounds = canvas.getBoundingClientRect();
    const frame = Math.min(frameCount - 1, Math.floor((event.clientX - bounds.left) / bounds.width * frameCount));
    const token = Math.min(tokenCount - 1, Math.floor((event.clientY - bounds.top) / bounds.height * tokenCount));
    const time = windowStart + frame / frameCount * data.duration_seconds;
    document.querySelector('#heatmap-hover').textContent = `${data.tokens[token]} · ${formatTimestamp(time)} s · cosine ${matrix[frame][token].toFixed(4)}`;
  };
  canvas.onmouseleave = () => {
    document.querySelector('#heatmap-hover').textContent = 'Hover a cell for cosine similarity';
  };
  document.querySelector('#alignment-panel').scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function renderBenchmark(name) {
  currentBenchmark = name;
  const data = benchmarkResults[name];
  const renderChart = (items) => items.map(([model, value, kind]) => {
    const classes = ['bar-row', kind ? `is-${kind}` : ''].filter(Boolean).join(' ');
    return `<div class="${classes}" title="${model}: ${value.toFixed(2)}%"><span class="bar-label">${model}</span><div class="bar-track"><div class="bar-fill" style="--bar-width:${Math.max(1, value / 50 * 100)}%"></div></div><span class="bar-value">${value.toFixed(2)}</span></div>`;
  }).join('');
  document.querySelector('#t2a-chart').innerHTML = renderChart(data.t2a);
  document.querySelector('#a2t-chart').innerHTML = renderChart(data.a2t);
  const figma = data.t2a.find(([model]) => model === 'FIGMA')[1];
  const clap = data.t2a.find(([model]) => model === 'LAION-CLAP (Music)')[1];
  document.querySelector('#benchmark-summary').textContent = `On ${data.name}, FIGMA reports ${figma.toFixed(2)}% T2A R@1 versus ${clap.toFixed(2)}% for LAION-CLAP (Music).`;
  document.querySelectorAll('.benchmark-tab').forEach((tab) => tab.classList.toggle('active', tab.dataset.benchmark === name));
}

document.querySelector('#load-model-button').addEventListener('click', loadModel);
document.querySelector('#text-search-form').addEventListener('submit', submitTextSearch);
document.querySelector('#compare-prompts').addEventListener('click', comparePrompts);
document.querySelector('#audio-search-form').addEventListener('submit', submitAudioSearch);
document.querySelectorAll('[data-search-mode]').forEach((button) => {
  button.addEventListener('click', () => setTextAudioMode(button.dataset.searchMode));
});
document.querySelector('#locator-file').addEventListener('change', (event) => {
  const file = event.currentTarget.files[0];
  if (file) indexLocatorFile(file);
});
document.querySelector('#clear-locator').addEventListener('click', clearLocatorResults);
document.querySelector('#choose-corpus').addEventListener('click', (event) => {
  event.preventDefault();
  document.querySelector('#corpus-files').click();
});
document.querySelector('#corpus-dropzone').addEventListener('click', (event) => {
  if (event.target.closest('button')) return;
  document.querySelector('#corpus-files').click();
});
document.querySelector('#corpus-dropzone').addEventListener('dragover', (event) => {
  event.preventDefault();
  event.currentTarget.classList.add('drag-over');
});
document.querySelector('#corpus-dropzone').addEventListener('dragleave', (event) => event.currentTarget.classList.remove('drag-over'));
document.querySelector('#corpus-dropzone').addEventListener('drop', (event) => {
  event.preventDefault();
  event.currentTarget.classList.remove('drag-over');
  addToCorpus(event.dataTransfer.files);
});
document.querySelector('#corpus-files').addEventListener('change', (event) => addToCorpus(event.currentTarget.files));
document.querySelector('#query-audio').addEventListener('change', (event) => {
  const file = event.currentTarget.files[0];
  document.querySelector('#audio-file-name').textContent = file ? file.name : 'Choose an audio clip';
  currentAudioFile = file || null;
});
document.querySelector('#clear-corpus').addEventListener('click', clearCorpus);
document.querySelectorAll('.benchmark-tab').forEach((tab) => tab.addEventListener('click', () => renderBenchmark(tab.dataset.benchmark)));
document.querySelectorAll('.nav-link').forEach((link) => link.addEventListener('click', () => {
  document.querySelectorAll('.nav-link').forEach((item) => item.classList.remove('active'));
  link.classList.add('active');
}));

renderBenchmark(currentBenchmark);
refreshStatus();
refreshCorpus().catch((error) => showToast(error.message, true));
refreshLocator().catch((error) => showToast(error.message, true));
setInterval(refreshStatus, 30_000);
