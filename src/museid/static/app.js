const $ = (id) => document.getElementById(id);

const state = {
  file: null,
  objectUrl: null,
  analyzing: false,
};

const STATUS_MESSAGES = [
  "Warming up the models…",
  "Listening for the tonic…",
  "Finding the groove…",
  "Comparing genre fingerprints…",
  "Mapping mood and instruments…",
  "Writing the track profile…",
];

let statusTimer = null;

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function pct(value) {
  return Math.round(Math.max(0, Math.min(1, Number(value) || 0)) * 100);
}

function confidenceLabel(value) {
  if (value >= 0.75) return "high";
  if (value >= 0.5) return "medium";
  if (value >= 0.3) return "low";
  return "very low";
}

function fmtBytes(bytes) {
  if (!bytes) return "";
  const mb = bytes / (1024 * 1024);
  return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function fmtTime(seconds) {
  const total = Math.max(0, Math.round(Number(seconds) || 0));
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
}

function showError(message) {
  const box = $("errorBox");
  box.textContent = message;
  box.classList.remove("hidden");
}

function hideError() {
  $("errorBox").classList.add("hidden");
}

function setFile(file) {
  if (!file) return;
  const looksAudio =
    (file.type && file.type.startsWith("audio/")) ||
    /\.(mp3|wav|flac|m4a|ogg|oga|opus|webm|aac|aiff?)$/i.test(file.name || "");
  if (!looksAudio) {
    showError("That does not look like an audio file. Try MP3, WAV, FLAC, OGG or M4A.");
    return;
  }
  if (file.size > 200 * 1024 * 1024) {
    showError("That file is larger than the 200 MB upload limit.");
    return;
  }

  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.file = file;
  state.objectUrl = URL.createObjectURL(file);

  $("fileName").textContent = file.name;
  $("fileMeta").textContent = `${fmtBytes(file.size)} · ${file.type || "audio"}`;
  $("audioPlayer").src = state.objectUrl;
  $("audioPlayer").classList.remove("hidden");
  $("fileRow").classList.remove("hidden");
  $("dropzone").classList.add("hidden");
  $("analyzeBtn").disabled = false;
  $("results").classList.add("hidden");
  hideError();
  $("fileInput").value = "";
}

function clearFile() {
  if (state.objectUrl) {
    URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = null;
  }
  state.file = null;
  $("audioPlayer").pause();
  $("audioPlayer").removeAttribute("src");
  $("audioPlayer").classList.add("hidden");
  $("fileRow").classList.add("hidden");
  $("dropzone").classList.remove("hidden");
  $("results").classList.add("hidden");
  $("status").classList.add("hidden");
  hideError();
  $("fileInput").value = "";
}

function startStatusRotation() {
  let index = 0;
  $("statusText").textContent = STATUS_MESSAGES[0];
  $("status").classList.remove("hidden");
  statusTimer = setInterval(() => {
    index = (index + 1) % STATUS_MESSAGES.length;
    $("statusText").textContent = STATUS_MESSAGES[index];
  }, 2400);
}

function stopStatus() {
  if (statusTimer) {
    clearInterval(statusTimer);
    statusTimer = null;
  }
  $("status").classList.add("hidden");
}

async function analyze() {
  if (!state.file || state.analyzing) return;
  state.analyzing = true;
  hideError();
  $("results").classList.add("hidden");
  $("analyzeBtn").disabled = true;
  $("analyzeBtn").textContent = "Analyzing…";
  startStatusRotation();

  const form = new FormData();
  form.append("file", state.file, state.file.name);

  try {
    const response = await fetch("/api/analyze", { method: "POST", body: form });
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    if (!response.ok) {
      let detail = payload && payload.detail;
      if (Array.isArray(detail)) {
        detail = detail.map((entry) => entry.msg || JSON.stringify(entry)).join("; ");
      }
      throw new Error(detail || `Analysis failed (HTTP ${response.status}).`);
    }
    render(payload);
    $("results").classList.remove("hidden");
    window.setTimeout(() => {
      $("results").scrollIntoView({ behavior: "smooth", block: "start" });
    }, 80);
  } catch (error) {
    showError(error.message || "Analysis failed. Please try another file.");
  } finally {
    state.analyzing = false;
    $("analyzeBtn").disabled = false;
    $("analyzeBtn").textContent = "Analyze track";
    stopStatus();
  }
}

function setBar(id, value) {
  const element = $(id);
  if (element) element.style.width = `${pct(value)}%`;
}

function barItem(label, score, valueText = null, normalize = 1) {
  const width = normalize > 0 ? Math.min(100, (Number(score) / normalize) * 100) : 0;
  return `
    <div class="bar-item">
      <span class="bar-label">${escapeHtml(label)}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${width.toFixed(1)}%"></span></span>
      <span class="bar-value">${valueText ?? `${pct(score)}%`}</span>
    </div>`;
}

function render(result) {
  const file = result.file;
  const key = result.key;
  const tempo = result.tempo;
  const meter = result.time_signature;
  const genre = result.genre;

  $("resultTitle").textContent = file.display_name || file.name.replace(/\.[^.]+$/, "");
  const fileBits = [
    file.album ? escapeHtml(file.album) : "",
    `${escapeHtml(fmtTime(file.duration_sec))} · ${(file.sample_rate / 1000).toFixed(1)} kHz · ${file.channels} ch`,
  ].filter(Boolean);
  if (file.analyzed_sec + 1 < file.duration_sec) {
    fileBits.push(`analysed ${escapeHtml(fmtTime(file.analyzed_sec))}`);
  }
  $("resultFile").innerHTML = fileBits.join(" · ");

  // Key
  $("keyValue").textContent = key.label;
  $("camelotBadge").textContent = key.camelot || "—";
  $("keySub").textContent = key.relative
    ? `relative: ${key.relative} · ${confidenceLabel(key.confidence)} confidence`
    : `${confidenceLabel(key.confidence)} confidence`;
  setBar("keyBar", key.confidence);
  $("keyFoot").textContent = `${key.profiles.length} HPCP profile voters · strength ${pct(key.strength)}%`;

  // Tempo
  $("tempoValue").textContent = Number(tempo.bpm).toFixed(1);
  $("tempoSub").textContent = `${confidenceLabel(tempo.confidence)} confidence · ${tempo.source}`;
  setBar("tempoBar", tempo.confidence);
  const candidates = (tempo.candidates || []).slice(0, 2)
    .map((item) => `${item.bpm.toFixed(1)} (${pct(item.probability)}%)`).join(" · ");
  const tempoBits = [];
  if (tempo.octave_corrected && tempo.global_bpm) {
    tempoBits.push(`TempoCNN ${tempo.global_bpm.toFixed(1)} folded to beat pulse`);
  }
  if (tempo.beat_tracker_bpm) tempoBits.push(`beat tracker ${tempo.beat_tracker_bpm.toFixed(1)} BPM`);
  if (candidates) tempoBits.push(candidates);
  $("tempoFoot").textContent = tempoBits.join(" · ") || `${tempo.beat_count} beats`;

  // Meter
  $("meterValue").textContent = meter.value;
  $("meterSub").textContent = `${confidenceLabel(meter.confidence)} confidence · ${meter.beats_per_bar} beats/bar`;
  setBar("meterBar", meter.confidence);
  const alt = (meter.candidates || [])[1];
  $("meterFoot").textContent = alt
    ? `next candidate: ${alt.value} (${pct(alt.confidence)}%)`
    : "best accent-pattern fit";

  // Genre
  $("genreValue").textContent = genre.display;
  $("genreSub").textContent = `match ${pct(genre.score)}%${genre.style ? ` · ${genre.style}` : ""}`;
  $("genreTags").innerHTML = (genre.tags || []).slice(0, 4)
    .map((tag) => `<span class="tag">${escapeHtml(tag.display)}</span>`).join("");
  $("genreFoot").textContent = genre.family ? `closest style family: ${genre.family}` : "";

  // Genre DNA
  $("genreBars").innerHTML = (genre.tags || [])
    .map((tag) => barItem(tag.display, tag.score)).join("");
  $("familyList").innerHTML = (genre.families || [])
    .map((tag) => `<span class="chip"><b>${escapeHtml(tag.display)}</b><span>${pct(tag.score)}%</span></span>`).join("");
  $("styleList").innerHTML = (genre.styles || [])
    .map((tag) => `<span class="chip"><b>${escapeHtml(tag.display)}</b><span>${pct(tag.score)}%</span></span>`).join("");

  // Mood
  const moodEntries = Object.entries(result.mood.scores || {}).sort((a, b) => b[1] - a[1]);
  $("moodTop").textContent = `top: ${result.mood.display}`;
  $("moodBars").innerHTML = moodEntries
    .map(([name, score]) => barItem(name.charAt(0).toUpperCase() + name.slice(1), score)).join("");

  // Character
  const traits = [
    ["Danceability", result.character.danceability],
    ["Acoustic", result.character.acoustic],
    ["Electronic", result.character.electronic],
    ["Vocal", result.character.voice],
    ["Tonality", result.character.tonal],
  ];
  $("traitList").innerHTML = traits.map(([name, trait]) => `
    <div class="trait">
      <span class="trait-name">${name}</span>
      <span class="trait-value">${escapeHtml(trait.label)}<span class="trait-score">${pct(trait.score)}%</span></span>
    </div>`).join("");

  // Instruments
  const instruments = result.instruments.tags || [];
  const maxInstrument = Math.max(...instruments.map((tag) => tag.score), 0.01);
  $("instrumentBars").innerHTML = instruments
    .map((tag) => barItem(tag.display, tag.score, `${pct(tag.score)}%`, maxInstrument)).join("");

  // Chords
  const chords = result.chords;
  if (chords && chords.top_chords && chords.top_chords.length) {
    $("chordTop").innerHTML = chords.top_chords
      .map((tag) => `<span class="chip"><b>${escapeHtml(tag.label)}</b><span>${pct(tag.score)}%</span></span>`).join("");
    $("chordProgression").innerHTML = (chords.progression || [])
      .slice(0, 12)
      .map((segment) => `<span class="chord-pill"><b>${escapeHtml(segment.chord)}</b><span>${fmtTime(segment.start)}</span></span>`).join("");
  } else {
    $("chordTop").innerHTML = `<span class="chip">No clear chord sequence</span>`;
    $("chordProgression").innerHTML = "";
  }

  // Audio profile
  const audio = result.audio;
  const stats = [
    ["Duration", fmtTime(audio.duration_sec)],
    ["Analysed", fmtTime(audio.analyzed_sec)],
    ["Loudness", `${audio.loudness_dbfs.toFixed(1)} dBFS`],
    ["Peak", `${audio.peak_dbfs.toFixed(1)} dBFS`],
    ["Dynamic range", `${audio.dynamic_range_db.toFixed(1)} dB`],
    ["Brightness", `${Math.round(audio.spectral_centroid_hz)} Hz`],
    ["Onset rate", `${audio.onset_rate_per_sec.toFixed(1)}/s`],
    ["Tuning", audio.tuning_hz ? `${audio.tuning_hz.toFixed(1)} Hz` : "n/a"],
    ["Beats", String(audio.beat_count)],
    ["Beat interval", audio.beat_interval_sec ? `${audio.beat_interval_sec.toFixed(3)} s` : "n/a"],
    ["Sample rate", `${(audio.sample_rate / 1000).toFixed(1)} kHz`],
    ["Codec", audio.codec || "n/a"],
  ];
  $("audioStats").innerHTML = stats
    .map(([label, value]) => `<div class="stat"><div class="stat-label">${escapeHtml(label)}</div><div class="stat-value">${escapeHtml(value)}</div></div>`).join("");

  // Warnings
  const warnings = result.warnings || [];
  if (warnings.length) {
    $("warningList").innerHTML = warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("");
    $("notesPanel").classList.remove("hidden");
  } else {
    $("notesPanel").classList.add("hidden");
  }

  // Models
  $("modelsUsed").innerHTML = (result.models || [])
    .map((model) => `<span class="chip">${escapeHtml(model)}</span>`).join("");
}

function init() {
  const dropzone = $("dropzone");
  const input = $("fileInput");

  dropzone.addEventListener("click", () => input.click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", () => setFile(input.files && input.files[0]));

  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) setFile(file);
  });
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  $("clearBtn").addEventListener("click", clearFile);
  $("analyzeBtn").addEventListener("click", analyze);

  fetch("/api/models")
    .then((response) => response.json())
    .then((payload) => {
      const note = $("modelNote");
      if (payload.ready) {
        note.textContent = "Models ready · all inference runs locally on this machine.";
        note.classList.add("ready");
      } else {
        note.textContent = "First run downloads ~34 MB of open music models. Everything stays local.";
      }
    })
    .catch(() => {});
}

document.addEventListener("DOMContentLoaded", init);
