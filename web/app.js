"use strict";

const $ = (id) => document.getElementById(id);
const video = $("video");
const state = {
  events: [], target: 0, mode: "kis", image: null, result: null, frame: null,
  picked: null, window: [], request: 0, inspection: 0, busy: false, windowPending: false,
  motion: 0,
};
let searchRunning = false;
let draftVersion = 0;
let shownItems = [];
const llmTab = new URLSearchParams(location.search).get("tim") === "llm";
if (llmTab) {
  document.title = "AIC · Tìm với LLM";
  $("query-title").textContent = "Tìm với LLM";
  $("hints-title").textContent = "Truy vấn LLM đã viết lại";
  $("other-search").href = "/";
  $("other-search").textContent = "Tìm trực tiếp ↗";
  $("query-form").hidden = true;
  $("llm-form").hidden = false;
  $("search-edits").hidden = false;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Không đọc được dữ liệu.");
  return data;
}

function timecode(ms) {
  const seconds = Math.floor(ms / 1000);
  const pad = (value, width = 2) => String(value).padStart(width, "0");
  return `${pad(Math.floor(seconds / 60))}:${pad(seconds % 60)}.${pad(ms % 1000, 3)}`;
}

function renderHints() {
  const count = state.events.length;
  $("hint-area").hidden = !count;
  $("relation").hidden = !count;
  $("target-label").hidden = count < 2;
  const list = $("hints");
  const target = $("target-event");
  target.replaceChildren();
  list.replaceChildren();
  state.events.forEach((event, number) => {
    const name = `Sự kiện ${number + 1}`;
    target.append(new Option(name, number));
    const item = element("li");
    item.append(element("strong", name));
    if (llmTab) {
      for (const [key, title] of [["vector", "Hình ảnh · Vector"], ["ocr", "Chữ trên màn hình · OCR"], ["asr", "Lời nói · ASR"]]) {
        if (!event[0][key]) continue;
        const label = element("label", title);
        const input = element("input");
        input.dataset.field = key;
        input.maxLength = 4000;
        input.value = event[0][key];
        label.append(input);
        item.append(label);
      }
      list.append(item);
      return;
    }
    for (const hint of event) {
      const description = [hint.image ? "Ảnh chụp" : null, hint.text, hint.words ? `Chữ hoặc lời nói “${hint.words}”` : null]
        .filter(Boolean).join(" · ");
      item.append(element("p", description, "hint-description"));
    }
    const remove = element("button", "Bỏ sự kiện", "button quiet small");
    remove.type = "button";
    remove.addEventListener("click", () => {
      state.events.splice(number, 1);
      state.target = Math.max(0, Math.min(state.target - (number < state.target ? 1 : 0), state.events.length - 1));
      renderHints();
      refreshResults();
    });
    item.append(remove);
    list.append(item);
  });
  target.value = state.target;
  $("search").textContent = count && $("relation").value !== "new" ? "Thêm gợi ý và tìm" : "Tìm khoảnh khắc";
}

function matchExcerpt(hit, eventLabel) {
  const part = element("div", null, "match-excerpt");
  const channel = hit.channel === "ocr" ? "Chữ trên màn hình" : "Lời nói";
  part.append(element("strong", eventLabel ? `${eventLabel} · ${channel}` : channel));
  const line = element("span");
  const terms = new Set(hit.terms);
  for (const word of hit.text.split(/([\p{L}\p{M}\p{N}]+)/u)) {
    const key = word.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").replaceAll("đ", "d");
    line.append(terms.has(key) ? element("mark", word) : document.createTextNode(word));
  }
  part.append(line);
  return part;
}

function updateCards(items, browsing = false) {
  shownItems = items;
  const results = $("results");
  results.replaceChildren();
  $("result-title").textContent = browsing ? "Duyệt kho video" : "Đoạn ứng viên";
  $("result-status").textContent = `${items.length} ${browsing ? "ảnh" : "đoạn"}`;
  if (!items.length) results.append(element("p", state.events.length > 1
    ? "Chưa thấy đoạn khớp đủ các sự kiện. Thử mô tả rõ hơn hoặc tăng khoảng cách giữa hai sự kiện."
    : "Chưa thấy đoạn khớp. Thử sửa gợi ý.", "result-message"));
  for (const item of items) {
    const frame = item.events[state.target] ?? item.frame;
    const button = element("button", null, "card");
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    button.title = `Mở ${item.video}, frame ${frame.frame}`;
    const thumb = element("img");
    thumb.src = `/api/thumb?id=${frame.id}`;
    thumb.alt = "";
    thumb.loading = "lazy";
    const text = element("div", null, "card-body");
    text.append(element("strong", item.video), element("time", timecode(frame.ms)));
    button.append(thumb, text);
    if (item.matches) {
      const index = item.matches[state.target] ? state.target : item.matches.findIndex(Boolean);
      if (index >= 0) button.append(matchExcerpt(item.matches[index], item.events.length > 1 ? `Sự kiện ${index + 1}` : ""));
    }
    button.addEventListener("click", (event) => {
      results.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-pressed", "true");
      inspect(item);
      if (event.isTrusted && matchMedia("(max-width: 760px)").matches) {
        $("player-title").scrollIntoView({block: "start"});
      }
    });
    results.append(button);
  }
  if (browsing && !state.result && items.length) results.firstElementChild.click();
}

async function refreshResults() {
  const request = ++state.request;
  const name = $("video-filter").value.trim();
  const browsing = !state.events.length;
  if (llmTab && browsing) {
    shownItems = [];
    $("results").replaceChildren();
    $("result-title").textContent = "Kết quả tìm với LLM";
    $("result-status").textContent = "";
    return;
  }
  $("result-status").textContent = browsing ? "Đang mở kho…" : "Đang tìm trên kho video…";
  if (searchRunning) return;
  searchRunning = true;
  try {
    const data = browsing
      ? await api(`/api/browse?video=${encodeURIComponent(name)}`)
      : await api("/api/search", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({events: state.events, gap: $("gap").value, video: name, mode: state.mode}),
        });
    if (request !== state.request) return;
    updateCards(data.results, browsing);
    if (!browsing) {
      const hintCount = state.events.reduce((total, event) => total + event.length, 0);
      $("result-status").textContent += ` · ${hintCount} gợi ý, ${state.events.length} sự kiện`;
    }
    if (data.warnings?.length) $("result-status").textContent += ` · ${data.warnings.join(" · ")}`;
  } catch (error) {
    if (request !== state.request) return;
    $("results").replaceChildren(element("p", error.message, "result-message"));
    $("result-status").textContent = "Chưa có kết quả";
  } finally {
    searchRunning = false;
    if (request !== state.request) refreshResults();
  }
}

function displayImage(source) {
  state.image = source;
  $("image-preview").hidden = !source;
  if (source) $("query-image").src = source;
  else {
    $("query-image").removeAttribute("src");
    $("image-file").value = "";
  }
}

async function useImage(file) {
  if (!file || !file.type.startsWith("image/")) return;
  try {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 1280 / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    displayImage(canvas.toDataURL("image/jpeg", 0.9));
  } catch {
    $("result-status").textContent = "Không mở được ảnh đã chọn.";
  }
}

$("image-file").addEventListener("change", (event) => useImage(event.target.files[0]));
document.addEventListener("paste", (event) => {
  if (llmTab) return;
  const image = Array.from(event.clipboardData?.files || []).find((file) => file.type.startsWith("image/"));
  if (image && !$("crop-dialog").open) {
    event.preventDefault();
    useImage(image);
  }
});
$("image-remove").addEventListener("click", () => displayImage(null));

const crop = $("crop-canvas");
let cropStart = null, cropEnd = null, dragging = false;
function cropPoint(event) {
  const rect = crop.getBoundingClientRect();
  return [
    Math.max(0, Math.min(crop.width, (event.clientX - rect.left) * crop.width / rect.width)),
    Math.max(0, Math.min(crop.height, (event.clientY - rect.top) * crop.height / rect.height)),
  ];
}
function cropRect() {
  return [Math.min(cropStart[0], cropEnd[0]), Math.min(cropStart[1], cropEnd[1]),
    Math.abs(cropStart[0] - cropEnd[0]), Math.abs(cropStart[1] - cropEnd[1])];
}
function drawCrop() {
  const ctx = crop.getContext("2d");
  ctx.drawImage($("query-image"), 0, 0, crop.width, crop.height);
  if (cropStart && cropEnd) {
    const rect = cropRect();
    ctx.strokeStyle = "#ffca85";
    ctx.lineWidth = 4;
    ctx.strokeRect(...rect);
    $("crop-apply").disabled = rect[2] < 12 || rect[3] < 12;
  }
}
$("crop-open").addEventListener("click", () => {
  const image = $("query-image");
  if (!image.naturalWidth) return;
  crop.width = image.naturalWidth;
  crop.height = image.naturalHeight;
  crop.style.width = `${Math.min(650, crop.width, innerHeight * 0.55 * crop.width / crop.height)}px`;
  cropStart = cropEnd = null;
  $("crop-apply").disabled = true;
  drawCrop();
  $("crop-dialog").showModal();
});
crop.addEventListener("pointerdown", (event) => {
  crop.setPointerCapture(event.pointerId);
  dragging = true;
  cropStart = cropEnd = cropPoint(event);
});
crop.addEventListener("pointermove", (event) => {
  if (!dragging) return;
  cropEnd = cropPoint(event);
  drawCrop();
});
crop.addEventListener("pointerup", (event) => {
  dragging = false;
  cropEnd = cropPoint(event);
  drawCrop();
});
$("crop-cancel").addEventListener("click", () => $("crop-dialog").close());
$("crop-apply").addEventListener("click", () => {
  const [x, y, w, h] = cropRect();
  const selected = document.createElement("canvas");
  selected.width = Math.round(w);
  selected.height = Math.round(h);
  selected.getContext("2d").drawImage($("query-image"), x, y, w, h, 0, 0, selected.width, selected.height);
  displayImage(selected.toDataURL("image/jpeg", 0.92));
  $("crop-dialog").close();
});

$("relation").addEventListener("change", renderHints);
$("llm-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("llm-search").disabled) return;
  const query = $("llm-query").value.trim();
  if (!query) return $("llm-query").focus();
  const version = ++draftVersion;
  $("llm-search").disabled = true;
  $("llm-query").readOnly = true;
  $("search-edits").disabled = true;
  $("llm-status").textContent = "LLM đang viết lại đề bài…";
  try {
    const {hints} = await api("/api/rewrite", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({query}),
    });
    if (version !== draftVersion) return;
    state.events = hints.map((hint) => [hint]);
    state.target = hints.length - 1;
    renderHints();
    $("llm-status").textContent = "LLM đã chọn kênh. AIC tự tìm theo các truy vấn bên dưới.";
    refreshResults();
  } catch (error) {
    if (version === draftVersion) {
      $("llm-status").textContent = error.message + (state.events.length ? " Bên dưới vẫn là lượt tìm trước." : "");
    }
  } finally {
    if (version === draftVersion) {
      $("llm-query").readOnly = false;
      $("llm-search").disabled = false;
      $("search-edits").disabled = false;
    }
  }
});
$("search-edits").addEventListener("click", () => {
  const events = [];
  for (const row of $("hints").children) {
    const hint = {vector: "", ocr: "", asr: ""};
    for (const input of row.querySelectorAll("[data-field]")) hint[input.dataset.field] = input.value.trim();
    if (!Object.values(hint).some(Boolean)) {
      $("llm-status").textContent = "Mỗi cảnh cần có mô tả hoặc cụm từ để tìm.";
      row.querySelector("input").focus();
      return;
    }
    events.push([hint]);
  }
  state.events = events;
  $("llm-status").textContent = "Đang dùng truy vấn bạn đã sửa.";
  refreshResults();
});
$("query-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("query").value.trim();
  const words = $("words").value.trim();
  const image = state.image?.split(",")[1];
  if (!text && !words && !image) {
    if (state.events.length || $("video-filter").value.trim()) refreshResults();
    else $("query").focus();
    return;
  }
  const version = ++draftVersion;
  const relation = $("relation").value;
  $("search").disabled = true;
  try {
    const {hints} = text ? await api("/api/plan", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({query: text}),
    }) : {hints: [{}]};
    if (version !== draftVersion) return;
    const events = relation === "new" ? [] : state.events.map((group) => [...group]);
    const extend = events.length && relation === "same";
    if (!extend) events.push([]);
    if (image) hints[0].image = image;
    const first = events.at(-1);
    first.push(hints[0]);
    if (words && hints[0].words) first.push({words});
    else if (words) hints[0].words = words;
    for (const hint of hints.slice(1)) events.push([hint]);
    if (first.length > 6 || events.length > 8) throw new Error("Tối đa 8 sự kiện và 6 gợi ý mỗi sự kiện.");
    if (relation === "new" || !state.events.length || state.target === state.events.length - 1) {
      state.target = events.length - 1;
    }
    state.events = events;
    $("query").value = "";
    $("words").value = "";
    displayImage(null);
    $("relation").value = "new";
    renderHints();
    refreshResults();
  } catch (error) {
    if (version === draftVersion) $("result-status").textContent = error.message;
  } finally {
    if (version === draftVersion) $("search").disabled = false;
  }
});
$("target-event").addEventListener("change", (event) => {
  state.target = Number(event.target.value);
  const selected = Array.from($("results").children).findIndex((card) => card.getAttribute("aria-pressed") === "true");
  updateCards(shownItems);
  if (selected >= 0) $("results").children[selected]?.click();
});

function playerControls(ready) {
  for (const id of ["play", "back", "forward", "pick", "go-frame", "preroll", "seek", "seek-marker"]) $(id).disabled = !ready;
}

function displayFrame(frame) {
  state.frame = frame;
  $("current-frame").textContent = `#${frame.frame} · ${timecode(frame.ms)}`;
  $("go-frame").value = frame.frame;
  displayTime(frame.time);
}

function displayTime(seconds) {
  $("seek").value = seconds;
  const position = timecode(Math.round(seconds * 1000));
  $("seek").setAttribute("aria-valuetext", position);
  $("seek-time").textContent = `${position} / ${timecode(Math.round(Number($("seek").max) * 1000))}`;
}

function seekVideo(time) {
  if (video.readyState > 0) video.currentTime = time;
  else {
    const motion = state.motion;
    video.addEventListener("loadedmetadata", () => {
      if (motion === state.motion) video.currentTime = time;
    }, {once: true});
  }
}

function seekExact(frameNo, existingThumb = null, seconds = null) {
  if (!state.result || state.busy) return;
  const request = state.inspection;
  const id = state.result.video_id;
  state.motion++;
  state.windowPending = false;
  state.busy = true;
  playerControls(false);
  video.pause();
  const apply = async () => {
    const findFrame = () => seconds === null ? state.window.find((row) => row.frame === frameNo) : nearestFrame(seconds);
    let frame = findFrame();
    if (!frame) {
      const position = seconds === null ? `frame=${frameNo}` : `time=${seconds}`;
      const {frames} = await api(`/api/window?id=${id}&${position}`);
      if (state.inspection !== request) return;
      state.window = frames;
      frame = seconds === null ? findFrame() : nearestFrame(seconds, true);
    }
    if (!frame) throw new Error("Không tìm thấy frame này.");
    const source = existingThumb ?? `/api/still?id=${id}&frame=${frame.frame}`;
    const decoded = new Image();
    decoded.src = source;
    await decoded.decode();
    if (state.inspection !== request) return;
    $("still").src = source;
    $("still").hidden = false;
    displayFrame(frame);
    seekVideo(frame.time);
    $("player-status").textContent = `Frame đề xuất #${state.result.frame.frame}`;
  };
  apply().catch((error) => {
    if (state.inspection === request) {
      $("player-status").textContent = error.message;
      if (state.frame) {
        displayFrame(state.frame);
        seekVideo(state.frame.time);
      }
    }
  }).finally(() => {
    if (state.inspection === request) {
      state.busy = false;
      playerControls(Boolean(state.frame));
    }
  });
}

function inspect(item) {
  const frame = item.events[state.target] ?? item.frame;
  const sameVideo = state.result?.video_id === item.video_id;
  state.inspection++;
  state.result = {...item, frame};
  state.frame = null;
  state.window = [];
  state.busy = false;
  state.windowPending = false;
  video.pause();
  if (!sameVideo) video.src = `/api/video?id=${item.video_id}`;
  $("still").src = `/api/thumb?id=${frame.id}`;
  $("still").hidden = false;
  $("screen-empty").hidden = true;
  $("viewer-video").textContent = item.video;
  $("current-frame").textContent = "Đang mở video…";
  $("player-status").textContent = "Đang xác minh số frame gốc…";
  $("seek-panel").hidden = false;
  $("seek").max = item.duration;
  $("seek-marker").style.left = `${Math.min(100, 100 * frame.time / item.duration)}%`;
  displayTime(frame.time);
  const markers = $("event-markers");
  markers.replaceChildren();
  item.events.forEach((frame, index) => {
    const label = item.events.length > 1 ? `Sự kiện ${index + 1}` : "Mốc đề xuất";
    const button = element("button", `${label} · ${timecode(frame.ms)}`, "button quiet small");
    button.type = "button";
    button.addEventListener("click", () => seekExact(frame.frame, `/api/thumb?id=${frame.id}`));
    markers.append(button);
  });
  seekExact(frame.frame, `/api/thumb?id=${frame.id}`);
  loadEvidence(item);
}

function nearestFrame(seconds, clamp = false) {
  const frames = state.window;
  if (!frames.length || (!clamp && (seconds < frames[0].time - 0.15 || seconds > frames.at(-1).time + 0.15))) return null;
  return frames.reduce((current, frame) =>
    Math.abs(frame.time - seconds) < Math.abs(current.time - seconds) ? frame : current);
}

function observedFrame(seconds) {
  if (video.paused || !state.result) return;
  const frame = nearestFrame(seconds);
  if (frame) displayFrame(frame);
  else {
    displayTime(seconds);
    $("current-frame").textContent = timecode(Math.round(seconds * 1000));
    if (!state.windowPending) syncPlayback(seconds);
  }
}

async function syncPlayback(seconds) {
  const request = state.inspection;
  const motion = state.motion;
  state.windowPending = true;
  try {
    const data = await api(`/api/window?id=${state.result.video_id}&time=${seconds}`);
    if (request !== state.inspection || motion !== state.motion) return null;
    state.window = data.frames;
    return nearestFrame(video.currentTime);
  } catch (error) {
    if (request === state.inspection && motion === state.motion) $("player-status").textContent = error.message;
    return null;
  } finally {
    if (request === state.inspection && motion === state.motion) state.windowPending = false;
  }
}

if ("requestVideoFrameCallback" in video) {
  const update = (_, metadata) => {
    observedFrame(metadata.mediaTime);
    video.requestVideoFrameCallback(update);
  };
  video.requestVideoFrameCallback(update);
} else video.addEventListener("timeupdate", () => observedFrame(video.currentTime));

async function playFrom(seconds) {
  if (!state.frame || state.busy) return;
  const motion = ++state.motion;
  state.windowPending = false;
  try {
    seekVideo(seconds);
    await video.play();
    if (motion === state.motion) $("still").hidden = true;
  } catch {
    if (motion === state.motion) $("player-status").textContent = "Trình duyệt không phát được MP4 này. Bạn vẫn có thể bước từng frame.";
  }
}
$("play").addEventListener("click", () => {
  if (video.paused) playFrom(state.frame.time);
  else seekExact(null, null, video.currentTime);
});
$("preroll").addEventListener("click", () => playFrom(Math.max(0, state.result.frame.time - 10)));
$("seek-marker").addEventListener("click", () => seekExact(state.result.frame.frame, `/api/thumb?id=${state.result.frame.id}`));
$("seek").addEventListener("input", () => {
  video.pause();
  $("pick").disabled = true;
  displayTime(Number($("seek").value));
});
$("seek").addEventListener("change", () => seekExact(null, null, Number($("seek").value)));
video.addEventListener("play", () => {
  $("play").textContent = "Tạm dừng";
  $("pick").disabled = true;
});
video.addEventListener("pause", () => {
  $("play").textContent = "Phát";
});
video.addEventListener("ended", () => {
  if (state.result) seekExact(null, null, Math.min(video.currentTime, state.result.duration));
});

function step(delta) {
  if (state.frame && state.frame.frame + delta >= 0) seekExact(state.frame.frame + delta);
}
$("back").addEventListener("click", () => step(-1));
$("forward").addEventListener("click", () => step(1));
$("go-frame").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && event.target.value && event.target.validity.valid) {
    event.preventDefault();
    seekExact(Number(event.target.value));
  }
});
document.addEventListener("keydown", (event) => {
  if (!state.frame || $("crop-dialog").open || event.metaKey || event.ctrlKey ||
      /input|textarea|select/i.test(event.target.tagName) || event.target.isContentEditable) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    step(event.key === "ArrowRight" ? 1 : -1);
  }
});

async function loadEvidence(item) {
  const request = state.inspection;
  const root = $("evidence-content");
  root.replaceChildren(element("p", "Đang tải bằng chứng…"));
  const params = new URLSearchParams({id: item.video_id});
  item.events.forEach((frame) => params.append("t", frame.time));
  try {
    const evidence = await api(`/api/evidence?${params}`);
    if (request !== state.inspection) return;
    root.replaceChildren();
    for (const [channel, records] of Object.entries(evidence)) {
      root.append(element("h3", channel === "ocr" ? "Chữ trên màn hình" : "Lời nói"));
      const list = element("ul", null, "evidence-list");
      if (!records.length) list.append(element("li", "Không có kết quả gần mốc này."));
      for (const {start, text} of records) {
        const entry = element("li");
        const button = element("button", text, "button quiet small");
        button.type = "button";
        button.title = "Dùng chữ hoặc lời thoại này làm câu trả lời QA";
        button.addEventListener("click", () => {
          setMode("qa", false);
          $("answer").value = text.replace(/\s+/g, " ").slice(0, 300);
          $("answer").focus();
          updateOutput();
        });
        entry.append(element("time", timecode(Math.round(start * 1000))), button);
        list.append(entry);
      }
      root.append(list);
    }
    if (state.mode === "qa") $("evidence").open = true;
  } catch (error) {
    if (request === state.inspection) root.replaceChildren(element("p", error.message));
  }
}

function updateOutput() {
  const picked = state.picked;
  $("out-video").value = picked?.video ?? "";
  $("out-ms").value = picked?.ms ?? "";
  $("selected-label").textContent = picked ? `Frame #${picked.frame}` : "Chưa chốt";
  for (const id of ["copy-video", "copy-ms", "copy-both"]) $(id).disabled = !picked;
  $("copy-json").disabled = !picked || (state.mode === "qa" && !$("answer").value.trim());
}
$("pick").addEventListener("click", () => {
  if (!state.frame || !video.paused || state.busy) return;
  state.picked = {video: state.result.video, ...state.frame};
  $("copy-status").textContent = "Đã chốt frame đang xem.";
  updateOutput();
});
$("answer").addEventListener("input", updateOutput);

async function copyValue(value, message) {
  try {
    await navigator.clipboard.writeText(String(value));
    $("copy-status").textContent = message;
  } catch {
    const field = element("textarea", null, "visually-hidden");
    field.value = String(value);
    field.readOnly = true;
    const previous = document.activeElement;
    document.body.append(field);
    field.select();
    const copied = document.execCommand("copy");
    field.remove();
    previous?.focus();
    $("copy-status").textContent = copied ? message :
      "Trình duyệt chưa cho phép sao chép. Bạn có thể chọn giá trị và nhấn Ctrl+C.";
  }
}
for (const [button, field, message] of [["copy-video", "video", "Đã sao chép Video ID."], ["copy-ms", "ms", "Đã sao chép thời gian."]]) {
  $(button).addEventListener("click", () => copyValue(state.picked[field], message));
}
$("copy-both").addEventListener("click", () => copyValue(
  `${state.picked.video}\t${state.picked.ms}`, "Đã sao chép ID và thời gian."));
$("copy-json").addEventListener("click", () => {
  const {video: name, ms} = state.picked;
  const answer = state.mode === "qa" ? {text: `QA-${$("answer").value.trim()}-${name}-${ms}`}
    : {mediaItemName: name, start: ms, end: ms};
  copyValue(JSON.stringify({answerSets: [{answers: [answer]}]}, null, 2), "Đã sao chép JSON.");
});

function setMode(mode, rerun = true) {
  state.mode = mode;
  $("mode-kis").setAttribute("aria-pressed", mode === "kis");
  $("mode-qa").setAttribute("aria-pressed", mode === "qa");
  $("qa-answer").hidden = mode !== "qa";
  $("query-label").textContent = mode === "qa" ? "Đề bài hoặc câu hỏi" : "Đề bài hoặc mô tả cảnh";
  updateOutput();
  if (rerun && state.events.length) refreshResults();
}
$("mode-kis").addEventListener("click", () => setMode("kis"));
$("mode-qa").addEventListener("click", () => setMode("qa"));
$("reset").addEventListener("click", () => {
  state.inspection++;
  state.motion++;
  draftVersion++;
  $("llm-form").reset();
  $("llm-query").readOnly = false;
  $("llm-search").disabled = false;
  $("search-edits").disabled = false;
  $("llm-status").textContent = "";
  $("search").disabled = false;
  $("seek-panel").hidden = true;
  Object.assign(state, {events: [], target: 0, result: null, frame: null, picked: null, window: [], busy: false, windowPending: false});
  $("query-form").reset();
  $("answer").value = "";
  $("copy-status").textContent = "";
  video.pause();
  video.removeAttribute("src");
  video.load();
  $("still").hidden = true;
  $("screen-empty").hidden = false;
  $("event-markers").replaceChildren();
  $("current-frame").textContent = "Chưa chọn frame";
  $("viewer-video").textContent = "Chọn một kết quả để mở video gốc";
  $("player-status").textContent = "";
  $("evidence-content").replaceChildren(element("p", "Chọn một kết quả để xem bằng chứng."));
  displayImage(null);
  playerControls(false);
  renderHints();
  updateOutput();
  refreshResults();
});
api("/api/status").then(({videos, frames}) => {
  $("collection").textContent = `${videos.toLocaleString("vi")} video · ${frames.toLocaleString("vi")} keyframe`;
}).catch(() => { $("collection").textContent = "Chưa kết nối được kho dữ liệu"; });
refreshResults();
