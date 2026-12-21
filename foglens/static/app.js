const byId = (id) => document.getElementById(id);
const form = byId("upload");
const input = byId("media");
const process = byId("process");
const sample = byId("sample");
const drop = byId("drop");
const types = {
  image: {name:"image", formats:"JPG, PNG or WebP · up to 20 MB", file:"foggy-street.jpg",
          accept:"image/jpeg,image/png,image/webp", note:"A street image with simulated fog."},
  video: {name:"video", formats:"Up to 150 MB and 3 minutes", file:"foggy-street.mp4",
          accept:"video/*", note:"A short street clip with simulated fog."},
};
let kind = "image";
let selected = null;
let busy = false;
let lastPreview = 0;
let activeJob = null;
const states = {image:null, video:null};

function resetJobView() {
  for (const id of ["progress","image-results","video-results","preview","player","save-video"]) {
    byId(id).hidden = true;
  }
  byId("player").pause();
  byId("progress").classList.remove("error");
  byId("bar").hidden = false;
  byId("bar").removeAttribute("value");
  byId("detail").textContent = "";
  lastPreview = 0;
}
function choose(file) {
  selected = file;
  byId("pick").textContent = file ? file.name : `Choose an ${kind}`.replace("an video","a video");
  process.disabled = busy || !file;
}
function switchTab(next) {
  if (next === kind) return;
  if (states[kind]) states[kind].file = selected;
  kind = next;
  for (const tab of document.querySelectorAll("[role=tab]")) {
    tab.setAttribute("aria-selected", String(tab.dataset.kind === kind));
    tab.tabIndex = tab.dataset.kind === kind ? 0 : -1;
  }
  byId("workspace").setAttribute("aria-labelledby", `tab-${kind}`);
  resetJobView();
  input.value = "";
  input.accept = types[kind].accept;
  byId("formats").textContent = types[kind].formats;
  byId("demo-note").textContent = types[kind].note;
  process.textContent = `Process ${kind}`;
  sample.textContent = `Use sample ${kind}`;
  choose(states[kind]?.file ?? null);
  if (states[kind]?.status) show(states[kind].id, states[kind].status);
}
for (const tab of document.querySelectorAll("[role=tab]")) {
  tab.addEventListener("click", () => switchTab(tab.dataset.kind));
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft","ArrowRight","Home","End"].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? "image" : event.key === "End" ? "video" :
      (kind === "image" ? "video" : "image");
    switchTab(next);
    byId(`tab-${next}`).focus();
  });
}
byId("tab-video").tabIndex = -1;
input.addEventListener("change", () => choose(input.files[0] ?? null));
for (const type of ["dragover","dragleave","drop"]) {
  drop.addEventListener(type, (event) => {
    event.preventDefault();
    drop.classList.toggle("over", type === "dragover");
    if (type === "drop") choose(event.dataTransfer.files[0] ?? null);
  });
}
function countString(value) {
  const entries = Object.entries(value || {});
  return entries.length ? entries.map(([key,n]) => `${key} × ${n}`).join(" · ") : "None detected";
}
function show(id, state) {
  byId("progress").hidden = false;
  byId("stage").textContent = state.error || state.stage;
  if (state.error) {
    byId("progress").classList.add("error");
    byId("bar").hidden = true;
    return;
  }
  if (state.total && state.frame !== undefined) {
    byId("bar").max = state.total;
    byId("bar").value = Math.min(state.frame, state.total);
    byId("detail").textContent = `${state.frame} / ${state.total} frames`;
  } else if (state.done) {
    byId("bar").max = 1;
    byId("bar").value = 1;
  }
  const files = `/api/jobs/${id}/files`;
  if (state.kind === "image" && state.done) {
    for (const item of ["original","defogged","detected"]) byId(item).src = `${files}/${item}.jpg`;
    byId("before").textContent = `Before defogging · ${countString(state.before)}`;
    byId("after").textContent = `After defogging · ${countString(state.after)}`;
    byId("save-image").href = `${files}/detected.jpg?download=true`;
    byId("image-results").hidden = false;
  }
  if (state.kind === "video" && state.preview_frame && !state.done && state.preview_frame !== lastPreview) {
    lastPreview = state.preview_frame;
    byId("preview").src = `${files}/preview.jpg?frame=${lastPreview}`;
    byId("preview").hidden = false;
    byId("video-caption").textContent = `Live preview · frame ${lastPreview}`;
    byId("video-count-label").textContent = "Preview frame counts";
    byId("video-count").textContent = countString(state.counts);
    byId("video-results").hidden = false;
  }
  if (state.kind === "video" && state.done) {
    byId("preview").hidden = true;
    byId("player").src = `${files}/detected.mp4`;
    byId("player").hidden = false;
    byId("video-caption").textContent = "Processed video";
    byId("video-count-label").textContent = "Detections across frames";
    byId("video-count").textContent = `${countString(state.counts)} · repeated objects counted in each frame`;
    byId("detail").textContent += ` · ${state.fps} processing FPS`;
    byId("save-video").href = `${files}/detected.mp4?download=true`;
    byId("save-video").hidden = false;
    byId("video-results").hidden = false;
  }
}
async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
    throw new Error("Cannot reach FogLens. Start ./run.sh in the project folder, then retry.");
  }
  const bodyIsJSON = response.headers.get("content-type")?.includes("application/json");
  if (response.ok && (!url.startsWith("/api/") || bodyIsJSON)) return response;
  const body = bodyIsJSON ? await response.json().catch(() => ({})) : {};
  if (typeof body.detail === "string") throw new Error(body.detail);
  if (response.status >= 500 || response.ok) {
    throw new Error("The FogLens server did not respond correctly. Check the terminal, then retry.");
  }
  throw new Error(`FogLens could not complete the request (HTTP ${response.status}).`);
}
async function run(file, submittedKind) {
  if (busy || !file) return;
  busy = true;
  activeJob = submittedKind;
  process.disabled = sample.disabled = true;
  resetJobView();
  const entry = {file, status:{stage:"Uploading", kind:submittedKind}};
  states[submittedKind] = entry;
  show(null, entry.status);
  try {
    const limitMB = submittedKind === "image" ? 20 : 150;
    if (!file.size) throw new Error("The uploaded file is empty.");
    if (file.size > limitMB * 1024 ** 2) throw new Error(`File exceeds the ${limitMB} MB limit.`);
    const data = new FormData();
    data.append("file", file);
    const response = await request(`/api/jobs/${submittedKind}`, {method:"POST", body:data});
    ({id:entry.id} = await response.json());
    do {
      await new Promise(resolve => setTimeout(resolve, 300));
      const result = await request(`/api/jobs/${entry.id}`, {cache:"no-store"});
      entry.status = await result.json();
      if (kind === activeJob) show(entry.id, entry.status);
    } while (!entry.status.done);
  } catch (error) {
    entry.status = {stage:"Failed", error:error.message, kind:submittedKind, done:true};
    if (kind === activeJob) show(entry.id, entry.status);
  } finally {
    busy = false;
    activeJob = null;
    sample.disabled = false;
    process.disabled = !selected;
  }
}
form.noValidate = true;
form.addEventListener("submit", (event) => {event.preventDefault(); run(selected,kind);});
sample.addEventListener("click", async () => {
  const current = kind;
  const filename = types[current].file;
  sample.disabled = true;
  try {
    const response = await request(`/samples/${filename}`);
    const file = new File([await response.blob()],filename);
    if (kind === current) {choose(file); await run(file,current);}
  } catch (error) {
    if (kind === current) show(null,{error:error.message,stage:"Failed",kind:current});
  } finally {
    if (!busy) sample.disabled = false;
  }
});
