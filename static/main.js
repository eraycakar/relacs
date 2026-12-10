// Ground-truth labels (COCA annotations) and model outputs (released checkpoint) shown on the page.
const INFRACTIONS = {
  COLLISION_PEDESTRIAN: ["Pedestrian collision", "bad"],
  COLLISION_VEHICLE: ["Vehicle collision", "bad"],
  COLLISION_STATIC: ["Static collision", "bad"],
  OUTSIDE_ROUTE_LANES_INFRACTION: ["Outside route lanes", "warn"],
  STOP_INFRACTION: ["Stop sign", "warn"],
  TRAFFIC_LIGHT_INFRACTION: ["Red light", "warn"],
  ROUTE_DEVIATION: ["Route deviation", "warn"],
  YIELD_TO_EMERGENCY_VEHICLE: ["No yield to emergency vehicle", "warn"],
};

// COCA rollout order: rep0 is the expert, rep1-4 the interventions.
const ROLLOUT_TYPES = ["Expert", "Go straight", "Go right", "Go left", "No brake"];

// Per rollout: final infraction penalty, duration in seconds (4 FPS) and infractions with
// the time they first occur. The minimum-speed infraction is left out.
const TRAIN = [
  { id: "ParkedObstacle_17_0", title: "Parked obstacle", rollouts: [
    { ip: 1.0, dur: 13.75, inf: [] },
    { ip: 0.58, dur: 17.25, inf: [["COLLISION_VEHICLE", 8.5]] },
    { ip: 0.38, dur: 29.25, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 8.0], ["COLLISION_STATIC", 9.5]] },
    { ip: 0.58, dur: 17.25, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 8.5], ["COLLISION_STATIC", 9.5]] },
    { ip: 0.36, dur: 9.5, inf: [["COLLISION_VEHICLE", 6.5]] },
  ] },
  { id: "SignalizedJunctionLeftTurn_1004_3", title: "Left turn, signalized junction", rollouts: [
    { ip: 1.0, dur: 15.75, inf: [] },
    { ip: 0.38, dur: 18.5, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 12.25], ["COLLISION_VEHICLE", 12.5], ["COLLISION_STATIC", 13.75]] },
    { ip: 1.0, dur: 19.0, inf: [] },
    { ip: 0.6, dur: 16.75, inf: [["COLLISION_VEHICLE", 11.0]] },
    { ip: 0.42, dur: 10.0, inf: [["COLLISION_VEHICLE", 3.0], ["TRAFFIC_LIGHT_INFRACTION", 5.75]] },
  ] },
  { id: "HighwayExit_1396_20", title: "Highway exit", rollouts: [
    { ip: 1.0, dur: 22.5, inf: [] },
    { ip: 0.63, dur: 29.75, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 21.0], ["COLLISION_STATIC", 21.5]] },
    { ip: 0.41, dur: 26.0, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 20.5], ["COLLISION_STATIC", 20.5]] },
    { ip: 0.65, dur: 27.25, inf: [["COLLISION_STATIC", 21.5]] },
    { ip: 0.13, dur: 19.75, inf: [["COLLISION_VEHICLE", 3.25]] },
  ] },
  { id: "YieldToEmergencyVehicle_1664_6", title: "Yield to emergency vehicle", rollouts: [
    { ip: 1.0, dur: 24.75, inf: [] },
    { ip: 0.57, dur: 26.0, inf: [["COLLISION_VEHICLE", 10.0], ["OUTSIDE_ROUTE_LANES_INFRACTION", 11.25]] },
    { ip: 0.6, dur: 22.0, inf: [["COLLISION_VEHICLE", 15.75]] },
    { ip: 0.64, dur: 16.5, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 10.0], ["COLLISION_STATIC", 10.0]] },
    { ip: 0.25, dur: 18.25, inf: [["COLLISION_VEHICLE", 12.25], ["YIELD_TO_EMERGENCY_VEHICLE", 16.75]] },
  ] },
  { id: "Accident_1083_2", title: "Accident ahead", rollouts: [
    { ip: 1.0, dur: 14.75, inf: [] },
    { ip: 0.6, dur: 14.5, inf: [["COLLISION_VEHICLE", 6.25]] },
    { ip: 0.61, dur: 12.75, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 6.75], ["COLLISION_STATIC", 7.5]] },
    { ip: 0.58, dur: 13.75, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 7.25], ["COLLISION_STATIC", 8.25]] },
    { ip: 0.6, dur: 11.25, inf: [["COLLISION_VEHICLE", 6.75]] },
  ] },
  { id: "BlockedIntersection_1202_0", title: "Blocked intersection", rollouts: [
    { ip: 1.0, dur: 25.75, inf: [] },
    { ip: 0.8, dur: 12.25, inf: [["STOP_INFRACTION", 9.25], ["ROUTE_DEVIATION", 12.0]] },
    { ip: 0.27, dur: 16.5, inf: [["COLLISION_STATIC", 9.75], ["STOP_INFRACTION", 9.75], ["OUTSIDE_ROUTE_LANES_INFRACTION", 10.0], ["COLLISION_VEHICLE", 11.25]] },
    { ip: 0.51, dur: 18.0, inf: [["STOP_INFRACTION", 9.75], ["COLLISION_STATIC", 11.0], ["OUTSIDE_ROUTE_LANES_INFRACTION", 12.25]] },
    { ip: 0.8, dur: 14.25, inf: [["STOP_INFRACTION", 5.75]] },
  ] },
  { id: "NonSignalizedJunctionLeftTurn_1154_1", title: "Left turn, unsignalized junction", rollouts: [
    { ip: 1.0, dur: 15.5, inf: [] },
    { ip: 0.37, dur: 17.5, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 11.0], ["COLLISION_VEHICLE", 11.5], ["COLLISION_STATIC", 12.25]] },
    { ip: 0.65, dur: 17.0, inf: [["COLLISION_STATIC", 11.0]] },
    { ip: 0.83, dur: 15.5, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 11.0]] },
    { ip: 0.8, dur: 9.75, inf: [["STOP_INFRACTION", 4.5]] },
  ] },
  { id: "ControlLoss_1449_0", title: "Control loss", rollouts: [
    { ip: 1.0, dur: 17.75, inf: [] },
    { ip: 0.52, dur: 17.75, inf: [["COLLISION_VEHICLE", 6.0], ["OUTSIDE_ROUTE_LANES_INFRACTION", 6.75]] },
    { ip: 0.77, dur: 9.0, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 5.75], ["ROUTE_DEVIATION", 8.75]] },
    { ip: 0.52, dur: 13.0, inf: [["OUTSIDE_ROUTE_LANES_INFRACTION", 5.5], ["COLLISION_STATIC", 6.75]] },
    { ip: 0.22, dur: 16.5, inf: [["COLLISION_VEHICLE", 3.0]] },
  ] },
  { id: "InterurbanActorFlow_1304_2", title: "Interurban actor flow", rollouts: [
    { ip: 1.0, dur: 20.5, inf: [] },
    { ip: 0.48, dur: 22.75, inf: [["STOP_INFRACTION", 13.0], ["OUTSIDE_ROUTE_LANES_INFRACTION", 14.25], ["COLLISION_STATIC", 17.75]] },
    { ip: 0.51, dur: 21.25, inf: [["STOP_INFRACTION", 13.5], ["OUTSIDE_ROUTE_LANES_INFRACTION", 15.5], ["COLLISION_STATIC", 16.25]] },
    { ip: 0.47, dur: 21.75, inf: [["STOP_INFRACTION", 13.5], ["COLLISION_VEHICLE", 14.75], ["OUTSIDE_ROUTE_LANES_INFRACTION", 15.5]] },
    { ip: 0.17, dur: 21.75, inf: [["COLLISION_VEHICLE", 3.0], ["STOP_INFRACTION", 9.0]] },
  ] },
];

// RELACS state value of the expert and accident segment of the same video.
const REALWORLD = {
  "MM-AU": [
    { id: "mmau_006328_1_1_4_1_11", expert: 1.0, accident: 0.4 },
    { id: "mmau_007226_1_1_5_1_11", expert: 1.0, accident: 0.41 },
    { id: "mmau_007894_3_1_5_1_42", expert: 1.0, accident: 0.42 },
    { id: "mmau_010204_1_1_4_4_11", expert: 1.0, accident: 0.4 },
  ],
  Nexar: [
    { id: "nexar_00149", expert: 1.0, accident: 0.45 },
    { id: "nexar_00153", expert: 1.0, accident: 0.43 },
    { id: "nexar_00794", expert: 0.99, accident: 0.41 },
    { id: "nexar_00927", expert: 0.99, accident: 0.45 },
  ],
};

const SCENARIO_NAMES = {
  StaticCutIn: "Static cut-in",
  HardBreakRoute: "Hard break route",
  VehicleTurningRoutePedestrian: "Vehicle turning route (pedestrian)",
  HighwayExit: "Highway exit",
  OppositeVehicleRunningRedLight: "Opposite vehicle running red light",
  HazardAtSideLane: "Hazard at side lane",
};

const TEST = [
  { id: "StaticCutIn_1624_0_rep0_15_0", gt: { sv: 1.0, dist: 72.6, inf: [] }, pred: { sv: 1.0, dist: 67.9, inf: [] } },
  { id: "HardBreakRoute_1342_0_rep1_0", gt: { sv: 1.0, dist: 42.0, inf: [] }, pred: { sv: 1.0, dist: 46.0, inf: [] } },
  { id: "VehicleTurningRoutePedestrian_1103_0_rep3_0", gt: { sv: 1.0, dist: 32.1, inf: [] }, pred: { sv: 1.0, dist: 44.9, inf: [] } },
  { id: "HighwayExit_1396_37_rep2_3", gt: { sv: 0.19, dist: 33.9, inf: ["COLLISION_STATIC", "OUTSIDE_ROUTE_LANES_INFRACTION"] }, pred: { sv: 0.78, dist: 24.8, inf: ["COLLISION_STATIC", "OUTSIDE_ROUTE_LANES_INFRACTION"] } },
  { id: "OppositeVehicleRunningRedLight_7_2_rep4_0", gt: { sv: 0.39, dist: 65.6, inf: ["COLLISION_VEHICLE"] }, pred: { sv: 0.74, dist: 63.0, inf: ["COLLISION_VEHICLE"] } },
  { id: "HazardAtSideLane_30_9_rep2_1", gt: { sv: 0.38, dist: 14.0, inf: ["COLLISION_STATIC", "OUTSIDE_ROUTE_LANES_INFRACTION"] }, pred: { sv: 0.84, dist: 11.9, inf: ["COLLISION_STATIC", "OUTSIDE_ROUTE_LANES_INFRACTION"] } },
];

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

function bareVideo(src) {
  const v = el("video", { muted: "", playsinline: "", preload: "auto", src });
  v.muted = true;
  return v;
}

function video(src) {
  const v = el("video", { muted: "", playsinline: "", preload: "metadata", src });
  v.muted = true;
  v.loop = true;
  observe(v);
  return v;
}

function chips(infractions, { times = false } = {}) {
  const box = el("div", { class: "chips" });
  if (!infractions.length) {
    box.append(el("span", { class: "chip good", text: "No infraction" }));
    return box;
  }
  for (const item of infractions) {
    const [name, t] = Array.isArray(item) ? item : [item, null];
    const [label, kind] = INFRACTIONS[name] || [name, "warn"];
    const chip = el("span", { class: `chip ${kind}`, text: label });
    if (times && t !== null) chip.append(" ", el("span", { class: "t", text: `${t.toFixed(1)} s` }));
    box.append(chip);
  }
  return box;
}

function tabs(container, names, onSelect) {
  const buttons = names.map((name, i) =>
    el("button", { class: "tab", type: "button", role: "tab", "aria-selected": String(i === 0), text: name })
  );
  buttons.forEach((b, i) =>
    b.addEventListener("click", () => {
      buttons.forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      onSelect(i);
    })
  );
  container.replaceChildren(...buttons);
  onSelect(0);
}

// Looping clips play only while they are on screen.
const observer =
  "IntersectionObserver" in window
    ? new IntersectionObserver(
        (entries) => {
          for (const e of entries) {
            if (e.isIntersecting) e.target.play().catch(() => {});
            else e.target.pause();
          }
        },
        { threshold: 0.15 }
      )
    : null;

function observe(v) {
  if (observer) observer.observe(v);
  else v.autoplay = true;
}

// ---------------------------------------------------------------------------------------
// Training rollouts: five videos on one shared clock, with play/pause, 1x/2x, frame steps
// and seeking. Each rollout plays to its own end; the clock loops after the longest one.
// ---------------------------------------------------------------------------------------
const FRAME = 0.25; // 4 FPS
const clock = { t: 0, playing: true, rate: 1, max: 1, onScreen: false, rollouts: [], last: null };
const ui = {
  play: document.getElementById("tp-play"),
  seek: document.getElementById("tp-seek"),
  time: document.getElementById("tp-time"),
};

function setPlaying(playing) {
  clock.playing = playing;
  ui.play.textContent = playing ? "Pause" : "Play";
  ui.play.setAttribute("aria-label", playing ? "Pause" : "Play");
  if (!playing) syncVideos(true);
}

function seekTo(t) {
  clock.t = Math.min(Math.max(t, 0), clock.max);
  syncVideos(true);
}

function syncVideos(force) {
  const running = clock.playing && clock.onScreen;
  for (const r of clock.rollouts) {
    const end = Number.isFinite(r.video.duration) ? r.video.duration : r.dur;
    const ended = clock.t >= end;
    r.box.classList.toggle("is-ended", ended);
    const target = Math.min(clock.t, Math.max(end - 0.01, 0));
    if (ended || !running) {
      if (!r.video.paused) r.video.pause();
      if (force || Math.abs(r.video.currentTime - target) > 0.05) r.video.currentTime = target;
    } else {
      r.video.playbackRate = clock.rate;
      if (force || Math.abs(r.video.currentTime - target) > 0.3) r.video.currentTime = target;
      if (r.video.paused) r.video.play().catch(() => {});
    }
    const shown = Math.min(clock.t, r.dur);
    r.done.style.width = `${(shown / clock.max) * 100}%`;
  }
  ui.seek.value = String(clock.t);
  ui.time.textContent = `${clock.t.toFixed(1)} / ${clock.max.toFixed(1)} s`;
}

function tick(now) {
  if (clock.last !== null && clock.playing && clock.onScreen) {
    clock.t += ((now - clock.last) / 1000) * clock.rate;
    if (clock.t >= clock.max) {
      clock.t = 0;
      syncVideos(true);
    } else {
      syncVideos(false);
    }
  }
  clock.last = now;
  requestAnimationFrame(tick);
}

function showScenario(i) {
  const s = TRAIN[i];
  clock.max = Math.max(...s.rollouts.map((r) => r.dur));
  clock.t = 0;
  ui.seek.max = String(clock.max);
  clock.rollouts = [];
  const cards = s.rollouts.map((r, k) => {
    const v = bareVideo(`static/videos/coca_train/${s.id}_rep${k}.mp4`);
    const box = el("div", { class: "vbox" }, [v, el("div", { class: "ended", text: `Rollout ended at ${r.dur.toFixed(1)} s` })]);
    const done = el("div", { class: "done" });
    const track = el("div", { class: "track", role: "slider", tabindex: "0", "aria-label": `${ROLLOUT_TYPES[k]} timeline` }, [
      el("div", { class: "rail", style: `width:${(r.dur / clock.max) * 100}%` }),
      done,
      ...r.inf.map(([name, t]) => {
        const [label, kind] = INFRACTIONS[name] || [name, "warn"];
        const m = el("div", { class: `mark ${kind}`, style: `left:${(t / clock.max) * 100}%`, title: `${label} at ${t.toFixed(2)} s` });
        return m;
      }),
    ]);
    track.addEventListener("click", (e) => {
      const rect = track.getBoundingClientRect();
      const t = ((e.clientX - rect.left) / rect.width) * clock.max;
      seekTo(Math.round(t / FRAME) * FRAME);
    });
    clock.rollouts.push({ video: v, box, done, dur: r.dur });
    return el("div", { class: `card${k === 0 ? " expert" : ""}`, style: `--c:var(--r${k})` }, [
      box,
      track,
      el("div", { class: "label" }, [el("span", { text: ROLLOUT_TYPES[k] }), el("span", { class: "ip", text: `penalty ${r.ip.toFixed(2)}` })]),
      chips(r.inf, { times: true }),
    ]);
  });
  document.getElementById("train-grid").replaceChildren(...cards);
  syncVideos(true);
}

function setupPlayer() {
  ui.play.addEventListener("click", () => setPlaying(!clock.playing));
  document.getElementById("tp-back").addEventListener("click", () => {
    setPlaying(false);
    seekTo(Math.round(clock.t / FRAME) * FRAME - FRAME);
  });
  document.getElementById("tp-fwd").addEventListener("click", () => {
    setPlaying(false);
    seekTo(Math.round(clock.t / FRAME) * FRAME + FRAME);
  });
  ui.seek.addEventListener("input", () => seekTo(parseFloat(ui.seek.value)));
  const speeds = [...document.querySelectorAll("#train-player [data-rate]")];
  for (const b of speeds) {
    b.addEventListener("click", () => {
      clock.rate = parseFloat(b.dataset.rate);
      speeds.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      syncVideos(true);
    });
  }
  const grid = document.getElementById("train-grid");
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(
      (entries) => {
        clock.onScreen = entries[0].isIntersecting;
        syncVideos(true);
      },
      { threshold: 0.1 }
    ).observe(grid);
  } else {
    clock.onScreen = true;
  }
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------------------------------

function scoreRow(label, value, kind) {
  return el("div", { class: "score" }, [
    el("div", {}, [
      el("div", { text: label }),
      el("div", { class: `bar ${kind}` }, [el("span", { style: `width:${Math.round(value * 100)}%` })]),
    ]),
    el("b", { text: value.toFixed(2) }),
  ]);
}

function showRealWorld(i) {
  const name = Object.keys(REALWORLD)[i];
  const cards = REALWORLD[name].map((p) =>
    el("div", { class: "card" }, [
      el("div", { class: "pair-videos" }, [
        el("div", {}, [el("div", { class: "lbl", text: "Expert" }), video(`static/videos/realworld/${p.id}_expert.mp4`), scoreRow("RELACS", p.expert, "good")]),
        el("div", {}, [el("div", { class: "lbl", text: "Accident" }), video(`static/videos/realworld/${p.id}_accident.mp4`), scoreRow("RELACS", p.accident, "bad")]),
      ]),
    ])
  );
  document.getElementById("rw-grid").replaceChildren(...cards);
}

function prettyScenario(id) {
  const key = id.replace(/_\d.*$/, "");
  return SCENARIO_NAMES[key] || key.replace(/([a-z])([A-Z])/g, "$1 $2");
}

function showTests() {
  const cards = TEST.map((t) => {
    const row = (label, gt, pred) => el("tr", {}, [el("th", { text: label }), el("td", { class: "num" }, [gt]), el("td", { class: "num" }, [pred])]);
    const table = el("table", {}, [
      el("thead", {}, [el("tr", {}, [el("th", {}), el("th", { text: "Ground truth" }), el("th", { text: "RELACS" })])]),
      el("tbody", {}, [
        row("State value", t.gt.sv.toFixed(2), t.pred.sv.toFixed(2)),
        row("Distance", `${t.gt.dist.toFixed(1)} m`, `${t.pred.dist.toFixed(1)} m`),
        row("Infractions", chips(t.gt.inf), chips(t.pred.inf)),
      ]),
    ]);
    return el("div", { class: "card" }, [video(`static/videos/coca_test/${t.id}.mp4`), el("div", { class: "scenario", text: prettyScenario(t.id) }), table]);
  });
  document.getElementById("test-grid").replaceChildren(...cards);
}

function renderMath() {
  if (!window.katex) return;
  for (const node of document.querySelectorAll("[data-tex]")) {
    try {
      window.katex.render(node.dataset.tex, node, { displayMode: true, throwOnError: false });
    } catch (e) {
      // Keep the plain-text fallback.
    }
  }
}

function setupCopy() {
  const button = document.getElementById("copy-bib");
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById("bib-text").textContent);
      button.textContent = "Copied";
    } catch (e) {
      button.textContent = "Select and copy";
    }
    setTimeout(() => (button.textContent = "Copy"), 1800);
  });
}

setupPlayer();
tabs(document.getElementById("train-tabs"), TRAIN.map((s) => s.title), showScenario);
tabs(document.getElementById("rw-tabs"), Object.keys(REALWORLD), showRealWorld);
showTests();
setupCopy();
window.addEventListener("load", renderMath);
