/* Reins project page. Vanilla JS: the decision player, the painted-wall comparison, the blind viewer, charts. */
(function () {
  "use strict";
  const $ = (sel, el = document) => el.querySelector(sel);
  const h = (tag, attrs = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v; else if (k === "html") e.innerHTML = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (v !== null && v !== undefined) e.setAttribute(k, v);
    }
    for (const c of kids.flat()) if (c !== null && c !== undefined) e.append(c.nodeType ? c : document.createTextNode(c));
    return e;
  };
  const svgNS = "http://www.w3.org/2000/svg";
  const s = (tag, attrs = {}, text) => {
    const e = document.createElementNS(svgNS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const load = (name) => fetch(`assets/data/${name}.json`).then((r) => r.json());

  const EXAMPLES = {
    horse: { title: "A zebra steps off the curb", sub: "Gemini 4 Neon · Fail2Drive, unseen route", find: /horse/i },
    pigs: { title: "Three pigs at a green light", sub: "Gemini 4 Neon · Fail2Drive, unseen route", find: /pig/i },
    ambulance_g: { title: "Yielding to an ambulance", sub: "Gemini 4 Neon · Bench2Drive", find: /ambulance/i, inset: "CAM_BACK" },
    hippo: { title: "A hippo on the road", sub: "GPT-6.2 Sol · Fail2Drive, unseen route", find: /hippo/i },
    ambulance: { title: "Yielding to an ambulance", sub: "GPT-6.2 Sol · Bench2Drive", find: /ambulance/i, inset: "CAM_BACK" },
    left_turn: { title: "Unprotected left at a stop sign", sub: "Gemini 4 Neon · Bench2Drive", find: /stop sign/i },
    wall_seen: { title: "Spotting the painted wall", sub: "Gemini 4 Neon · Fail2Drive", find: /illusion|painted|wall/i },
    left_onc: { title: "Left turn across oncoming traffic", sub: "Gemini 4 Neon · Bench2Drive", find: /gap/i },
    wall_fooled: { title: "Fooled by the painted wall", sub: "GPT-6.2 Sol · Fail2Drive", find: /panel|duplicate|wall|street view/i },
  };
  const QS = ["Slow zone", "Follow", "Stop line", "Conflict", "Overtake"];

  function splitWhy(why) {
    const m = why.match(/^\s*(Q1:\s*[yn]\s*Q2:\s*[yn]\s*Q3:\s*[yn]\s*Q4:\s*[yn]\s*Q5:\s*[yn])[.\s]*/i);
    if (!m) return { qs: null, text: why };
    const qs = [...m[1].matchAll(/Q\d:\s*([yn])/gi)].map((x) => x[1].toLowerCase() === "y");
    return { qs, text: why.slice(m[0].length) };
  }
  function cmdLabel(d) {
    const dur = d.ticks ? `${(d.ticks * 0.05).toFixed(d.ticks % 20 ? 2 : 1)} s` : "";
    if (d.cmd === "hold" || d.target === 0) return { text: `brake · hold ${dur}`, stop: true };
    if (d.cmd === "apply_plan") return { text: `drive ${d.target ?? "?"} m/s · ${dur}`, stop: false };
    return { text: `${d.cmd} ${dur}`, stop: false };
  }
  function firstMatch(data, re, back = 0) {
    const k = data.decisions.findIndex((d) => re.test(d.why));
    return Math.max(0, (k < 0 ? 0 : k) - back);
  }
  function preload(src) { if (src) { const i = new Image(); i.src = src; } }

  /* ---------------------------------------------------------------- decision player */
  function Player(root, data, opts = {}) {
    const ex = EXAMPLES[data.id] || {};
    const D = data.decisions;
    let k = opts.start ?? 0, timer = null;
    root.innerHTML = "";
    root.classList.add("player");

    const img = h("img", { class: "frame", alt: "" });
    const inset = ex.inset ? h("div", { class: "inset" }, h("img", { alt: "" }), h("span", {}, "rear camera")) : null;
    const bL = h("span", { class: "badge l" }), bR = h("span", { class: "badge r" }, data.agent);
    const bC = h("span", { class: "badge cmd", style: "top:auto;bottom:10px;left:10px" });
    const vid = data.video ? h("video", { class: "frame", muted: "", playsinline: "", preload: opts.autoplay ? "auto" : "metadata", loop: "" }) : null;
    if (vid) vid.muted = true;
    const pausedFlash = h("span", { class: "paused-flash", hidden: "" });
    const lbImg = h("img", { alt: "" }), lbCap = h("span", { class: "lb-cap" });
    const lightbox = h("div", { class: "lightbox", hidden: "", onclick: () => (lightbox.hidden = true) }, lbImg, lbCap,
      h("button", { class: "lb-close", "aria-label": "Close" }, "×"));
    const stage = h("div", { class: "stage" }, img, vid, inset, bL, bR, bC, pausedFlash, lightbox);
    let view = vid ? (opts.view || "chase") : "frames";
    const views = vid ? h("div", { class: "views" }, [["chase", "Chase camera"], ["front", "Driver's view"], ["frames", "What it saw"]].map(([v, t]) =>
      h("button", { class: "view", "data-v": v, onclick: () => setView(v) }, t))) : null;
    const tl = h("div", { class: "timeline" });
    const playBtn = h("button", { "aria-label": "Play", onclick: () => (timer ? stop() : play()) });
    const prev = h("button", { class: "ghost", "aria-label": "Previous decision", onclick: () => { stop(); show(k - 1); } }, icon("prev"));
    const next = h("button", { class: "ghost", "aria-label": "Next decision", onclick: () => { stop(); show(k + 1); } }, icon("next"));
    const count = h("span");
    const left = h("div", {}, stage, tl, h("div", { class: "controls" }, prev, playBtn, next, count, views));

    const meta = h("div", { class: "meta" });
    const qs = h("div", { class: "qs" });
    const why = h("blockquote", { class: "why" });
    const cmd = h("div", { class: "cmdline" });
    const chips = h("div", { class: "chips" });
    const box = h("div", { class: "codebox", hidden: "" });
    const side = h("div", { class: "side" }, meta, qs, why, cmd, h("div", { class: "tools" }, h("h4", {}, "What it looked at before deciding"), chips, box));
    root.append(left, side);

    const ok = data.ds >= 90;
    meta.innerHTML = `<b>${ex.title || data.id}</b><br>${data.agent} · ${data.bench} · ${data.route}<br>` +
      `Driving score <b style="color:${ok ? css("--green") : css("--red")}">${data.ds}</b> · ${data.status}`;

    // timeline: speed over time, decision ticks, scoring events
    const W = 1000, H = 78, P = 6, tMax = Math.max(...data.speed.map((p) => p[0]), D[D.length - 1].t + 1);
    const vMax = Math.max(8, ...data.speed.map((p) => p[1])) * 1.1;
    const X = (t) => P + (t / tMax) * (W - 2 * P), Y = (v) => H - 16 - (v / vMax) * (H - 26);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none" });
    svg.append(s("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent" }));
    D.forEach((d) => svg.append(s("line", { x1: X(d.t), x2: X(d.t), y1: H - 14, y2: H - 6, stroke: css("--ink-3"), "stroke-width": 1.2 })));
    const area = "M" + data.speed.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("L");
    svg.append(s("path", { d: area + `L${X(data.speed[data.speed.length - 1][0])},${H - 16}L${X(0)},${H - 16}Z`, fill: css("--navy"), opacity: 0.08 }));
    svg.append(s("path", { d: area, fill: "none", stroke: css("--navy"), "stroke-width": 2, "vector-effect": "non-scaling-stroke" }));
    svg.append(s("text", { x: P + 2, y: 12, "font-size": 11, fill: css("--ink-3") }, "speed"));
    const cur = s("line", { y1: 0, y2: H - 4, stroke: css("--gold"), "stroke-width": 3, "vector-effect": "non-scaling-stroke" });
    svg.append(cur);
    svg.addEventListener("click", (e) => {
      const r = svg.getBoundingClientRect(), t = ((e.clientX - r.left) / r.width * W - P) / (W - 2 * P) * tMax;
      let best = 0; D.forEach((d, i) => { if (d.t <= t) best = i; });
      if (vid && view !== "frames") { vid.currentTime = Math.max(0, t - 0.05); show(best, true); } else { stop(); show(best); }
    });
    tl.append(svg);

    function show(i, fromVideo) {
      k = (i + D.length) % D.length;
      const d = D[k];
      if (view !== "frames" && vid && !fromVideo) vid.currentTime = Math.max(0, d.t - 0.05);
      if (fromVideo && d.think_s) { pausedFlash.hidden = false; pausedFlash.textContent = `world paused ${d.think_s.toFixed(0)} s while it thought`;
        pausedFlash.classList.remove("on"); void pausedFlash.offsetWidth; pausedFlash.classList.add("on"); }
      const src = d.imgs.CAM_FRONT;
      if (src && img.getAttribute("src") !== src) { img.style.opacity = 0.35; img.onload = () => (img.style.opacity = 1); img.src = src; }
      if (inset) { const b = d.imgs[ex.inset]; inset.hidden = !b; if (b) inset.querySelector("img").src = b; }
      preload(D[(k + 1) % D.length].imgs.CAM_FRONT);
      bL.textContent = `t = ${d.t.toFixed(1)} s`;
      const c = cmdLabel(d);
      bC.textContent = c.text; bC.classList.toggle("stop", c.stop);
      const w = splitWhy(d.why);
      qs.innerHTML = "";
      if (w.qs) w.qs.forEach((y, j) => qs.append(h("span", { class: "q" + (y ? " y" : ""), title: QS[j] }, `Q${j + 1} ${QS[j]}`)));
      why.textContent = w.text;
      cmd.textContent = `${d.cmd}(target_speed=${d.target ?? "-"}, ticks=${d.ticks ?? "-"})` + (d.speed_after != null ? `  →  ${d.speed_after.toFixed(1)} m/s after` : "");
      renderTools(d);
      if (view === "frames" || !vid) { cur.setAttribute("x1", X(d.t)); cur.setAttribute("x2", X(d.t)); }
      count.textContent = `decision ${k + 1} of ${D.length}` + (d.think_s ? ` · thought ${d.think_s.toFixed(0)} s` : "");
    }
    const KIND = { camera: "camera", generated: "its own code", tool: "perception tool" };
    function renderTools(d) {
      chips.innerHTML = ""; box.hidden = true; lightbox.hidden = true;
      const tools = d.tools || [];
      const outs = tools.filter((t) => t.tool === "run").map((t) => t.out || "(no output)");
      if (!d.looks) {  // older data: chips only
        if (!tools.length) chips.append(h("span", { class: "chip" }, "nothing: it decided from the reply"));
        return;
      }
      if (!d.looks.length) { chips.append(h("span", { class: "chip" }, "nothing new: it decided from the reply")); return; }
      let r = 0;
      const strip = h("div", { class: "looks" });
      d.looks.forEach((l) => {
        if (l.kind === "run") {
          const out = outs[r++] || "(no output)";
          strip.append(h("button", { class: "look-run", onclick: () => {
            box.hidden = false; box.innerHTML = ""; box.append(h("span", { class: "h" }, `$ python ${l.label}`), out); } },
            h("span", {}, `ran ${l.label}`), h("b", {}, (l.uses || []).join(" · "))));
        } else {
          strip.append(h("button", { class: `look ${l.kind}`, title: `${l.label} (${l.file})`, onclick: () => {
            lbImg.src = l.src; lbCap.textContent = `${l.label}: ${KIND[l.kind] || ""}` + (l.kind === "tool" && !l.opened ? ", which the agent read as text, not as this picture" : ""); lightbox.hidden = false; stop(); } },
            h("img", { src: l.src, alt: l.label, loading: "lazy" }), h("span", {}, l.label + (l.kind === "tool" ? (l.opened ? " (opened)" : " (read as text)") : ""))));
        }
      });
      chips.append(strip,
        h("div", { class: "look-legend" }, h("i", { class: "camera" }), "camera image ", h("i", { class: "tool" }, ""), "perception tool output ",
          h("i", { class: "generated" }), "made by its own code"));
    }
    function play() {
      playBtn.innerHTML = ""; playBtn.append(icon("pause"));
      if (view !== "frames" && vid) { timer = 1; vid.play().catch(() => {}); }
      else timer = setInterval(() => show(k + 1), opts.interval || 3200);
    }
    function stop() { if (timer !== 1) clearInterval(timer); if (vid) vid.pause(); timer = null; playBtn.innerHTML = ""; playBtn.append(icon("play")); }
    function setView(v) {
      const was = !!timer; stop(); view = v;
      views.querySelectorAll(".view").forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === v));
      if (v === "frames") { vid.hidden = true; img.hidden = false; show(k); }
      else { vid.hidden = false; img.hidden = true; const t = vid.currentTime; vid.src = data.video[v]; vid.currentTime = Math.max(0, D[k].t - 0.05) || t; }
      if (inset) inset.hidden = v !== "frames" || !D[k].imgs[ex.inset];
      if (was) play();
    }
    if (vid) {
      vid.addEventListener("timeupdate", () => {
        if (view === "frames") return;
        const t = vid.currentTime + 0.05;
        cur.setAttribute("x1", X(t)); cur.setAttribute("x2", X(t));
        let j = 0; D.forEach((d, i) => { if (d.t <= t + 0.02) j = i; });
        if (j !== k) show(j, true);
      });
      vid.addEventListener("ended", () => show(0));
      setView(view);
    }
    playBtn.append(icon("play"));
    show(k);
    if (opts.autoplay && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const io = new IntersectionObserver((es) => es.forEach((e) => (e.isIntersecting ? (timer || play()) : stop())), { threshold: 0.4 });
      io.observe(root);
    }
    return { stop };
  }
  function icon(name) {
    const p = { play: "M7 5v14l12-7z", pause: "M7 5h4v14H7zM13 5h4v14h-4z", prev: "M17 5v14L6 12zM6 5h2v14H6z", next: "M7 5v14l11-7zM16 5h2v14h-2z" }[name];
    const e = s("svg", { viewBox: "0 0 24 24" }); e.append(s("path", { d: p, fill: "currentColor" })); return e;
  }

  /* ---------------------------------------------------------------- shared video sync */
  // A video of the drive, re-rendered at real time; t_video + 0.05 = simulation time of the decision log.
  function decisionAt(D, t) { let j = 0; D.forEach((d, i) => { if (d.t <= t + 0.02) j = i; }); return j; }
  function VideoBox(data, view, onDecision, opts = {}) {
    const D = data.decisions;
    const vid = h("video", { class: "frame", muted: "", playsinline: "", preload: "metadata", loop: "", src: data.video[view] });
    vid.muted = true;
    const t = h("span", { class: "badge l" }), who = h("span", { class: "badge r" }, data.agent);
    const flash = h("span", { class: "paused-flash", hidden: "" });
    const bar = h("div", { class: "vbar" }, h("i"));
    const stage = h("div", { class: "stage" }, vid, t, who, flash, bar);
    let k = -1;
    vid.addEventListener("timeupdate", () => {
      const tt = vid.currentTime + 0.05;
      t.textContent = `t = ${tt.toFixed(1)} s`;
      bar.firstChild.style.width = `${(vid.currentTime / (vid.duration || 1)) * 100}%`;
      const j = decisionAt(D, tt);
      if (j !== k) {
        k = j; onDecision(D[j], j);
        if (D[j].think_s && !vid.paused) { flash.hidden = false; flash.textContent = `world paused ${D[j].think_s.toFixed(0)} s while it thought`;
          flash.classList.remove("on"); void flash.offsetWidth; flash.classList.add("on"); }
      }
    });
    bar.addEventListener("click", (e) => { const r = bar.getBoundingClientRect(); vid.currentTime = (e.clientX - r.left) / r.width * (vid.duration || 0); });
    if (opts.start) vid.addEventListener("loadedmetadata", () => { vid.currentTime = Math.max(0, opts.start); }, { once: true });
    return { stage, vid };
  }
  function autoplayWhenVisible(root, vids) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    new IntersectionObserver((es) => es.forEach((e) => vids.forEach((v) => (e.isIntersecting ? v.play().catch(() => {}) : v.pause()))), { threshold: 0.35 }).observe(root);
  }
  function playToggle(vids) {
    const b = h("button", { class: "ghost", "aria-label": "Play or pause" }, icon("pause"));
    b.addEventListener("click", () => { const go = vids[0].paused; vids.forEach((v) => (go ? v.play() : v.pause())); });
    vids[0].addEventListener("play", () => { b.innerHTML = ""; b.append(icon("pause")); });
    vids[0].addEventListener("pause", () => { b.innerHTML = ""; b.append(icon("play")); });
    return b;
  }

  /* ---------------------------------------------------------------- painted wall: two drives side by side */
  function Versus(root, datas) {
    root.innerHTML = "";
    const vids = [];
    datas.forEach((data) => {
      const ex = EXAMPLES[data.id];
      const ok = data.ds >= 90;
      const why = h("blockquote", { class: "why" });
      const q = h("div", { class: "qs" });
      const card = h("div", { class: "vcard" });
      if (data.video) {
        const start = Math.max(0, data.decisions[firstMatch(data, ex.find, 2)].t - 1);
        const { stage, vid } = VideoBox(data, "front", (d) => { why.textContent = splitWhy(d.why).text; }, { start });
        vids.push(vid); card.append(stage);
      } else {
        const img = h("img", { class: "frame", alt: "" }); const k = firstMatch(data, ex.find, 0);
        img.src = data.decisions[k].imgs.CAM_FRONT; why.textContent = splitWhy(data.decisions[k].why).text;
        card.append(h("div", { class: "stage" }, img, h("span", { class: "badge r" }, data.agent)));
      }
      card.append(h("div", { class: "body" },
        h("p", { class: "verdict " + (ok ? "ok" : "bad") }, ok ? `${data.agent} spots it and stops safely in front of it: ${data.ds} DS` : `${data.agent} is fooled and drives into it: ${data.ds} DS`),
        q, why));
      root.append(card);
    });
    if (vids.length) { root.append(h("div", { class: "controls vcontrols" }, playToggle(vids), h("span", {}, "Driver's view, real time. Both play together."))); autoplayWhenVisible(root, vids); }
  }

  /* ---------------------------------------------------------------- blind Gemini: the drive and its character map */
  function Blind(root, data) {
    const D = data.decisions;
    let last = "";
    const maps = D.map((d) => {
      const outs = d.tools.filter((t) => t.tool === "run" && /@/.test(t.out || "")).map((t) => t.out);
      if (outs.length) last = outs[outs.length - 1];
      return last;
    });
    const pre = h("pre", { class: "ascii" });
    const why = h("blockquote", { class: "why" });
    const esc = (x) => x.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    const showMap = (d, k) => {
      why.textContent = splitWhy(d.why).text;
      const m = (maps[k] || "(no map yet: the first decisions read the guide)").split("\n").filter((l) => !/^Duration:/.test(l)).join("\n");
      pre.innerHTML = esc(m).replace(/@/g, '<span class="ego">@</span>').replace(/(?<=\|[^\n]*?)([OXV]+)/g, '<span class="obj">$1</span>');
    };
    if (data.video) {
      const { stage, vid } = VideoBox(data, "chase", showMap);
      stage.append(h("span", { class: "unseen" }, "Gemini never saw any image of this drive"));
      root.append(h("div", {}, stage, h("div", { class: "controls" }, playToggle([vid]), h("span", {}, "Chase camera, real time")), why), pre);
      autoplayWhenVisible(root, [vid]);
      showMap(D[0], 0);
    } else {
      const img = h("img", { class: "frame", alt: "" }); const k = Math.max(0, maps.findIndex((m) => m));
      img.src = D[k].imgs.CAM_FRONT;
      root.append(h("div", {}, h("div", { class: "stage" }, img), why), pre); showMap(D[k], k);
    }
  }

  /* ---------------------------------------------------------------- charts */
  function legend(items) {
    return h("div", { class: "legend" }, items.map(([c, t]) => h("span", {}, h("i", { style: `background:${c}` }), t)));
  }
  function barsB2D(root, rows) {
    rows = [...rows].sort((a, b) => a.ds - b.ds);
    const W = 1000, rowH = 30, L = 260, H = rows.length * rowH + 30, x0 = 70, x1 = 100;
    const X = (v) => L + (v - x0) / (x1 - x0) * (W - L - 70);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}` });
    for (let v = 70; v <= 100; v += 5) {
      svg.append(s("line", { x1: X(v), x2: X(v), y1: 0, y2: H - 22, stroke: css("--line") }));
      svg.append(s("text", { x: X(v), y: H - 6, "text-anchor": "middle", "font-size": 12, fill: css("--ink-3") }, v));
    }
    const col = { reins: css("--gold"), vla: "#9aa7b3", e2e: css("--navy") };
    rows.forEach((r, i) => {
      const y = i * rowH + 4, bold = r.kind === "reins";
      svg.append(s("text", { x: L - 12, y: y + 17, "text-anchor": "end", "font-size": 14, "font-weight": bold ? 700 : 400, fill: css("--ink") }, r.name));
      svg.append(s("rect", { x: X(x0), y: y + 3, width: X(r.ds) - X(x0), height: rowH - 10, rx: 5, fill: col[r.kind] }));
      svg.append(s("text", { x: X(r.ds) + 8, y: y + 18, "font-size": 13.5, "font-weight": 700, fill: css("--ink") }, r.ds.toFixed(2)));
    });
    root.append(legend([[col.reins, "Reins + frontier agent (ours, zero driving data)"], [col.e2e, "End-to-end driving model"], [col.vla, "Driving VLA (trained on CARLA)"]]), svg,
      h("p", { class: "note" }, "Bench2Drive driving score, 220 routes. Camera-only methods; methods with LiDAR or privileged inputs reach 95 to 97."));
  }
  function scatterB2DF2D(root, pts) {
    const W = 1000, H = 520, L = 80, R = 40, T = 30, B = 70, x0 = 76, x1 = 98, y0 = 45, y1 = 93;
    const X = (v) => L + (v - x0) / (x1 - x0) * (W - L - R), Y = (v) => T + (y1 - v) / (y1 - y0) * (H - T - B);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}` });
    for (let v = 80; v <= 95; v += 5) {
      svg.append(s("line", { x1: X(v), x2: X(v), y1: T, y2: H - B, stroke: css("--line") }));
      svg.append(s("text", { x: X(v), y: H - B + 22, "text-anchor": "middle", "font-size": 14, fill: css("--ink-3") }, v));
    }
    for (let v = 50; v <= 90; v += 10) {
      svg.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: css("--line") }));
      svg.append(s("text", { x: L - 12, y: Y(v) + 5, "text-anchor": "end", "font-size": 14, fill: css("--ink-3") }, v));
    }
    svg.append(s("text", { x: (L + W - R) / 2, y: H - 18, "text-anchor": "middle", "font-size": 15, "font-weight": 600, fill: css("--ink-2") }, "Bench2Drive driving score →"));
    const yl = s("text", { x: 22, y: (T + H - B) / 2, "text-anchor": "middle", "font-size": 15, "font-weight": 600, fill: css("--ink-2"), transform: `rotate(-90 22 ${(T + H - B) / 2})` }, "Fail2Drive, unseen scenarios (HM) →");
    svg.append(yl);
    const col = { reins: css("--gold"), vla: "#9aa7b3", lidar: css("--navy") };
    pts.forEach((p) => {
      const cx = X(p.b2d), cy = Y(p.f2d), big = p.kind === "reins";
      svg.append(s("circle", { cx, cy, r: big ? 10 : 7, fill: p.kind === "lidar" ? "none" : col[p.kind], stroke: col[p.kind], "stroke-width": p.kind === "lidar" ? 3 : 0 }));
      svg.append(s("text", { x: cx + p.dx, y: cy + p.dy, "text-anchor": p.anchor, "font-size": big ? 16 : 14, "font-weight": big ? 700 : 500,
        fill: big ? css("--gold-2") : css("--ink-2") }, p.name));
    });
    root.append(legend([[col.reins, "Reins + frontier agent (no driving data)"], [col.lidar, "end-to-end driver with LiDAR (hollow)"], [col.vla, "driving VLA, cameras"]]), svg,
      h("p", { class: "note" }, "Methods reported on both benchmarks. Up and right is better: up means the method keeps its skill on Fail2Drive's unseen twins of each scenario. The privileged rule-based expert PDM-Lite, which reads the simulator's ground truth, is not shown."));
  }
  function barsGuide(root, g) {
    const W = 1000, rowH = 46, L = 300, H = g.rows.length * rowH + 30;
    const X = (v) => L + v / 100 * (W - L - 60);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}` });
    const cA = css("--gold"), cB = css("--navy");
    g.rows.forEach((r, i) => {
      const y = i * rowH + 4, full = i === g.rows.length - 1;
      svg.append(s("text", { x: L - 12, y: y + 24, "text-anchor": "end", "font-size": 14, "font-weight": full || i === 2 ? 700 : 400, fill: css("--ink") }, r));
      [[g.cam[i], cA, 0], [g.gt[i], cB, 18]].forEach(([v, c, dy]) => {
        svg.append(s("rect", { x: X(0), y: y + 6 + dy, width: X(v) - X(0), height: 15, rx: 4, fill: c }));
        svg.append(s("text", { x: X(v) + 6, y: y + 18 + dy, "font-size": 12.5, fill: css("--ink-2") }, v.toFixed(1)));
      });
    });
    root.append(legend([[cA, "from the cameras"], [cB, "with the ground-truth scene"]]), svg,
      h("p", { class: "note" }, "GPT-6.2 Sol, driving score on 10 development routes, as parts of the operator guide are added back. Bold: three lines on waypoint spacing recover most of the loss."));
  }
  function lineLadder(root, L) {
    const W = 1000, H = 300, P = 60, names = Object.keys(L).filter((k) => k !== "steps");
    const X = (i) => P + i * (W - 2 * P) / (L.steps.length - 1), Y = (v) => 20 + (100 - v) / 30 * (H - 70);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}` });
    for (let v = 70; v <= 100; v += 10) {
      svg.append(s("line", { x1: P, x2: W - P, y1: Y(v), y2: Y(v), stroke: css("--line") }));
      svg.append(s("text", { x: P - 10, y: Y(v) + 4, "text-anchor": "end", "font-size": 12, fill: css("--ink-3") }, v));
    }
    L.steps.forEach((t, i) => svg.append(s("text", { x: X(i), y: H - 16, "text-anchor": "middle", "font-size": 13, "font-weight": 600, fill: css("--ink-2") }, t)));
    svg.append(s("rect", { x: X(2.5), y: 10, width: X(3) - X(2.5) + 40, height: H - 60, fill: css("--bg-2"), opacity: 0.7 }));
    const cols = [css("--gold"), css("--navy"), css("--green")];
    names.forEach((n, j) => {
      svg.append(s("path", { d: "M" + L[n].map((v, i) => `${X(i)},${Y(v)}`).join("L"), fill: "none", stroke: cols[j], "stroke-width": 3 }));
      L[n].forEach((v, i) => svg.append(s("circle", { cx: X(i), cy: Y(v), r: 5, fill: cols[j] })));
    });
    root.append(legend(names.map((n, j) => [cols[j], n])), svg,
      h("p", { class: "note" }, "Driving score on 10 development routes as perception improves. Every configuration has the code tool. Ground truth is a reference."));
  }
  function costTable(root, rows) {
    const maxT = Math.max(...rows.map((r) => r.tokens));
    root.append(h("thead", {}, h("tr", {}, ["Model", "Driving score", "Decisions / route", "Time / decision", "Tokens / route"].map((t) => h("th", {}, t)))));
    root.append(h("tbody", {}, rows.map((r) => h("tr", {},
      h("td", {}, r.name), h("td", {}, r.ds.toFixed(1)), h("td", {}, r.decisions), h("td", {}, `${r.sec} s`),
      h("td", {}, `${r.tokens}M`, h("span", { class: "bar", style: `width:${(r.tokens / maxT * 80).toFixed(0)}px` }))))));
  }
  function codeSample(root, datas) {
    let best = null;
    for (const d of datas) for (const dec of d.decisions) for (const t of dec.tools)
      if (t.tool === "write" && t.lines >= 22 && t.lines <= 60 && (!best || t.lines > best.t.lines)) best = { t, d };
    if (!best) return;
    root.append(h("span", { class: "h" }, `${best.t.what}, written by ${best.d.agent} mid-drive (${best.d.bench}, route ${best.d.route})`), best.t.src);
  }

  /* ---------------------------------------------------------------- boot */
  document.querySelectorAll("[data-paper-gated]").forEach((el) => {
    if (!window.PAPER_AVAILABLE) return;
    el.hidden = false; el.removeAttribute("aria-disabled");
    if (el.tagName === "A" && el.getAttribute("href") === "#" && window.PAPER_URL) el.href = window.PAPER_URL;
    const soon = el.querySelector(".soon"); if (soon) soon.remove();
  });
  document.querySelectorAll(".copy").forEach((b) => b.addEventListener("click", () => {
    navigator.clipboard.writeText(b.dataset.copy).then(() => { b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy"), 1500); });
  }));

  load("wall_seen").then((d) => Player($("#hero-player"), d, { start: firstMatch(d, EXAMPLES.wall_seen.find, 1), autoplay: true, interval: 3400 }));

  const tabsEl = $("#watch-tabs"), watchEl = $("#watch-player");
  const order = ["horse", "left_onc", "ambulance_g", "pigs", "wall_seen", "wall_fooled"];
  Promise.all(order.map(load)).then((datas) => {
    let current = null;
    const pick = (i) => {
      if (current) current.stop();
      tabsEl.querySelectorAll(".tab").forEach((t, j) => t.setAttribute("aria-selected", i === j));
      current = Player(watchEl, datas[i], { start: firstMatch(datas[i], EXAMPLES[order[i]].find, 1) });
    };
    datas.forEach((d, i) => tabsEl.append(h("button", { class: "tab", role: "tab", onclick: () => pick(i) },
      h("span", { class: "ds" + (d.ds < 90 ? " bad" : "") }, d.ds), EXAMPLES[order[i]].title, h("small", {}, EXAMPLES[order[i]].sub))));
    pick(0);
    Versus($("#wall-versus"), [datas[4], datas[5]]);
    codeSample($("#code-sample"), datas);
  });
  load("blind").then((d) => Blind($("#blind-viewer"), d));
  load("results").then((r) => {
    barsB2D($("#chart-b2d"), r.b2d);
    scatterB2DF2D($("#chart-f2d"), r.scatter);
    barsGuide($("#chart-guide"), r.guide);
    lineLadder($("#chart-ladder"), r.ladder);
    costTable($("#cost-table"), r.cost);
  });
})();
