const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

/* Hero: domain-warped noise drawn as slow crimson silk. */
function silk(canvas) {
  const gl = canvas.getContext("webgl", { antialias: false });
  if (!gl) return; // the CSS gradient behind the canvas stays
  const vs = "attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}";
  const fs = `precision highp float;uniform vec2 r;uniform float t;
  float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
  float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
    return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+1.),f.x),f.y);}
  float fbm(vec2 p){float v=0.,a=.5;for(int i=0;i<5;i++){v+=a*n(p);p=mat2(1.6,1.2,-1.2,1.6)*p;a*=.5;}return v;}
  void main(){
    vec2 uv=gl_FragCoord.xy/r, p=(gl_FragCoord.xy-.5*r)/r.y*1.5;
    vec2 q=vec2(fbm(p+t*.035),fbm(p+vec2(5.2,1.3)-t*.028));
    vec2 s=vec2(fbm(p+3.*q+vec2(1.7,9.2)+t*.045),fbm(p+3.*q+vec2(8.3,2.8)));
    float f=fbm(p+2.6*s);
    float ridge=pow(1.-abs(2.*fbm(p*.8+2.*s)-1.),7.);
    vec3 c=vec3(.040,.022,.026);
    c=mix(c,vec3(.46,.015,.06),smoothstep(.22,.66,f));
    c=mix(c,vec3(.95,.09,.13),smoothstep(.45,.90,f*length(s)));
    c+=vec3(1.,.42,.28)*ridge*.75*smoothstep(.28,.68,f);
    c*=1.-.32*pow(length((uv-vec2(.5,.62))*vec2(1.1,1.)),2.);
    c+=(h(gl_FragCoord.xy)-.5)/90.;
    gl_FragColor=vec4(c,1.);}`;
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return;
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const res = gl.getUniformLocation(program, "r");
  const time = gl.getUniformLocation(program, "t");

  let visible = true;
  let frame = 0;
  const draw = (ms) => {
    frame = 0;
    const w = Math.ceil(canvas.clientWidth * 0.6);
    const h = Math.ceil(canvas.clientHeight * 0.6);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
    gl.uniform2f(res, w, h);
    gl.uniform1f(time, ms / 1000 + 14);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (!still && visible) frame = requestAnimationFrame(draw);
  };
  const wake = () => { if (!frame) frame = requestAnimationFrame(draw); };
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) wake(); }).observe(canvas);
  addEventListener("resize", wake);
  wake();
}

/* The first 64 bytes of wal_0_1.log under golden_vectors, identical for both engines. */
function twins() {
  const hex = ("41 44 42 5f 57 41 4c 31 01 00 00 00 00 00 00 00 " +
    "01 00 00 00 00 00 00 00 01 00 00 00 00 00 00 00 " +
    "39 30 00 00 00 00 00 00 00 00 00 00 00 00 00 00 " +
    "00 00 00 00 00 00 00 00 00 00 00 00 84 9d 62 42").split(" ");
  const fields = [["magic", 0, 8], ["version", 8, 10], ["shard_id", 10, 12], ["flags", 12, 16],
    ["file_seq", 16, 24], ["base_lsn", 24, 32], ["created_at_ns", 32, 40], ["reserved", 40, 60], ["header_crc32", 60, 64]];
  const fieldOf = (i) => fields.find(([, a, b]) => i >= a && i < b)[0];
  const grids = $$(".bytes");
  for (const grid of grids) {
    grid.innerHTML = hex.map((b, i) => `<i data-i="${i}" data-f="${fieldOf(i)}"${b !== "00" ? ' class="set"' : ""}>${b}</i>`).join("");
  }
  const bar = $(".fields");
  bar.innerHTML = fields.filter(([n]) => n !== "reserved")
    .map(([n]) => `<button type="button" data-k="${n}" aria-pressed="false">${n}</button>`).join("");

  const light = (match) => grids.forEach((g) => $$("i", g).forEach((el) => el.classList.toggle("lit", match(el))));
  const pick = (name) => {
    light((el) => el.dataset.f === name);
    $$("button", bar).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.k === name)));
  };
  let tour = 0;
  let step = 0;
  const names = $$("button", bar).map((b) => b.dataset.k);
  const play = () => { if (!still && !tour) tour = setInterval(() => pick(names[step++ % names.length]), 1800); };
  const stop = () => { clearInterval(tour); tour = 0; };
  for (const b of $$("button", bar)) {
    for (const type of ["pointerenter", "focus", "click"]) b.addEventListener(type, () => { stop(); pick(b.dataset.k); });
  }
  for (const grid of grids) {
    grid.addEventListener("pointerover", (e) => {
      const i = e.target.dataset.i;
      if (i === undefined) return;
      stop();
      light((el) => el.dataset.i === i);
      $$("button", bar).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.k === e.target.dataset.f)));
    });
  }
  $(".twins").addEventListener("pointerleave", play);
  pick("magic");
  step = 1;
  play();
}

/* Illustration of the five query stages over made-up memories. */
function pipeline() {
  const root = $(".pipe");
  const rows = $$(".memories li", root);
  // Per stage: row order (by data-k), dimmed rows, score bars, right-hand label.
  const stages = [
    { order: "abcdef", out: "f", score: {}, label: { f: "expired" } },
    { order: "abcdef", out: "bdf", score: { a: 0.8, c: 0.7, e: 0.55 }, label: {} },
    { order: "acebdf", out: "bdf", score: { a: 0.92, c: 0.74, e: 0.56 }, label: {} },
    { order: "caebdf", out: "bdf", score: { c: 0.96, a: 0.84, e: 0.4 }, label: {} },
    { order: "caebdf", out: "ebdf", score: { c: 0.96, a: 0.84 }, label: { e: "over budget" } },
  ];
  const buttons = $$(".steps button", root);
  let at = 0;
  let timer = 0;
  const show = (n) => {
    at = n;
    const s = stages[n];
    for (const li of rows) {
      const k = li.dataset.k;
      li.style.transform = `translateY(${s.order.indexOf(k) * 3.8}rem)`;
      li.classList.toggle("out", s.out.includes(k));
      li.classList.toggle("top", n >= 2 && !s.out.includes(k));
      li.style.setProperty("--score", s.score[k] ?? 0);
      $("em", li).textContent = s.label[k] ?? "";
      $("u", li).hidden = Boolean(s.label[k]);
    }
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(i === n)));
  };
  const stop = () => { clearInterval(timer); timer = 0; };
  buttons.forEach((b, i) => b.addEventListener("click", () => { stop(); show(i); }));
  show(still ? 4 : 0);
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting && !still && !timer && !root.dataset.held) timer = setInterval(() => show((at + 1) % 5), 2400);
    if (!e.isIntersecting) stop();
  }, { threshold: 0.4 }).observe(root);
  root.addEventListener("pointerdown", () => { root.dataset.held = "1"; });
}

function tabs() {
  const list = $(".tabs");
  const all = $$('[role="tab"]', list);
  const select = (tab) => {
    for (const t of all) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    }
  };
  all.forEach((t, i) => {
    t.addEventListener("click", () => select(t));
    t.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      const next = all[(i + d + all.length) % all.length];
      select(next);
      next.focus();
    });
  });
}

function copying() {
  for (const button of $$("[data-copy]")) {
    button.addEventListener("click", async () => {
      const source = button.dataset.copy === "tab" ? $(".code pre:not([hidden])") : $(button.dataset.copy);
      const clone = source.cloneNode(true);
      $$(".c", clone).forEach((c) => c.remove());
      try {
        await navigator.clipboard.writeText(clone.textContent.trim());
        button.textContent = "Copied";
      } catch {
        button.textContent = "Select it";
      }
      setTimeout(() => (button.textContent = "Copy"), 1600);
    });
  }
}

function reveal() {
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
  }, { rootMargin: "0px 0px -8% 0px" });
  $$(".rise").forEach((el) => io.observe(el));
  addEventListener("pointermove", (e) => {
    const panel = e.target.closest?.(".panel");
    if (!panel) return;
    const box = panel.getBoundingClientRect();
    panel.style.setProperty("--mx", `${e.clientX - box.left}px`);
    panel.style.setProperty("--my", `${e.clientY - box.top}px`);
  }, { passive: true });
}

silk($(".hero canvas"));
twins();
pipeline();
tabs();
copying();
reveal();
