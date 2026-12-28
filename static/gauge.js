/* Power speedometer. One canvas: dial, needle, and two effects driven by how
   far round the dial the needle sits — sparks from SPARK_AT, flames from
   FIRE_AT, both growing toward full scale. Past full scale it melts down: the
   needle rattles on its stop, the glass cracks further the larger the excess,
   and the flames burn blue. The dial is dark in either colour
   scheme, because glow does not show on white.

   It animates only while something moves and the canvas is on screen. With
   prefers-reduced-motion it draws one still frame per update, no effects. */
(function () {
  const W = 300, H = 236, CX = 150, CY = 138, R = 108;
  const A0 = Math.PI * 5 / 6, SWEEP = Math.PI * 4 / 3;       // 240 degrees
  const SPARK_AT = 0.4, FIRE_AT = 0.7, FRAME_MS = 33;
  const CALM_AT = 0.983;                  // meltdown ends here, not at 1: no flicker at the limit
  const FULL_CRACK = 1 / 6;               // excess, as a share of full scale, that cracks it all
  const MAX_BOLTS_PER_S = 2.5;                               // under 3 flashes/s

  const cv = document.getElementById("power-gauge");
  if (!cv) return;
  const g = cv.getContext("2d");
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let frac = 0, shown = 0, watts = null, max = 1000;
  let flames = [], bolts = [], raf = 0, last = 0, onScreen = true;
  let over = false, crack = 0, cracks = null;

  const clamp = (x) => Math.max(0, Math.min(1, x));
  const ang = (f) => A0 + SWEEP * f;
  const at = (a, r) => [CX + Math.cos(a) * r, CY + Math.sin(a) * r];
  const rand = (a, b) => a + Math.random() * (b - a);
  const heat = (f) => `hsl(${Math.round(135 - 135 * clamp(f))} 85% 55%)`;
  const fmt = (w) => w >= 1000 ? (w / 1000).toFixed(2) + " kW" : Math.round(w) + " W";

  // One soft blob per colour, stamped many times: far cheaper than a gradient
  // per particle per frame.
  const blob = (rgb) => {
    const c = document.createElement("canvas"); c.width = c.height = 64;
    const x = c.getContext("2d"), gr = x.createRadialGradient(32, 32, 0, 32, 32, 32);
    gr.addColorStop(0, `rgba(${rgb},.55)`); gr.addColorStop(1, `rgba(${rgb},0)`);
    x.fillStyle = gr; x.fillRect(0, 0, 64, 64); return c;
  };
  const HOT = blob("255,205,90"), MID = blob("255,115,25"), LOW = blob("190,30,15");
  const HOT2 = blob("225,242,255"), MID2 = blob("60,150,255"), LOW2 = blob("70,50,225");

  function stepFire(dt) {
    const k = still.matches ? 0 : clamp((shown - FIRE_AT) / (1 - FIRE_AT));
    if (shown >= FIRE_AT && k >= 0 && !still.matches) {
      const n = dt * (150 + 170 * k);
      for (let i = Math.floor(n + Math.random()); i > 0; i--)
      {
        // Two drifting waves make some spots burn taller, which reads as tongues.
        const x = rand(4, W - 4), blue = over && crack > 0, s = last / 1000;
        const tall = .55 + .45 * Math.sin(x * .085 + s * 2.1) * Math.sin(x * .031 - s * 1.3);
        flames.push({ x, blue, y: H + 10, vx: rand(-5, 5), age: 0, vy: (75 + 95 * k) * (.55 + tall),
                      life: rand(.45, .95), r: rand(8, 15) });
      }
    }
    flames.forEach(p => { p.age += dt; p.y -= p.vy * dt;
                          p.x += (p.vx + Math.sin(p.age * 9 + p.r) * 14) * dt; });
    flames = flames.filter(p => p.age < p.life);
  }

  function drawFire() {
    g.globalCompositeOperation = "lighter";
    flames.forEach(p => {
      const t = p.age / p.life, r = p.r * (1.2 - t * .95);
      g.globalAlpha = .75 * (1 - t);
      g.drawImage(p.blue ? (t < .16 ? HOT2 : t < .6 ? MID2 : LOW2) : t < .16 ? HOT : t < .6 ? MID : LOW, p.x - r, p.y - r * 2.3, r * 2, r * 4.6);
    });
    g.globalAlpha = 1; g.globalCompositeOperation = "source-over";
  }

  /** How far the glass should be broken for the present reading, 0 to 1. */
  const crackGoal = () => !over ? 0 : .15 + .85 * clamp((watts / max - 1) / FULL_CRACK);

  /** Fracture lines from the point where the needle hits its stop. Each is a
      polyline plus how far from the impact it begins, so one growing distance
      draws the whole web outward. Made afresh for every meltdown. */
  function shatter() {
    const out = [], hit = at(ang(1), R - 20), home = Math.atan2(CY - 40 - hit[1], CX - hit[0]);
    const line = (x, y, dir, len, from, depth) => {
      const pts = [[x, y]];
      for (let d = 0; d < len; d += 13) {
        dir += rand(-.3, .3); x += Math.cos(dir) * 13; y += Math.sin(dir) * 13; pts.push([x, y]);
        if (depth && Math.random() < .2)
          line(x, y, dir + rand(.5, 1.1) * (Math.random() < .5 ? -1 : 1), len * rand(.2, .45), from + d + 13, depth - 1);
      }
      out.push({ pts, from, thin: depth < 2 });
    };
    for (let i = 0; i < 8; i++) line(...hit, home + (i - 3.5) * .33 + rand(-.1, .1), rand(140, 250), 0, 2);
    for (let i = 0; i < 6; i++) line(...hit, rand(0, 7), rand(12, 26), 0, 1);     // the chip itself
    return out;
  }

  function stepCrack(dt) {
    // The glass only gives once the needle has arrived.
    const goal = over && shown < .97 && !still.matches ? 0 : crackGoal();
    if (goal > 0 && !cracks) cracks = shatter();
    crack = still.matches ? goal : crack + (goal - crack) * Math.min(1, dt * 2.2);
    if (goal === 0 && crack < .01) { crack = 0; cracks = null; }
  }

  function drawCracks() {
    if (!cracks || !crack) return;
    const reach = crack * 250;
    g.save(); g.lineJoin = "round";
    // A dark edge beside a light one is what makes a line read as broken glass.
    [["rgba(0,0,0,.75)", 1.2, 1], ["rgba(225,238,250,.85)", 0, 0]].forEach(([color, off, extra]) => {
      g.strokeStyle = color;
      cracks.forEach(c => {
        const n = Math.floor((reach - c.from) / 13);
        if (n < 1) return;
        g.lineWidth = (c.thin ? .7 : 1.3) + extra;
        g.beginPath();
        c.pts.slice(0, n + 1).forEach(([x, y], i) => i ? g.lineTo(x + off, y + off) : g.moveTo(x + off, y + off));
        g.stroke();
      });
    });
    g.restore();
  }

  /** Needle position; in a meltdown it bounces back off its stop. */
  function needle() {
    if (!over || still.matches || shown < .97) return ang(shown);
    const t = last / 1000, shake = Math.abs(Math.sin(t * 31) * .6 + Math.sin(t * 47 + 1) * .4);
    return ang(1) + .03 - shake * (.05 + .06 * crack);
  }

  /** Midpoint displacement: split each segment, push the middle sideways. */
  function jagged(a, b, spread) {
    let pts = [a, b];
    for (let s = spread; s > 1.5; s /= 2) {
      const out = [pts[0]];
      for (let i = 1; i < pts.length; i++) {
        const [p, q] = [pts[i - 1], pts[i]], len = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1;
        const o = rand(-s, s);
        out.push([(p[0] + q[0]) / 2 - (q[1] - p[1]) / len * o,
                  (p[1] + q[1]) / 2 + (q[0] - p[0]) / len * o], q);
      }
      pts = out;
    }
    return pts;
  }

  function stepBolts(dt) {
    bolts.forEach(b => b.age += dt);
    bolts = bolts.filter(b => b.age < b.life);
    if (still.matches || shown < SPARK_AT) return;
    const k = clamp((shown - SPARK_AT) / (1 - SPARK_AT));
    if (bolts.length || Math.random() > dt * (.5 + (MAX_BOLTS_PER_S - .5) * k)) return;
    const main = jagged(at(ang(shown), R - 26), at(ang(Math.random()), R - 4), 16 + 14 * k);
    const paths = [main];
    for (let i = 0; i < Math.round(3 * k); i++) {
      const p = main[Math.floor(rand(.2, .8) * main.length)];
      paths.push(jagged(p, [p[0] + rand(-38, 38), p[1] + rand(-32, 32)], 8));
    }
    bolts.push({ paths, age: 0, life: .22, w: 1 + 1.4 * k });
  }

  function drawBolts() {
    g.save(); g.lineJoin = "round"; g.shadowColor = "#6fb7ff"; g.shadowBlur = 12;
    bolts.forEach(b => {
      g.globalAlpha = 1 - b.age / b.life;
      b.paths.forEach((pts, i) => {
        g.beginPath(); pts.forEach((p, j) => j ? g.lineTo(...p) : g.moveTo(...p));
        g.strokeStyle = i ? "#9fd0ff" : "#eaf5ff"; g.lineWidth = i ? b.w * .6 : b.w; g.stroke();
      });
    });
    g.restore();
  }

  function text(s, x, y, size, color, weight = 400) {
    g.font = `${weight} ${size}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    g.fillStyle = color; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(s, x, y);
  }

  function render() {
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    g.setTransform(cv.width / W, 0, 0, cv.height / H, 0, 0);
    g.fillStyle = "#0b0f15"; g.fillRect(0, 0, W, H);
    drawFire();

    g.lineCap = "butt"; g.lineWidth = 11;
    g.strokeStyle = "rgba(120,135,155,.22)";
    g.beginPath(); g.arc(CX, CY, R, A0, A0 + SWEEP); g.stroke();
    for (let i = 0, n = 60; i < n && i / n < shown; i++) {
      g.strokeStyle = heat(i / n);
      g.beginPath(); g.arc(CX, CY, R, ang(i / n), ang(Math.min(shown, (i + 1) / n)) + .004); g.stroke();
    }
    for (let i = 0; i <= 30; i++) {
      const a = ang(i / 30), big = i % 5 === 0;
      g.strokeStyle = big ? "#c9d3df" : "#5b6675"; g.lineWidth = big ? 2 : 1;
      g.beginPath(); g.moveTo(...at(a, R - 9)); g.lineTo(...at(a, R - (big ? 18 : 14))); g.stroke();
      if (big) { const [x, y] = at(a, R - 31);
        text(max >= 1000 ? (max * i / 30000).toFixed(1) : String(Math.round(max * i / 30)), x, y, 10, "#9aa6b5"); }
    }

    if (watts != null) {
      const a = needle(), c = heat(shown);
      g.save(); g.shadowColor = c; g.shadowBlur = 10; g.fillStyle = c;
      g.beginPath(); g.moveTo(...at(a, R - 22)); g.lineTo(...at(a + Math.PI / 2, 4.5));
      g.lineTo(...at(a + Math.PI, 15)); g.lineTo(...at(a - Math.PI / 2, 4.5)); g.closePath(); g.fill();
      g.restore();
    }
    g.fillStyle = "#d5dde7"; g.beginPath(); g.arc(CX, CY, 7, 0, 7); g.fill();
    g.fillStyle = "#0b0f15"; g.beginPath(); g.arc(CX, CY, 3, 0, 7); g.fill();
    drawCracks();
    drawBolts();
    // A dark plate keeps the reading legible in front of the flames.
    const excess = watts != null && watts > max ? watts - max : 0;
    g.save(); g.fillStyle = "rgba(8,11,16,.78)";
    g.beginPath(); g.roundRect(CX - 60, CY + 35, 120, watts == null || excess ? 50 : 34, 8); g.fill();
    if (over) { g.shadowColor = "#ff2a1a"; g.shadowBlur = 14; }
    text(watts == null ? "—" : fmt(watts), CX, CY + 52, 25, over ? "#ff6a5c" : "#fff", 700);
    if (watts == null) text("no reading", CX, CY + 74, 11, "#d0d8e2");
    else if (excess) text("+" + fmt(excess), CX, CY + 74, 12, "#ffb3aa", 700);
    g.restore();
  }

  const moving = () => Math.abs(frac - shown) > .001 || flames.length || bolts.length
                       || shown >= SPARK_AT || crack > 0;

  function frame(t) {
    raf = 0;
    if (!onScreen || document.hidden) return;
    if (t - last < FRAME_MS - 3) { raf = requestAnimationFrame(frame); return; }
    const dt = Math.min(.1, (t - last) / 1000); last = t;
    shown += (frac - shown) * Math.min(1, dt * 3.5);
    if (Math.abs(frac - shown) < .001) shown = frac;
    stepCrack(dt); stepFire(dt); stepBolts(dt); render();
    if (moving()) raf = requestAnimationFrame(frame);
  }

  function wake() {
    if (still.matches) { shown = frac; flames = []; bolts = []; stepCrack(0); render(); return; }
    if (!raf && onScreen && !document.hidden) raf = requestAnimationFrame(frame);
  }

  new IntersectionObserver(es => { onScreen = es[es.length - 1].isIntersecting; if (onScreen) wake(); })
    .observe(cv);
  document.addEventListener("visibilitychange", wake);
  still.addEventListener("change", wake);

  window.PowerGauge = {
    set(w, full) {
      watts = w; max = full || max; frac = w == null ? 0 : clamp(w / max);
      over = w != null && w > max * (over ? CALM_AT : 1);
      cv.setAttribute("aria-label", w == null ? "Power gauge: no reading"
        : `Power gauge: ${fmt(w)}, ${Math.round(frac * 100)}% of ${fmt(max)}`
          + (w > max ? `, over by ${fmt(w - max)}` : ""));
      wake();
    },
  };
  render();
})();
