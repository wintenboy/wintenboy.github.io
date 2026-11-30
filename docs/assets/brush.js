(() => {
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const highContrast = matchMedia("(forced-colors: active)");
  const masthead = document.querySelector(".masthead");
  const artwork = [...document.querySelectorAll(".project-visual")].map((link) => ({
    link,
    image: link.querySelector("img")
  })).filter(({ image }) => image);

  if (!artwork.length) return;

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  canvas.className = "brush-canvas";
  canvas.setAttribute("aria-hidden", "true");
  artwork.forEach(({ link }) => { link.dataset.brushReady = ""; });

  const duration = 1480;
  const pens = [
    { delay: 0, direction: 1, lift: -18 },
    { delay: .09, direction: -1, lift: 18 },
    { delay: .16, direction: 1, lift: 22 }
  ];
  const clamp = (value) => Math.max(0, Math.min(1, value));
  const smooth = (value) => value * value * (3 - 2 * value);
  let scene = null;
  let frame = 0;
  let scrollTimer = 0;
  let scrollY = window.scrollY;
  let lastDown = -Infinity;

  function viewport() {
    const top = masthead && getComputedStyle(masthead).position === "sticky"
      ? masthead.getBoundingClientRect().bottom : 0;
    return { top: Math.max(0, top), bottom: window.innerHeight };
  }

  function visibility(rect, bounds) {
    return Math.min(rect.bottom, bounds.bottom) - Math.max(rect.top, bounds.top);
  }

  function chooseArtwork() {
    const bounds = viewport();
    const middle = (bounds.top + bounds.bottom) / 2;
    const available = [];
    for (const item of artwork) {
      const { link, image } = item;
      if (!link.hasAttribute("data-brush-ready") || !image.complete || !image.naturalWidth) continue;
      const rect = image.getBoundingClientRect();
      if (!rect.width || !rect.height || visibility(rect, bounds) < rect.height * .72) continue;
      available.push({ item, distance: Math.abs((rect.top + rect.bottom) / 2 - middle) });
    }
    available.sort((a, b) => a.distance - b.distance);
    return available[0]?.item;
  }

  function sourceRectangle(image, link, width, height) {
    const sourceWidth = image.naturalWidth;
    const sourceHeight = image.naturalHeight;
    if (!link.hasAttribute("data-preview")) return [0, 0, sourceWidth, sourceHeight];

    const scale = Math.max(width / sourceWidth, height / sourceHeight);
    const cropWidth = width / scale;
    const cropHeight = height / scale;
    const top = link.dataset.preview === "top" ? 0 : (sourceHeight - cropHeight) / 2;
    return [(sourceWidth - cropWidth) / 2, top, cropWidth, cropHeight];
  }

  function startVisible() {
    if (scene || reducedMotion.matches || highContrast.matches) return;
    const item = chooseArtwork();
    if (!item) return;

    const { link, image } = item;
    const width = image.clientWidth;
    const height = image.clientHeight;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    canvas.style.left = image.offsetLeft + "px";
    canvas.style.top = image.offsetTop + "px";
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    link.append(canvas);

    scene = { link, image, width, height, crop: sourceRectangle(image, link, width, height), start: performance.now() };
    frame = requestAnimationFrame(draw);
  }

  function brush(x, y, angle, alpha, width) {
    const size = width < 390 ? .9 : 1;
    const radius = 40 * size;
    const min = (x - width + 5) / radius;
    const max = (x - 5) / radius;
    const horizontal = Math.cos(angle);
    const fit = Math.max(-1, Math.min(1, Math.max(min, Math.min(max, horizontal))));
    const tilt = fit === horizontal ? angle : Math.acos(fit) * (Math.sin(angle) < 0 ? -1 : 1);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(tilt);
    ctx.scale(size, size);
    ctx.globalAlpha = alpha;

    ctx.beginPath();
    ctx.moveTo(1.5, 0);
    ctx.bezierCurveTo(-3.5, -4.5, -8, -4.15, -13, -3.3);
    ctx.lineTo(-36, -2.55);
    ctx.quadraticCurveTo(-41, 0, -36, 2.55);
    ctx.lineTo(-13, 3.3);
    ctx.bezierCurveTo(-8, 4.15, -3.5, 4.5, 1.5, 0);
    ctx.closePath();
    ctx.strokeStyle = "#fbf5e9";
    ctx.lineWidth = 2.8;
    ctx.stroke();
    ctx.fillStyle = "#182937";
    ctx.fill();

    ctx.fillStyle = "#c8a876";
    ctx.fillRect(-16, -3.4, 5.2, 6.8);
    ctx.restore();
  }

  function revealBand(index, pen, progress) {
    const { width, height, image, crop } = scene;
    if (progress <= 0) return;
    const band = height / pens.length;
    const top = index * band;
    const bottom = top + band + .6;
    const edge = width * progress;
    const forward = pen.direction === 1;
    const origin = forward ? -1 : width + 1;
    const front = forward ? edge : width - edge;
    const taper = Math.min(12, edge * .28, (width - edge) * .28) * pen.direction;
    const fade = Math.min(9, edge * .35, (width - edge) * .35) * pen.direction;

    // The stroke reveals the real image behind the moving tip. A small feather
    // at the wet edge avoids a hard rectangular wipe between brush and artwork.
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(origin, top);
    ctx.lineTo(front - taper, top);
    ctx.quadraticCurveTo(front + taper, top + band * .48, front - taper * .55, bottom);
    ctx.lineTo(origin, bottom);
    ctx.closePath();
    ctx.clip();
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, width, height);
    ctx.drawImage(image, ...crop, 0, 0, width, height);
    if (Math.abs(fade) > .2) {
      const wetEdge = ctx.createLinearGradient(front - fade, 0, front + fade, 0);
      wetEdge.addColorStop(0, "rgba(240,218,178,0)");
      wetEdge.addColorStop(.66, "rgba(240,218,178,.42)");
      wetEdge.addColorStop(1, "rgba(240,218,178,0)");
      ctx.fillStyle = wetEdge;
      ctx.fillRect(Math.min(front - fade, front + fade), top, Math.abs(fade * 2), band + 1);
    }
    ctx.restore();
  }

  function draw(now) {
    const t = clamp((now - scene.start) / duration);
    if (t === 1) {
      finish();
      return;
    }

    const { width, height } = scene;
    const clampX = (x) => Math.max(6, Math.min(width - 6, x));
    const phases = pens.map((pen) => {
      const local = t - pen.delay;
      return { pen, local, progress: smooth(clamp((local - .20) / .57)) };
    });

    ctx.clearRect(0, 0, width, height);
    phases.forEach(({ pen, progress }, index) => revealBand(index, pen, progress));
    for (const [index, { pen, local, progress }] of phases.entries()) {
      if (local <= 0) continue;
      const y = height * ((index + .5) / pens.length);
      const from = pen.direction === 1 ? 0 : width;
      const entry = smooth(clamp(local / .20));
      const exit = smooth(clamp((local - .77) / .075));
      if (exit === 1) continue;

      const tip = from + pen.direction * (width * progress + (1 - entry) * 38);
      const lift = (1 - entry) * pen.lift - exit * 12;
      const heading = pen.direction === 1 ? .12 : Math.PI - .13;
      const angle = heading + (1 - entry) * -.6 - exit * .4;
      brush(clampX(tip), y + lift - Math.sin(progress * Math.PI) * 4, angle, clamp(entry * 4) * (1 - exit), width);
    }
    frame = requestAnimationFrame(draw);
  }

  function finish() {
    if (!scene) return;
    cancelAnimationFrame(frame);
    delete scene.link.dataset.brushReady;
    canvas.remove();
    scene = null;
  }

  addEventListener("scroll", () => {
    const y = window.scrollY;
    const down = y > scrollY;
    scrollY = y;
    if (down) lastDown = performance.now();
    clearTimeout(scrollTimer);
    if (scene) {
      const rect = scene.image.getBoundingClientRect();
      if (visibility(rect, viewport()) < rect.height * .28) finish();
    }
    if (down && !scene) scrollTimer = window.setTimeout(startVisible, 100);
  }, { passive: true });

  for (const { image } of artwork) {
    image.addEventListener("load", () => {
      if (!scene && performance.now() - lastDown < 1200) {
        clearTimeout(scrollTimer);
        scrollTimer = window.setTimeout(startVisible, 100);
      }
    }, { once: true });
  }

  addEventListener("resize", () => {
    if (scene && (scene.image.clientWidth !== scene.width || scene.image.clientHeight !== scene.height)) finish();
  });
  reducedMotion.addEventListener("change", finish);
  highContrast.addEventListener("change", finish);
})();
