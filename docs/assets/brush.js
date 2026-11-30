(() => {
  const preference = window.matchMedia("(prefers-reduced-motion: reduce), (forced-colors: active)");
  if (!("IntersectionObserver" in window) || !Element.prototype.animate) return;

  const sections = document.querySelectorAll(
    ".home-index > section, .project-records > .project, .article-body > section, .section-page > .records > .record"
  );
  const tracks = new Map();
  for (const section of sections) {
    const heading = section.querySelector("h2, h3");
    if (heading) tracks.set(heading, section);
  }
  if (!tracks.size) return;

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  canvas.className = "brush-canvas";
  canvas.setAttribute("aria-hidden", "true");

  const brush = new Image();
  brush.src = new URL("brush-cursor.png", document.currentScript.src);
  const duration = 1120;
  const scenes = [];
  const reveals = new Set();
  let frame = 0;
  let scrollY = window.scrollY;
  let movingDown = false;

  window.addEventListener("scroll", () => {
    const next = window.scrollY;
    if (next !== scrollY) movingDown = next > scrollY;
    scrollY = next;
  }, { passive: true });

  function sizeCanvas() {
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvas.clientWidth * scale);
    canvas.height = Math.round(canvas.clientHeight * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
  }

  function point(curve, t) {
    const u = 1 - t;
    const [a, b, c, d] = curve;
    const value = (axis) => u ** 3 * a[axis] + 3 * u * u * t * b[axis]
      + 3 * u * t * t * c[axis] + t ** 3 * d[axis];
    return [value(0), value(1)];
  }

  function paintStroke(curve, progress, color, weight, fade) {
    if (progress <= 0) return;
    const tip = point(curve, progress);
    ctx.strokeStyle = color;
    ctx.lineCap = "round";
    ctx.globalAlpha = fade * .82;
    ctx.beginPath();
    ctx.moveTo(...curve[0]);
    // Vary the width along the trace to give the ink a tapered end.
    const segments = 12;
    for (let index = 1; index <= segments; index += 1) {
      const t = index * progress / segments;
      const location = point(curve, t);
      ctx.lineWidth = weight * (.45 + .55 * Math.sin(Math.PI * t));
      ctx.lineTo(...location);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(...location);
    }

    if (!brush.naturalWidth) return;
    const tail = point(curve, Math.max(0, progress - .025));
    ctx.save();
    ctx.globalAlpha = fade;
    ctx.translate(...tip);
    ctx.rotate(Math.atan2(tip[1] - tail[1], tip[0] - tail[0]) + Math.PI * .75);
    const size = canvas.clientWidth < 600 ? 24 : 28;
    const hotspot = size * 5 / 32;
    ctx.drawImage(brush, -hotspot, -hotspot, size, size);
    ctx.restore();
  }

  function paintScene(scene, time) {
    const heading = scene.caption.getBoundingClientRect();
    const section = scene.section.getBoundingClientRect();
    const x = Math.max(20, heading.left);
    const y = Math.min(canvas.clientHeight - 24, heading.bottom + 9);
    if (y < 30 || y > canvas.clientHeight) return;

    const span = Math.min(418, section.right - x - 12, canvas.clientWidth - x - 17);
    if (span < 40) return;
    const fade = Math.min(1, (1 - time) / .24);
    const progress = (delay, travel) => {
      const t = Math.max(0, Math.min(1, (time - delay) / travel));
      return t * t * (3 - 2 * t);
    };

    ctx.save();
    ctx.translate(x, y);
    paintStroke([[-17, 28], [10, 1], [span * .55, -5], [span, 0]], progress(0, .74), "#344999", 2.8, fade);
    paintStroke([[span * .87, 50], [span * .94, 16], [span * .63, 11], [span * .36, 11]],
      progress(.10, .64), "#a78147", 2.2, fade);
    paintStroke([[span * .34, 57], [span * .15, 35], [span * .04, 32], [4, 23]],
      progress(.21, .52), "#172238", 1.6, fade);
    ctx.restore();
  }

  function draw(now) {
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    for (let index = scenes.length - 1; index >= 0; index -= 1) {
      const scene = scenes[index];
      const time = Math.max(0, (now - scene.start) / duration);
      if (time < 1) paintScene(scene, time);
      else scenes.splice(index, 1);
    }
    frame = scenes.length ? requestAnimationFrame(draw) : 0;
    if (!frame) canvas.remove();
  }

  function contentAfterHeading(section, heading) {
    return [...section.children].flatMap((child) => {
      if (child === heading) return [];
      return child.contains(heading) ? contentAfterHeading(child, heading) : [child];
    });
  }

  function startScene(heading, section) {
    if (scenes.length >= 2 || section.contains(document.activeElement)) return;
    if (!canvas.isConnected) {
      document.body.append(canvas);
      sizeCanvas();
    }
    const caption = heading.querySelector("a") ?? heading;
    scenes.push({ caption, section, start: performance.now() });
    for (const [index, element] of contentAfterHeading(section, heading).entries()) {
      const animation = element.animate([
        { clipPath: "inset(0 0 84% 0)", opacity: .22 },
        { clipPath: "inset(-4px)", opacity: 1 }
      ], { duration: 510, delay: 145 + Math.min(160, index * 65), easing: "cubic-bezier(.22, 1, .36, 1)", fill: "backwards" });
      reveals.add(animation);
      const cleanup = () => reveals.delete(animation);
      animation.finished.then(cleanup, cleanup);
    }
    if (!frame) frame = requestAnimationFrame(draw);
  }

  const observer = new IntersectionObserver((entries) => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting || !movingDown || preference.matches) continue;
      const section = tracks.get(target);
      if (!section) continue;
      observer.unobserve(target);
      tracks.delete(target);
      startScene(target, section);
    }
  }, { rootMargin: "0px 0px -12% 0px", threshold: .15 });
  tracks.forEach((_, heading) => observer.observe(heading));

  window.addEventListener("resize", () => {
    if (canvas.isConnected) sizeCanvas();
  });
  preference.addEventListener("change", () => {
    if (!preference.matches) return;
    cancelAnimationFrame(frame);
    frame = 0;
    scenes.length = 0;
    reveals.forEach((animation) => animation.cancel());
    canvas.remove();
  });
})();
