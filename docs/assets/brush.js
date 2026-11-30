(() => {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  const forcedColors = window.matchMedia("(forced-colors: active)");
  if (!Element.prototype.animate) return;

  const sections = document.querySelectorAll(
    ".home-index > section, .project-records > .project, .detail-page, .article-body > section, .section-page > .records > .record"
  );
  const chapters = [];
  for (const section of sections) {
    const detail = section.classList.contains("detail-page");
    if (detail && !section.querySelector(":scope > .project-figure")) continue;
    const heading = section.querySelector(detail ? ".route-heading h1" : "h2, h3");
    if (heading) chapters.push({ section, heading, caption: heading.querySelector("a") ?? heading, played: false });
  }
  if (!chapters.length) return;

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  canvas.className = "brush-canvas";
  canvas.setAttribute("aria-hidden", "true");

  const brush = new Image();
  brush.src = new URL("brush-cursor.png", document.currentScript.src);
  const masthead = document.querySelector(".masthead");
  const duration = 1510;
  const clamp = (value) => Math.max(0, Math.min(1, value));
  let scene = null;
  let frame = 0;
  let scrollFrame = 0;
  let staticTimer = 0;
  let scrollY = window.scrollY;
  let queued = false;

  function resizeCanvas() {
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvas.clientWidth * scale);
    canvas.height = Math.round(canvas.clientHeight * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
  }

  function contentParts(parent, heading) {
    return [...parent.children].flatMap((child) => {
      if (child === heading || child.matches(".article-body, .back-link")) return [];
      if (child.contains(heading)) return contentParts(child, heading);
      const list = child.querySelector(":scope > .index-list");
      return list ? [...list.children, ...[...child.children].filter((item) => item !== list)] : [child];
    });
  }

  function prepareJob(kind, elements, color, delay) {
    const animations = reduce.matches || kind === "finish" ? [] : elements.map((element) => {
      const start = kind === "title" ? "inset(0 100% 0 0)"
        : kind === "image" ? "inset(6% 10% 90% 10%)" : "inset(0 0 94% 0)";
      const animation = element.animate(
        [{ clipPath: start, opacity: .18 }, { clipPath: "inset(0)", opacity: 1 }],
        { duration: 1000, fill: "both", easing: kind === "title" ? "linear" : "cubic-bezier(.22, 1, .36, 1)" }
      );
      animation.pause();
      animation.currentTime = 0;
      return animation;
    });
    return { kind, elements, animations, color, delay };
  }

  function buildJobs(chapter) {
    const elements = contentParts(chapter.section, chapter.heading);
    const figure = elements.find((element) => element.matches(".project-figure"));
    const copy = elements.filter((element) => element !== figure);
    const split = figure ? copy.length : Math.ceil(copy.length / 2);
    const rest = copy.slice(split);
    return [
      prepareJob("title", [chapter.caption], "#344999", 0),
      prepareJob("content", copy.slice(0, split), "#273957", .06),
      figure ? prepareJob("image", [figure], "#ac7938", .11)
        : rest.length ? prepareJob("content", rest, "#ac7938", .11)
          : prepareJob("finish", copy.slice(-1), "#ac7938", .11)
    ].filter((job) => job.elements.length);
  }

  function routeFor(job) {
    const bounds = job.elements.map((element) => element.getBoundingClientRect());
    const left = Math.max(13, Math.min(...bounds.map((rect) => rect.left)));
    const right = Math.min(canvas.clientWidth - 14, Math.max(...bounds.map((rect) => rect.right)));
    const top = Math.max(8, Math.min(...bounds.map((rect) => rect.top)));
    const bottom = Math.min(canvas.clientHeight - 12, Math.max(...bounds.map((rect) => rect.bottom)));
    if (right - left < 12 || bottom - top < 4) return [];

    if (job.kind === "title") {
      const baseline = Math.min(canvas.clientHeight - 12, bottom + 6);
      return [[left, baseline], [right, baseline - 1]];
    }
    if (job.kind === "image") {
      return [[right, top], [left, top], [left, bottom], [right, bottom], [right, top + 1]];
    }
    if (job.kind === "finish") {
      return [[right - 22, bottom + 4], [right - 12, bottom + 9], [right, bottom - 5]];
    }
    return [[left - 6, top], [left - 6, bottom], [left + 10, bottom]];
  }

  function pen(x, y, angle, opacity) {
    if (!brush.naturalWidth) return;
    const size = canvas.clientWidth < 600 ? 30 : 38;
    const hotspot = size * 5 / 32;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle + Math.PI * .75);
    ctx.globalAlpha = opacity;
    ctx.drawImage(brush, -hotspot, -hotspot, size, size);
    ctx.restore();
  }

  function trace(route, progress, color, fade) {
    const lengths = route.slice(1).map(([x, y], index) => Math.hypot(x - route[index][0], y - route[index][1]));
    let distance = progress * lengths.reduce((sum, length) => sum + length, 0);
    ctx.beginPath();
    ctx.moveTo(...route[0]);
    for (const [index, length] of lengths.entries()) {
      if (!length) continue;
      const [x, y] = route[index];
      const [nextX, nextY] = route[index + 1];
      const fraction = Math.min(distance / length, 1);
      const tip = [x + (nextX - x) * fraction, y + (nextY - y) * fraction];
      ctx.lineTo(...tip);
      if (distance <= length || index === lengths.length - 1) {
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.lineWidth = 2.8;
        ctx.strokeStyle = color;
        ctx.globalAlpha = fade * .9;
        ctx.stroke();
        pen(...tip, Math.atan2(nextY - y, nextX - x), fade);
        break;
      }
      distance -= length;
    }
  }

  function paint(time) {
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    const fade = Math.min(1, (1 - time) / .18);
    for (const [index, job] of scene.jobs.entries()) {
      const route = routeFor(job);
      const approach = clamp((time - job.delay) / .18);
      const progress = clamp((time - job.delay - .18) / .56);
      const reveal = job.kind === "image" ? clamp((progress - .12) / .74) : progress;

      // Each brush advances the reveal of the component it is drawing.
      for (const [part, animation] of job.animations.entries()) {
        const offset = .37 * part / Math.max(1, job.animations.length - 1);
        animation.currentTime = 1000 * clamp((reveal - offset) / (1 - offset));
      }
      if (!route.length || time < job.delay) continue;
      if (approach < 1) {
        const [x, y] = route[0];
        const offset = [[-48, -33], [-22, 56], [58, -38]][index];
        const t = (1 - approach) ** 2;
        pen(x + offset[0] * t, y + offset[1] * t, Math.atan2(-offset[1], -offset[0]), Math.min(1, approach * 3));
      } else {
        trace(route, progress, job.color, fade);
      }
    }
  }

  function draw(now) {
    const time = Math.max(0, (now - scene.start) / duration);
    if (time >= 1) {
      finishScene();
      return;
    }
    paint(time);
    frame = requestAnimationFrame(draw);
  }

  function startVisible() {
    if (forcedColors.matches) return;
    const top = masthead && getComputedStyle(masthead).position === "sticky"
      ? Math.max(20, masthead.getBoundingClientRect().bottom) : 20;
    const chapter = chapters.find((entry) => {
      if (entry.played || entry.section.contains(document.activeElement)) return false;
      const rect = entry.caption.getBoundingClientRect();
      return rect.bottom > top + 8 && rect.top <= window.innerHeight * .83;
    });
    if (!chapter) return;

    chapter.played = true;
    scene = { caption: chapter.caption, jobs: buildJobs(chapter), start: performance.now() };
    document.body.append(canvas);
    resizeCanvas();
    if (reduce.matches) {
      paint(.80);
      staticTimer = window.setTimeout(finishScene, 1000);
    } else {
      frame = requestAnimationFrame(draw);
    }
  }

  function finishScene() {
    cancelAnimationFrame(frame);
    window.clearTimeout(staticTimer);
    if (scene) {
      for (const job of scene.jobs) job.animations.forEach((animation) => animation.cancel());
    }
    scene = null;
    canvas.remove();
    if (queued) {
      queued = false;
      startVisible();
    }
  }

  function onScroll() {
    scrollFrame = 0;
    const next = window.scrollY;
    if (next === scrollY) return;
    const movingDown = next > scrollY;
    scrollY = next;

    if (!movingDown) {
      queued = false;
      for (const chapter of chapters) {
        if (chapter.played && chapter.caption.getBoundingClientRect().top > window.innerHeight + 24) {
          chapter.played = false;
        }
      }
      if (scene && reduce.matches) finishScene();
      return;
    }

    if (!scene) {
      startVisible();
    } else {
      queued = true;
      if (scene.caption.getBoundingClientRect().bottom < 16) finishScene();
      else if (reduce.matches) paint(.80);
    }
  }

  window.addEventListener("scroll", () => {
    if (!scrollFrame) scrollFrame = requestAnimationFrame(onScroll);
  }, { passive: true });

  window.addEventListener("resize", () => {
    if (!scene) return;
    resizeCanvas();
    if (reduce.matches) paint(.80);
  });

  function syncPreferences() {
    queued = false;
    finishScene();
  }
  reduce.addEventListener("change", syncPreferences);
  forcedColors.addEventListener("change", syncPreferences);
})();
