(() => {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  const forcedColors = window.matchMedia("(forced-colors: active)");
  const masthead = document.querySelector(".masthead");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  canvas.className = "brush-canvas";
  canvas.setAttribute("aria-hidden", "true");

  const ink = "#394b83";
  const brass = "#946a36";
  const duration = 1330;
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const lerp = (a, b, t) => a + (b - a) * t;

  const sections = document.querySelectorAll(
    ".home-index > section, .project-records > .project, .detail-page, .article-body > section, .section-page > .records > .record"
  );

  function createJob(kind, elements, color) {
    return { kind, elements, color, drawn: false };
  }

  function copyParts(section, heading) {
    return [...section.children].flatMap((child) => {
      if (child === heading || child.matches(".article-body, .back-link, .project-figure")) return [];
      if (child.contains(heading)) return copyParts(child, heading);
      const list = child.querySelector(":scope > .index-list");
      return list ? [...list.children] : [child];
    });
  }

  const chapters = [...sections].flatMap((section) => {
    const detail = section.classList.contains("detail-page");
    const figure = section.querySelector(":scope > .project-figure .project-visual");
    if (detail && !figure) return [];
    const heading = section.querySelector(detail ? ".route-heading h1" : "h2, h3");
    if (!heading) return [];
    const copy = copyParts(section, heading);
    const body = copy.filter((element) => !element.matches(".metadata"));
    const text = body.length ? body : copy;
    const split = figure ? text.length : Math.ceil(text.length / 2);
    const jobs = [
      createJob("title", [heading], ink),
      createJob("body", text.slice(0, split), "#4d626b"),
      figure ? createJob("image", [figure], brass) : createJob("body", text.slice(split), brass)
    ].filter((job) => job.elements.length);
    return [jobs];
  });

  if (!chapters.length) return;

  let scene = null;
  let frame = 0;
  let scrollFrame = 0;
  let previousY = window.scrollY;
  let queued = false;
  let width = 0;
  let height = 0;

  function viewportTop() {
    if (masthead && getComputedStyle(masthead).position === "sticky") {
      return Math.max(0, masthead.getBoundingClientRect().bottom + 3);
    }
    return 0;
  }

  function resizeCanvas() {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
  }

  function onScreen(rect, top, bottom, minimum) {
    return rect.width > 0 && rect.height > 0 &&
      Math.min(rect.bottom, bottom) - Math.max(rect.top, top) >= Math.min(minimum, rect.height * .6);
  }

  function outline(job, top, bottom) {
    const boxes = job.elements.map((el) => el.getBoundingClientRect()).filter((rect) => onScreen(rect, top, bottom, 16));
    if (!boxes.length) return null;

    if (job.kind === "title") {
      const label = job.elements[0].querySelector("a") ?? job.elements[0];
      const range = document.createRange();
      range.selectNodeContents(label);
      const lines = [...range.getClientRects()].filter((rect) => rect.width > 4 && rect.height > 4);
      const last = lines.at(-1) ?? boxes[0];
      const row = lines.filter((rect) => Math.abs(rect.bottom - last.bottom) < 6);
      const left = Math.min(last.left, ...row.map((rect) => rect.left));
      const right = Math.max(last.right, ...row.map((rect) => rect.right));
      const y = last.bottom + 3;
      return { path: [[left, y], [lerp(left, right, .62), y - 1], [right + 6, y - 3]] };
    }

    const left = Math.min(...boxes.map((rect) => rect.left));
    const right = Math.max(...boxes.map((rect) => rect.right));
    const start = Math.min(...boxes.map((rect) => rect.top));
    const end = Math.max(...boxes.map((rect) => rect.bottom));

    if (job.kind === "image") {
      // Keep the geometry fixed during a stroke, even if an edge is offscreen.
      // Start at the edge that is already visible if the top has passed the masthead.
      const fromTop = start >= top + 8;
      const edge = fromTop ? start : end;
      const direction = fromTop ? 1 : -1;
      return {
        image: boxes[0],
        path: [[left, edge + direction * 16], [left + 8, edge], [right - 8, edge],
          [right, edge + direction * 16]]
      };
    }

    const x = Math.max(6, left - 8);
    return { path: [[x + 7, start + 2], [x, start + 4], [x, end - 3], [x + 11, end - 3]] };
  }

  function prepareStroke(path, color, delay, image) {
    const segments = path.slice(1).map(([x, y], i) => Math.hypot(x - path[i][0], y - path[i][1]));
    return { path, segments, length: segments.reduce((sum, n) => sum + n, 0), color, delay, image };
  }

  function addFigureStrokes(strokes, image, top) {
    const [x, y, right, end] = [image.left, image.top, image.right, image.bottom];
    const mid = (x + right) / 2;
    const sideStart = Math.min(end - 10, Math.max(y + 12, top + 12));
    strokes.push(
      prepareStroke([[x, sideStart], [x, end - 8], [x + 8, end], [mid, end]], ink, .09),
      prepareStroke([[right, sideStart], [right, end - 8], [right - 8, end], [mid, end]], "#4d626b", .15)
    );
  }

  function startVisible() {
    if (forcedColors.matches || reduce.matches) return;
    const top = viewportTop();
    const bottom = window.innerHeight - 26;
    for (const chapter of chapters) {
      const ready = chapter.filter((job) => !job.drawn && job.elements.some((el) => {
        const rect = el.getBoundingClientRect();
        return onScreen(rect, top + 5, bottom, job.kind === "image" ? 84 : 22);
      }));
      if (!ready.length) continue;

      const strokes = [];
      for (const job of ready) {
        const shape = outline(job, top, bottom);
        if (!shape) continue;
        strokes.push(prepareStroke(shape.path, job.color, strokes.length * .085, shape.image));
        job.drawn = true;
      }
      if (!strokes.length) continue;

      // In a narrow view the figure can arrive after the heading and copy.
      // The two side strokes meet at its foot while the third brush draws the top.
      if (strokes.length === 1 && strokes[0].image) addFigureStrokes(strokes, strokes[0].image, top);

      document.body.append(canvas);
      resizeCanvas();
      scene = { start: performance.now(), originX: window.scrollX, originY: window.scrollY, strokes };
      frame = requestAnimationFrame(draw);
      return;
    }
  }

  function drawPen(x, y, angle, alpha) {
    const size = width < 600 ? .86 : 1;
    const handle = 44 * size;
    const cosine = Math.cos(angle);
    const fit = Math.max((x - width + 5) / handle, Math.min((x - 5) / handle, cosine));
    const tilt = fit === cosine ? angle : Math.acos(Math.max(-1, Math.min(1, fit))) * (Math.sin(angle) < 0 ? -1 : 1);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(tilt);
    ctx.scale(size, size);
    ctx.globalAlpha = alpha;

    ctx.fillStyle = "#242c39";
    ctx.beginPath();
    ctx.moveTo(1, 0);
    ctx.quadraticCurveTo(-6, -4, -13, -3);
    ctx.lineTo(-39, -2.2);
    ctx.quadraticCurveTo(-44, 0, -39, 2.2);
    ctx.lineTo(-13, 3);
    ctx.quadraticCurveTo(-6, 4, 1, 0);
    ctx.fill();

    ctx.fillStyle = "#c3a273";
    ctx.fillRect(-16, -3.3, 5, 6.6);
    ctx.strokeStyle = "#7e8996";
    ctx.lineWidth = .85;
    ctx.beginPath();
    ctx.moveTo(-37, -1.05);
    ctx.lineTo(-19, -1.65);
    ctx.stroke();
    ctx.restore();
  }

  function plot(stroke, progress, alpha) {
    const { path, segments, length, color } = stroke;
    let remaining = progress * length;
    ctx.beginPath();
    ctx.moveTo(...path[0]);
    for (const [i, distance] of segments.entries()) {
      if (!distance) continue;
      const [x, y] = path[i];
      const [nextX, nextY] = path[i + 1];
      const t = Math.min(remaining / distance, 1);
      const tip = [lerp(x, nextX, t), lerp(y, nextY, t)];
      ctx.lineTo(...tip);
      if (remaining <= distance || i === segments.length - 1) {
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.lineWidth = 1.65;
        ctx.strokeStyle = color;
        ctx.globalAlpha = .82 * alpha;
        ctx.stroke();
        return [...tip, Math.atan2(nextY - y, nextX - x)];
      }
      remaining -= distance;
    }
    return [...path.at(-1), 0];
  }

  function sweep(rect, progress, alpha) {
    const x = lerp(rect.left - 70, rect.right + 70, progress);
    const wash = ctx.createLinearGradient(x - 65, 0, x + 65, 0);
    wash.addColorStop(0, "rgba(235,211,165,0)");
    wash.addColorStop(.55, "rgba(235,211,165,.24)");
    wash.addColorStop(1, "rgba(235,211,165,0)");
    ctx.globalAlpha = alpha;
    ctx.fillStyle = wash;
    ctx.fillRect(rect.left + 2, rect.top + 2, rect.width - 4, rect.height - 4);
  }

  function paint(stroke, index, t) {
    const local = t - stroke.delay;
    if (local < 0) return;

    const entry = clamp(local / .2);
    if (entry < 1) {
      const [x, y] = stroke.path[0];
      const [offsetX, offsetY] = [[-29, -28], [-18, 39], [42, -21]][index];
      const approachX = Math.max(7 - x, Math.min(width - x - 7, offsetX));
      const tail = (1 - entry) ** 2;
      const wave = Math.sin(entry * Math.PI) * 7;
      drawPen(x + approachX * tail, y + offsetY * tail + wave, Math.atan2(-offsetY, -approachX), clamp(entry * 3));
      return;
    }

    const progress = clamp((local - .2) / .52);
    const finish = clamp((local - .72) / .13);
    const alpha = 1 - clamp((t - .82) / .18);
    if (stroke.image) sweep(stroke.image, progress, alpha);
    const [x, y, angle] = plot(stroke, progress, alpha);
    if (finish < 1) drawPen(x + 12 * finish, y - 16 * finish, angle, 1 - finish);
  }

  function draw(now) {
    const t = (now - scene.start) / duration;
    if (t >= 1) {
      finishScene();
      return;
    }
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    const top = viewportTop();
    ctx.beginPath();
    ctx.rect(0, top, width, height - top);
    ctx.clip();
    ctx.translate(scene.originX - window.scrollX, scene.originY - window.scrollY);
    scene.strokes.forEach((stroke, index) => paint(stroke, index, t));
    ctx.restore();

    frame = requestAnimationFrame(draw);
  }

  function finishScene() {
    cancelAnimationFrame(frame);
    scene = null;
    canvas.remove();
    if (queued) {
      queued = false;
      startVisible();
    }
  }

  function onScroll() {
    scrollFrame = 0;
    const y = window.scrollY;
    if (y === previousY) return;
    const down = y > previousY;
    previousY = y;
    if (!down) {
      queued = false;
      for (const chapter of chapters) {
        for (const job of chapter) {
          if (job.drawn && (y <= 4 || job.elements.every((el) => el.getBoundingClientRect().top > window.innerHeight + 32))) {
            job.drawn = false;
          }
        }
      }
      return;
    }
    if (!scene) {
      startVisible();
      return;
    }
    const delta = y - scene.originY;
    if (delta < 85) return;
    queued = true;
    if (delta > window.innerHeight * .39) finishScene();
  }

  window.addEventListener("scroll", () => {
    if (!scrollFrame) scrollFrame = requestAnimationFrame(onScroll);
  }, { passive: true });

  function resetScene() {
    queued = false;
    finishScene();
  }
  window.addEventListener("resize", () => {
    if (!scene) return;
    if (canvas.clientWidth === width) resizeCanvas();
    else resetScene();
  });
  reduce.addEventListener("change", resetScene);
  forcedColors.addEventListener("change", resetScene);
})();
