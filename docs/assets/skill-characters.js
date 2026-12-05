const SPRITES = new Map([
  ["Codex", [0, "#8776e5"]],
  ["Claude", [1, "#dc8167"]],
  ["Figma", [2, "#aa79da"]],
  ["Flower", [3, "#8eaa72"]],
  ["PyTorch", [4, "#e97150"]],
  ["Linux", [5, "#d8a759"]],
  ["Docker", [6, "#429ac8"]],
  ["Jenkins", [7, "#cf6e73"]],
]);
const FRAME_COUNT = 4;
const EDGE = 6;
const KEYS = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};
const POP = [
  {opacity: 0, transform: "translateY(8px) scale(.35)"},
  {opacity: 1, transform: "translateY(-13px) scale(1.14, .92)", offset: .52},
  {opacity: 1, transform: "translateY(0) scale(1)"},
];
const HOP = [
  {transform: "scale(1.09, .85)"},
  {transform: "translateY(-15px) scale(.94, 1.09)", offset: .43},
  {transform: "scale(1.05, .94)", offset: .84},
  {transform: "scale(1)"},
];

function clamp(value, low, high) {
  return Math.min(Math.max(value, low), Math.max(low, high));
}

function mount(card, toggle, field) {
  const skills = [...card.querySelectorAll(".skill-chip")].map(chip => {
    const name = chip.querySelector(".skill-chip__name")?.textContent.trim();
    return {name, tile: chip.querySelector(".skill-chip__tile"), sprite: SPRITES.get(name)};
  }).filter(skill => skill.tile && skill.sprite);
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const controller = new AbortController();
  const options = {signal: controller.signal};
  let characters = [];
  let characterEvents;
  let bounds;
  let toggleBounds;
  let size;
  let loop = 0;
  let previousTime = 0;

  function limitX(x) {
    return clamp(x, EDGE, bounds.width - size - EDGE);
  }

  function limitY(y) {
    return clamp(y, EDGE, bounds.height - size - EDGE);
  }

  function overlapsToggle(x, y) {
    const left = bounds.left + x;
    const top = bounds.top + y;
    return left + size > toggleBounds.left && left < toggleBounds.right
      && top + size > toggleBounds.top && top < toggleBounds.bottom;
  }

  function clearOfToggle(x, y) {
    if (!overlapsToggle(x, y)) return [x, y];
    const gap = 3;
    const edges = [
      [limitX(toggleBounds.left - bounds.left - size - gap), y],
      [limitX(toggleBounds.right - bounds.left + gap), y],
      [x, limitY(toggleBounds.top - bounds.top - size - gap)],
      [x, limitY(toggleBounds.bottom - bounds.top + gap)],
    ];
    const freeEdges = edges.filter(([left, top]) => !overlapsToggle(left, top));
    freeEdges.sort(([ax, ay], [bx, by]) => Math.hypot(ax - x, ay - y) - Math.hypot(bx - x, by - y));
    return freeEdges[0] || [x, y];
  }

  function measureToggle() {
    if (field.hidden) return;
    toggleBounds = toggle.getBoundingClientRect();
    for (const npc of characters) {
      if (!npc.drag && overlapsToggle(npc.x, npc.y)) place(npc, npc.x, npc.y);
    }
  }

  function place(npc, x, y) {
    const point = [limitX(x), limitY(y)];
    [npc.x, npc.y] = npc.drag ? point : clearOfToggle(...point);
    npc.button.style.transform = "translate3d(" + npc.x + "px, " + npc.y + "px, 0)";
    npc.button.classList.toggle("label-above", npc.y + size + 13 > bounds.height);
  }

  function pose(npc, frame) {
    if (frame === npc.frame) return;
    npc.frame = frame;
    npc.sprite.style.setProperty("--sprite-y", (frame * 100 / (FRAME_COUNT - 1)) + "%");
  }

  function chooseDestination(npc) {
    const minTrip = Math.min(180, Math.min(bounds.width, bounds.height) * .27);
    let bestDistance = -1;
    for (let attempt = 0; attempt < 5; attempt++) {
      const [x, y] = clearOfToggle(
        limitX(Math.random() * (bounds.width - size)),
        limitY(Math.random() * (bounds.height - size)),
      );
      const distance = Math.hypot(x - npc.x, y - npc.y);
      if (distance > bestDistance) {
        npc.targetX = x;
        npc.targetY = y;
        bestDistance = distance;
      }
      if (distance >= minTrip) break;
    }
  }

  function walkDirection(npc, dx, dy, distance) {
    let x = dx / distance;
    let y = dy / distance;
    const spacing = size * 1.2;
    for (const other of characters) {
      const gapX = npc.x - other.x;
      const gapY = npc.y - other.y;
      const gap = Math.hypot(gapX, gapY);
      if (gap > 0 && gap < spacing) {
        const weight = (1 - gap / spacing) * 1.2 / gap;
        x += gapX * weight;
        y += gapY * weight;
      }
    }
    const length = Math.hypot(x, y) || 1;
    return [x / length, y / length];
  }

  function sizeField() {
    if (field.hidden) return;
    bounds = field.getBoundingClientRect();
    size = Number.parseFloat(getComputedStyle(field).getPropertyValue("--skill-character-size"));
    measureToggle();
    for (const npc of characters) {
      place(npc, npc.x, npc.y);
      [npc.targetX, npc.targetY] = clearOfToggle(limitX(npc.targetX), limitY(npc.targetY));
    }
  }

  function tick(now) {
    const elapsed = Math.min(.08, (now - (previousTime || now)) / 1000);
    const reduced = motion.matches;
    previousTime = now;
    for (const npc of characters) {
      const keyboardFocus = document.activeElement === npc.button && npc.button.matches(":focus-visible");
      if (npc.drag || keyboardFocus || now < npc.waitUntil) continue;
      const dx = npc.targetX - npc.x;
      const dy = npc.targetY - npc.y;
      const distance = Math.hypot(dx, dy);
      if (distance < 3) {
        chooseDestination(npc);
        npc.waitUntil = now + 150 + Math.random() * 300;
        pose(npc, 0);
        continue;
      }

      const launching = !reduced && now < npc.launchUntil;
      const speed = launching ? 325 : npc.speed * (reduced ? .72 : 1);
      const stride = Math.min(distance, elapsed * speed);
      const [directionX, directionY] = launching ? [dx / distance, dy / distance]
        : walkDirection(npc, dx, dy, distance);
      const nextX = limitX(npc.x + directionX * stride);
      const nextY = limitY(npc.y + directionY * stride);
      if (overlapsToggle(nextX, nextY) || (stride > .1 && Math.hypot(nextX - npc.x, nextY - npc.y) < .08)) {
        chooseDestination(npc);
        continue;
      }
      if (Math.abs(directionX) > .06) npc.button.classList.toggle("faces-left", directionX < 0);
      place(npc, nextX, nextY);
      if (!reduced) pose(npc, 1 + (Math.floor(now / 120 + npc.phase) % 2));
    }
    loop = requestAnimationFrame(tick);
  }

  function updateMotion() {
    if (!motion.matches) return;
    for (const npc of characters) {
      npc.animation?.cancel();
      if (!npc.button.classList.contains("is-reacting")) pose(npc, 0);
    }
  }

  function animate(npc, frames, timing) {
    npc.animation?.cancel();
    if (!motion.matches) npc.animation = npc.art.animate(frames, timing);
  }

  function react(npc) {
    clearTimeout(npc.reaction);
    npc.waitUntil = performance.now() + 560;
    npc.button.classList.add("is-reacting");
    pose(npc, 3);
    animate(npc, HOP, {duration: 440, easing: "ease-out"});
    npc.reaction = setTimeout(() => {
      npc.button.classList.remove("is-reacting");
      pose(npc, 0);
    }, 510);
  }

  function bindCharacter(npc) {
    const {button} = npc;
    const options = {signal: characterEvents.signal};
    button.addEventListener("pointerenter", event => {
      if (event.pointerType === "mouse") {
        npc.waitUntil = Math.max(npc.waitUntil, performance.now() + 260);
        if (!npc.button.classList.contains("is-reacting")) pose(npc, 0);
      }
    }, options);

    button.addEventListener("pointerdown", event => {
      if (!event.isPrimary || event.button !== 0 || npc.drag) return;
      event.stopPropagation();
      npc.drag = {
        id: event.pointerId,
        x: event.clientX,
        y: event.clientY,
        originX: npc.x,
        originY: npc.y,
        moved: false,
      };
      button.setPointerCapture(event.pointerId);
    }, options);

    button.addEventListener("pointermove", event => {
      const drag = npc.drag;
      if (!drag || drag.id !== event.pointerId) return;
      const dx = event.clientX - drag.x;
      const dy = event.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 5) return;
      if (!drag.moved) {
        drag.moved = true;
        button.classList.add("is-dragging");
        npc.animation?.cancel();
        clearTimeout(npc.reaction);
        button.classList.remove("is-reacting");
        pose(npc, 0);
      }
      event.stopPropagation();
      place(npc, drag.originX + dx, drag.originY + dy);
    }, options);

    function release(event) {
      const drag = npc.drag;
      if (!drag || drag.id !== event.pointerId) return;
      npc.drag = null;
      button.classList.remove("is-dragging");
      const tap = event.type === "pointerup" && !drag.moved
        && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5;
      if (tap) {
        react(npc);
        return;
      }
      place(npc, npc.x, npc.y);
      npc.waitUntil = performance.now() + 200;
      chooseDestination(npc);
    }
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      button.addEventListener(type, release, options);
    }

    button.addEventListener("click", event => {
      event.stopPropagation();
      if (event.detail === 0) react(npc);
    }, options);

    button.addEventListener("keydown", event => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        hide();
        toggle.focus({preventScroll: true});
        return;
      }
      const direction = KEYS[event.key];
      if (!direction) return;
      event.preventDefault();
      event.stopPropagation();
      place(npc, npc.x + direction[0] * 14, npc.y + direction[1] * 14);
      chooseDestination(npc);
    }, options);
  }

  function show() {
    if (!skills.length) return;
    characterEvents = new AbortController();
    field.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    toggle.title = "Recall skill characters";
    sizeField();

    const hub = card.getBoundingClientRect();
    const radiusX = Math.min(145, Math.max(0, (bounds.width - size) / 2 - EDGE));
    const radiusY = Math.min(112, Math.max(0, (bounds.height - size) / 2 - EDGE));
    const centerX = clamp(hub.left + (hub.width - size) / 2 - bounds.left,
      EDGE + radiusX, bounds.width - size - EDGE - radiusX);
    const centerY = clamp(hub.top + (hub.height - size) / 2 - bounds.top,
      EDGE + radiusY, bounds.height - size - EDGE - radiusY);
    const now = performance.now();

    characters = skills.map(({name, tile, sprite: [column, color]}, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "skill-character";
      button.setAttribute("aria-label", name + " character");
      button.setAttribute("aria-describedby", "skill-character-controls");
      button.style.setProperty("--sprite-x", (column * 100 / (SPRITES.size - 1)) + "%");
      button.style.setProperty("--skill-character-accent", color);
      button.innerHTML = '<span class="skill-character__art" aria-hidden="true">' +
        '<span class="skill-character__sprite"></span></span>' +
        '<span class="skill-character__spark" aria-hidden="true"></span>' +
        '<span class="skill-character__label" aria-hidden="true"></span>';
      button.querySelector(".skill-character__label").textContent = name;
      field.append(button);

      const delay = index * 32;
      const angle = (index / skills.length - .25) * 2 * Math.PI;
      const targetX = limitX(centerX + Math.cos(angle) * radiusX);
      const targetY = limitY(centerY + Math.sin(angle) * radiusY);
      const npc = {
        button, targetX, targetY, frame: 0,
        art: button.querySelector(".skill-character__art"),
        sprite: button.querySelector(".skill-character__sprite"),
        speed: 65 + Math.random() * 29,
        phase: index % 2,
        waitUntil: now + delay,
        launchUntil: now + delay + 570,
      };
      const origin = tile.getBoundingClientRect();
      place(npc,
        motion.matches ? targetX : origin.left + (origin.width - size) / 2 - bounds.left,
        motion.matches ? targetY : origin.top + (origin.height - size) / 2 - bounds.top);
      bindCharacter(npc);
      animate(npc, POP, {delay, duration: 460, easing: "ease-out", fill: "backwards"});
      return npc;
    });
    previousTime = 0;
    loop = requestAnimationFrame(tick);
  }

  function hide() {
    characterEvents?.abort();
    characterEvents = null;
    cancelAnimationFrame(loop);
    loop = 0;
    for (const npc of characters) {
      clearTimeout(npc.reaction);
      npc.animation?.cancel();
    }
    characters = [];
    field.replaceChildren();
    field.hidden = true;
    toggle.setAttribute("aria-expanded", "false");
    toggle.title = "Release skill characters";
  }

  function toggleCharacters() {
    if (field.hidden) show();
    else hide();
  }

  let tap;
  let touchActivatedAt = -Infinity;
  toggle.addEventListener("pointerdown", event => {
    if (event.isPrimary && event.pointerType === "touch") {
      tap = {id: event.pointerId, x: event.clientX, y: event.clientY};
    }
  }, options);
  toggle.addEventListener("pointercancel", () => { tap = null; }, options);
  toggle.addEventListener("pointerup", event => {
    if (!tap || tap.id !== event.pointerId) return;
    const moved = Math.hypot(event.clientX - tap.x, event.clientY - tap.y);
    tap = null;
    if (moved > 10 || !toggle.contains(document.elementFromPoint(event.clientX, event.clientY))) return;
    // A swipe ending near the card can suppress the next synthesized click.
    touchActivatedAt = performance.now();
    toggleCharacters();
  }, options);
  toggle.addEventListener("click", event => {
    const touchClick = event.pointerType !== "mouse" || event.sourceCapabilities?.firesTouchEvents;
    if (event.detail && touchClick && performance.now() - touchActivatedAt < 650) return;
    toggleCharacters();
  }, options);
  card.addEventListener("click", event => {
    if (event.target instanceof Element && !event.target.closest("a, button")) toggle.click();
  }, options);
  window.addEventListener("resize", sizeField, options);
  window.addEventListener("scroll", measureToggle, {passive: true, ...options});
  motion.addEventListener("change", updateMotion, options);

  return () => {
    hide();
    controller.abort();
  };
}

let dispose;
function connect() {
  const toggle = document.getElementById("skills-character-toggle");
  const field = document.getElementById("skill-characters");
  const card = toggle?.closest(".skills-card");
  if (!dispose && card && field) dispose = mount(card, toggle, field);
}

document.addEventListener("astro:before-swap", () => {
  dispose?.();
  dispose = null;
});
document.addEventListener("astro:page-load", connect);
connect();
