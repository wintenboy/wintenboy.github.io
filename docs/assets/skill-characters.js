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

  function keepToggleClickable(npc) {
    const x = bounds.left + npc.x;
    const y = bounds.top + npc.y;
    const overlaps = x + size > toggleBounds.left && x < toggleBounds.right
      && y + size > toggleBounds.top && y < toggleBounds.bottom;
    npc.button.classList.toggle("over-toggle", overlaps && !npc.drag);
  }

  function measureToggle() {
    if (field.hidden) return;
    toggleBounds = toggle.getBoundingClientRect();
    characters.forEach(keepToggleClickable);
  }

  function place(npc, x, y) {
    npc.x = limitX(x);
    npc.y = limitY(y);
    npc.button.style.transform = "translate3d(" + npc.x + "px, " + npc.y + "px, 0)";
    npc.button.classList.toggle("label-above", npc.y + size + 13 > bounds.height);
    keepToggleClickable(npc);
  }

  function pose(npc, frame) {
    if (frame === npc.frame) return;
    npc.frame = frame;
    npc.sprite.style.setProperty("--sprite-y", (frame * 100 / (FRAME_COUNT - 1)) + "%");
  }

  function chooseDestination(npc) {
    const angle = Math.random() * 2 * Math.PI;
    const distance = 85 + Math.random() * 170;
    npc.targetX = limitX(npc.x + Math.cos(angle) * distance);
    npc.targetY = limitY(npc.y + Math.sin(angle) * distance);
    if (Math.hypot(npc.x - npc.targetX, npc.y - npc.targetY) < 20) {
      npc.targetX = limitX(Math.random() * (bounds.width - size));
      npc.targetY = limitY(Math.random() * (bounds.height - size));
    }
  }

  function sizeField() {
    if (field.hidden) return;
    bounds = field.getBoundingClientRect();
    size = Number.parseFloat(getComputedStyle(field).getPropertyValue("--skill-character-size"));
    measureToggle();
    for (const npc of characters) {
      place(npc, npc.x, npc.y);
      npc.targetX = limitX(npc.targetX);
      npc.targetY = limitY(npc.targetY);
    }
  }

  function tick(now) {
    const elapsed = Math.min(.05, (now - (previousTime || now)) / 1000);
    previousTime = now;
    for (const npc of characters) {
      const keyboardFocus = document.activeElement === npc.button && npc.button.matches(":focus-visible");
      if (npc.drag || keyboardFocus || now < npc.waitUntil) continue;
      const dx = npc.targetX - npc.x;
      const dy = npc.targetY - npc.y;
      const distance = Math.hypot(dx, dy);
      if (distance < 2) {
        chooseDestination(npc);
        npc.waitUntil = now + 220 + Math.random() * 550;
        pose(npc, 0);
        continue;
      }

      const stride = Math.min(distance, elapsed * (now < npc.launchUntil ? 325 : npc.speed));
      if (Math.abs(dx) > 3) npc.button.classList.toggle("faces-left", dx < 0);
      place(npc, npc.x + dx / distance * stride, npc.y + dy / distance * stride);
      pose(npc, 1 + (Math.floor(now / 155 + npc.phase) % 2));
    }

    loop = requestAnimationFrame(tick);
  }

  function updateMotion() {
    cancelAnimationFrame(loop);
    loop = 0;
    previousTime = 0;
    if (field.hidden) return;
    if (motion.matches) {
      for (const npc of characters) {
        npc.animation?.cancel();
        if (!npc.button.classList.contains("is-reacting")) pose(npc, 0);
      }
    } else {
      loop = requestAnimationFrame(tick);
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
      keepToggleClickable(npc);
      if (drag.moved || event.type !== "pointerup") {
        const now = performance.now();
        npc.suppressClickUntil = now + 320;
        npc.waitUntil = now + 350;
        chooseDestination(npc);
      }
    }
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      button.addEventListener(type, release, options);
    }

    button.addEventListener("click", event => {
      event.stopPropagation();
      if (event.detail === 0 || performance.now() >= npc.suppressClickUntil) react(npc);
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
        speed: 27 + Math.random() * 24,
        phase: index % 2,
        waitUntil: now + delay,
        launchUntil: now + delay + 570,
        suppressClickUntil: 0,
      };
      const origin = tile.getBoundingClientRect();
      place(npc,
        motion.matches ? targetX : origin.left + (origin.width - size) / 2 - bounds.left,
        motion.matches ? targetY : origin.top + (origin.height - size) / 2 - bounds.top);
      bindCharacter(npc);
      animate(npc, POP, {delay, duration: 460, easing: "ease-out", fill: "backwards"});
      return npc;
    });
    updateMotion();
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
