import {installAttractions, rideSeat} from "./park-attractions.js";

let unmountPark;

function startPark() {
  const dataElement = document.getElementById("park-data");
  if (dataElement && !unmountPark) unmountPark = mountPark(JSON.parse(dataElement.textContent));
}

document.addEventListener("astro:page-load", startPark);
document.addEventListener("astro:before-swap", () => {
  unmountPark?.();
  unmountPark = undefined;
});
startPark();

function parkGraph(trails) {
  const nodes = new Map();
  const edges = [];
  for (const trail of trails) {
    let previous;
    for (const [x, y] of trail) {
      const key = x + "," + y;
      if (!nodes.has(key)) nodes.set(key, {x, y, neighbors: []});
      const node = nodes.get(key);
      if (previous && previous !== node && !previous.neighbors.includes(node)) {
        previous.neighbors.push(node);
        node.neighbors.push(previous);
        edges.push([previous, node]);
      }
      previous = node;
    }
  }
  return edges;
}

function nearestTrail(edges, x, y) {
  let closest;
  let best = Infinity;
  for (const [start, end] of edges) {
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const t = Math.max(0, Math.min(1, ((x - start.x) * dx + (y - start.y) * dy) / (dx * dx + dy * dy)));
    const point = {x: start.x + dx * t, y: start.y + dy * t, next: t > .5 ? end : start};
    const distance = (x - point.x) ** 2 + (y - point.y) ** 2;
    if (distance < best) {
      best = distance;
      closest = point;
    }
  }
  return closest;
}

function nextStop(npc) {
  const current = npc.target;
  const ahead = current.neighbors.filter(node => node !== npc.previous);
  const choices = ahead.length ? ahead : current.neighbors;
  npc.previous = current;
  npc.target = choices[Math.floor(Math.random() * choices.length)];
}

function pathBetween(start, finish) {
  const queue = [start];
  const previous = new Map([[start, null]]);
  for (const node of queue) {
    if (node === finish) {
      const path = [];
      for (let step = node; step; step = previous.get(step)) path.push(step);
      return path.reverse();
    }
    for (const neighbor of node.neighbors) {
      if (!previous.has(neighbor)) {
        previous.set(neighbor, node);
        queue.push(neighbor);
      }
    }
  }
  return [];
}

function skillAsset(file) {
  return "/assets/skills/" + encodeURIComponent(file);
}

function spriteInfo(skill, atlas) {
  if (skill.sprite?.file) {
    return {file: skill.sprite.file, columns: 1, column: 0, frames: skill.sprite.frames || 1};
  }
  if (Number.isInteger(skill.sprite?.column)) {
    return {...atlas, column: skill.sprite.column};
  }
  return {file: skill.icon, columns: 1, column: 0, frames: 1, icon: true};
}

function mountPark({catalog, map}) {
  const viewport = document.getElementById("park-viewport");
  const world = document.getElementById("park-map");
  const field = document.getElementById("park-characters");
  const roster = document.getElementById("park-roster");
  const pauseButton = document.getElementById("park-pause");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const lifetime = new AbortController();
  const edges = parkGraph(map.trails);
  if (!edges.length || !catalog.skills.length) return;
  const stops = new Map(edges.flat().map(node => [node.x + "," + node.y, node]));

  let paused = false;
  let frame = 0;
  let lastTime = 0;

  function place(npc, x, y) {
    npc.x = Math.max(32, Math.min(x, map.width - 32));
    npc.y = Math.max(55, Math.min(y, map.height - 20));
    npc.button.style.setProperty("--map-x", npc.x * 100 / map.width + "%");
    npc.button.style.setProperty("--map-y", npc.y * 100 / map.height + "%");
  }

  function pose(npc, index) {
    if (npc.frames < 2 || npc.pose === index) return;
    npc.pose = index;
    npc.button.style.setProperty("--sprite-y", index * 100 / (npc.frames - 1) + "%");
  }

  function returnToTrail(npc) {
    const landing = nearestTrail(edges, npc.x, npc.y);
    place(npc, landing.x, landing.y);
    npc.target = landing.next;
    npc.previous = null;
    npc.waitUntil = performance.now() + 160;
  }

  function leaveAttraction(npc) {
    if (!npc.visit) return;
    npc.visit.scene.guest = null;
    npc.visit = null;
    delete npc.button.dataset.visiting;
    npc.button.classList.remove("is-riding");
    pose(npc, 0);
  }

  function startAttraction(scene) {
    if (paused) setPaused(false);
    const stop = stops.get(scene.stop.join(","));
    if (!stop) return;
    const available = characters.filter(npc => !npc.drag && !npc.visit && document.activeElement !== npc.button);
    const guest = available.sort((a, b) =>
      Math.hypot(a.x - stop.x, a.y - stop.y) - Math.hypot(b.x - stop.x, b.y - stop.y))[0];
    if (!guest) return;
    const trail = nearestTrail(edges, guest.x, guest.y);
    const path = pathBetween(trail.next, stop);
    if (!path.length) return;
    guest.visit = {scene, waypoints: [trail, ...path]};
    scene.guest = guest;
  }

  function finishAttraction(scene) {
    const guest = scene.guest;
    if (!guest) return;
    if (guest.visit.boarded) place(guest, ...scene.stop);
    leaveAttraction(guest);
    returnToTrail(guest);
  }

  function tick(now) {
    const delta = Math.min(.07, (now - (lastTime || now)) / 1000);
    lastTime = now;
    attractions.tick(delta);
    for (const npc of characters) {
      const keyboardFocus = document.activeElement === npc.button && npc.button.matches(":focus-visible");
      if (npc.visit?.boarded && !npc.drag) {
        place(npc, ...rideSeat(npc.visit.scene));
        continue;
      }
      if (npc.drag || keyboardFocus || now < npc.waitUntil) continue;

      const target = npc.visit?.waypoints[0] ?? npc.target;
      const dx = target.x - npc.x;
      const dy = target.y - npc.y;
      const distance = Math.hypot(dx, dy);
      if (distance < 2) {
        if (npc.visit) {
          npc.visit.waypoints.shift();
          if (!npc.visit.waypoints.length) {
            npc.visit.boarded = true;
            const {scene} = npc.visit;
            npc.button.dataset.visiting = scene.id;
            npc.button.classList.toggle("is-riding", scene.id === "ferris-wheel" || scene.id === "carousel");
            pose(npc, 0);
          }
          continue;
        }
        nextStop(npc);
        npc.waitUntil = now + 90 + Math.random() * 280;
        pose(npc, 0);
        continue;
      }
      const stride = Math.min(distance, delta * npc.speed * (reduced.matches ? .83 : 1));
      if (Math.abs(dx) > 2) npc.button.classList.toggle("is-facing-left", dx < 0);
      place(npc, npc.x + dx / distance * stride, npc.y + dy / distance * stride);
      if (!reduced.matches && npc.frames > 1) pose(npc, 1 + Math.floor(now / 135 + npc.phase) % Math.min(2, npc.frames - 1));
    }
    frame = requestAnimationFrame(tick);
  }

  function greet(npc) {
    window.clearTimeout(npc.greeting);
    npc.animation?.cancel();
    npc.waitUntil = performance.now() + 530;
    npc.button.classList.add("is-greeting");
    pose(npc, npc.frames - 1);
    if (!reduced.matches) {
      npc.animation = npc.art.animate([
        {transform: "scale(1.08, .9)"},
        {transform: "translateY(-12px) scale(.94, 1.06)", offset: .43},
        {transform: "scale(1)"},
      ], {duration: 400, easing: "ease-out"});
    }
    npc.greeting = window.setTimeout(() => {
      npc.button.classList.remove("is-greeting");
      pose(npc, 0);
    }, 500);
  }

  function mapPoint(event) {
    const bounds = world.getBoundingClientRect();
    return {
      x: (event.clientX - bounds.left) * map.width / bounds.width,
      y: (event.clientY - bounds.top) * map.height / bounds.height,
    };
  }

  function bindControls(npc) {
    const {button} = npc;
    button.addEventListener("pointerenter", event => {
      if (event.pointerType === "mouse") npc.waitUntil = Math.max(npc.waitUntil, performance.now() + 230);
    });
    button.addEventListener("pointerdown", event => {
      if (!event.isPrimary || event.button !== 0 || npc.drag) return;
      const point = mapPoint(event);
      npc.drag = {
        id: event.pointerId,
        x: event.clientX,
        y: event.clientY,
        offsetX: npc.x - point.x,
        offsetY: npc.y - point.y,
        moved: false,
      };
      button.setPointerCapture(event.pointerId);
    });
    button.addEventListener("pointermove", event => {
      const drag = npc.drag;
      if (!drag || drag.id !== event.pointerId) return;
      if (!drag.moved && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5) return;
      if (!drag.moved) {
        drag.moved = true;
        leaveAttraction(npc);
        window.clearTimeout(npc.greeting);
        npc.animation?.cancel();
        button.classList.remove("is-greeting");
        button.classList.add("is-dragging");
        pose(npc, 0);
      }
      const point = mapPoint(event);
      place(npc, point.x + drag.offsetX, point.y + drag.offsetY);
    });

    function release(event) {
      const drag = npc.drag;
      if (!drag || drag.id !== event.pointerId) return;
      npc.drag = null;
      button.classList.remove("is-dragging");
      if (event.type === "pointerup" && !drag.moved) greet(npc);
      else returnToTrail(npc);
    }
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      button.addEventListener(type, release);
    }
    button.addEventListener("click", event => {
      if (event.detail === 0) greet(npc);
    });
    button.addEventListener("keydown", event => {
      const direction = {
        ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
      }[event.key];
      if (!direction) return;
      event.preventDefault();
      leaveAttraction(npc);
      place(npc, npc.x + direction[0] * 23, npc.y + direction[1] * 23);
      npc.movedByKey = true;
    });
    button.addEventListener("blur", () => {
      if (!npc.movedByKey) return;
      npc.movedByKey = false;
      returnToTrail(npc);
    });
  }

  const characters = catalog.skills.map((skill, index) => {
    const sprite = spriteInfo(skill, catalog.atlas);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "park-character" + (sprite.icon ? " is-icon" : "");
    button.setAttribute("aria-label", skill.name + " character");
    button.setAttribute("aria-describedby", "park-character-instructions");
    button.style.setProperty("--sprite-image", 'url("' + skillAsset(sprite.file) + '")');
    if (!sprite.icon) {
      button.style.setProperty("--sprite-size", sprite.columns * 100 + "% " + sprite.frames * 100 + "%");
      button.style.setProperty("--sprite-x", (sprite.columns > 1 ? sprite.column * 100 / (sprite.columns - 1) : 50) + "%");
      button.style.setProperty("--sprite-y", "0%");
    }
    if (skill.color) button.style.setProperty("--spark-color", skill.color);
    button.innerHTML = '<span class="park-character__shadow" aria-hidden="true"></span>' +
      '<span class="park-character__art" aria-hidden="true"><span class="park-character__sprite"></span></span>' +
      '<span class="park-character__spark" aria-hidden="true"></span>' +
      '<span class="park-character__name" aria-hidden="true"></span>';
    button.querySelector(".park-character__name").textContent = skill.name;
    field.append(button);

    const spawn = (index + .5) * edges.length / catalog.skills.length;
    const [start, end] = edges[Math.floor(spawn)];
    const offset = .2 + (spawn % 1) * .6;
    const npc = {
      button,
      art: button.querySelector(".park-character__art"),
      frames: sprite.frames,
      pose: 0,
      target: end,
      previous: start,
      phase: index % 2,
      speed: 87 + Math.random() * 34,
      waitUntil: 0,
    };
    place(npc, start.x + (end.x - start.x) * offset, start.y + (end.y - start.y) * offset);
    bindControls(npc);

    const resident = document.createElement("button");
    resident.type = "button";
    resident.className = "park-resident";
    resident.setAttribute("aria-label", "Find " + skill.name);
    const icon = document.createElement("img");
    icon.src = skillAsset(skill.icon);
    icon.alt = "";
    const name = document.createElement("span");
    name.textContent = skill.name;
    resident.append(icon, name);
    resident.addEventListener("click", () => {
      viewport.scrollTo({
        left: npc.x / map.width * world.clientWidth - viewport.clientWidth / 2,
        behavior: reduced.matches ? "instant" : "smooth",
      });
      npc.button.focus({preventScroll: true});
      greet(npc);
    });
    roster.append(resident);
    return npc;
  });

  const attractions = installAttractions(world, map, {start: startAttraction, finish: finishAttraction});
  roster.hidden = false;
  pauseButton.disabled = false;
  function setPaused(value) {
    paused = value;
    pauseButton.setAttribute("aria-pressed", String(paused));
    pauseButton.setAttribute("aria-label", paused ? "Resume park" : "Pause park");
    pauseButton.querySelector(".park-pause__label").textContent = paused ? "Resume" : "Pause";
    cancelAnimationFrame(frame);
    if (paused) {
      for (const npc of characters) {
        if (!npc.button.classList.contains("is-greeting")) pose(npc, 0);
      }
    } else {
      lastTime = 0;
      frame = requestAnimationFrame(tick);
    }
  }
  pauseButton.addEventListener("click", () => setPaused(!paused));
  reduced.addEventListener("change", () => {
    if (reduced.matches) {
      setPaused(true);
      for (const npc of characters) {
        npc.animation?.cancel();
        if (!npc.button.classList.contains("is-greeting")) pose(npc, 0);
      }
    }
  }, {signal: lifetime.signal});
  viewport.scrollLeft = (world.clientWidth - viewport.clientWidth) / 2;
  setPaused(reduced.matches);

  return () => {
    lifetime.abort();
    cancelAnimationFrame(frame);
    for (const npc of characters) {
      clearTimeout(npc.greeting);
      npc.animation?.cancel();
    }
  };
}
