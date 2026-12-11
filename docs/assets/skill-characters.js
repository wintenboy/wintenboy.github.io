import {createTerrain, distance} from "./park-world.js?v=park-world";
import {createAttractions} from "./park-attractions.js?v=park-world";
import {createActivities, loadProgress} from "./park-activities.js?v=park-world";

const directions = {
  ArrowLeft: [-1, 0], KeyA: [-1, 0],
  ArrowRight: [1, 0], KeyD: [1, 0],
  ArrowUp: [0, -1], KeyW: [0, -1],
  ArrowDown: [0, 1], KeyS: [0, 1],
};
const asset = file => "/assets/skills/" + encodeURIComponent(file);
const dataElement = document.getElementById("park-data");
if (dataElement) mountPark(JSON.parse(dataElement.textContent));

function spriteInfo(skill, atlas) {
  if (skill.sprite?.file) {
    return {file: skill.sprite.file, columns: 1, column: 0, frames: skill.sprite.frames || 1};
  }
  if (Number.isInteger(skill.sprite?.column)) return {...atlas, column: skill.sprite.column};
  return {file: skill.icon, columns: 1, column: 0, frames: 1, icon: true};
}

function mountPark({catalog, map}) {
  const viewport = document.getElementById("park-viewport");
  const world = document.getElementById("park-map");
  const field = world.querySelector(".park-characters");
  const markerLayer = world.querySelector(".park-markers");
  const crossingLayer = world.querySelector(".park-crossings");
  const target = world.querySelector(".park-target");
  const hud = document.getElementById("park-location");
  const announcement = document.getElementById("park-announcement");
  const pauseButton = document.getElementById("park-pause");
  const actionButton = document.getElementById("park-interact");
  const mapDialog = document.getElementById("park-map-dialog");
  const journal = document.getElementById("park-journal-dialog");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const terrain = createTerrain(map);
  const progress = loadProgress();
  const stage = world.querySelector(".park-effects");
  const hubGround = world.querySelector('[data-district="festival"]');
  stage.style.setProperty("--tile-col", terrain.hub.col);
  stage.style.setProperty("--tile-row", terrain.hub.row);
  const attractions = createAttractions(stage, hubGround, map.attractions);
  const stationById = new Map(map.stations.map(station => [station.id, station]));
  const stampList = [...map.stations, ...attractions.scenes];
  const markers = [];
  const keys = new Set();
  let paused = false;
  let lastTime = 0;
  let scale = 1;
  let viewportWidth = 0;
  let viewportHeight = 0;
  let currentDistrict;
  let nearby;
  let pan;
  let arrival;
  let waypoints = [];
  let boarding = false;

  const player = {
    ...terrain.worldPoint(terrain.hub, [768, 552]),
    el: world.querySelector(".park-player"),
    direction: 1,
  };
  const focusMap = () => viewport.focus({preventScroll: true});
  const activities = createActivities({reduced, progress, award, stationById, focusMap});

  function announce(message) {
    announcement.textContent = message;
  }

  function place(el, {x, y}) {
    el.style.translate = x * scale + "px " + y * scale + "px";
  }

  function positionMarker(el, {x, y}) {
    el.style.left = x * 100 / terrain.width + "%";
    el.style.top = y * 100 / terrain.height + "%";
  }

  for (const {point, vertical} of terrain.crossings) {
    const path = document.createElement("div");
    path.className = "park-crossing" + (vertical ? " park-crossing--vertical" : "");
    positionMarker(path, point);
    crossingLayer.append(path);
  }

  function centerOn({x, y}) {
    viewport.scrollLeft = x * scale - viewportWidth / 2;
    viewport.scrollTop = y * scale - viewportHeight / 2;
  }

  function resize() {
    scale = world.clientWidth / terrain.width;
    viewportWidth = viewport.clientWidth;
    viewportHeight = viewport.clientHeight;
    place(player.el, player);
    for (const npc of characters) place(npc.button, npc);
    centerOn(player);
  }

  function updateHud() {
    const district = terrain.districtAt(player);
    if (district === currentDistrict) return;
    currentDistrict = district;
    hud.textContent = district.name;
    hud.style.setProperty("--district-color", district.color);
    for (const tile of mapDialog.querySelectorAll("[data-region]")) {
      if (tile.dataset.region === district.id) tile.setAttribute("aria-current", "location");
      else tile.removeAttribute("aria-current");
    }
    announce(district.name);
  }

  function setPlayer(point) {
    const dx = point.x - player.x;
    if (Math.abs(dx) > 0.01) player.direction = Math.sign(dx);
    player.x = point.x;
    player.y = point.y;
    place(player.el, player);
    player.el.classList.toggle("is-facing-left", player.direction < 0);
    updateHud();
  }

  function nearestInteraction() {
    let closest;
    let best = 91;
    for (const marker of markers) {
      const length = distance(player, marker.stop);
      if (length >= best) continue;
      best = length;
      closest = marker;
    }
    for (const npc of characters) {
      if (npc.drag) continue;
      const length = distance(player, npc);
      if (length >= best) continue;
      best = length;
      closest = npc.interaction;
    }
    if (closest !== nearby) {
      nearby = closest;
      if (nearby) actionButton.querySelector("span").textContent = nearby.label;
    }
    actionButton.hidden = !nearby || activities.visible;
  }

  function cancelRoute() {
    waypoints = [];
    arrival = undefined;
    target.hidden = true;
  }

  function stepToward(actor, next, stride) {
    const gap = distance(actor, next);
    if (gap <= stride) return {x: next.x, y: next.y, arrived: true};
    return {x: actor.x + (next.x - actor.x) * stride / gap, y: actor.y + (next.y - actor.y) * stride / gap};
  }

  function walkTo(point, callback) {
    const path = terrain.route(player, point);
    if (!path.length) return;
    waypoints = path.filter((step, index) => !index || distance(step, path[index - 1]) > 1);
    arrival = callback;
    place(target, path.at(-1));
    target.hidden = false;
  }

  function movePlayer(delta) {
    let dx = 0;
    let dy = 0;
    for (const code of keys) {
      const [x, y] = directions[code];
      dx += x;
      dy += y;
    }
    const length = Math.hypot(dx, dy);
    const stride = delta * 430;
    const moving = !!(length || waypoints.length);
    if (length) {
      const x = stride * dx / length;
      const y = stride * dy / length;
      if (terrain.walk(player, x, y)) setPlayer({x: player.x + x, y: player.y + y});
      else if (x && terrain.walk(player, x, 0)) setPlayer({x: player.x + x, y: player.y});
      else if (y && terrain.walk(player, 0, y)) setPlayer({x: player.x, y: player.y + y});
    } else if (waypoints.length) {
      const point = stepToward(player, waypoints[0], stride);
      setPlayer(point);
      if (point.arrived) waypoints.shift();
    }
    player.el.classList.toggle("is-walking", moving);
    if (moving) centerOn(player);
    if (moving && !length && !waypoints.length) {
      const open = arrival;
      cancelRoute();
      open?.();
    }
  }

  function travel(district) {
    activities.close();
    cancelRoute();
    keys.clear();
    setPaused(false);
    setPlayer(terrain.worldPoint(district, [768, 528]));
    centerOn(player);
    focusMap();
  }

  function requestInteraction(marker) {
    if (paused) setPaused(false);
    activities.close();
    keys.clear();
    if (distance(player, marker.stop) <= 96) {
      cancelRoute();
      marker.open();
    } else {
      focusMap();
      announce("Walking to " + marker.name);
      walkTo(marker.stop, marker.open);
    }
  }

  function addMarker({id, name, district, position, stop, open, ride}) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "park-marker" + (ride ? " park-attraction" : " park-station");
    button.dataset[ride ? "attraction" : "station"] = id;
    button.textContent = name;
    button.title = name;
    positionMarker(button, terrain.worldPoint(district, position));
    markerLayer.append(button);
    const marker = {
      id, name, button, label: (ride ? "Play " : "Visit ") + name,
      stop: terrain.worldPoint(district, stop), open,
    };
    button.addEventListener("click", () => requestInteraction(marker));
    markers.push(marker);
  }

  for (const scene of attractions.scenes) {
    addMarker({
      id: scene.id, name: scene.label, district: terrain.hub,
      position: scene.marker, stop: scene.stop, ride: true,
      open: () => activities.openRide(scene),
    });
  }

  for (const district of terrain.districts) {
    const station = stationById.get(district.station);
    if (!station) continue;
    addMarker({
      ...station, district, stop: station.position,
      open: () => activities.openStation(station),
    });
  }

  function award(activity) {
    progress.stamps.add(activity.id);
    progress.save();
    updateProgress();
  }

  function greet(npc) {
    cancelRoute();
    const first = !progress.skills.has(npc.skill.name);
    progress.skills.add(npc.skill.name);
    progress.save();
    updateProgress();
    npc.waitUntil = performance.now() + 720;
    npc.button.classList.remove("is-greeting");
    npc.animation?.cancel();
    npc.button.classList.add("is-greeting");
    pose(npc, npc.frames - 1);
    if (!reduced.matches) {
      npc.animation = npc.art.animate([
        {transform: "scale(1.08, .9)"},
        {transform: "translateY(-11px) scale(.94, 1.05)", offset: .43},
        {transform: "none"},
      ], {duration: 420, easing: "ease-out"});
    }
    clearTimeout(npc.greeting);
    npc.greeting = setTimeout(() => {
      npc.button.classList.remove("is-greeting");
      pose(npc, 0);
    }, 650);
    activities.openSkill(npc.skill, first);
  }

  function pose(npc, index) {
    if (npc.frames < 2 || npc.pose === index) return;
    npc.pose = index;
    npc.button.style.setProperty("--sprite-y", index * 100 / (npc.frames - 1) + "%");
  }

  function positionNpc(npc, point) {
    npc.x = Math.max(26, Math.min(point.x, terrain.width - 26));
    npc.y = Math.max(50, Math.min(point.y, terrain.height - 20));
    place(npc.button, npc);
  }

  function returnToTrail(npc) {
    npc.tour = null;
    npc.district = terrain.districtAt(npc);
    npc.target = terrain.nearest(npc, npc.district);
    npc.previous = null;
    npc.waitUntil = performance.now() + 240;
  }

  function roam(npc, now, delta) {
    if (npc.drag) {
      if (npc.drag.target) {
        positionNpc(npc, npc.drag.target);
        npc.drag.target = null;
      }
      return;
    }
    if (now < npc.waitUntil || npc.hover || npc.button.matches(":focus-visible")) return;
    const current = npc.target;
    const point = stepToward(npc, current, delta * npc.speed * (reduced.matches ? .7 : 1));
    if (Math.abs(point.x - npc.x) > .05) npc.button.classList.toggle("is-facing-left", point.x < npc.x);
    positionNpc(npc, point);
    if (point.arrived) {
      if (npc.tour?.length) {
        npc.target = npc.tour.shift();
        return;
      }
      if (npc.tour) {
        returnToTrail(npc);
        pose(npc, 0);
        return;
      }
      const links = current.neighbors ?? current.edge;
      const branches = links.filter(node => node !== npc.previous);
      const choices = branches.length ? branches : links;
      npc.previous = current;
      npc.target = choices[Math.floor(Math.random() * choices.length)];
      npc.waitUntil = now + 140 + Math.random() * 360;
      pose(npc, 0);
    } else if (!reduced.matches) {
      pose(npc, 1 + Math.floor(now / 150 + npc.phase) % Math.min(2, npc.frames - 1));
    }
  }

  function bindNpc(npc) {
    const {button} = npc;
    button.addEventListener("pointerenter", event => {
      if (event.pointerType === "mouse") npc.hover = true;
    });
    button.addEventListener("pointerleave", () => { npc.hover = false; });
    button.addEventListener("pointerdown", event => {
      if (!event.isPrimary || event.button !== 0) return;
      npc.drag = {id: event.pointerId, clientX: event.clientX, clientY: event.clientY, x: npc.x, y: npc.y};
      button.setPointerCapture(event.pointerId);
    });
    button.addEventListener("pointermove", event => {
      const drag = npc.drag;
      if (!drag || drag.id !== event.pointerId) return;
      const dx = event.clientX - drag.clientX;
      const dy = event.clientY - drag.clientY;
      if (!drag.moved && Math.hypot(dx, dy) < 5) return;
      if (!drag.moved) {
        drag.moved = true;
        cancelRoute();
        npc.animation?.cancel();
        button.classList.remove("is-greeting");
        button.classList.add("is-dragging");
        pose(npc, 0);
      }
      drag.target = {x: drag.x + dx / scale, y: drag.y + dy / scale};
      if (paused) positionNpc(npc, drag.target);
    });
    const release = event => {
      const drag = npc.drag;
      if (drag?.id !== event.pointerId) return;
      npc.drag = null;
      npc.hover = false;
      button.classList.remove("is-dragging");
      if (event.type === "pointerup" && !drag.moved) greet(npc);
      else {
        if (drag.target) positionNpc(npc, drag.target);
        returnToTrail(npc);
      }
    };
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) button.addEventListener(name, release);
    button.addEventListener("click", event => {
      if (!event.detail) greet(npc);
    });
    button.addEventListener("keydown", event => {
      const direction = event.code.startsWith("Arrow") && directions[event.code];
      if (!direction) return;
      event.preventDefault();
      positionNpc(npc, {x: npc.x + direction[0] * 23, y: npc.y + direction[1] * 23});
      npc.keyboardMove = true;
    });
    button.addEventListener("blur", () => {
      if (!npc.keyboardMove) return;
      npc.keyboardMove = false;
      returnToTrail(npc);
    });
  }

  const fallbackDistrict = terrain.districts.find(district => district.id === "workshop") ?? terrain.hub;
  const districtCounts = new Map();
  const characters = catalog.skills.map((skill, index) => {
    const district = terrain.districts.find(place => place.id === skill.district) ?? fallbackDistrict;
    const count = districtCounts.get(district) ?? 0;
    districtCounts.set(district, count + 1);
    const spots = district.npcStarts;
    const [x, y] = spots[count % spots.length];
    const home = terrain.nearest(terrain.worldPoint(district, [x + Math.floor(count / spots.length) * 55, y]), district);
    const origin = skill.festivalVisit ? terrain.nearest(terrain.worldPoint(terrain.hub, skill.festivalVisit), terrain.hub) : home;
    const tour = skill.festivalVisit ? terrain.route(origin, home).slice(1) : null;
    const sprite = spriteInfo(skill, catalog.atlas);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "park-character" + (sprite.icon ? " is-icon" : "");
    button.dataset.skill = skill.name;
    button.setAttribute("aria-label", skill.name + " character");
    button.setAttribute("aria-describedby", "park-character-instructions");
    button.style.setProperty("--sprite-image", 'url("' + asset(sprite.file) + '")');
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
    const npc = {
      x: origin.x, y: origin.y, target: tour?.shift() ?? origin.edge[index % 2], skill, district, button, tour,
      art: button.querySelector(".park-character__art"),
      frames: sprite.frames, pose: 0, phase: index % 2,
      speed: 94 + index % 3 * 11, waitUntil: tour ? performance.now() + 500 : 0,
    };
    npc.interaction = {label: "Meet " + skill.name, open: () => greet(npc)};
    bindNpc(npc);
    return npc;
  });

  const regions = document.getElementById("park-districts");
  regions.style.setProperty("--district-columns", terrain.cols);
  for (const district of terrain.districts) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.region = district.id;
    button.style.setProperty("--district-color", district.color);
    button.style.gridArea = (district.row + 1) + " / " + (district.col + 1);
    const preview = document.createElement("img");
    preview.src = world.querySelector('[data-district="' + district.id + '"]').src;
    preview.alt = "";
    preview.loading = "lazy";
    const name = document.createElement("strong");
    name.textContent = district.name;
    const caption = document.createElement("small");
    caption.textContent = district.caption;
    button.append(preview, name, caption);
    button.addEventListener("click", () => {
      mapDialog.close();
      travel(district);
    });
    regions.append(button);
  }

  for (const npc of characters) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.resident = npc.skill.name;
    button.setAttribute("aria-label", "Find " + npc.skill.name);
    const icon = document.createElement("img");
    icon.src = asset(npc.skill.icon);
    icon.alt = "";
    const info = document.createElement("span");
    const name = document.createElement("strong");
    name.textContent = npc.skill.name;
    const status = document.createElement("small");
    status.dataset.residentStatus = "";
    info.append(name, status);
    button.append(icon, info);
    button.addEventListener("click", () => {
      journal.close();
      travel(terrain.districtAt(npc));
      npc.waitUntil = performance.now() + 3500;
      announce("Looking for " + npc.skill.name);
      walkTo(npc, () => npc.button.focus({preventScroll: true}));
    });
    npc.journalButton = button;
    document.getElementById("park-roster").append(button);
  }

  const stampBoard = document.getElementById("park-stamps");
  function updateProgress() {
    const found = characters.filter(npc => progress.skills.has(npc.skill.name)).length;
    const stampCount = stampList.filter(stamp => progress.stamps.has(stamp.id)).length;
    document.getElementById("park-skill-count").textContent = found + "/" + characters.length;
    document.getElementById("park-journal-progress").textContent =
      found + " / " + characters.length + " skills met · " + stampCount + " / " + stampList.length + " stamps";
    for (const npc of characters) {
      const visited = progress.skills.has(npc.skill.name);
      npc.journalButton.dataset.visited = String(visited);
      npc.journalButton.querySelector("[data-resident-status]").textContent = visited ? "Met" : npc.district.name;
    }
    stampBoard.replaceChildren(...stampList.map(stamp => {
      const entry = document.createElement("li");
      const collected = progress.stamps.has(stamp.id);
      entry.dataset.collected = String(collected);
      entry.textContent = stamp.stamp;
      if (!collected) {
        const label = document.createElement("small");
        label.textContent = "To earn";
        entry.append(label);
      }
      return entry;
    }));
    for (const marker of markers) marker.button.dataset.collected = String(progress.stamps.has(marker.id));
    world.dataset.observatoryOpen = String(progress.stamps.has("observatory"));
  }

  const canvasVisible = () => {
    const x = terrain.hub.col * map.width * scale;
    const y = terrain.hub.row * map.height * scale;
    return viewport.scrollLeft + viewportWidth >= x && viewport.scrollLeft <= x + map.width * scale &&
      viewport.scrollTop + viewportHeight >= y && viewport.scrollTop <= y + map.height * scale;
  };

  function tick(now) {
    const delta = Math.min(0.064, (now - (lastTime || now)) / 1000);
    lastTime = now;
    if (!paused && !mapDialog.open && !journal.open) {
      movePlayer(delta);
      for (const npc of characters) roam(npc, now, delta);
      const mounted = attractions.scenes.some(scene => scene.playing && (scene.id === "ferris-wheel" || scene.id === "carousel"));
      if (boarding !== mounted) {
        boarding = mounted;
        player.el.dataset.boarding = String(boarding);
      }
      attractions.tick(delta, canvasVisible(), !reduced.matches);
      activities.tick(delta);
      nearestInteraction();
    }
    requestAnimationFrame(tick);
  }

  function setPaused(value) {
    paused = value;
    pauseButton.textContent = paused ? "Resume" : "Pause";
    pauseButton.setAttribute("aria-pressed", String(paused));
    world.dataset.paused = String(paused);
    activities.setPaused(value);
    if (paused) {
      player.el.classList.remove("is-walking");
      keys.clear();
    }
  }

  function openDialog(dialog) {
    keys.clear();
    dialog.showModal();
  }

  document.getElementById("park-open-map").addEventListener("click", () => openDialog(mapDialog));
  document.getElementById("park-open-journal").addEventListener("click", () => openDialog(journal));
  for (const dialog of [mapDialog, journal]) {
    dialog.addEventListener("click", event => {
      if (event.target === dialog) dialog.close();
    });
  }
  pauseButton.addEventListener("click", () => {
    setPaused(!paused);
    if (!paused) focusMap();
  });
  actionButton.addEventListener("click", () => {
    if (!nearby) return;
    if (paused) setPaused(false);
    nearby.open();
  });

  const hasControl = target => target.closest?.("a, button, input, textarea, select, [contenteditable]");
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || mapDialog.open || journal.open) return;
    if (activities.keyboard(event)) {
      event.preventDefault();
      return;
    }
    if (hasControl(event.target)) return;
    if (event.code === "KeyE") {
      if (!event.repeat && nearby && !activities.visible) actionButton.click();
      return;
    }
    if (!directions[event.code]) return;
    event.preventDefault();
    if (paused) return;
    if (!keys.size) {
      cancelRoute();
      activities.close();
    }
    keys.add(event.code);
  });
  window.addEventListener("keyup", event => keys.delete(event.code));
  window.addEventListener("blur", () => keys.clear());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) keys.clear();
    lastTime = 0;
  });

  viewport.addEventListener("pointerdown", event => {
    if (hasControl(event.target) || !event.isPrimary || event.button !== 0) return;
    pan = {
      id: event.pointerId, x: event.clientX, y: event.clientY,
      left: viewport.scrollLeft, top: viewport.scrollTop, rect: viewport.getBoundingClientRect(),
    };
    viewport.setPointerCapture(event.pointerId);
  });
  viewport.addEventListener("pointermove", event => {
    if (pan?.id !== event.pointerId) return;
    const dx = event.clientX - pan.x;
    const dy = event.clientY - pan.y;
    if (!pan.moved && Math.hypot(dx, dy) < 6) return;
    if (!pan.moved) {
      pan.moved = true;
      viewport.dataset.panning = "true";
      cancelRoute();
      keys.clear();
    }
    viewport.scrollLeft = pan.left - dx;
    viewport.scrollTop = pan.top - dy;
  });
  function finishPan(event) {
    if (pan?.id !== event.pointerId) return;
    const gesture = pan;
    pan = null;
    delete viewport.dataset.panning;
    if (gesture.moved || event.type !== "pointerup") return;
    const point = {
      x: (event.clientX - gesture.rect.left + gesture.left) / scale,
      y: (event.clientY - gesture.rect.top + gesture.top) / scale,
    };
    const path = terrain.nearest(point);
    if (distance(path, point) > 156) return;
    if (paused) setPaused(false);
    activities.close();
    focusMap();
    walkTo(path);
  }
  for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) viewport.addEventListener(name, finishPan);

  updateProgress();
  updateHud();
  resize();
  new ResizeObserver(resize).observe(viewport);
  requestAnimationFrame(tick);
}
