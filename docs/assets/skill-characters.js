import {createTerrain, distance} from "./park-world.js?v=autonomous-park";
import {createAttractions, rideGuestPosition} from "./park-attractions.js?v=autonomous-park";
import {createActivities, loadProgress} from "./park-activities.js?v=pond";
import {createVillage} from "./park-village.js?v=pond";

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

function mountPark({catalog, map, village: data}) {
  const viewport = document.getElementById("park-viewport");
  const world = document.getElementById("park-map");
  const field = world.querySelector(".park-characters");
  const markerLayer = world.querySelector(".park-markers");
  const crossingLayer = world.querySelector(".park-crossings");
  const target = world.querySelector(".park-target");
  const hud = document.getElementById("park-location");
  const announcement = document.getElementById("park-announcement");
  const regions = document.getElementById("park-districts");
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
  let lastTime = 0;
  let scale = 1;
  let viewportWidth = 0;
  let viewportHeight = 0;
  let currentDistrict;
  let nearby;
  let activateAt = 0;
  let pan;
  let waypoints = [];
  let boarding = false;

  const spawn = terrain.worldPoint(terrain.hub, [768, 552]);
  const player = {
    ...spawn,
    el: world.querySelector(".park-player"),
    direction: 1,
  };
  const focusMap = () => viewport.focus({preventScroll: true});
  const activities = createActivities({progress, award, stationById});
  const village = createVillage({data, terrain, player, world, activities, walkTo, travel, positionMarker, focusMap, announce});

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
    // Frame the plaza pond beside the owl on a phone without clipping the spawn.
    const nearSpawn = Math.max(0, 1 - distance(player, spawn) / 500);
    const offset = nearSpawn * Math.min(viewportWidth * .15, Math.max(0, 465 * scale - viewportWidth / 2));
    viewport.scrollLeft = x * scale - viewportWidth / 2 + offset;
    viewport.scrollTop = y * scale - viewportHeight / 2;
  }

  function resize() {
    scale = world.clientWidth / terrain.width;
    viewportWidth = viewport.clientWidth;
    viewportHeight = viewport.clientHeight;
    place(player.el, player);
    for (const npc of characters) place(npc.element, npc);
    centerOn(player);
  }

  function updateHud() {
    const district = terrain.districtAt(player);
    if (district === currentDistrict) return;
    currentDistrict = district;
    hud.textContent = district.name;
    hud.style.setProperty("--district-color", district.color);
    for (const tile of regions.querySelectorAll("[data-region]")) {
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

  function checkVicinity(now) {
    if (village.engaged || activities.id === "village") return;
    let closest;
    let best = 78;
    for (const marker of markers) {
      const length = distance(player, marker.stop);
      if (length >= best) continue;
      best = length;
      closest = marker;
    }
    if (closest !== nearby) {
      if (activities.id === nearby?.id) activities.close();
      nearby = closest;
      activateAt = closest ? now + 240 : 0;
    }
    if (nearby && activateAt && now >= activateAt) {
      activateAt = 0;
      nearby.open();
    }
    for (const npc of characters) {
      if (npc.drag || npc.visit?.scene || progress.skills.has(npc.skill.name)) continue;
      if (distance(player, npc) < 58) greet(npc, !nearby);
    }
  }

  function cancelRoute() {
    village.cancel();
    waypoints = [];
    target.hidden = true;
  }

  function stepToward(actor, next, stride) {
    const gap = distance(actor, next);
    if (gap <= stride) return {x: next.x, y: next.y, arrived: true};
    return {x: actor.x + (next.x - actor.x) * stride / gap, y: actor.y + (next.y - actor.y) * stride / gap};
  }

  function walkTo(point) {
    keys.clear();
    const path = terrain.route(player, point);
    if (!path.length) return;
    waypoints = path.filter((step, index) => !index || distance(step, path[index - 1]) > 1);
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
    if (moving && !length && !waypoints.length) target.hidden = true;
  }

  function travel(district) {
    activities.close();
    cancelRoute();
    keys.clear();
    nearby = undefined;
    activateAt = 0;
    setPlayer(terrain.worldPoint(district, [768, 528]));
    centerOn(player);
    viewport.scrollIntoView({block: "nearest"});
    focusMap();
  }

  function addMarker({id, name, district, position, stop, open, scene}) {
    const sign = document.createElement("span");
    sign.className = "park-landmark" + (scene ? " park-landmark--ride" : " park-landmark--station");
    sign.dataset[scene ? "attraction" : "station"] = id;
    sign.textContent = name;
    const anchor = terrain.worldPoint(district, position);
    positionMarker(sign, anchor);
    markerLayer.append(sign);
    const marker = {
      id, sign, district, scene, anchor, stop: terrain.worldPoint(district, stop), open,
    };
    markers.push(marker);
  }

  for (const scene of attractions.scenes) {
    addMarker({
      id: scene.id, name: scene.label, district: terrain.hub,
      position: scene.marker, stop: scene.stop, scene,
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
    if (progress.stamps.has(activity.id)) return;
    progress.stamps.add(activity.id);
    progress.save();
    updateProgress();
  }

  function greet(npc, show = true) {
    if (show) village.cancel();
    if (!progress.skills.has(npc.skill.name)) {
      progress.skills.add(npc.skill.name);
      progress.save();
      updateProgress();
    }
    npc.waitUntil = performance.now() + 720;
    npc.element.classList.remove("is-greeting");
    npc.animation?.cancel();
    npc.element.classList.add("is-greeting");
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
      npc.element.classList.remove("is-greeting");
      pose(npc, 0);
    }, 650);
    if (show && !nearby) activities.openSkill(npc.skill);
  }

  function pose(npc, index) {
    if (npc.frames < 2 || npc.pose === index) return;
    npc.pose = index;
    npc.element.style.setProperty("--sprite-y", index * 100 / (npc.frames - 1) + "%");
  }

  function positionNpc(npc, point) {
    npc.x = Math.max(26, Math.min(point.x, terrain.width - 26));
    npc.y = Math.max(50, Math.min(point.y, terrain.height - 20));
    place(npc.element, npc);
  }

  function returnToTrail(npc) {
    npc.tour = null;
    npc.goal = null;
    npc.target = terrain.nearest(npc, terrain.districtAt(npc));
    npc.previous = null;
    npc.waitUntil = performance.now() + 240;
  }

  const rideMarkers = markers.filter(mark => mark.scene);

  function tourTo(npc, point, goal = null) {
    const path = terrain.route(npc, point);
    if (!path.length) return;
    npc.target = path.shift();
    npc.tour = path;
    npc.goal = goal;
  }

  function leaveVisit(npc) {
    const mark = npc.visit?.mark;
    if (mark && !mark.scene) {
      mark.workers = Math.max(0, mark.workers - 1);
      mark.sign.dataset.working = String(mark.workers > 0);
    }
    delete npc.element.dataset.ride;
    npc.element.classList.remove("is-riding");
    npc.visit = null;
  }

  function beginVisit(npc, mark, now) {
    const scene = mark.scene;
    npc.visit = {mark, scene, until: now + (scene ? 6400 : 4200)};
    npc.nextOuting = now + 15500 + npc.index * 1700;
    pose(npc, 0);
    if (scene) {
      npc.element.dataset.ride = scene.id;
      npc.element.classList.toggle("is-riding", scene.id === "ferris-wheel" || scene.id === "carousel");
      if (scene.id === "pond") scene.feed = {duck: npc.index % 2, time: 1.4};
    } else {
      mark.workers = (mark.workers ?? 0) + 1;
      mark.sign.dataset.working = "true";
    }
  }

  function roam(npc, now, delta) {
    if (npc.drag) {
      if (npc.drag.target) {
        positionNpc(npc, npc.drag.target);
        npc.drag.target = null;
      }
      return;
    }
    if (npc.visit) {
      const {mark, scene, until} = npc.visit;
      if (now < until) {
        if (scene) positionNpc(npc, terrain.worldPoint(terrain.hub, rideGuestPosition(scene, npc.index)));
        return;
      }
      leaveVisit(npc);
      if (scene) {
        positionNpc(npc, mark.stop);
        tourTo(npc, npc.home);
      } else {
        returnToTrail(npc);
      }
      return;
    }
    if (now < npc.waitUntil || npc.hover || npc.element.matches(":focus-visible")) return;
    if (!npc.tour && now >= npc.nextOuting) {
      const ride = rideMarkers[(npc.index + npc.outings) % rideMarkers.length];
      const marker = npc.outings % 2 === 0 ? npc.station ?? ride : ride;
      npc.outings += 1;
      tourTo(npc, marker.stop, marker);
    }
    const current = npc.target;
    const point = stepToward(npc, current, delta * npc.speed * (reduced.matches ? .7 : 1));
    if (Math.abs(point.x - npc.x) > .05) npc.element.classList.toggle("is-facing-left", point.x < npc.x);
    positionNpc(npc, point);
    if (point.arrived) {
      if (npc.tour?.length) {
        npc.target = npc.tour.shift();
        return;
      }
      if (npc.tour) {
        if (npc.goal) {
          const goal = npc.goal;
          npc.tour = null;
          npc.goal = null;
          beginVisit(npc, goal, now);
        } else {
          returnToTrail(npc);
          pose(npc, 0);
        }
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
    const {element} = npc;
    element.addEventListener("pointerenter", event => {
      if (event.pointerType === "mouse") npc.hover = true;
    });
    element.addEventListener("pointerleave", () => { npc.hover = false; });
    element.addEventListener("pointerdown", event => {
      if (!event.isPrimary || event.button !== 0) return;
      npc.drag = {id: event.pointerId, clientX: event.clientX, clientY: event.clientY, x: npc.x, y: npc.y};
      element.setPointerCapture(event.pointerId);
    });
    element.addEventListener("pointermove", event => {
      const drag = npc.drag;
      if (!drag || drag.id !== event.pointerId) return;
      const dx = event.clientX - drag.clientX;
      const dy = event.clientY - drag.clientY;
      if (!drag.moved && Math.hypot(dx, dy) < 5) return;
      if (!drag.moved) {
        drag.moved = true;
        cancelRoute();
        keys.clear();
        leaveVisit(npc);
        npc.animation?.cancel();
        element.classList.remove("is-greeting");
        element.classList.add("is-dragging");
        pose(npc, 0);
      }
      drag.target = {x: drag.x + dx / scale, y: drag.y + dy / scale};
    });
    const release = event => {
      const drag = npc.drag;
      if (drag?.id !== event.pointerId) return;
      npc.drag = null;
      npc.hover = false;
      element.classList.remove("is-dragging");
      if (event.type === "pointerup" && !drag.moved) greet(npc);
      else {
        if (drag.target) positionNpc(npc, drag.target);
        returnToTrail(npc);
        npc.nextOuting = performance.now() + 6000;
      }
    };
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) element.addEventListener(name, release);
    element.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        greet(npc);
        return;
      }
      const direction = event.code.startsWith("Arrow") && directions[event.code];
      if (!direction) return;
      event.preventDefault();
      leaveVisit(npc);
      positionNpc(npc, {x: npc.x + direction[0] * 23, y: npc.y + direction[1] * 23});
      npc.keyboardMove = true;
    });
    element.addEventListener("blur", () => {
      if (!npc.keyboardMove) return;
      npc.keyboardMove = false;
      returnToTrail(npc);
    });
  }

  const fallbackDistrict = terrain.districts.find(district => district.id === "workshop") ?? terrain.hub;
  const districtCounts = new Map();
  let startingGuest = 0;
  const characters = catalog.skills.map((skill, index) => {
    const district = terrain.districts.find(place => place.id === skill.district) ?? fallbackDistrict;
    const count = districtCounts.get(district) ?? 0;
    districtCounts.set(district, count + 1);
    const spots = district.npcStarts;
    const [x, y] = spots[count % spots.length];
    const home = terrain.nearest(terrain.worldPoint(district, [x + Math.floor(count / spots.length) * 55, y]), district);
    const origin = skill.festivalVisit ? terrain.nearest(terrain.worldPoint(terrain.hub, skill.festivalVisit), terrain.hub) : home;
    const sprite = spriteInfo(skill, catalog.atlas);
    const element = document.createElement("div");
    element.tabIndex = 0;
    element.setAttribute("role", "group");
    element.className = "park-character" + (sprite.icon ? " is-icon" : "");
    element.dataset.skill = skill.name;
    element.setAttribute("aria-label", skill.name + " character");
    element.setAttribute("aria-describedby", "park-character-instructions");
    element.style.setProperty("--sprite-image", 'url("' + asset(sprite.file) + '")');
    if (!sprite.icon) {
      element.style.setProperty("--sprite-size", sprite.columns * 100 + "% " + sprite.frames * 100 + "%");
      element.style.setProperty("--sprite-x", (sprite.columns > 1 ? sprite.column * 100 / (sprite.columns - 1) : 50) + "%");
      element.style.setProperty("--sprite-y", "0%");
    }
    if (skill.color) element.style.setProperty("--spark-color", skill.color);
    element.innerHTML = '<span class="park-character__shadow" aria-hidden="true"></span>' +
      '<span class="park-character__art" aria-hidden="true"><span class="park-character__sprite"></span></span>' +
      '<span class="park-character__spark" aria-hidden="true"></span>' +
      '<span class="park-character__name" aria-hidden="true"></span>';
    element.querySelector(".park-character__name").textContent = skill.name;
    field.append(element);
    const npc = {
      x: origin.x, y: origin.y, target: origin.edge[index % 2], skill, district, element, home, index,
      station: markers.find(mark => !mark.scene && mark.district === district),
      art: element.querySelector(".park-character__art"),
      frames: sprite.frames, pose: 0, phase: index % 2,
      speed: 94 + index % 3 * 11, waitUntil: 0, outings: 0,
      nextOuting: performance.now() + 7600 + index * 910,
    };
    if (skill.festivalVisit) {
      const ride = rideMarkers[startingGuest % rideMarkers.length];
      startingGuest += 1;
      tourTo(npc, ride.stop, ride);
    }
    bindNpc(npc);
    return npc;
  });

  regions.style.setProperty("--district-columns", terrain.cols);
  for (const district of terrain.districts) {
    const link = document.createElement("a");
    link.href = "#park-viewport";
    link.dataset.region = district.id;
    link.style.setProperty("--district-color", district.color);
    link.style.gridArea = (district.row + 1) + " / " + (district.col + 1);
    const preview = document.createElement("img");
    preview.src = world.querySelector('[data-district="' + district.id + '"]').src;
    preview.alt = "";
    preview.loading = "lazy";
    const name = document.createElement("strong");
    name.textContent = district.name;
    const caption = document.createElement("small");
    caption.textContent = district.caption;
    link.append(preview, name, caption);
    link.addEventListener("click", event => {
      event.preventDefault();
      travel(district);
    });
    regions.append(link);
  }

  for (const npc of characters) {
    const link = document.createElement("a");
    link.href = "#park-viewport";
    link.dataset.resident = npc.skill.name;
    link.setAttribute("aria-label", "Find " + npc.skill.name);
    const icon = document.createElement("img");
    icon.src = asset(npc.skill.icon);
    icon.alt = "";
    const info = document.createElement("span");
    const name = document.createElement("strong");
    name.textContent = npc.skill.name;
    const status = document.createElement("small");
    status.dataset.residentStatus = "";
    info.append(name, status);
    link.append(icon, info);
    link.addEventListener("click", event => {
      event.preventDefault();
      const destination = npc.visit?.mark.stop ?? npc;
      travel(terrain.districtAt(destination));
      npc.waitUntil = performance.now() + 3500;
      announce("Looking for " + npc.skill.name);
      walkTo(destination);
    });
    npc.journalLink = link;
    document.getElementById("park-roster").append(link);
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
      npc.journalLink.dataset.visited = String(visited);
      npc.journalLink.querySelector("[data-resident-status]").textContent = visited ? "Met" : npc.district.name;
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
    for (const marker of markers) marker.sign.dataset.collected = String(progress.stamps.has(marker.id));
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
    movePlayer(delta);
    for (const npc of characters) roam(npc, now, delta);
    village.tick(delta, now, !waypoints.length);
    checkVicinity(now);
    attractions.tick(delta, canvasVisible(), !reduced.matches);
    activities.tick(delta);
    const mounted = !keys.size && !waypoints.length && attractions.scenes.some(scene =>
      scene.playing && (scene.id === "ferris-wheel" || scene.id === "carousel"));
    if (boarding !== mounted) {
      boarding = mounted;
      player.el.dataset.boarding = String(boarding);
    }
    requestAnimationFrame(tick);
  }

  const hasControl = target => target.closest?.("a, .park-character, input, textarea, select, [contenteditable]");
  document.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "Escape") {
      cancelRoute();
      activities.close();
      return;
    }
    if (hasControl(event.target)) return;
    if ((event.code === "Space" || event.code === "KeyE") && !event.repeat && village.action()) {
      event.preventDefault();
      return;
    }
    if (!directions[event.code]) return;
    event.preventDefault();
    if (!keys.size) cancelRoute();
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
    if (village.fishing) {
      village.action();
      return;
    }
    village.cancel();
    const point = {
      x: (event.clientX - gesture.rect.left + gesture.left) / scale,
      y: (event.clientY - gesture.rect.top + gesture.top) / scale,
    };
    const landmark = markers.find(mark => distance(mark.anchor, point) < 61 ||
      (mark.scene && distance(terrain.worldPoint(mark.district, mark.scene.center), point) < 123));
    if (landmark) {
      focusMap();
      walkTo(landmark.stop);
      return;
    }
    const path = terrain.nearest(point);
    if (distance(path, point) > 156) return;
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
