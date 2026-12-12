import {distance} from "./park-world.js?v=autonomous-park";

const icon = id => "/assets/skills/" + id + ".png";
const key = "wintenboy.village.v1";
const amount = (n, max = 9999) => Number.isInteger(n) && n > 0 ? Math.min(max, n) : 0;

// Keep collecting independent from the existing skill journal and achievement stamps.
export function openBag({items, villagers, spots}, warn, storage) {
  let data = {}, previous = null, writable = true;
  try {
    storage ??= window.localStorage;
    for (const slot of [key, key + ".bak"]) {
      const raw = storage.getItem(slot);
      if (!raw) continue;
      try {
        const candidate = JSON.parse(raw);
        if (candidate?.version > 1) { writable = false; break; }
        if (candidate?.version !== 1 || !candidate.bag || !candidate.hearts) continue;
        data = candidate;
        previous = raw;
        if (slot !== key) warn("Recovered the last saved inventory.");
        break;
      } catch { /* Try the previous complete snapshot. */ }
    }
  } catch { writable = false; }
  if (!writable) warn("Your bag will last for this visit only.");
  const make = (list, read) => Object.fromEntries(list.map(id => [id, read(id)]));
  const ids = Object.keys(items);
  const bag = make(ids, id => amount(data.bag?.[id]));
  const best = make(ids, id => amount(data.best?.[id], items[id].cm?.[1] ?? 0));
  const hearts = make(villagers.map(v => v.id), id =>
    amount(data.hearts?.[id], villagers.find(v => v.id === id).requests.length));
  const ready = make(spots.filter(s => s.item).map(s => s.id), id =>
    Math.min(Number(data.ready?.[id]) || 0, Date.now() + 30000));
  const dry = make(spots.filter(s => s.fish).map(s => s.id), id => amount(data.dry?.[id], 3));
  function save() {
    if (!writable) return;
    const next = JSON.stringify({version: 1, bag, hearts, best, ready, dry});
    try {
      if (previous) storage.setItem(key + ".bak", previous);
      storage.setItem(key, next);
      previous = next;
    } catch {
      writable = false;
      warn("Your new items will last for this visit only.");
    }
  }
  return {
    bag, best, hearts, ready,
    harvest(spot, now) {
      if (ready[spot.id] > now) return 0;
      const count = hearts.maple ? 2 : 1;
      bag[spot.item] += count;
      ready[spot.id] = now + 30000;
      save();
      return count;
    },
    fish(spot, random = Math.random) {
      const rare = dry[spot.id] >= 3 || random() < (hearts.nori ? .4 : .18);
      dry[spot.id] = rare ? 0 : dry[spot.id] + 1;
      const id = spot.fish[Number(rare)];
      const [low, high] = items[id].cm;
      const size = low + Math.floor(random() * (high - low + 1));
      const record = best[id] < size;
      bag[id]++;
      best[id] = Math.max(size, best[id]);
      save();
      return {id, size, record};
    },
    deliver(resident, step) {
      const request = resident.requests[step];
      if (!request || hearts[resident.id] !== step || !bag[request[0]]) return false;
      bag[request[0]]--;
      hearts[resident.id]++;
      save();
      return true;
    },
  };
}

function link(label, visit) {
  const el = document.createElement("a");
  el.href = "#park-viewport";
  el.setAttribute("aria-label", label);
  el.addEventListener("click", event => {
    event.preventDefault();
    visit();
  });
  return el;
}

export function createVillage({data, terrain, player, world, activities, walkTo, travel, positionMarker, focusMap, announce}) {
  const {items, spots, villagers} = data;
  const store = openBag(data, message => {
    const notice = document.getElementById("village-save");
    notice.hidden = false;
    notice.textContent = message;
  });
  const {bag, best, hearts, ready} = store;
  const line = world.querySelector(".fishing-line");
  const hover = matchMedia("(hover: hover)");
  const layer = world.querySelector(".village-spots");
  const count = document.getElementById("bag-count");
  const district = id => terrain.districts.find(d => d.id === id);
  const point = (entry, coordinates) => terrain.worldPoint(district(entry.district), coordinates);
  const message = (name, text, hint = "", seconds = 4) => {
    activities.message("village", name, text, hint, seconds);
    announce(name + ". " + text + " " + hint);
  };
  let visit = null, fishing = null, conversation = null, lastSecond = -1;
  const spotsById = new Map();
  const itemLinks = new Map();
  const friends = [];
  function cancel() {
    if (fishing) delete fishing.spot.el.dataset.cast;
    fishing = conversation = visit = null;
    line.setAttribute("hidden", "");
    if (activities.id === "village") activities.close();
  }

  function approach(entry, warp = false) {
    if (!warp && fishing && fishing.spot === entry) return reel();
    if (!warp && conversation?.friend === entry) return talk(entry, true);
    cancel();
    activities.close();
    if (warp) travel(district(entry.district));
    focusMap();
    visit = entry;
    walkTo(entry.stop ?? entry);
  }

  for (const spot of spots) {
    const entry = {...spot, at: point(spot, spot.at), stop: point(spot, spot.stop)};
    const el = link(spot.fish ? "Fish at " + spot.name : "Gather at " + spot.name, () => approach(entry));
    el.className = "village-spot";
    el.dataset.spot = spot.id;
    el.style.setProperty("--item", "url(" + icon(spot.item ?? spot.fish[0]) + ")");
    el.innerHTML = '<span class="spot-art"></span><span class="spot-hint"></span>';
    positionMarker(el, entry.at);
    layer.append(el);
    entry.el = el;
    entry.hint = el.lastElementChild;
    spotsById.set(entry.id, entry);
  }
  for (const friend of villagers) {
    const route = friend.route.map(pair => point(friend, pair));
    const actor = {...friend, ...route[0], route, step: 0, pause: 0, path: []};
    const el = link("Talk to " + friend.name, () => approach(actor));
    el.className = "village-friend";
    el.dataset.friend = friend.id;
    el.style.setProperty("--face", "url(" + icon(friend.id + "-walk") + ")");
    el.innerHTML = '<span class="friend-sprite"></span><span class="friend-name"></span>';
    el.lastElementChild.textContent = friend.name;
    actor.el = el;
    positionMarker(el, actor);
    layer.append(el);
    actor.card = link("Find " + friend.name, () => approach(actor, true));
    actor.card.style.setProperty("--face", el.style.getPropertyValue("--face"));
    actor.card.innerHTML = '<span class="friend-sprite"></span><strong></strong><small></small><span class="friend-hearts"></span>';
    actor.card.querySelector("strong").textContent = friend.name;
    document.getElementById("neighbors").append(actor.card);
    friends.push(actor);
  }
  for (const [id, item] of Object.entries(items)) {
    const spot = spotsById.get(item.source);
    const el = link("Find " + item.name + " at " + spot.name, () => approach(spot, true));
    const img = document.createElement("img");
    img.alt = "";
    img.src = icon(id);
    el.append(img, document.createElement("strong"), document.createElement("small"));
    document.getElementById("bag-items").append(el);
    itemLinks.set(id, el);
  }

  function updateSpots(now) {
    for (const {id, item, el, hint} of spotsById.values()) {
      if (!item) { hint.textContent = "Fish"; continue; }
      const remaining = Math.ceil((ready[id] - now) / 1000);
      el.dataset.resting = String(remaining > 0);
      hint.textContent = remaining > 0 ? remaining + "s" : items[item].name;
    }
  }

  function refresh() {
    const species = Object.values(items).filter(i => i.cm).length;
    const found = Object.values(best).filter(Boolean).length;
    document.getElementById("catch-record").textContent = found + " / " + species + " fish species";
    count.textContent = Object.values(bag).reduce((a, b) => a + b, 0);
    for (const [id, el] of itemLinks) {
      el.querySelector("strong").textContent = items[id].name + " ×" + bag[id];
      el.querySelector("small").textContent = best[id] ? "Best " + best[id] + " cm" : spotsById.get(items[id].source).name;
      el.dataset.empty = String(!bag[id]);
      el.setAttribute("aria-label", el.querySelector("strong").textContent + ". Visit " + spotsById.get(items[id].source).name);
    }
    for (const friend of friends) {
      const n = hearts[friend.id], request = friend.requests[n];
      const want = request?.[0];
      friend.el.dataset.ready = String(!!bag[want]);
      friend.card.querySelector("small").textContent = request ?
        (bag[want] ? "Deliver " : "Find ") + items[want].name : "Best friends";
      friend.card.querySelector(".friend-hearts").textContent = "♥".repeat(n) + "♡".repeat(friend.requests.length - n);
      friend.card.title = (n ? friend.gift + " " : "") + "Visit " + district(friend.district).name;
    }
    updateSpots(Date.now());
    const gifts = document.getElementById("village-gifts");
    gifts.textContent = friends.filter(f => hearts[f.id]).map(f => f.gift).join(" ");
    gifts.hidden = !gifts.textContent;
    player.el.classList.toggle("is-crowned", friends.every(f => hearts[f.id] === f.requests.length));
  }

  function talk(friend, handOver) {
    const step = hearts[friend.id];
    const request = friend.requests[step];
    if (handOver && conversation?.step === step && store.deliver(friend, step)) {
      conversation = null;
      friend.pause = 3;
      refresh();
      message(friend.name + "  ♥", request[2], player.el.classList.contains("is-crowned") ?
        "All neighbors befriended! Your owl earned a crown." : step === 0 ? friend.gift : "Friendship +1", 5);
      return;
    }
    if (!request) {
      conversation = null;
      friend.pause = 3;
      message(friend.name + "  ♥♥♥", "Welcome back, friend! How's the park today?", friend.gift);
      return;
    }
    const id = request[0];
    conversation = {friend, step, time: 12};
    message(friend.name, request[1], bag[id] ?
      "Tap me again or press E to give one " + items[id].name.toLowerCase() + "." :
      "Find it at " + spotsById.get(items[id].source).name + " · Check your bag for directions.", 12);
  }

  // A cast has one bite window. Only input during that window can add a catch.
  function cast(spot) {
    const x = player.x, y = player.y - 23, {x: tx, y: ty} = spot.at;
    const tip = (tx < x ? -56 : 56) + x;
    line.children[0].setAttribute("d", "M"+x+" "+y+" L"+tip+" "+(y-48));
    line.children[1].setAttribute("d", "M"+tip+" "+(y-48)+" Q"+tip+" "+ty+" "+tx+" "+ty);
    line.removeAttribute("hidden");
    spot.el.dataset.cast = "waiting";
    fishing = {spot, remaining: 1.5 + Math.random() * 1.6, bite: false};
    message(spot.name, "Watch the float…", "Wait for the splash, then tap or press Space.", 0);
  }
  function collect(id, origin) {
    const loot = document.createElement("img");
    loot.className = "village-loot";
    loot.src = icon(id);
    loot.alt = "";
    positionMarker(loot, player);
    layer.append(loot);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      const scale = world.clientWidth / terrain.width;
      loot.animate([
        {translate: (origin.x - player.x) * scale + "px " + ((origin.y - player.y) * scale + 65) + "px", scale: .6},
        {translate: "0 -16px", scale: 1.15, offset: .44},
        {translate: "0 0", scale: 1, offset: .72},
        {translate: "0 -12px", opacity: 0},
      ], {duration: 1250, easing: "ease-out", fill: "forwards"});
    }
    setTimeout(() => loot.remove(), 1300);
  }
  function reel() {
    const {spot, bite} = fishing;
    cancel();
    if (!bite) {
      message("Too soon!", "Wait for the float to dip.", "Tap the fish to cast again.");
      return;
    }
    const {id, size, record} = store.fish(spot);
    collect(id, spot.at);
    refresh();
    message(items[id].name + " · " + size + " cm", record ? "New personal best!" : "You caught one!",
      "In your bag ×" + bag[id] + " · Tap the fish to cast again.");
  }
  function gather(spot) {
    const n = store.harvest(spot, Date.now());
    refresh();
    if (n) {
      collect(spot.item, spot.at);
      message(items[spot.item].name + "  +" + n, "In your bag ×" + bag[spot.item], "Check your neighbors' requests.");
    }
    else message(spot.name, "Come back in " + spot.hint.textContent + ".");
  }

  function stroll(friend, delta, now) {
    friend.pause = Math.max(0, friend.pause - delta);
    const still = friend === visit || friend === conversation?.friend || friend.pause || friend.el.matches(":focus-visible") ||
      (hover.matches && friend.el.matches(":hover"));
    if (still) {
      friend.el.style.setProperty("--pose", friend === conversation?.friend ? "100%" : "0%");
      return;
    }
    if (!friend.path.length) {
      friend.step = (friend.step + 1) % friend.route.length;
      friend.path = terrain.route(friend, friend.route[friend.step]);
    }
    const target = friend.path[0];
    if (!target) return;
    const gap = distance(friend, target), stride = delta * 74;
    if (gap <= stride) {
      friend.x = target.x;
      friend.y = target.y;
      friend.path.shift();
      if (!friend.path.length) friend.pause = 1.8;
    } else {
      if (Math.abs(target.x - friend.x) > 1) friend.el.dataset.left = String(target.x < friend.x);
      friend.x += (target.x - friend.x) * stride / gap;
      friend.y += (target.y - friend.y) * stride / gap;
    }
    friend.el.style.setProperty("--pose", Math.floor(now / 185) % 2 ? "33.333%" : "66.667%");
    positionMarker(friend.el, friend);
  }

  function tick(delta, now, arrived) {
    for (const friend of friends) stroll(friend, delta, now);
    if (lastSecond !== Math.floor(now / 1000)) {
      lastSecond = Math.floor(now / 1000);
      updateSpots(Date.now());
    }
    if (visit && arrived) {
      const target = visit;
      visit = null;
      if (distance(player, target.stop ?? target) > 36) return;
      if (target.fish) cast(target);
      else if (target.item) gather(target);
      else talk(target, false);
    }
    if (conversation) {
      conversation.time -= delta;
      if (conversation.time <= 0 || distance(player, conversation.friend) > 100) cancel();
    }
    if (!fishing) return;
    fishing.remaining -= delta;
    if (fishing.remaining > 0) return;
    if (fishing.bite) {
      cancel();
      message("It got away!", "Try reeling in as soon as the float dips.", "Tap the fish to cast again.");
    } else {
      fishing.bite = true;
      fishing.remaining = hearts.pip ? 2.7 : 1.85;
      fishing.spot.el.dataset.cast = "bite";
      message("A bite!", "Tap now or press Space!", "", 0);
    }
  }

  function action() {
    if (fishing) reel();
    else if (conversation) talk(conversation.friend, true);
    else {
      const closest = [...friends, ...spotsById.values()].map(entry =>
        ({entry, gap: distance(player, entry.stop ?? entry)})).sort((a,b) => a.gap - b.gap)[0];
      if (closest.gap > 135) return false;
      approach(closest.entry);
    }
    return true;
  }

  refresh();
  return {tick, action, cancel, get engaged() { return !!(visit || conversation || fishing); },
    get fishing() { return !!fishing; }};
}
