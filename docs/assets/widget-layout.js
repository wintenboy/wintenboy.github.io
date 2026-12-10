const sizes = new Map([["small", "Small"], ["wide", "Wide"], ["large", "Large"]]);

function button(label, className) {
  const element = document.createElement("button");
  element.type = "button";
  element.className = className;
  element.textContent = label;
  return element;
}

function readLayout(key) {
  try {
    const value = JSON.parse(localStorage.getItem(key) || "{}");
    return value && typeof value === "object" ? value : {};
  } catch {
    return {};
  }
}

function applySaved(group, layout) {
  const available = new Map(group.original.map(item => [item.id, item]));
  group.original.forEach(item => { item.size = item.defaultSize; });
  group.items = [];
  for (const entry of Array.isArray(layout) ? layout : []) {
    const item = available.get(entry?.id);
    if (!item) continue;
    item.size = sizes.has(entry.size) ? entry.size : item.defaultSize;
    group.items.push(item);
    available.delete(item.id);
  }
  group.items.push(...available.values());
}

function isCustomized(group) {
  return group.items.some((item, index) => item !== group.original[index] || item.size !== item.defaultSize);
}

function makeGroup(grid) {
  const wrapsCards = grid.classList.contains("bento-grid");
  const original = Array.from(grid.children).map((card, index) => {
    const name = card.dataset.widgetName || card.querySelector("h2, h3")?.textContent.trim() || card.dataset.widget || "Widget";
    const id = card.dataset.widget || name + "-" + index;
    const shell = wrapsCards || card.matches("a") ? document.createElement("div") : card;
    const face = card.matches("a") ? card : card.querySelector("summary, a[href]");
    const defaultSize = sizes.has(card.dataset.widgetDefaultSize) ? card.dataset.widgetDefaultSize : "small";
    return {id, name, card, shell, face, defaultSize, size: defaultSize};
  });
  return {key: grid.dataset.widgetGrid, original, items: [...original], grid};
}

function mountEditor(root) {
  const groups = Array.from(root.querySelectorAll("[data-widget-grid]"), makeGroup);
  if (!groups.length) return;
  const key = "wintenboy-widget-layout:" + (location.pathname.replace(/\/+$/, "") || "/");
  const listeners = new AbortController();
  const bound = {signal: listeners.signal};
  const toolbar = document.createElement("div");
  toolbar.className = "widget-toolbar";
  const edit = button("Edit layout", "widget-toolbar__toggle");
  edit.setAttribute("aria-pressed", "false");
  const reset = button("Reset layout", "widget-toolbar__action");
  const cancel = button("Cancel", "widget-toolbar__action");
  const status = document.createElement("span");
  status.className = "widget-layout-status";
  status.setAttribute("role", "status");
  toolbar.append(reset, cancel, edit, status);
  const about = root.querySelector(".about-section");
  if (about) about.prepend(toolbar);
  else groups[0].grid.before(toolbar);

  let editing = false;
  let previous = {};
  let drag;

  function readCurrent() {
    return Object.fromEntries(groups.filter(isCustomized).map(group =>
      [group.key, group.items.map(item => ({id: item.id, size: item.size}))]));
  }

  function renderGroup(group) {
    const custom = editing || isCustomized(group);
    group.grid.classList.toggle("widget-layout", custom);
    const nodes = group.items.map(item => {
      const {card, shell, controls, select} = item;
      const node = custom ? shell : card;
      if (shell !== card) {
        if (custom && card.parentElement !== shell) shell.prepend(card);
        if (!custom && card.parentElement === shell) {
          shell.before(card);
          shell.remove();
        }
      }
      node.classList.toggle("widget-item", custom);
      if (custom) node.dataset.widgetSize = item.size;
      else delete node.dataset.widgetSize;
      if (editing) {
        select.value = item.size;
        if (controls.parentElement !== node) node.append(controls);
      } else {
        controls.remove();
      }
      return node;
    });
    for (const [index, node] of nodes.entries()) {
      if (group.grid.children[index] !== node) group.grid.insertBefore(node, group.grid.children[index] || null);
    }
  }

  function render() {
    root.toggleAttribute("data-widgets-editing", editing);
    edit.textContent = editing ? "Done" : "Edit layout";
    edit.setAttribute("aria-pressed", String(editing));
    cancel.hidden = reset.hidden = !editing;
    groups.forEach(renderGroup);
  }

  function move(group, item, target) {
    const from = group.items.indexOf(item);
    const to = group.items.indexOf(target);
    if (from === to || to < 0) return;
    group.items.splice(from, 1);
    group.items.splice(to, 0, item);
    renderGroup(group);
    item.face?.focus({preventScroll: true});
    status.textContent = item.name + " moved to position " + (to + 1) + ".";
  }

  function clearDrag() {
    if (!drag) return;
    const {item, group, pointer, target, frame} = drag;
    drag = null;
    cancelAnimationFrame(frame);
    item.shell.style.removeProperty("translate");
    item.shell.classList.remove("is-widget-grabbed");
    target?.shell.classList.remove("is-widget-drop-target");
    if (group.grid.hasPointerCapture(pointer)) group.grid.releasePointerCapture(pointer);
  }

  function targetAt() {
    const {group, item, x, y} = drag;
    const hit = document.elementFromPoint(x, y);
    if (!group.grid.contains(hit)) return null;
    const direct = group.items.find(candidate => candidate.shell === hit.closest(".widget-item"));
    if (direct) return direct === item ? null : direct;

    // Allow drops in the gutters by snapping to the closest widget.
    let nearest = null;
    let distance = Infinity;
    for (const candidate of group.items) {
      if (candidate === item) continue;
      const rect = candidate.shell.getBoundingClientRect();
      const gap = Math.hypot(Math.max(rect.left - x, x - rect.right, 0), Math.max(rect.top - y, y - rect.bottom, 0));
      if (gap < distance) {
        nearest = candidate;
        distance = gap;
      }
    }
    return distance <= 34 ? nearest : null;
  }

  function positionDrag() {
    const {item, scale, x, y, startX, startY, scrollX, scrollY} = drag;
    item.shell.style.translate = `${(x - startX + window.scrollX - scrollX) / scale}px ${(y - startY + window.scrollY - scrollY) / scale}px`;
    const target = targetAt();
    if (target === drag.target) return;
    drag.target?.shell.classList.remove("is-widget-drop-target");
    drag.target = target;
    target?.shell.classList.add("is-widget-drop-target");
  }

  function autoScrollDrag() {
    const edge = 54;
    const speed = drag.y < edge ? -14 : drag.y > innerHeight - edge ? 14 : 0;
    if (speed) {
      window.scrollBy({top: speed, behavior: "instant"});
      positionDrag();
    }
    drag.frame = requestAnimationFrame(autoScrollDrag);
  }

  function addDragListeners(group) {
    const {grid} = group;
    grid.addEventListener("pointerdown", event => {
      if (!editing || drag || event.button !== 0 || !event.isPrimary || event.target.closest(".widget-controls")) return;
      const shell = event.target.closest(".widget-item");
      const item = group.items.find(candidate => candidate.shell === shell);
      if (!item) return;
      const rect = shell.getBoundingClientRect();
      drag = {
        group, item, pointer: event.pointerId, startX: event.clientX, startY: event.clientY,
        x: event.clientX, y: event.clientY, scrollX: window.scrollX, scrollY: window.scrollY,
        scale: rect.width / shell.offsetWidth || 1, target: null, moving: false, frame: 0,
      };
      grid.setPointerCapture(event.pointerId);
    }, bound);

    grid.addEventListener("pointermove", event => {
      if (event.pointerId !== drag?.pointer) return;
      drag.x = event.clientX;
      drag.y = event.clientY;
      if (!drag.moving) {
        if (Math.hypot(drag.x - drag.startX, drag.y - drag.startY) < 5) return;
        drag.moving = true;
        drag.item.shell.classList.add("is-widget-grabbed");
        drag.frame = requestAnimationFrame(autoScrollDrag);
      }
      positionDrag();
    }, bound);

    grid.addEventListener("pointerup", event => {
      if (event.pointerId !== drag?.pointer) return;
      drag.x = event.clientX;
      drag.y = event.clientY;
      const {item, moving} = drag;
      const target = moving ? targetAt() : null;
      clearDrag();
      if (target) move(group, item, target);
    }, bound);

    for (const type of ["pointercancel", "lostpointercapture"]) {
      grid.addEventListener(type, event => {
        if (event.pointerId === drag?.pointer) clearDrag();
      }, bound);
    }
    grid.addEventListener("dragstart", event => {
      if (editing) event.preventDefault();
    }, bound);
  }

  function addControls(group, item) {
    const {name} = item;
    const controls = document.createElement("div");
    controls.className = "widget-controls";
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Size of " + name);
    for (const [value, label] of sizes) select.add(new Option(label, value));
    controls.append(select);
    Object.assign(item, {controls, select});

    select.addEventListener("change", () => {
      item.size = select.value;
      renderGroup(group);
      status.textContent = name + " is " + sizes.get(item.size).toLowerCase() + ".";
    }, bound);

    item.face?.addEventListener("keydown", event => {
      if (!editing) return;
      const offsets = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1};
      const offset = offsets[event.key];
      if (!offset) return;
      event.preventDefault();
      const target = group.items[group.items.indexOf(item) + offset];
      if (target) move(group, item, target);
    }, bound);
  }

  const stored = readLayout(key);
  for (const group of groups) {
    applySaved(group, stored[group.key]);
    for (const item of group.original) addControls(group, item);
    addDragListeners(group);
  }

  function finish(keep) {
    clearDrag();
    editing = false;
    if (keep) {
      try {
        const layout = readCurrent();
        if (Object.keys(layout).length) localStorage.setItem(key, JSON.stringify(layout));
        else localStorage.removeItem(key);
        status.textContent = "Layout saved.";
      } catch {
        status.textContent = "Layout updated for this visit.";
      }
    } else {
      for (const group of groups) applySaved(group, previous[group.key]);
      status.textContent = "Layout editing canceled.";
    }
    render();
    edit.focus({preventScroll: true});
  }

  edit.addEventListener("click", () => {
    if (editing) {
      finish(true);
      return;
    }
    previous = readCurrent();
    editing = true;
    root.querySelectorAll(".widget-disclosure[open]").forEach(details => { details.open = false; });
    render();
    status.textContent = "Drag a widget or focus it and use the arrow keys. Choose sizes in the menus.";
  }, bound);

  reset.addEventListener("click", () => {
    for (const group of groups) applySaved(group);
    render();
    status.textContent = "Default layout restored. Select Done to save.";
  }, bound);
  cancel.addEventListener("click", () => finish(false), bound);
  root.addEventListener("keydown", event => {
    if (editing && event.key === "Escape" && !event.defaultPrevented && !event.target.matches("select")) {
      event.preventDefault();
      finish(false);
    }
  }, bound);
  root.addEventListener("click", event => {
    if (editing && event.target.closest("a, summary")?.closest("[data-widget-grid]")) {
      event.preventDefault();
      event.stopImmediatePropagation();
    }
  }, {capture: true, ...bound});
  render();

  return () => {
    clearDrag();
    listeners.abort();
    toolbar.remove();
  };
}

let mountedRoot;
let dispose;

function connect() {
  const root = document.querySelector("[data-widget-editor]");
  if (root === mountedRoot) return;
  dispose?.();
  mountedRoot = root;
  dispose = root ? mountEditor(root) : undefined;
}

document.addEventListener("astro:page-load", connect);
connect();
