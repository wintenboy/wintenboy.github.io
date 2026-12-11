const sizes = new Map([["small", "Small"], ["wide", "Wide"], ["large", "Large"]]);
const holdDuration = 460;
const holdSlop = 9;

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
    const defaultSize = sizes.has(card.dataset.widgetDefaultSize) ? card.dataset.widgetDefaultSize : "small";
    return {id, name, card, shell, defaultSize, size: defaultSize};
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
  const done = button("Done", "widget-toolbar__done");
  const reset = button("Reset layout", "widget-toolbar__action");
  const cancel = button("Cancel", "widget-toolbar__action");
  const status = document.createElement("span");
  status.className = "widget-layout-status";
  status.setAttribute("role", "status");
  const hint = document.createElement("span");
  hint.id = "widget-layout-instructions";
  hint.className = "widget-layout-status";
  hint.textContent = "Hold to arrange widgets. With a widget focused, press Shift+F10 to arrange.";
  toolbar.append(reset, cancel, done);
  groups[0].grid.before(toolbar);
  root.append(status, hint);

  let editing = false;
  let previous = {};
  let drag;
  let press;
  let returnFocus;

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
    toolbar.hidden = !editing;
    groups.forEach(renderGroup);
  }

  function move(group, item, target) {
    const from = group.items.indexOf(item);
    const to = group.items.indexOf(target);
    if (from === to || to < 0) return;
    group.items.splice(from, 1);
    group.items.splice(to, 0, item);
    renderGroup(group);
    item.grip.focus({preventScroll: true});
    status.textContent = item.name + " moved to position " + (to + 1) + ".";
  }

  function clearDrag() {
    if (!drag) return;
    drag.item.shell.classList.remove("is-widget-grabbed");
    drag.target?.classList.remove("is-widget-drop-target");
    drag = null;
  }

  function grab(item, pointer, x, y) {
    item.grip.setPointerCapture(pointer);
    drag = {item, pointer, x, y, target: null};
    item.shell.classList.add("is-widget-grabbed");
  }

  function clearPress() {
    if (!press) return;
    window.clearTimeout(press.timer);
    press = null;
  }

  function begin(item, preserveScroll) {
    previous = readCurrent();
    returnFocus = item.entry;
    editing = true;
    render();
    item.grip.focus({preventScroll: preserveScroll});
    status.textContent = "Drag the Move handles or use the arrow keys. Choose sizes in the menus.";
  }

  function targetAt(group, event) {
    const target = document.elementFromPoint(event.clientX, event.clientY)?.closest(".widget-item");
    return target?.parentElement === group.grid ? target : null;
  }

  function addControls(group, item) {
    const {card, name} = item;
    const entry = card.matches("a") ? card : card.querySelector("a[href]") || card;
    if (!entry.matches("a")) entry.tabIndex = 0;
    entry.setAttribute("aria-keyshortcuts", "Shift+F10");
    const description = entry.getAttribute("aria-describedby");
    entry.setAttribute("aria-describedby", description ? description + " " + hint.id : hint.id);
    if (!entry.title) entry.title = "Hold to arrange widgets";
    const controls = document.createElement("div");
    controls.className = "widget-controls";
    const grip = button("Move", "widget-controls__move");
    grip.setAttribute("aria-label", "Move " + name);
    grip.title = "Drag or use the arrow keys";
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Size of " + name);
    for (const [value, label] of sizes) select.add(new Option(label, value));
    controls.append(grip, select);
    Object.assign(item, {controls, grip, select, entry});

    card.addEventListener("pointerdown", event => {
      if (editing || !event.isPrimary || event.button !== 0 || event.ctrlKey || event.metaKey) return;
      if (event.target.closest("button, input, select, textarea, video, [contenteditable]")) return;
      clearPress();
      const {pointerId: pointer, pointerType, clientX: x, clientY: y} = event;
      const timer = window.setTimeout(() => {
        press = null;
        begin(item, true);
        if (pointerType === "mouse") grab(item, pointer, x, y);
      }, holdDuration);
      press = {pointer, x, y, timer};
    }, bound);

    card.addEventListener("keydown", event => {
      if (editing || !event.shiftKey || event.key !== "F10") return;
      event.preventDefault();
      clearPress();
      begin(item, false);
    }, bound);

    select.addEventListener("change", () => {
      item.size = select.value;
      renderGroup(group);
      status.textContent = name + " is " + sizes.get(item.size).toLowerCase() + ".";
    }, bound);

    grip.addEventListener("keydown", event => {
      const offsets = {ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1};
      const offset = offsets[event.key];
      if (!offset) return;
      event.preventDefault();
      const target = group.items[group.items.indexOf(item) + offset];
      if (target) move(group, item, target);
    }, bound);

    grip.addEventListener("pointerdown", event => {
      if (event.button !== 0 || !event.isPrimary) return;
      grab(item, event.pointerId, event.clientX, event.clientY);
    }, bound);

    grip.addEventListener("pointermove", event => {
      if (event.pointerId !== drag?.pointer) return;
      const target = targetAt(group, event);
      if (target !== drag.target) {
        drag.target?.classList.remove("is-widget-drop-target");
        drag.target = target === item.shell ? null : target;
        drag.target?.classList.add("is-widget-drop-target");
      }
      if (event.clientY < 38) window.scrollBy(0, -12);
      else if (event.clientY > innerHeight - 38) window.scrollBy(0, 12);
    }, bound);

    grip.addEventListener("pointerup", event => {
      if (event.pointerId !== drag?.pointer) return;
      const target = targetAt(group, event);
      const distance = Math.hypot(event.clientX - drag.x, event.clientY - drag.y);
      clearDrag();
      if (distance < 6) return;
      const next = group.items.find(candidate => candidate.shell === target);
      if (next) move(group, item, next);
    }, bound);

    for (const type of ["pointercancel", "lostpointercapture"]) {
      grip.addEventListener(type, clearDrag, bound);
    }
  }

  const stored = readLayout(key);
  for (const group of groups) {
    applySaved(group, stored[group.key]);
    for (const item of group.original) addControls(group, item);
  }

  function finish(keep) {
    clearPress();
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
    returnFocus?.focus({preventScroll: true});
  }

  window.addEventListener("pointermove", event => {
    if (event.pointerId !== press?.pointer) return;
    if (Math.hypot(event.clientX - press.x, event.clientY - press.y) > holdSlop) clearPress();
  }, bound);
  for (const type of ["pointerup", "pointercancel"]) {
    window.addEventListener(type, event => {
      if (event.pointerId === press?.pointer) clearPress();
    }, bound);
  }
  window.addEventListener("scroll", clearPress, {capture: true, ...bound});
  window.addEventListener("blur", clearPress, bound);
  root.addEventListener("contextmenu", event => {
    if (event.pointerType === "touch" && event.target.closest("[data-widget-grid]")) event.preventDefault();
  }, bound);

  toolbar.addEventListener("touchend", event => {
    if (event.touches.length || event.changedTouches.length !== 1) return;
    const action = event.target.closest("button");
    const {clientX, clientY} = event.changedTouches[0];
    if (!action || document.elementFromPoint(clientX, clientY) !== action) return;
    // Mobile browsers can suppress the click immediately after a drag.
    event.preventDefault();
    action.click();
  }, {passive: false, ...bound});

  done.addEventListener("click", () => finish(true), bound);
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
    if (editing && event.target.closest("a")?.closest("[data-widget-grid]")) {
      event.preventDefault();
      event.stopImmediatePropagation();
    }
  }, {capture: true, ...bound});
  render();

  return () => {
    clearPress();
    clearDrag();
    listeners.abort();
    toolbar.remove();
    status.remove();
    hint.remove();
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
