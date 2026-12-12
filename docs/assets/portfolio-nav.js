const navSelector = ".portfolio-nav";
const activationDistance = 8;
const scrollEdge = 30;
let gesture;
let suppressClickIn;

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function tabAt(tabs, x) {
  return tabs.find(tab => x <= tab.left + tab.width + 1) ?? tabs.at(-1);
}

function railX(state, clientX) {
  return clientX - state.left + state.nav.scrollLeft;
}

function drawSlide() {
  const state = gesture;
  state.frame = 0;

  // Bring further tabs within reach while dragging against a clipped edge.
  const {nav, x, left, width} = state;
  const towardStart = clamp(1 - (x - left) / scrollEdge, 0, 1);
  const towardEnd = clamp(1 - (left + width - x) / scrollEdge, 0, 1);
  const originalScroll = nav.scrollLeft;
  if (towardStart !== towardEnd) nav.scrollLeft += (towardEnd - towardStart) * 9;

  const pointer = railX(state, x);
  const tab = tabAt(state.tabs, pointer);
  const indicatorLeft = clamp(pointer - state.grabPoint * tab.width, 4, state.contentWidth - tab.width - 4);
  nav.style.setProperty("--slide-left", `${indicatorLeft}px`);
  nav.style.setProperty("--slide-top", `${tab.top}px`);
  nav.style.setProperty("--slide-width", `${tab.width}px`);
  nav.style.setProperty("--slide-height", `${tab.height}px`);
  nav.dataset.sliding = "";

  if (nav.scrollLeft !== originalScroll) state.frame = requestAnimationFrame(drawSlide);
}

function endGesture() {
  if (!gesture) return;
  const {nav, id, frame} = gesture;
  gesture = undefined;
  cancelAnimationFrame(frame);
  delete nav.dataset.sliding;
  if (nav.hasPointerCapture(id)) nav.releasePointerCapture(id);
}

function cancelGesture() {
  if (gesture?.sliding) gesture.nav.scrollLeft = gesture.startScroll;
  endGesture();
}

document.addEventListener("pointerdown", event => {
  if (!event.isPrimary || gesture) return;
  suppressClickIn = undefined;
  if (event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  const nav = event.target instanceof Element && event.target.closest(navSelector);
  if (!nav) return;

  const box = nav.getBoundingClientRect();
  const tabs = [...nav.querySelectorAll(".nav-link")].map(link => ({
    link, left: link.offsetLeft, top: link.offsetTop, width: link.offsetWidth, height: link.offsetHeight,
  }));
  const left = box.left + nav.clientLeft;
  const pointer = event.clientX - left + nav.scrollLeft;
  const startTab = tabAt(tabs, pointer);
  gesture = {
    nav, tabs, startTab, left, box, id: event.pointerId,
    width: nav.clientWidth, contentWidth: nav.scrollWidth,
    startX: event.clientX, startY: event.clientY, startScroll: nav.scrollLeft, x: event.clientX,
    grabPoint: clamp((pointer - startTab.left) / startTab.width, 0, 1),
    frame: 0, sliding: false,
  };
});

document.addEventListener("pointermove", event => {
  const state = gesture;
  if (state?.id !== event.pointerId) return;
  const dx = Math.abs(event.clientX - state.startX);
  const dy = Math.abs(event.clientY - state.startY);
  if (!state.sliding) {
    if (dx < activationDistance || dx < dy) return;
    state.nav.setPointerCapture(state.id);
    state.sliding = true;
    suppressClickIn = state.nav;
  }
  state.x = event.clientX;
  if (!state.frame) state.frame = requestAnimationFrame(drawSlide);
});

document.addEventListener("pointerup", event => {
  const state = gesture;
  if (state?.id !== event.pointerId) return;
  const {top, bottom} = state.box;
  const inRail = event.clientY >= top - 16 && event.clientY <= bottom + 16;
  const target = state.sliding && inRail ? tabAt(state.tabs, railX(state, event.clientX)) : null;
  if (!target || target === state.startTab) {
    cancelGesture();
    return;
  }
  endGesture();
  target.link.click();
});

document.addEventListener("lostpointercapture", event => {
  if (gesture?.nav === event.target && gesture.id === event.pointerId) cancelGesture();
});
document.addEventListener("pointercancel", event => {
  if (gesture?.id === event.pointerId) cancelGesture();
});
document.addEventListener("click", event => {
  if (event.detail && suppressClickIn?.contains(event.target)) {
    event.preventDefault();
    event.stopImmediatePropagation();
  }
}, true);
document.addEventListener("keydown", event => {
  if (event.key === "Escape") cancelGesture();
});

const navLayout = new ResizeObserver(() => {
  const current = document.querySelector(`${navSelector} [aria-current]`);
  const nav = current?.parentElement;
  if (!gesture && nav && nav.scrollWidth > nav.clientWidth) {
    nav.scrollLeft = current.offsetLeft - (nav.clientWidth - current.offsetWidth) / 2;
  }
});

function observeCurrentTab() {
  navLayout.disconnect();
  const current = document.querySelector(`${navSelector} [aria-current]`);
  if (!current) return;
  // Astro can swap the links before the stylesheet and font settle.
  navLayout.observe(current.parentElement);
  navLayout.observe(current);
}

document.addEventListener("astro:before-swap", endGesture);
document.addEventListener("astro:after-swap", observeCurrentTab);
window.addEventListener("blur", cancelGesture);
window.addEventListener("resize", cancelGesture);
observeCurrentTab();
