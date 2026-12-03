(() => {
  const otherLanguage = document.querySelector(".language-switch a:not([aria-current])");
  if (!otherLanguage) return;

  function preserveAnchor() {
    const destination = new URL(otherLanguage.href);
    destination.hash = window.location.hash;
    otherLanguage.href = destination.href;
  }

  preserveAnchor();
  window.addEventListener("hashchange", preserveAnchor);
})();

(() => {
  const demo = document.querySelector("[data-specimen]");
  if (!demo) return;

  const field = demo.querySelector(".specimen-field");
  const plate = field.querySelector(".specimen-object");
  const steps = [...demo.querySelectorAll(".specimen-steps p")];
  let stage = 0;
  let x = 0;
  let y = 0;
  let gesture = null;
  let skipPointerClick = false;

  function move(nextX, nextY) {
    const halfWidth = Math.max(0, (field.clientWidth - plate.offsetWidth) / 2 - 9);
    const halfHeight = Math.max(0, (field.clientHeight - plate.offsetHeight) / 2 - 9);
    x = Math.max(-halfWidth, Math.min(nextX, halfWidth));
    y = Math.max(-halfHeight, Math.min(nextY, halfHeight));
    plate.style.setProperty("--sample-x", x + "px");
    plate.style.setProperty("--sample-y", y + "px");
  }

  plate.addEventListener("click", (event) => {
    if (event.detail && skipPointerClick) return;
    steps[stage].hidden = true;
    stage = (stage + 1) % steps.length;
    steps[stage].hidden = false;
    demo.dataset.stage = stage;
  });

  plate.addEventListener("pointerdown", (event) => {
    if (gesture || event.button !== 0) return;
    skipPointerClick = false;
    gesture = { id: event.pointerId, startX: event.clientX, startY: event.clientY, x, y, moved: false };
    plate.setPointerCapture(event.pointerId);
  });

  plate.addEventListener("pointermove", (event) => {
    if (!gesture || gesture.id !== event.pointerId) return;
    const dx = event.clientX - gesture.startX;
    const dy = event.clientY - gesture.startY;
    if (!gesture.moved && Math.hypot(dx, dy) < 5) return;
    gesture.moved = true;
    plate.dataset.dragging = "";
    move(gesture.x + dx, gesture.y + dy);
  });

  function endGesture(event) {
    if (!gesture || gesture.id !== event.pointerId) return;
    skipPointerClick = gesture.moved;
    gesture = null;
    delete plate.dataset.dragging;
  }

  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
    plate.addEventListener(event, endGesture);
  }

  const directions = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  plate.addEventListener("keydown", (event) => {
    if (!Object.hasOwn(directions, event.key)) return;
    event.preventDefault();
    const [dx, dy] = directions[event.key];
    const distance = event.shiftKey ? 30 : 10;
    move(x + dx * distance, y + dy * distance);
  });

  window.addEventListener("resize", () => move(x, y));
  plate.disabled = false;
  demo.dataset.ready = "";
})();
