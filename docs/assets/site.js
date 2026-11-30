(() => {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  const progressBar = document.querySelector(".reading-progress");
  let frame = 0;

  const languageLink = document.querySelector(".language-switch a:not([aria-current])");
  const otherLanguageUrl = new URL(languageLink.href);
  function keepSection() {
    otherLanguageUrl.hash = window.location.hash;
    languageLink.href = otherLanguageUrl.href;
  }

  keepSection();
  window.addEventListener("hashchange", keepSection);

  function draw() {
    frame = 0;
    const at = Math.max(0, window.scrollY);
    const distance = document.documentElement.scrollHeight - window.innerHeight;
    const progress = distance > 0 ? Math.min(at / distance, 1) : 0;
    progressBar.style.transform = "scaleX(" + progress + ")";
  }

  function scheduleDraw() {
    if (!frame) frame = window.requestAnimationFrame(draw);
  }

  window.addEventListener("scroll", scheduleDraw, { passive: true });
  window.addEventListener("resize", scheduleDraw);
  window.addEventListener("load", scheduleDraw, { once: true });
  scheduleDraw();

  if (!("IntersectionObserver" in window)) return;

  const intro = document.querySelector(".intro");
  const name = intro?.querySelector("h1");
  if (name) {
    let leftView = false;
    const nameObserver = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) leftView = true;
      if (entry.intersectionRatio < .7 || !leftView) return;
      leftView = false;
      if (reduce.matches) return;
      intro.classList.add("reset-name");
      // Commit the animation reset before replaying the word roll.
      void name.offsetWidth;
      intro.classList.remove("reset-name");
    }, { threshold: [0, .7] });
    nameObserver.observe(name);
  }

  if (!Element.prototype.animate) return;
  const titleTokens = new WeakMap();
  const activeAnimations = new Set();

  function prepareTitle(title, byLetter) {
    const label = title.textContent.trim();
    const visual = document.createElement("span");
    visual.setAttribute("aria-hidden", "true");
    const tokens = [];

    for (const word of label.split(/\s+/)) {
      if (tokens.length) visual.append(" ");
      const group = document.createElement("span");
      group.className = "type-word";
      for (const text of byLetter ? Array.from(word) : [word]) {
        const token = document.createElement("span");
        token.className = "type-token";
        token.textContent = text;
        group.append(token);
        tokens.push(token);
      }
      visual.append(group);
    }

    title.setAttribute("aria-label", label);
    title.replaceChildren(visual);
    titleTokens.set(title, tokens);
    return tokens;
  }

  function animateTitle(title) {
    const byLetter = title.dataset.motionTitle === "letters";
    const tokens = titleTokens.get(title) ?? prepareTitle(title, byLetter);
    const transform = byLetter ? "translateY(1.05em) rotate(7deg)" : "translateY(.88em)";

    tokens.forEach((token, index) => {
      token.getAnimations().forEach((animation) => animation.cancel());
      const animation = token.animate(
        [{ transform, opacity: .25 }, { transform: "none", opacity: 1 }],
        {
          delay: Math.min(index * (byLetter ? 34 : 58), 310),
          duration: 470,
          easing: "cubic-bezier(.22, 1, .36, 1)",
          fill: "backwards"
        }
      );
      activeAnimations.add(animation);
      const done = () => activeAnimations.delete(animation);
      animation.finished.then(done, done);
    });
  }

  reduce.addEventListener("change", () => {
    if (reduce.matches) activeAnimations.forEach((animation) => animation.cancel());
  });

  const titleObserver = new IntersectionObserver((entries) => {
    if (reduce.matches) return;
    for (const { target, isIntersecting, intersectionRatio } of entries) {
      if (isIntersecting && intersectionRatio >= .18) animateTitle(target);
    }
  }, { threshold: .18, rootMargin: "0px 0px -12% 0px" });
  document.querySelectorAll("[data-motion-title]").forEach((heading) => titleObserver.observe(heading));
})();
