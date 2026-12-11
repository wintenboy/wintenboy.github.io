const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
let mounted;

function mountPetVideos() {
  const section = document.querySelector(".pet-section");
  if (!section || mounted?.section === section || !("IntersectionObserver" in window)) return;

  const abort = new AbortController();
  const events = {signal: abort.signal};
  const players = [...section.querySelectorAll(".pet-widget")].map(widget => ({
    video: widget.querySelector("video"),
    button: widget.querySelector("button"),
    name: widget.dataset.widgetName,
    visible: false,
    choice: "auto",
    pending: false,
  }));
  const lookup = new Map(players.map(player => [player.video, player]));

  function sync(player) {
    const {video, button, name} = player;
    const playing = !video.paused && !video.ended;
    button.dataset.playing = String(playing);
    button.setAttribute("aria-label", (playing ? "Pause " : "Play ") + name);
  }

  function stop(player) {
    if (!player.video.paused || player.pending) player.video.pause();
  }

  function play(player) {
    if (player.pending || !player.video.paused) return;
    player.pending = true;
    player.video.play().catch(() => {
      // Native controls remain available if playback is unsupported.
      if (player.video.error) {
        player.video.controls = true;
        player.button.hidden = true;
      }
    }).finally(() => {
      player.pending = false;
      if (abort.signal.aborted) player.video.pause();
      else sync(player);
    });
  }

  function refresh(player) {
    const allowed = player.choice === "play" || (player.choice === "auto" && !reduceMotion.matches);
    if (player.visible && !document.hidden && allowed) play(player);
    else stop(player);
  }

  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const player = lookup.get(entry.target);
      player.visible = entry.intersectionRatio >= .5;
      refresh(player);
    }
  }, {threshold: [.5]});
  for (const player of players) {
    player.video.controls = false;
    player.video.muted = true;
    player.button.hidden = false;
    for (const event of ["play", "pause", "ended"]) {
      player.video.addEventListener(event, () => sync(player), events);
    }
    player.button.addEventListener("click", () => {
      if (player.video.paused && !player.pending) {
        player.choice = "play";
        play(player);
      } else {
        player.choice = "pause";
        stop(player);
      }
    }, events);
    observer.observe(player.video);
  }

  function refreshAll() {
    players.forEach(refresh);
  }

  document.addEventListener("visibilitychange", refreshAll, events);
  reduceMotion.addEventListener("change", refreshAll, events);
  mounted = {
    section,
    dispose() {
      abort.abort();
      observer.disconnect();
      players.forEach(stop);
    },
  };
}

mountPetVideos();
document.addEventListener("astro:page-load", mountPetVideos);
document.addEventListener("astro:before-swap", () => {
  mounted?.dispose();
  mounted = undefined;
});
