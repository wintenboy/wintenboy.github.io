const TAU = Math.PI * 2;

function wheelAngle(scene) {
  return Math.PI / 2 + scene.elapsed * TAU / scene.seconds;
}

function wheelSeat(scene) {
  const [x, y] = scene.center;
  const angle = wheelAngle(scene);
  return [x + 99 * Math.cos(angle), y + 99 * Math.sin(angle) + 15];
}

function carouselAngle(scene) {
  return scene.elapsed * 1.05;
}

function carouselSeat(scene) {
  const [x, y] = scene.center;
  const angle = carouselAngle(scene);
  return [x + 86 * Math.sin(angle), y + 91 + 23 * Math.cos(angle)];
}

function isGrass(red, green, blue) {
  return green > red + 16 && green > blue + 35;
}

function wheelBackdrop(ground, [x, y], mapWidth, mapHeight) {
  const left = x - 128;
  const top = y - 120;
  const patch = document.createElement("canvas");
  patch.width = 256;
  patch.height = 264;
  const ctx = patch.getContext("2d", {willReadFrequently: true});
  const scaleX = ground.naturalWidth / mapWidth;
  const scaleY = ground.naturalHeight / mapHeight;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(ground, left * scaleX, top * scaleY, patch.width * scaleX, patch.height * scaleY,
    0, 0, patch.width, patch.height);
  const pixels = ctx.getImageData(0, 0, patch.width, patch.height);
  const data = pixels.data;
  const grass = isGrass(data[0], data[1], data[2]) ? data.slice(0, 3) : [164, 205, 83];
  // Replace the painted wheel and supports with the flat grass inside its enclosure.
  for (let i = 0; i < data.length; i += 4) {
    if (isGrass(data[i], data[i + 1], data[i + 2])) continue;
    data.set(grass, i);
  }
  ctx.putImageData(pixels, 0, 0);
  return {patch, left, top};
}

function line(ctx, color, width, ...points) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  ctx.stroke();
}

function disc(ctx, x, y, radius, fill) {
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, TAU);
  ctx.fill();
}

function paintWheel(ctx, ground, scene) {
  const [x, y] = scene.center;
  scene.backdrop ??= wheelBackdrop(ground, scene.center, ctx.canvas.width, ctx.canvas.height);
  const {patch, left, top} = scene.backdrop;
  ctx.drawImage(patch, left, top);
  ctx.beginPath();
  ctx.arc(x, y, 100, 0, TAU);
  ctx.lineWidth = 13;
  ctx.strokeStyle = "#ab5738";
  ctx.stroke();
  ctx.lineWidth = 5;
  ctx.strokeStyle = "#e78a54";
  ctx.stroke();
  const seats = [];
  const angle = wheelAngle(scene);
  for (let i = 0; i < 8; i += 1) {
    const bearing = angle + i * TAU / 8;
    const seat = [Math.round(x + 99 * Math.cos(bearing)), Math.round(y + 99 * Math.sin(bearing))];
    line(ctx, "#8c874e", 11, [x, y], seat);
    line(ctx, "#f5e0a0", 6, [x, y], seat);
    seats.push(seat);
  }
  const leftLeg = [x - 64, y + 131];
  const rightLeg = [x + 64, y + 131];
  line(ctx, "#9b452d", 19, leftLeg, [x, y], rightLeg);
  line(ctx, "#ef8850", 10, leftLeg, [x, y], rightLeg);
  line(ctx, "#a65b38", 17, [x - 74, y + 137], [x + 74, y + 137]);
  line(ctx, "#f7bd77", 7, [x - 74, y + 134], [x + 74, y + 134]);
  disc(ctx, x, y, 21, "#ae5a30");
  disc(ctx, x, y, 13, "#ffd568");
  for (const [i, [sx, sy]] of seats.entries()) {
    const roof = i % 2 ? "#ed7751" : "#f5bf60";
    ctx.fillStyle = "#925438";
    ctx.fillRect(sx - 26, sy - 9, 52, 27);
    ctx.fillRect(sx - 21, sy - 18, 42, 43);
    ctx.fillStyle = roof;
    ctx.fillRect(sx - 22, sy - 13, 44, 9);
    ctx.fillRect(sx - 17, sy + 15, 34, 5);
    ctx.fillStyle = "#ffdf9b";
    ctx.fillRect(sx - 19, sy - 4, 38, 20);
    ctx.fillStyle = "#90d9e9";
    ctx.fillRect(sx - 15, sy, 12, 11);
    ctx.fillRect(sx + 3, sy, 12, 11);
  }
}

function paintCarousel(ctx, ground, scene) {
  const [x, y] = scene.center;
  ctx.save();
  ctx.translate(x, y);
  ctx.beginPath();
  ctx.arc(0, 0, 91, 0, TAU);
  ctx.clip();
  ctx.rotate(carouselAngle(scene));
  ctx.drawImage(ground, -x, -y, ctx.canvas.width, ctx.canvas.height);
  ctx.restore();
}

function paintPopcorn(ctx, _ground, scene) {
  const [x, y] = scene.center;
  for (let i = 0; i < 13; i += 1) {
    const age = (scene.elapsed * 1.2 + i * .137) % 1;
    const dx = (i % 2 ? 1 : -1) * (8 + (i * 11) % 35);
    const px = Math.round(x + dx * age);
    const py = Math.round(y + 32 * age - 74 * Math.sin(Math.PI * age));
    ctx.globalAlpha = 1 - age;
    ctx.fillStyle = "#b77b36";
    ctx.fillRect(px - 4, py - 4, 12, 12);
    ctx.fillStyle = "#fff1ae";
    ctx.fillRect(px - 1, py - 6, 8, 11);
    ctx.fillRect(px - 4, py - 2, 15, 7);
  }
  ctx.globalAlpha = 1;
}

function paintPond(ctx, _ground, scene) {
  const [x, y] = scene.center;
  const turn = scene.elapsed * .9;
  for (const [i, [ox, oy]] of [[0, 0], [-66, 134]].entries()) {
    const angle = turn + i * Math.PI;
    const facing = Math.cos(angle) < 0 ? -1 : 1;
    const px = Math.round(x + ox + Math.sin(angle) * 63);
    const py = Math.round(y + oy + Math.cos(angle) * 20);
    ctx.save();
    ctx.translate(px, py);
    ctx.scale(facing, 1);
    ctx.fillStyle = "#9edcff";
    ctx.fillRect(-28, 8, 15, 2);
    ctx.fillRect(-20, 13, 32, 2);
    ctx.fillStyle = "#a05c29";
    ctx.fillRect(-10, -2, 22, 12);
    ctx.fillRect(4, -12, 14, 15);
    ctx.fillStyle = i ? "#fff0bf" : "#ffd773";
    ctx.fillRect(-13, 0, 24, 7);
    ctx.fillRect(6, -10, 10, 13);
    ctx.fillStyle = "#ea7b4b";
    ctx.fillRect(16, -4, 7, 4);
    ctx.fillStyle = "#442c22";
    ctx.fillRect(12, -8, 2, 2);
    ctx.restore();
  }
}

const painters = {
  "ferris-wheel": paintWheel,
  carousel: paintCarousel,
  popcorn: paintPopcorn,
  pond: paintPond,
};

export function rideSeat(scene) {
  if (scene.id === "ferris-wheel") return wheelSeat(scene);
  if (scene.id === "carousel") return carouselSeat(scene);
  return scene.stop;
}

export function installAttractions(world, map, {start, finish}) {
  const ground = world.querySelector(".park-map__ground");
  const canvas = world.querySelector(".park-effects");
  const controls = world.querySelector(".park-attractions");
  const status = document.querySelector(".park-ride-status");
  const ctx = canvas.getContext("2d");
  const active = new Set();
  if (!ctx) return {tick() {}};
  ctx.imageSmoothingEnabled = false;

  function stop(scene) {
    active.delete(scene);
    scene.button.setAttribute("aria-pressed", "false");
    finish(scene);
    status.textContent = `${scene.label} has stopped.`;
  }

  function render() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!ground.complete || !ground.naturalWidth) return;
    for (const scene of active) painters[scene.id](ctx, ground, scene);
  }

  for (const attraction of map.attractions) {
    const scene = {...attraction, elapsed: 0};
    const button = document.createElement("button");
    button.className = "park-attraction";
    button.type = "button";
    button.dataset.attraction = scene.id;
    button.textContent = scene.label;
    button.setAttribute("aria-pressed", "false");
    button.style.left = scene.marker[0] * 100 / map.width + "%";
    button.style.top = scene.marker[1] * 100 / map.height + "%";
    scene.button = button;
    button.addEventListener("click", () => {
      if (active.has(scene)) {
        stop(scene);
        render();
        return;
      }
      scene.elapsed = 0;
      active.add(scene);
      button.setAttribute("aria-pressed", "true");
      status.hidden = false;
      status.textContent = scene.activity;
      start(scene);
    });
    controls.append(button);
  }

  return {
    tick(delta) {
      if (!active.size) return;
      for (const scene of active) {
        scene.elapsed += delta;
        if (scene.elapsed >= scene.seconds) stop(scene);
      }
      render();
    },
  };
}
