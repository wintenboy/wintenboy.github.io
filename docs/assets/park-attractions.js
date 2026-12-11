const TAU = Math.PI * 2;

function wheelAngle(scene) {
  return Math.PI / 2 + scene.elapsed * TAU / scene.seconds;
}

export function rideCue(scene) {
  const seats = scene.id === "ferris-wheel" ? 8 : 6;
  const lap = scene.elapsed / scene.seconds * seats;
  const pass = Math.round(lap);
  const position = lap - pass + 0.5;
  return {pass, position, ready: Math.abs(position - 0.5) < (scene.assist ? 0.23 : 0.16)};
}

export function rideGuestPosition(scene, seat) {
  const [x, y] = scene.center;
  if (scene.id === "ferris-wheel") {
    const angle = wheelAngle(scene) + (seat % 7 + 1) * TAU / 8;
    return [x + 99 * Math.cos(angle), y + 99 * Math.sin(angle) + 14];
  }
  if (scene.id === "carousel") {
    const angle = scene.elapsed * TAU / scene.seconds + (seat % 5 + 1) * TAU / 6;
    return [x + 87 * Math.sin(angle), y + 58 + 30 * Math.cos(angle) + Math.sin(angle * 3) * 5];
  }
  return scene.stop;
}

function isGrass(red, green, blue) {
  return green > red + 16 && green > blue + 35;
}

function rideBackdrop(ground, [x, y], mapWidth, mapHeight) {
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
  // Clear the painted ride inside this enclosure while retaining its grass detail.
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

function ellipse(ctx, x, y, rx, ry, fill) {
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, 0, 0, TAU);
  ctx.fill();
}

function paintOwl(ctx, scene, x, y, width) {
  if (!scene.playing || !scene.owl.complete || !scene.owl.naturalWidth) return;
  ctx.drawImage(scene.owl, 0, 0, 80, 86, x - width / 2, y - width, width, width * 86 / 80);
}

function paintCue(ctx, scene, x, y) {
  if (!scene.playing && !scene.hit) return;
  const ready = scene.hit || rideCue(scene).ready;
  ctx.strokeStyle = ready ? "#f7ffc7" : "#8d591b";
  ctx.lineWidth = ready ? 4 : 3;
  ctx.beginPath();
  ctx.arc(x, y, scene.hit ? 15 + (1 - scene.hit / 0.42) * 18 : 12, 0, TAU);
  ctx.stroke();
}

function paintWheel(ctx, ground, scene) {
  const [x, y] = scene.center;
  scene.backdrop ??= rideBackdrop(ground, scene.center, ctx.canvas.width, ctx.canvas.height);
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
    if (i === 0) paintOwl(ctx, scene, sx, sy + 10, 33);
  }
  paintCue(ctx, scene, x, y - 108);
}

function paintHorse(ctx, scene, horse, y) {
  const {x, ground, bob, index, facing} = horse;
  const body = ground - 21 + bob;
  line(ctx, "#805037", 6, [x, y - 21], [x, ground + 4]);
  line(ctx, "#e2a953", 3, [x, y - 21], [x, ground + 4]);
  ctx.save();
  ctx.translate(x, body);
  ctx.scale(facing, 1);
  const coat = ["#ffe3a9", "#dca16d", "#fff4d7"][index % 3];
  ctx.fillStyle = "#77432f";
  ctx.fillRect(-17, -2, 34, 16);
  ctx.fillRect(8, -14, 16, 17);
  ctx.fillRect(-22, -1, 9, 10);
  ctx.fillRect(-13, 10, 7, 12);
  ctx.fillRect(8, 10, 7, 12);
  ctx.fillStyle = coat;
  ctx.fillRect(-14, 0, 28, 11);
  ctx.fillRect(10, -11, 13, 11);
  ctx.fillStyle = "#cb554d";
  ctx.fillRect(-6, -5, 13, 7);
  ctx.fillStyle = "#432a23";
  ctx.fillRect(17, -9, 3, 3);
  ctx.restore();
  if (index === 0) paintOwl(ctx, scene, x - 2, body - 3, 29);
}

function paintCanopy(ctx, x, y) {
  const rim = y + 1;
  const tip = y - 120;
  ellipse(ctx, x, rim + 8, 117, 41, "#a65a3d");
  ellipse(ctx, x, rim + 3, 118, 40, "#f7d397");
  for (let i = 0; i < 10; i += 1) {
    const start = -Math.PI + i * TAU / 10;
    ctx.beginPath();
    ctx.moveTo(x, tip);
    ctx.ellipse(x, rim, 117, 38, 0, start, start + TAU / 10);
    ctx.closePath();
    ctx.fillStyle = i % 2 ? "#f4ca71" : "#e86d57";
    ctx.fill();
  }
  for (let i = 0; i < 9; i += 1) {
    const angle = (i + .5) * Math.PI / 9;
    ellipse(ctx, x + Math.cos(angle) * 114, rim + Math.sin(angle) * 38 + 4, 9, 8, i % 2 ? "#ef7b61" : "#ffe5a2");
  }
  disc(ctx, x, tip + 2, 11, "#9f5838");
  disc(ctx, x - 1, tip, 8, "#ffe07c");
}

function paintCarousel(ctx, ground, scene) {
  const [x, y] = scene.center;
  scene.backdrop ??= rideBackdrop(ground, scene.center, ctx.canvas.width, ctx.canvas.height);
  const {patch, left, top} = scene.backdrop;
  ctx.drawImage(patch, left, top);
  ellipse(ctx, x + 4, y + 99, 118, 44, "#59883e");
  ellipse(ctx, x, y + 94, 113, 44, "#9b5538");
  ellipse(ctx, x, y + 80, 114, 44, "#e6a36a");
  ellipse(ctx, x, y + 78, 104, 37, "#f6ce92");
  const horses = [];
  const rotation = scene.elapsed * TAU / scene.seconds;
  for (let index = 0; index < 6; index += 1) {
    const angle = rotation + index * TAU / 6;
    const depth = Math.cos(angle);
    horses.push({
      index, depth, facing: depth >= 0 ? 1 : -1,
      x: Math.round(x + 87 * Math.sin(angle)),
      ground: Math.round(y + 75 + 30 * depth),
      bob: Math.round(Math.sin(angle * 3) * 5),
    });
  }
  horses.sort((a, b) => a.depth - b.depth);
  for (const horse of horses.filter(item => item.depth < 0)) paintHorse(ctx, scene, horse, y);
  line(ctx, "#ad613a", 18, [x, y - 32], [x, y + 81]);
  line(ctx, "#f7c66c", 9, [x, y - 32], [x, y + 81]);
  for (const horse of horses.filter(item => item.depth >= 0)) paintHorse(ctx, scene, horse, y);
  paintCanopy(ctx, x, y);
  paintCue(ctx, scene, x, y + 119);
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
  if (scene.cup) {
    const {lane, target, drop} = scene.cup;
    const trayX = x + (lane - 1) * 50;
    const kernelX = x + (target - 1) * 50;
    ctx.fillStyle = "#935438";
    ctx.fillRect(trayX - 16, y + 110, 32, 23);
    ctx.fillStyle = "#f88d6f";
    ctx.fillRect(trayX - 13, y + 112, 26, 18);
    ctx.fillStyle = "#fff0b0";
    ctx.fillRect(trayX - 4, y + 113, 7, 16);
    disc(ctx, kernelX, y + 29 + 78 * drop, 7, "#fff5b8");
    if (scene.hit) disc(ctx, trayX, y + 108, 6, "#ffdf75");
  }
}

function paintPond(ctx, _ground, scene) {
  const [x, y] = scene.center;
  const turn = scene.elapsed * .9;
  for (const [i, [ox, oy]] of [[0, 0], [-66, 134]].entries()) {
    const angle = turn + i * Math.PI;
    const facing = Math.cos(angle) < 0 ? -1 : 1;
    let px = x + ox + Math.sin(angle) * 60;
    let py = y + oy + Math.cos(angle) * 17;
    if (scene.feed?.duck === i) {
      const waterX = x + ox + (i ? 26 : -28);
      const waterY = y + oy + 4;
      const ripple = Math.sin(Math.PI * scene.feed.time / 1.4);
      px += (waterX - px) * ripple;
      py += (waterY - py) * ripple;
      ellipse(ctx, waterX, waterY, 7 + 11 * ripple, 3 + 5 * ripple, "#a4deeb");
      disc(ctx, waterX, waterY, 3, "#d39d59");
    }
    ctx.save();
    ctx.translate(Math.round(px), Math.round(py));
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
    if (scene.playing && scene.hungry === i) {
      disc(ctx, px, py - 25, 8, "#fff7d4");
      ctx.fillStyle = "#85542f";
      ctx.fillRect(px - 1, py - 30, 3, 5);
      ctx.fillRect(px - 1, py - 23, 3, 2);
    }
  }
}

const painters = {
  "ferris-wheel": paintWheel,
  carousel: paintCarousel,
  popcorn: paintPopcorn,
  pond: paintPond,
};

export function createAttractions(canvas, ground, attractions) {
  const ctx = canvas.getContext("2d");
  const owl = new Image();
  owl.src = "/assets/hero-owl/owl-flight.png";
  const scenes = attractions.map((attraction, index) => ({
    ...attraction, elapsed: index * 0.39, hit: 0, owl, playing: false,
  }));
  let sincePaint = 0;

  function render() {
    if (!ctx || !ground.naturalWidth) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = false;
    for (const scene of scenes) painters[scene.id](ctx, ground, scene);
  }

  ground.addEventListener("load", render, {once: true});
  if (ground.complete) render();
  return {
    scenes,
    tick(delta, visible, ambient) {
      for (const scene of scenes) {
        scene.elapsed += ambient ? delta : delta * .8;
        scene.hit = Math.max(0, scene.hit - delta);
        if (scene.feed) {
          scene.feed.time -= delta;
          if (scene.feed.time <= 0) scene.feed = null;
        }
      }
      sincePaint += delta;
      if (visible && sincePaint >= 1 / 32) {
        sincePaint = 0;
        render();
      }
    },
  };
}
