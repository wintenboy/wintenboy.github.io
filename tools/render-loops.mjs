// node tools/render-loops.mjs [ffmpeg executable] [optional scene stem]
// Keep the WebP plates for print and previews. Draw each frame at integral pixel coordinates.
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";

const ffmpeg = process.argv[2] || "ffmpeg";
function encode(args, input) {
  const result = spawnSync(ffmpeg, ["-v", "error", "-y", ...args], {input, maxBuffer: 128 * 1024 ** 2});
  if (result.error) throw result.error;
  if (result.status) throw new Error(result.stderr.toString());
  return result.stdout;
}
const wave = t => Math.sin(t * 2 * Math.PI);
const ease = t => (1 - Math.cos(t * Math.PI * 2)) / 2;
const white = 0xfffef1, gold = 0xffd071, mint = 0x86fff2;
function animate(name, frame, scale, width, height, t) {
  function box(x, y, w, h, color, opacity = 1) {
    const left = Math.max(0, Math.round(x) * scale), top = Math.max(0, Math.round(y) * scale);
    const right = Math.min(width, (Math.round(x) + Math.round(w)) * scale);
    const bottom = Math.min(height, (Math.round(y) + Math.round(h)) * scale);
    for (let j = top; j < bottom; j++) {
      let i = (j * width + left) * 3;
      for (let k = left; k < right; k++) {
        for (let shift = 16; shift >= 0; shift -= 8) {
          frame[i] += (((color >> shift) & 255) - frame[i]) * opacity;
          i++;
        }
      }
    }
  }
  function shine(x, y, phase, color = white) {
    const r = Math.round(5 * Math.max(0, wave(t + phase)) ** 3);
    if (!r) return;
    box(x - r, y, r * 2 + 1, 1, color);
    box(x, y - r, 1, r * 2 + 1, color);
    box(x - 1, y - 1, 3, 3, white, .65);
  }
  function blossom(x, y, w, h, count = 6) {
    for (let i = 0; i < count; i++) {
      const p = (t + i * .38196) % 1, alpha = Math.min(1, 6 * p, 6 * (1 - p));
      const left = x + w * ((.317 * i) % .75 + p * .21) + 7 * wave(p + i * .17);
      const top = y + p * h, dx = Math.round(wave(2 * p) * 2);
      box(left, top + 1, 4, 2, 0xeb8795, alpha);
      box(left + dx, top, 3, 2, 0xffdbdf, alpha);
      box(left + dx, top, 2, 1, white, alpha);
    }
  }
  function butterfly(x, y, phase, color) {
    const p = t + phase, dx = x + 24 * wave(p), dy = y + 7 * wave(2 * p) + 3 * wave(5 * p);
    const w = 1 + Math.round(3 * ease(p * 5));
    for (const s of [-1, 1]) {
      const left = s < 0 ? dx - w : dx + 1;
      box(left, dy - 2, w, 4, 0x754356);
      box(left, dy - 3, w, 3, color);
      box(left, dy - 3, 1, 1, white);
      box(dx + s - 1, dy + 1, 2, 2, color);
    }
    box(dx, dy - 1, 1, 4, 0x513c47);
  }
  function ripple(x, y, phase) {
    const p = (2 * t + phase) % 1, size = 2 + Math.floor(10 * p);
    for (const s of [-1, 1]) {
      box(x - size / 2, y + s * size * .35, size, 1, white, 1 - p);
      box(x + s * size, y - 1, 1, 3, mint, 1 - p);
    }
  }
  function sparks(x, y, amount, spread, fall) {
    for (let i = 0; i < amount; i++) {
      const p = (2 * t + i * .2781) % 1;
      const dx = x + wave(i * .317) * (spread * p + 7);
      const dy = y - (24 + i % 6 * 6) * p + fall * p ** 2;
      box(dx - 1, dy - 1, 4, 4, 0xff7932, .45 * (1 - p));
      box(dx, dy, 2, 2, i % 2 ? gold : white, 1 - p ** 3);
    }
  }
  function scan(x, y, length, color) {
    for (let offset = -3; offset <= 3; offset++) {
      box(x, y + offset, length, 1, color, .62 - Math.abs(offset) * .17);
    }
    box(x, y, length, 1, white, .92);
    shine(x + length * .7, y, .1);
  }
  function cursor(x, y, h) {
    box(x - 10, y, 10, h, mint, .1);
    box(x, y, 1, h, mint, .8);
  }
  const a = ease(t), b = ease(t * 2);
  switch (name) {
    case "research":
      cursor(78 + 134 * a, 47, 94);
      for (const x of [74, 90, 106]) box(x, 161, 5, 3, mint, ease(t * 3 + x / 80));
      box(278, 131, 8, 8, 0x95ff61, .65 * b);
      shine(281, 135, 0); shine(241, 184, .46); break;
    case "ecopro":
      blossom(10, 32, 106, 73);
      for (const x of [33, 60, 86]) for (let i = 0; i < 3; i++) {
        const p = (2 * t + x * .17 + i / 3) % 1;
        box(x + wave(p) * 3, 154 - p * 24, 2, 2, mint, .9 - p * .3);
      }
      shine(129, 174, 0); shine(203, 162, .3); shine(242, 195, .68); break;
    case "posco":
      sparks(233, 152, 17, 48, 40);
      for (let i = 0; i < 3; i++) {
        const p = (t + i / 3) % 1;
        box(205 - 195 * p, 157 + 25 * p, 14, 2, 0xffff9d, .9 * wave(p / 2));
      }
      box(213, 106 + 26 * b, 60, 2, white, .4 * wave(t * 2) ** 2);
      shine(265, 148, .2, gold); break;
    case "solideo":
      for (let i = 0; i < 3; i++) {
        const x = 128 + i * 11;
        box(x - 1, 102, 8, 8, 0x23795f);
        box(x, 104 - 5 * Math.max(0, wave(t * 2 - i * .22)), 5, 5, i === Math.floor(t * 6) % 3 ? gold : white);
      }
      for (let i = 0; i < 5; i++) box(238 - i * 4, 165 + i * 6, 43, 2, 0x489e92, .8 * Math.max(0, wave(t - i * .14)));
      shine(182, 91, .63); break;
    case "experience":
      blossom(218, 32, 118, 81); shine(266, 127, .17); shine(147, 88, .69);
      box(195, 177, 4, 6, 0x7fff9b, b); box(203, 177, 4, 6, gold, 1 - b); break;
    case "canvas-portrait":
      scan(172 - 15 * a, 111 + 41 * a, 33 + 30 * a, mint);
      shine(218, 163, .5); shine(100, 181, .17); break;
    case "topics":
      for (let i = 0; i < 5; i++) {
        const h = Math.round(4 + 11 * ease(2 * t - i * .22));
        box(102 + i * 4, 141, 3, 16, 0x24555c);
        box(102 + i * 4, 157 - h, 3, h, mint);
      }
      scan(59, 124 + 26 * a, 32, mint);
      box(165, 149, 8, 14, gold, b); box(186, 149, 8, 14, gold, 1 - b);
      shine(282, 132, 0, mint); break;
    case "canvas-wide":
      scan(211 - a * 15, 138 + a * 20, 9 + a * 29, mint);
      box(309, 53, 7, 5, 0xff6f39, b); box(309, 66, 7, 5, mint, 1 - b);
      shine(144, 180, .22); shine(225, 158, .65); break;
    case "care-products":
      blossom(59, 15, 102, 62); butterfly(171, 68, 0, 0xffb458);
      shine(255, 114, .75); shine(95, 104, 0); break;
    case "care-matching":
      blossom(78, 15, 108, 47);
      for (let i = 0; i < 2; i++) {
        const p = (t + i * .5) % 1, x = 166 + i * 22 + 4 * wave(p), y = 103 - 48 * p;
        ["0110110","1111111","1111111","0111110","0011100","0001000"].forEach((row,j) => {
          for (let k = 0; k < row.length; k++) if (row[k] === "1")
            box(x + k * 2, y + j * 2, 2, 2, j === 1 && k === 1 ? white : 0xf26a72, Math.min(1, 5 * p, 5 * (1 - p)));
        });
      }
      break;
    case "record":
      scan(164 - 21 * a, 134 + 49 * a, 43 + 42 * a, 0x61daff);
      shine(160, 167, 0); shine(202, 154, .44); break;
    case "projects":
      blossom(69, 27, 231, 163, 9); shine(135, 80, 0, gold); shine(230, 124, .35); shine(289, 148, .64); break;
    case "furnace":
      sparks(137, 104, 24, 44, 4);
      for (let i = 0; i < 42; i++) {
        const p = i / 42;
        box(136 + 38 * wave(p), 106 + 8 * wave(p + .25), 4, 2, white, .77 * ease(3 * p - t * 2));
      }
      cursor(270 + 39 * a, 95, 40); break;
    case "kiie":
      blossom(114, 0, 177, 42);
      shine(128, 83, 0, gold); shine(215, 153, .5, gold);
      for (let i = 0; i < 14; i++) {
        const p = (t + i / 140) % 1;
        box(145 + 70 * p, 138 - p * 33, 3, 2, i > 9 ? white : gold, wave(p / 2) * (i + 1) / 14);
      }
      break;
    case "field-station":
      for (let i = 0; i < 6; i++) {
        const p = (t + (i < 3 ? 0 : .45)) % 1;
        const x = (i < 3 ? 6 : 244) + p * 91 + i % 3 * 8;
        const y = (i < 3 ? 81 : 60) + 6 * wave(p) + (i % 3 === 1 ? -4 : i % 3 * 2);
        for (const side of [-1, 1]) for (let j = 0; j < 4; j++)
          box(x + side * j, y - j * wave(5 * p + i * .28) * .72, 1, 1, 0x486f78, .72 * Math.min(1, p * 10, (1 - p) * 10));
      }
      ripple(188, 222, 0); ripple(207, 209, .45); break;
    case "park-agent":
      butterfly(126, 184, 0, gold); butterfly(345, 99, .3, 0x84e7fe);
      for (const x of [78, 137, 280, 361]) shine(x, x > 200 ? 66 : 107, x / 140, mint);
      break;
    case "park-design":
      for (let i = 0; i < 12; i++) {
        const p = (t * 3 + i / 6) % 1;
        box(326 + (i < 6 ? -1 : 1) * 14 * p, 194 - 10 * wave(.5 * p) + p ** 2 * 19, 2, 3, white);
      }
      ripple(326, 212, 0); butterfly(119, 204, .12, 0xfe89bc); break;
    case "park-docks":
      for (const [x,y] of [[46,214],[85,195],[152,242],[286,237],[325,190],[385,219]]) {
        ripple(x, y, x / 132); shine(x + 12, y + 2, x / 150);
      }
      break;
    case "park-training":
      blossom(54, 171, 102, 69); butterfly(159, 218, .73, 0x8ce7ff);
      for (const x of [271, 323, 374]) shine(x, 66, x / 152); break;
    case "park-workshop":
      shine(125, 46, .17); shine(343, 65, .5, gold); ripple(299, 233, .28);
      butterfly(331, 202, 0, 0xffcf42); break;
    case "park-map":
      butterfly(270, 185, .32, 0xff9bbb); butterfly(152, 99, .74, 0x7df5ff);
      ripple(326, 196, .13); ripple(350, 233, .42); break;
    default: throw new Error(name);
  }
}

const scenes = ["ecopro","posco","solideo","experience","research","canvas-portrait","topics","canvas-wide",
  "care-products","care-matching","record","projects","furnace","kiie","field-station",
  "park-agent","park-design","park-docks","park-training","park-workshop","park-map"];
if (process.argv[3] && !scenes.includes(process.argv[3])) throw new Error("Unknown scene");
for (const name of scenes) {
  if (process.argv[3] && process.argv[3] !== name) continue;
  const park = name.startsWith("park-"), sky = name === "field-station";
  const dir = park ? "skills/" : sky ? "portfolio-art/" : "portfolio-art/retro/";
  const target = fileURLToPath(new URL("../docs/assets/" + dir + name, import.meta.url));
  const scale = sky ? 3 : 2;
  const width = (park ? 432 : 360) * scale, height = (park ? 288 : name === "kiie" ? 202 : 240) * scale;
  const plate = encode(["-i",target + ".webp","-vf","scale=" + width + ":" + height + ":flags=lanczos",
    "-f","rawvideo","-pix_fmt","rgb24","pipe:1"]);
  if (plate.length !== width * height * 3) throw new Error("Unexpected plate dimensions for " + name);
  const count = sky ? 48 : 32;
  const frames = Array.from({length: count}, (_, i) => {
    const frame = Buffer.from(plate);
    animate(name, frame, scale, width, height, i / count);
    return frame;
  });
  const filter = "split[a][b];[a]palettegen=stats_mode=full[pal];[b][pal]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle";
  encode(["-f","rawvideo","-pixel_format","rgb24","-video_size",width + "x" + height,"-framerate","8",
    "-i","pipe:0","-filter_complex",filter,"-loop","0","-gifflags","+transdiff+offsetting",target + ".gif"], Buffer.concat(frames));
  console.log(name, count, "frames");
}
