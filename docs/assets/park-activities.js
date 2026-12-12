import {rideCue} from "./park-attractions.js?v=autonomous-park";

export function loadProgress() {
  const key = "wintenboy.skills-park.v1";
  let saved;
  try {
    saved = JSON.parse(localStorage.getItem(key));
  } catch {
    saved = null;
  }
  const skills = new Set(Array.isArray(saved?.skills) ? saved.skills : []);
  const stamps = new Set(Array.isArray(saved?.stamps) ? saved.stamps : []);
  return {
    skills,
    stamps,
    save() {
      try {
        localStorage.setItem(key, JSON.stringify({skills: [...skills], stamps: [...stamps]}));
      } catch {
        // The current visit still works if storage is unavailable.
      }
    },
  };
}

export function createActivities({progress, award, stationById}) {
  const panel = document.getElementById("park-encounter");
  const title = document.getElementById("park-encounter-title");
  const copy = document.getElementById("park-encounter-copy");
  const display = document.getElementById("park-encounter-display");
  let active;

  function clearRide(scene) {
    if (!scene) return;
    scene.playing = false;
    scene.cup = null;
  }

  function close() {
    clearRide(active?.scene);
    active = undefined;
    panel.hidden = true;
  }

  function open(id, name, description) {
    close();
    active = {id, elapsed: 0, count: 0};
    panel.dataset.activity = id;
    delete panel.dataset.status;
    title.textContent = name;
    copy.textContent = description;
    display.textContent = "";
    panel.hidden = false;
  }

  function complete(stamp) {
    award(stamp);
    clearRide(active.scene);
    panel.dataset.status = "complete";
    copy.textContent = stamp.stamp + " · In your journal";
    display.textContent = "";
    active.update = null;
  }

  function openStation(station) {
    open(station.id, station.name, station.intro);
    const missing = station.requires?.filter(id => !progress.stamps.has(id)) ?? [];
    if (missing.length) {
      copy.textContent = "Opens after the district missions.";
      display.textContent = missing.map(id => stationById.get(id).name).join(" · ");
      return;
    }
    display.textContent = "0 / " + station.steps.length;
    active.update = run => {
      if (run.elapsed < 1.35) return;
      run.elapsed = 0;
      copy.textContent = station.steps[run.count];
      run.count += 1;
      display.textContent = run.count + " / " + station.steps.length;
      if (run.count === station.steps.length) {
        run.update = next => {
          if (next.elapsed >= 1.45) complete(station);
        };
      }
    };
  }

  function openSkill(skill) {
    open(skill.name, skill.name, skill.description || skill.name + " is part of the skill collection.");
    active.update = run => {
      if (run.elapsed >= 3.9) close();
    };
  }

  function timingRide(scene, run) {
    const cue = rideCue(scene);
    if (!cue.ready || run.pass === cue.pass) return;
    run.pass = cue.pass;
    run.count += 1;
    scene.hit = 0.42;
  }

  function popcornRide(scene, run) {
    const lane = (run.count * 2 + 1) % 3;
    scene.cup = {lane, target: lane, drop: Math.min(1, run.elapsed / 1.3)};
    if (run.elapsed < 1.3) return;
    run.elapsed = 0;
    run.count += 1;
    scene.hit = 0.42;
  }

  function pondRide(scene, run) {
    scene.hungry = run.count % 2;
    if (run.elapsed < 1.4) return;
    run.elapsed = 0;
    scene.feed = {duck: scene.hungry, time: 1.4};
    run.count += 1;
  }

  const rideRules = {
    "ferris-wheel": [timingRide, "photos"],
    carousel: [timingRide, "rings"],
    popcorn: [popcornRide, "kernels"],
    pond: [pondRide, "ducks fed"],
  };

  function openRide(scene) {
    open(scene.id, scene.challenge, scene.intro);
    const [updateRide, item] = rideRules[scene.id];
    active.scene = scene;
    scene.playing = true;
    display.textContent = "0 / 3 " + item;
    active.update = run => {
      const before = run.count;
      updateRide(scene, run);
      if (before === run.count) return;
      display.textContent = run.count + " / 3 " + item;
      if (run.count === 3) {
        run.elapsed = 0;
        run.update = next => {
          if (next.elapsed >= .85) complete(scene);
        };
      }
    };
  }

  return {
    close, openRide, openSkill, openStation,
    message(id, name, description, hint, seconds = 0) {
      open(id, name, description);
      display.textContent = hint;
      if (seconds) active.update = run => { if (run.elapsed >= seconds) close(); };
    },
    get id() { return active?.id; },
    tick(delta) {
      if (!active) return;
      active.elapsed += delta;
      active.update?.(active);
    },
  };
}
