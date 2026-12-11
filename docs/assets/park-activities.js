import {rideCue} from "./park-attractions.js?v=park-world";

const lanes = ["Left", "Center", "Right"];
const ducks = ["Gold", "Ivory"];
const kernels = [0, 2, 1, 2, 0];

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
        // The current visit can still be played when storage is unavailable.
      }
    },
  };
}

export function createActivities({reduced, progress, award, stationById, focusMap}) {
  const panel = document.getElementById("park-encounter");
  const title = document.getElementById("park-encounter-title");
  const type = document.getElementById("park-encounter-type");
  const copy = document.getElementById("park-encounter-copy");
  const display = document.getElementById("park-encounter-display");
  const feedback = document.getElementById("park-encounter-feedback");
  const controls = document.getElementById("park-encounter-actions");
  const dismiss = document.getElementById("park-dismiss");
  let run;
  let paused = false;

  function close(returnFocus = false) {
    if (run?.scene) {
      run.scene.playing = false;
      run.scene.cup = null;
    }
    run = null;
    panel.hidden = true;
    if (returnFocus) focusMap();
  }

  function open(name, label, description) {
    const fromKeyboard = document.activeElement?.matches(":focus-visible");
    close();
    title.textContent = name;
    type.textContent = label;
    copy.textContent = description;
    display.replaceChildren();
    display.className = "";
    controls.replaceChildren();
    feedback.textContent = "";
    delete panel.dataset.status;
    panel.hidden = false;
    if (fromKeyboard) dismiss.focus({preventScroll: true});
  }

  function button(label, handler) {
    const control = document.createElement("button");
    control.type = "button";
    control.textContent = label;
    control.disabled = paused;
    control.addEventListener("click", () => {
      if (!paused) handler();
    });
    controls.append(control);
    return control;
  }

  function complete(activity) {
    const saved = progress.stamps.has(activity.id);
    award(activity);
    type.textContent = saved ? "Stamp collected" : "Stamp earned";
    feedback.textContent = activity.stamp + " added to your field journal.";
    panel.dataset.status = "success";
    run = {id: activity.id};
    controls.replaceChildren();
    const next = button("Back to park", () => close(true));
    if (activity.scene) {
      activity.scene.playing = false;
      activity.scene.cup = null;
      button("Play again", () => openRide(activity.scene));
    }
    if (document.activeElement === document.body) next.focus({preventScroll: true});
  }

  function miss(message) {
    panel.dataset.status = "miss";
    feedback.textContent = message;
  }

  function openStation(station) {
    open(station.name, "Skill mission", station.intro);
    const missing = station.requires?.filter(id => !progress.stamps.has(id)) ?? [];
    if (missing.length) {
      type.textContent = "Locked";
      copy.textContent = "Collect the four district mission stamps to open the observatory.";
      feedback.textContent = "Still to finish: " + missing.map(id => stationById.get(id).name).join(", ") + ".";
      run = {id: station.id};
      return;
    }
    run = {id: station.id, stage: 0};
    const meter = document.createElement("p");
    meter.className = "park-encounter__meter";
    const updateMeter = () => { meter.textContent = (run.stage + " / " + station.steps.length + " steps"); };
    display.append(meter);
    updateMeter();
    for (const [action, label] of station.actions) {
      button(label, () => {
        const [expected, result] = station.steps[run.stage];
        if (action !== expected) {
          miss("Try the next step in the workflow.");
          return;
        }
        run.stage += 1;
        updateMeter();
        delete panel.dataset.status;
        if (run.stage === station.steps.length) {
          copy.textContent = result;
          complete(station);
        } else {
          feedback.textContent = result;
        }
      });
    }
  }

  function openSkill(skill, firstVisit) {
    open(skill.name, firstVisit ? "Skill discovered" : "Skill resident", skill.description || skill.name + " is part of the skill collection.");
    run = {id: skill.name};
    if (typeof skill.href === "string" && /^https?:\/\//.test(skill.href)) {
      const link = document.createElement("a");
      link.href = skill.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Visit website ↗";
      controls.append(link);
    }
  }

  function scoreText(score, goal, item) {
    return score + " / " + goal + " " + item;
  }

  function timingGame(scene) {
    const wheel = scene.id === "ferris-wheel";
    const goal = 3;
    const meter = document.createElement("div");
    meter.className = "park-timing";
    meter.setAttribute("aria-hidden", "true");
    meter.innerHTML = '<span class="park-timing__target"></span><span class="park-timing__cursor"></span>';
    const count = document.createElement("p");
    count.className = "park-encounter__meter";
    count.textContent = scoreText(0, goal, wheel ? "photos" : "rings");
    display.append(meter, count);
    const action = button(wheel ? "Take photo" : "Grab ring", () => {
      const cue = rideCue(scene);
      if (!cue.ready || cue.pass === run.lastPass) {
        miss(cue.pass === run.lastPass ? "Wait for the next pass." : "Try when the marker turns green.");
        return;
      }
      run.lastPass = cue.pass;
      run.score += 1;
      scene.hit = 0.42;
      count.textContent = scoreText(run.score, goal, wheel ? "photos" : "rings");
      if (run.score === goal) complete({...scene, scene});
      else {
        delete panel.dataset.status;
        feedback.textContent = wheel ? "Cabin captured." : "Ring caught.";
      }
    });
    run.paint = () => {
      const cue = rideCue(scene);
      meter.style.setProperty("--timing", cue.position * 100 + "%");
      meter.dataset.ready = String(cue.ready);
      action.dataset.ready = String(cue.ready);
    };
    run.paint();
  }

  function popcornGame(scene) {
    const round = kernels.slice();
    const offset = Math.floor(Math.random() * round.length);
    const guide = document.createElement("div");
    const count = document.createElement("p");
    guide.className = "park-pop";
    guide.setAttribute("aria-hidden", "true");
    count.className = "park-encounter__meter";
    display.append(guide, count);

    const slots = lanes.map((label, index) => {
      const slot = document.createElement("span");
      slot.className = "park-pop__slot";
      const kernel = document.createElement("i");
      slot.append(kernel);
      guide.append(slot);
      const move = button(label, () => select(index));
      return {slot, move};
    });
    let lane = 1;
    let index = 0;
    let elapsed = 0;
    let caught = 0;
    const duration = reduced.matches ? 2.9 : 1.8;
    function select(value) {
      lane = value;
      slots.forEach(({slot, move}, k) => {
        slot.dataset.cup = String(k === lane);
        move.setAttribute("aria-pressed", String(k === lane));
      });
    }
    function paint() {
      const target = round[(index + offset) % round.length];
      const drop = Math.min(1, elapsed / duration);
      const state = target + "/" + index;
      if (state !== guide.dataset.kernel) {
        guide.dataset.kernel = state;
        slots.forEach(({slot}, k) => { slot.dataset.falling = String(k === target); });
        count.textContent = caught + " caught · Kernel " + (index + 1) + " of " + round.length + " · " + lanes[target];
      }
      guide.style.setProperty("--drop", drop * 28 + "px");
      scene.cup = {lane, target, drop};
      return target;
    }
    select(1);
    paint();
    run.paint = delta => {
      elapsed += delta;
      const target = paint();
      if (elapsed < duration) return;
      if (lane === target) {
        caught += 1;
        scene.hit = 0.4;
        feedback.textContent = "Caught!";
        delete panel.dataset.status;
      } else {
        miss("That kernel landed in the " + lanes[target].toLowerCase() + " lane.");
      }
      index += 1;
      elapsed = 0;
      if (index < round.length) {
        paint();
        return;
      }
      count.textContent = caught + " / " + round.length + " kernels caught";
      if (caught >= 3) {
        complete({...scene, scene});
      } else {
        run = {id: scene.id};
        scene.playing = false;
        scene.cup = null;
        controls.replaceChildren();
        button("Try again", () => openRide(scene)).focus({preventScroll: true});
        miss("Catch at least three kernels to earn the stamp.");
      }
    };
    run.key = key => {
      const laneIndex = Number(key) - 1;
      if (!Number.isInteger(laneIndex) || !slots[laneIndex]) return false;
      select(laneIndex);
      return true;
    };
  }

  function pondGame(scene) {
    const demand = Math.floor(Math.random() * ducks.length);
    let hungry = demand;
    let fed = 0;
    const cue = document.createElement("p");
    cue.className = "park-encounter__meter";
    display.append(cue);
    function showDemand() {
      cue.textContent = ducks[hungry] + " duck is hungry · " + fed + " / 3 fed";
      scene.hungry = hungry;
    }
    for (const [i, duck] of ducks.entries()) {
      button("Feed " + duck.toLowerCase() + " duck", () => {
        if (i !== hungry) {
          miss("That duck is full. Look for the hungry one.");
          return;
        }
        scene.feed = {duck: i, time: 1.4};
        fed += 1;
        if (fed === 3) {
          cue.textContent = "3 / 3 fed";
          complete({...scene, scene});
        } else {
          delete panel.dataset.status;
          feedback.textContent = duck + " duck swims for the crumb.";
          hungry = 1 - hungry;
          showDemand();
        }
      });
    }
    showDemand();
  }

  function openRide(scene) {
    open(scene.challenge, scene.label, scene.intro);
    scene.playing = true;
    scene.assist = reduced.matches;
    run = {id: scene.id, scene, score: 0, lastPass: -1};
    if (scene.id === "popcorn") popcornGame(scene);
    else if (scene.id === "pond") pondGame(scene);
    else timingGame(scene);
  }

  dismiss.addEventListener("click", () => close(true));
  return {
    close,
    openRide,
    openSkill,
    openStation,
    get visible() { return !panel.hidden; },
    get id() { return run?.id; },
    tick(delta) {
      run?.paint?.(delta);
    },
    keyboard(event) {
      if (!paused && run?.key?.(event.key)) return true;
      if (event.key !== "Escape" || panel.hidden) return false;
      close(true);
      return true;
    },
    setPaused(value) {
      paused = value;
      for (const control of controls.querySelectorAll("button")) control.disabled = value;
    },
  };
}
