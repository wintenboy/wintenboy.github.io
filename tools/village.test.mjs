// node --experimental-default-type=module --test tools/village.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {openBag} from "../docs/assets/park-village.js";
import {createTerrain, distance} from "../docs/assets/park-world.js";

const read = name => JSON.parse(readFileSync(new URL("../content/" + name + ".json", import.meta.url)));
const data = read("village");
const terrain = createTerrain(read("skills-park"));
const [pip, maple, nori] = data.villagers;
const get = id => data.spots.find(s => s.id === id);
function memory() {
  const map = new Map();
  return {getItem:k => map.get(k), setItem:(k,v) => map.set(k,v)};
}

test("All sources, neighbors, requests and skill homes are reachable on park paths", () => {
  const origin = terrain.worldPoint(terrain.hub, [768,528]);
  for (const entry of [...data.villagers, ...data.spots, ...read("skills").skills]) {
    const district = terrain.districts.find(d => d.id === entry.district);
    assert.ok(district);
    for (const xy of entry.route ?? (entry.stop ? [entry.stop] : district.npcStarts)) {
      const target = terrain.worldPoint(district, xy);
      assert.ok(distance(target, terrain.nearest(target)) < 1, entry.id);
      assert.ok(terrain.route(origin, target).length, entry.id);
    }
    for (const [id, text, thanks] of entry.requests ?? []) {
      const source = get(data.items[id].source);
      assert.ok(source.item === id || source.fish.includes(id));
      assert.ok(text && thanks);
    }
  }
});

test("Cooldown, handover, perks and the complete nine-request sequence survive reload", () => {
  const storage = memory();
  let store = openBag(data, assert.fail, storage);
  assert.equal(store.deliver(pip, 0), false);
  assert.equal(store.harvest(get("orchard"), 1000), 1);
  assert.equal(store.harvest(get("orchard"), 1500), 0);
  assert.ok(store.deliver(pip, 0));
  assert.equal(store.deliver(pip, 0), false);
  assert.equal(store.bag.pear, 0);
  store = openBag(data, assert.fail, storage);
  assert.equal(store.harvest(get("orchard"), 2000), 0);
  store.harvest(get("garden"), 1000);
  assert.ok(store.deliver(maple, 0));
  assert.equal(store.harvest(get("beach"), 1000), 2);
  assert.ok(store.deliver(nori, 0));
  assert.ok(store.deliver(maple, 1));
  assert.equal(store.harvest(get("garden"), 32000), 2);
  for (const spot of [get("pier"), get("pond")]) {
    const normal = store.fish(spot, () => .8);
    const rare = store.fish(spot, () => .3);
    assert.deepEqual([normal.id, rare.id], spot.fish);
  }
  for (const [friend, step] of [[pip,1], [pip,2], [maple,2], [nori,1], [nori,2]]) {
    assert.ok(store.deliver(friend, step));
    assert.equal(store.deliver(friend, step), false);
  }
  const saved = openBag(data, assert.fail, storage);
  assert.deepEqual(saved.hearts, {pip:3, maple:3, nori:3});
  assert.equal(Object.values(saved.best).filter(Boolean).length, 4);
  assert.equal(saved.bag.koi, 0);
});

test("Fishing guarantees a rare catch and preserves personal bests", () => {
  const store = openBag(data, assert.fail, memory());
  for (let i=0; i<3; i++) assert.equal(store.fish(get("pond"), () => .9).id, "minnow");
  assert.equal(store.fish(get("pond"), () => .9).id, "koi");
  const size = store.best.koi;
  assert.equal(store.fish(get("pond"), () => .01).record, false);
  assert.equal(store.best.koi, size);
});

test("An unreadable bag recovers from backup. A newer version stays untouched.", () => {
  const storage = memory(), key = "wintenboy.village.v1", warnings = [];
  const visit = () => openBag(data, msg => warnings.push(msg), storage);
  const store = visit();
  store.harvest(get("orchard"), 1000);
  store.deliver(pip, 0);
  storage.setItem(key, "invalid");
  assert.equal(visit().bag.pear, 1);
  storage.setItem(key, '{"version":9}');
  visit().harvest(get("beach"), 1000);
  assert.equal(storage.getItem(key), '{"version":9}');
  assert.equal(warnings.length, 2);
});
