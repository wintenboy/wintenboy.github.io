export const distance = (from, to) => Math.hypot(to.x - from.x, to.y - from.y);

function makeGraph(trails) {
  const nodes = new Map();
  const edges = [];
  for (const trail of trails) {
    let previous;
    for (const [x, y] of trail) {
      const key = x + "," + y;
      if (!nodes.has(key)) nodes.set(key, {x, y, neighbors: []});
      const node = nodes.get(key);
      if (previous && previous !== node && !previous.neighbors.includes(node)) {
        previous.neighbors.push(node);
        node.neighbors.push(previous);
        edges.push([previous, node]);
      }
      previous = node;
    }
  }
  return edges;
}

function closestPoint(edges, point) {
  let closest;
  let best = Infinity;
  for (const edge of edges) {
    const [start, end] = edge;
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const t = Math.max(0, Math.min(1, ((point.x - start.x) * dx + (point.y - start.y) * dy) / (dx * dx + dy * dy)));
    const x = start.x + dx * t;
    const y = start.y + dy * t;
    const squared = (point.x - x) ** 2 + (point.y - y) ** 2;
    if (squared < best) {
      best = squared;
      closest = {x, y, edge};
    }
  }
  return closest;
}

function shortestPath(from, to) {
  if (from.edge === to.edge) return [from, to];
  const start = {x: from.x, y: from.y, neighbors: from.edge};
  const finish = {x: to.x, y: to.y, neighbors: []};
  const frontier = new Map([[start, 0]]);
  const previous = new Map([[start, null]]);
  const visited = new Set();
  while (frontier.size) {
    let current;
    let lowest = Infinity;
    for (const [node, cost] of frontier) {
      if (cost < lowest) {
        current = node;
        lowest = cost;
      }
    }
    if (current === finish) {
      const route = [];
      for (let step = current; step; step = previous.get(step)) route.push(step);
      return route.reverse();
    }
    frontier.delete(current);
    visited.add(current);
    const neighbors = to.edge.includes(current) ? [...current.neighbors, finish] : current.neighbors;
    for (const neighbor of neighbors) {
      if (visited.has(neighbor)) continue;
      const cost = lowest + distance(current, neighbor);
      if (cost >= (frontier.get(neighbor) ?? Infinity)) continue;
      frontier.set(neighbor, cost);
      previous.set(neighbor, current);
    }
  }
  return [];
}

const promenade = [
  [[96, 112], [768, 112], [1440, 112], [1440, 528], [1440, 921], [768, 921], [96, 921], [96, 528], [96, 112]],
  [[96, 528], [310, 528], [550, 528], [768, 528], [990, 528], [1230, 528], [1440, 528]],
  [[768, 112], [768, 320], [768, 528], [768, 756], [768, 921]],
];

export function createTerrain(map) {
  const districts = map.districts;
  const cols = Math.max(...districts.map(district => district.col)) + 1;
  const rows = Math.max(...districts.map(district => district.row)) + 1;
  const hub = districts.find(district => district.id === "festival");
  const byCell = new Map(districts.map(district => [district.col + "," + district.row, district]));
  const worldPoint = (district, [x, y]) => ({x: x + district.col * map.width, y: y + district.row * map.height});
  const districtAt = point => byCell.get(Math.floor(point.x / map.width) + "," + Math.floor(point.y / map.height)) ?? hub;
  const crossings = [];
  const localTrails = new Map();
  const crossingOffsets = [
    {col: -1, row: 0, trail: [[0, 528], [96, 528]]},
    {col: 1, row: 0, trail: [[1440, 528], [1536, 528]]},
    {col: 0, row: -1, trail: [[768, 0], [768, 112]]},
    {col: 0, row: 1, trail: [[768, 921], [768, 1024]]},
  ];
  for (const district of districts) {
    const trails = [...(district === hub ? map.trails : district.loop === false ? promenade.slice(1) : promenade)];
    const links = [];
    for (const exit of crossingOffsets) {
      const cell = (district.col + exit.col) + "," + (district.row + exit.row);
      if (!byCell.has(cell)) continue;
      links.push(exit.trail);
      if (exit.col === 1 || exit.row === 1) {
        crossings.push({point: worldPoint(district, exit.trail[1]), vertical: exit.row === 1});
      }
    }
    localTrails.set(district, {trails, links});
  }
  const lift = (district, trail) => trail.map(point => {
    const {x, y} = worldPoint(district, point);
    return [x, y];
  });
  const allTrails = [];
  const districtsEdges = new Map();
  for (const [district, {trails, links}] of localTrails) {
    const local = trails.map(trail => lift(district, trail));
    districtsEdges.set(district, makeGraph(local));
    allTrails.push(...local, ...links.map(trail => lift(district, trail)));
  }
  const edges = makeGraph(allTrails);
  return {
    cols, rows, hub, districts, crossings, worldPoint, districtAt,
    width: cols * map.width,
    height: rows * map.height,
    nearest(point, district) {
      return closestPoint(district ? districtsEdges.get(district) : edges, point);
    },
    route(start, finish) {
      return shortestPath(closestPoint(edges, start), closestPoint(edges, finish));
    },
    walk(start, dx, dy) {
      const candidate = {x: start.x + dx, y: start.y + dy};
      const nearest = closestPoint(edges, candidate);
      return distance(nearest, candidate) <= 26 && candidate.x > 12 && candidate.y > 12 &&
        candidate.x < cols * map.width - 12 && candidate.y < rows * map.height - 12;
    },
  };
}
