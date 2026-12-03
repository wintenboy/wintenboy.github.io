const BALL_RADIUS = 4;
const BRICK_HEIGHT = 6;
const BRICK_GAP = 4;
const STARTING_LIVES = 3;
const LAYOUT = [
  [1, 2, 3, 2, 1],
  [0, 3, 1, 3, 0],
];
const BRICK_COLORS = ["", "#a3b2a3", "#c1c9be", "#d0d2c9"];

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function mountGame(game, opener, status) {
  const canvas = game.querySelector("canvas");
  const paddle = game.querySelector(".arcade-paddle");
  const context = canvas.getContext("2d");
  if (!context) {
    opener.disabled = true;
    return;
  }

  const events = new AbortController();
  const listeners = {signal: events.signal};
  const idleLabel = opener.textContent;
  let width = 0;
  let height = 0;
  let paddleWidth = 0;
  let paddleX = 0;
  let paddleY = 0;
  let brickWidth = 0;
  let bricks = [];
  let ball = null;
  let lives = STARTING_LIVES;
  let timeToServe = 0;
  let active = false;
  let touchId = null;
  let frame = 0;
  let lastTime = 0;

  function movePaddle(x) {
    const edge = paddleWidth / 2 + 4;
    paddleX = clamp(x, edge, width - edge);
    // The visible paddle's top edge is the ball's collision line.
    paddle.style.transform = "translate3d(" + paddleX + "px, " +
      (paddleY + 3) + "px, 0) translate(-50%, -50%)";
  }

  function movePaddleFromPointer(clientX) {
    const rect = game.getBoundingClientRect();
    if (rect.width) movePaddle((clientX - rect.left) * width / rect.width);
  }

  function sizeField() {
    const oldWidth = width;
    const oldHeight = height;
    width = game.clientWidth;
    height = game.clientHeight;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    context.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);

    paddleWidth = paddle.offsetWidth;
    paddleY = height - 11;
    movePaddle(oldWidth ? paddleX / oldWidth * width : width / 2);

    const columns = LAYOUT[0].length;
    brickWidth = clamp(Math.floor((width - 32) / columns), 10, 18);
    const span = columns * (brickWidth + BRICK_GAP) - BRICK_GAP;
    const left = (width - span) / 2;
    const top = Math.round(height * 0.13);
    for (const brick of bricks) {
      brick.x = left + brick.column * (brickWidth + BRICK_GAP);
      brick.y = top + brick.row * (BRICK_HEIGHT + BRICK_GAP);
    }
    if (ball && oldWidth && oldHeight) {
      ball.x = clamp(ball.x / oldWidth * width, BALL_RADIUS, width - BALL_RADIUS);
      ball.y = clamp(ball.y / oldHeight * height, BALL_RADIUS, height - BALL_RADIUS);
    }
  }

  function serve() {
    const target = bricks.reduce((lowest, brick) => brick.y >= lowest.y ? brick : lowest);
    const y = paddleY - BALL_RADIUS - 5;
    const dx = target.x + brickWidth / 2 - paddleX;
    const dy = target.y + BRICK_HEIGHT / 2 - y;
    const speed = clamp(height * 0.68, 42, 108);
    const distance = Math.hypot(dx, dy);
    ball = {x: paddleX, y, vx: dx / distance * speed, vy: dy / distance * speed};
  }

  function draw() {
    context.clearRect(0, 0, width, height);
    for (const brick of bricks) {
      const x = Math.round(brick.x);
      const y = Math.round(brick.y);
      context.fillStyle = "#6b786d";
      context.fillRect(x + 1, y, brickWidth - 2, BRICK_HEIGHT);
      context.fillRect(x, y + 1, brickWidth, BRICK_HEIGHT - 2);
      context.fillStyle = BRICK_COLORS[brick.color];
      context.fillRect(x + 1, y + 1, brickWidth - 2, BRICK_HEIGHT - 2);
      context.fillStyle = "#f2f4ef9c";
      context.fillRect(x + 2, y + 1, brickWidth - 4, 1);
    }

    const x = Math.round(ball?.x ?? paddleX);
    const y = Math.round(ball?.y ?? paddleY - BALL_RADIUS - 5);
    context.fillStyle = "#475b4e";
    context.fillRect(x - 2, y - 4, 4, 8);
    context.fillRect(x - 4, y - 2, 8, 4);
    context.fillRect(x - 3, y - 3, 6, 6);
    context.fillStyle = "#e8eee5";
    context.fillRect(x - 2, y - 2, 2, 2);
  }

  function stopLoop() {
    cancelAnimationFrame(frame);
    frame = 0;
    lastTime = 0;
  }

  function stop(message, finished = false) {
    active = false;
    stopLoop();
    game.hidden = true;
    touchId = null;
    opener.textContent = finished ? "Play again" : idleLabel;
    delete opener.dataset.gameActive;
    status.textContent = message;
  }

  function updateBall(seconds) {
    if (!ball) {
      timeToServe -= seconds;
      if (timeToServe <= 0) serve();
      return;
    }

    const lastX = ball.x;
    const lastY = ball.y;
    ball.x += ball.vx * seconds;
    ball.y += ball.vy * seconds;
    if (ball.x < BALL_RADIUS || ball.x > width - BALL_RADIUS) {
      ball.x = clamp(ball.x, BALL_RADIUS, width - BALL_RADIUS);
      ball.vx *= -1;
    }
    if (ball.y < BALL_RADIUS) {
      ball.y = BALL_RADIUS;
      ball.vy = Math.abs(ball.vy);
    }

    const brickIndex = bricks.findIndex(brick =>
      ball.x + BALL_RADIUS >= brick.x && ball.x - BALL_RADIUS <= brick.x + brickWidth &&
      ball.y + BALL_RADIUS >= brick.y && ball.y - BALL_RADIUS <= brick.y + BRICK_HEIGHT);
    if (brickIndex !== -1) {
      const [brick] = bricks.splice(brickIndex, 1);
      if (bricks.length === 0) {
        stop("All bricks cleared.", true);
        return;
      }
      if (lastX + BALL_RADIUS < brick.x || lastX - BALL_RADIUS > brick.x + brickWidth) {
        ball.x = lastX;
        ball.vx *= -1;
      } else {
        ball.y = lastY;
        ball.vy *= -1;
      }
    }

    const reachesPaddle = lastY + BALL_RADIUS <= paddleY && ball.y + BALL_RADIUS >= paddleY;
    if (ball.vy > 0 && reachesPaddle) {
      const offset = (ball.x - paddleX) / (paddleWidth / 2 + BALL_RADIUS);
      if (Math.abs(offset) <= 1) {
        const speed = Math.min(134, Math.hypot(ball.vx, ball.vy) + 5);
        const angle = offset * Math.PI / 3;
        ball.y = paddleY - BALL_RADIUS;
        ball.vx = Math.sin(angle) * speed;
        ball.vy = -Math.cos(angle) * speed;
      }
    }

    if (ball.y - BALL_RADIUS > height) {
      lives -= 1;
      ball = null;
      if (lives === 0) {
        stop("Game over.", true);
        return;
      }
      timeToServe = 0.55;
      status.textContent = lives === 1 ? "One ball left." : "Two balls left.";
    }
  }

  function tick(now) {
    if (!active) return;
    if (lastTime) {
      // Short steps keep the ball from passing through the small sprites.
      const elapsed = Math.min((now - lastTime) / 1000, 0.04);
      const steps = Math.ceil(elapsed * 120);
      for (let step = 0; step < steps && active; step += 1) updateBall(elapsed / steps);
    }
    lastTime = now;
    if (!active) return;
    draw();
    frame = requestAnimationFrame(tick);
  }

  function start() {
    active = true;
    game.hidden = false;
    opener.textContent = "Stop";
    opener.dataset.gameActive = "true";
    lives = STARTING_LIVES;
    ball = null;
    width = 0;
    bricks = LAYOUT.flatMap((row, rowIndex) => row.flatMap((color, column) =>
      color ? [{row: rowIndex, column, color, x: 0, y: 0}] : []));
    sizeField();
    serve();
    status.textContent = "Game started.";
    draw();
    frame = requestAnimationFrame(tick);
  }

  opener.addEventListener("click", () => {
    if (active) stop("Game stopped.");
    else start();
  }, listeners);

  opener.addEventListener("keydown", event => {
    if (!active || (event.key !== "ArrowLeft" && event.key !== "ArrowRight")) return;
    event.preventDefault();
    movePaddle(paddleX + (event.key === "ArrowLeft" ? -10 : 10));
  }, listeners);

  window.addEventListener("pointermove", event => {
    if (active && (event.pointerType !== "touch" || event.pointerId === touchId)) movePaddleFromPointer(event.clientX);
  }, {...listeners, capture: true, passive: true});

  game.addEventListener("pointerdown", event => {
    if (!active || event.pointerType !== "touch" || !event.isPrimary) return;
    touchId = event.pointerId;
    game.setPointerCapture(touchId);
    movePaddleFromPointer(event.clientX);
  }, listeners);
  game.addEventListener("lostpointercapture", () => { touchId = null; }, listeners);

  document.addEventListener("keydown", event => {
    if (active && event.key === "Escape" && !event.defaultPrevented) stop("Game stopped.");
  }, listeners);
  document.addEventListener("visibilitychange", () => {
    if (!active) return;
    if (document.hidden) stopLoop();
    else if (!frame) frame = requestAnimationFrame(tick);
  }, listeners);

  const sizeObserver = new ResizeObserver(() => {
    if (active && (width !== game.clientWidth || height !== game.clientHeight)) {
      sizeField();
      draw();
    }
  });
  sizeObserver.observe(game);

  return () => {
    stopLoop();
    sizeObserver.disconnect();
    events.abort();
  };
}

let mountedGame;
let dispose;

function connect() {
  const game = document.querySelector("#arcade-game");
  const opener = document.querySelector("#arcade-toggle");
  const status = document.querySelector("#arcade-status");
  if (!game || !opener || !status || game === mountedGame) return;
  mountedGame = game;
  dispose = mountGame(game, opener, status);
}

document.addEventListener("astro:before-swap", () => {
  dispose?.();
  dispose = undefined;
  mountedGame = undefined;
});
document.addEventListener("astro:page-load", connect);
connect();