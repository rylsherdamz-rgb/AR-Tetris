// Browser-only AR Tetris: webcam + MediaPipe Tasks Hands + Canvas overlay.
// This is a lightweight, self-contained client (Django only serves files).

import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const hud = document.getElementById("hud");
const statusEl = document.getElementById("status");
const topStatusEl = document.getElementById("topStatus");
const ctx = canvas.getContext("2d");

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

const UI = {
  accent: "#79b4ff",
  green: "#32e39b",
  red: "#ff6b6b",
  white: "#eef0ff",
  sub: "#b5b8c9",
};

// --- Tetris (minimal) ---
const BOARD_W = 10, BOARD_H = 20;
const SHAPES = {
  I: [[[1,1,1,1]], [[1],[1],[1],[1]]],
  O: [[[1,1],[1,1]]],
  T: [[[0,1,0],[1,1,1]], [[1,0],[1,1],[1,0]], [[1,1,1],[0,1,0]], [[0,1],[1,1],[0,1]]],
  S: [[[0,1,1],[1,1,0]], [[1,0],[1,1],[0,1]]],
  Z: [[[1,1,0],[0,1,1]], [[0,1],[1,1],[1,0]]],
  J: [[[1,0,0],[1,1,1]], [[1,1],[1,0],[1,0]], [[1,1,1],[0,0,1]], [[0,1],[0,1],[1,1]]],
  L: [[[0,0,1],[1,1,1]], [[1,0],[1,0],[1,1]], [[1,1,1],[1,0,0]], [[1,1],[0,1],[0,1]]],
};
const COLORS = { I:"#f5f258", O:"#4ef0e6", T:"#d66bff", S:"#32e39b", Z:"#ff6b6b", J:"#ffb347", L:"#6ec1ff" };
const KIND_ORDER = ["I","O","T","S","Z","J","L"];

function newBag() {
  const b = [...KIND_ORDER];
  for (let i=b.length-1;i>0;i--) { const j = Math.floor(Math.random()*(i+1)); [b[i],b[j]]=[b[j],b[i]]; }
  return b;
}

function fits(board, piece) {
  const shape = SHAPES[piece.kind][piece.rot % SHAPES[piece.kind].length];
  for (let r=0;r<shape.length;r++) for (let c=0;c<shape[0].length;c++) {
    if (!shape[r][c]) continue;
    const x = piece.x + c, y = piece.y + r;
    if (x<0 || x>=BOARD_W || y<0 || y>=BOARD_H) return false;
    if (board[y][x]) return false;
  }
  return true;
}

function place(board, piece) {
  const shape = SHAPES[piece.kind][piece.rot % SHAPES[piece.kind].length];
  for (let r=0;r<shape.length;r++) for (let c=0;c<shape[0].length;c++) {
    if (!shape[r][c]) continue;
    board[piece.y+r][piece.x+c] = piece.kind;
  }
}

function clearLines(board) {
  let cleared=0;
  for (let y=BOARD_H-1;y>=0;y--) {
    if (board[y].every(v=>v)) { board.splice(y,1); board.unshift(Array(BOARD_W).fill("")); cleared++; y++; }
  }
  return cleared;
}

function spawn(kind) {
  const shape = SHAPES[kind][0];
  return { kind, rot:0, x: Math.floor((BOARD_W - shape[0].length)/2), y:0 };
}

const game = {
  board: Array.from({length:BOARD_H}, ()=>Array(BOARD_W).fill("")),
  bag: newBag(), bagI: 0,
  active: null,
  next: null,
  score: 0, lines: 0, level: 1,
  paused: false, over: false,
  fallAcc: 0, lockAcc: 0,
  soft: false,
};

function nextKind() {
  if (game.bagI >= game.bag.length) { game.bag = newBag(); game.bagI = 0; }
  return game.bag[game.bagI++];
}

function resetGame() {
  game.board = Array.from({length:BOARD_H}, ()=>Array(BOARD_W).fill(""));
  game.bag = newBag(); game.bagI = 0;
  game.active = spawn(nextKind());
  game.next = nextKind();
  game.score = 0; game.lines = 0; game.level = 1;
  game.paused = false; game.over = !fits(game.board, game.active);
  game.fallAcc = 0; game.lockAcc = 0;
}
resetGame();

function tryMove(dx) {
  const p = { ...game.active, x: game.active.x + dx };
  if (fits(game.board, p)) { game.active = p; game.lockAcc = 0; return true; }
  return false;
}
function tryRotate() {
  const p0 = { ...game.active, rot: game.active.rot + 1 };
  for (const k of [0,-1,1,-2,2]) {
    const p = { ...p0, x: p0.x + k };
    if (fits(game.board,p)) { game.active = p; game.lockAcc = 0; return true; }
  }
  return false;
}
function stepDown() {
  const p = { ...game.active, y: game.active.y + 1 };
  if (fits(game.board,p)) { game.active = p; return true; }
  return false;
}
function hardDrop() {
  let d=0;
  while (stepDown()) d++;
  game.score += 2*d;
  game.lockAcc = 0.5;
}

function lockIfNeeded() {
  if (game.lockAcc < 0.35) return;
  place(game.board, game.active);
  const cleared = clearLines(game.board);
  if (cleared) {
    const base = {1:100,2:300,3:500,4:800}[cleared];
    game.score += base * game.level;
    game.lines += cleared;
    game.level = 1 + Math.floor(game.lines/10);
  }
  const kind = game.next;
  game.next = nextKind();
  game.active = spawn(kind);
  game.over = !fits(game.board, game.active);
  game.fallAcc = 0; game.lockAcc = 0;
}

// --- Gestures ---
let lastMoveT = 0, lastRotT = 0, lastDropT = 0, lastPauseT = 0;
let pinched = false;
let fistStart = null;
let openStart = null;

function dist(a,b){ const dx=a.x-b.x, dy=a.y-b.y; return Math.hypot(dx,dy); }
function fingerExtended(lm, tip, pip){ return lm[tip].y < lm[pip].y; }
function isFist(lm){
  const idx=fingerExtended(lm,8,6), mid=fingerExtended(lm,12,10), ring=fingerExtended(lm,16,14), pinky=fingerExtended(lm,20,18);
  return !(idx||mid||ring||pinky);
}
function isOpen(lm){
  const idx=fingerExtended(lm,8,6), mid=fingerExtended(lm,12,10), ring=fingerExtended(lm,16,14), pinky=fingerExtended(lm,20,18);
  return (idx&&mid&&ring&&pinky);
}
function isPinch(lm){
  const d = dist(lm[4], lm[8]);
  const scale = Math.max(1e-6, dist(lm[0], lm[9]));
  return (d/scale) < 0.35;
}

// --- Rendering ---
function drawBoard(w, h, obs) {
  const cell = clamp(Math.floor(Math.min(w,h)/26), 18, 30);
  const hudW = 300, gap = 22;
  const boardWpx = BOARD_W*cell, boardHpx = BOARD_H*cell;
  const totalW = boardWpx + gap + hudW;
  const ox = clamp(Math.floor((w-totalW)/2), 10, w-boardWpx-hudW-10);
  const oy = clamp(Math.floor((h-boardHpx)/2), 10, h-boardHpx-10);

  // glass panel
  ctx.fillStyle = "rgba(20,22,30,0.55)";
  ctx.fillRect(ox-12, oy-12, boardWpx+24, boardHpx+24);
  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.strokeRect(ox-12, oy-12, boardWpx+24, boardHpx+24);

  // grid
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  for (let x=0;x<=BOARD_W;x++){ ctx.beginPath(); ctx.moveTo(ox+x*cell,oy); ctx.lineTo(ox+x*cell,oy+boardHpx); ctx.stroke(); }
  for (let y=0;y<=BOARD_H;y++){ ctx.beginPath(); ctx.moveTo(ox,oy+y*cell); ctx.lineTo(ox+boardWpx,oy+y*cell); ctx.stroke(); }

  // locked
  for (let y=0;y<BOARD_H;y++) for (let x=0;x<BOARD_W;x++){
    const k = game.board[y][x]; if (!k) continue;
    ctx.fillStyle = COLORS[k]; ctx.globalAlpha = 0.9;
    ctx.fillRect(ox+x*cell+1, oy+y*cell+1, cell-2, cell-2);
    ctx.globalAlpha = 1.0;
  }
  // active
  if (game.active) {
    const shape = SHAPES[game.active.kind][game.active.rot % SHAPES[game.active.kind].length];
    ctx.fillStyle = COLORS[game.active.kind];
    for (let r=0;r<shape.length;r++) for (let c=0;c<shape[0].length;c++){
      if (!shape[r][c]) continue;
      ctx.globalAlpha = 0.98;
      ctx.fillRect(ox+(game.active.x+c)*cell+1, oy+(game.active.y+r)*cell+1, cell-2, cell-2);
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = "rgba(255,255,255,0.65)";
      ctx.strokeRect(ox+(game.active.x+c)*cell+1, oy+(game.active.y+r)*cell+1, cell-2, cell-2);
    }
  }

  // zones for move
  ctx.strokeStyle = "rgba(255,255,255,0.18)";
  ctx.beginPath(); ctx.moveTo(0.42*w,0); ctx.lineTo(0.42*w,h); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(0.58*w,0); ctx.lineTo(0.58*w,h); ctx.stroke();

  // HUD panel
  const hx = ox + boardWpx + gap;
  const hy = oy;
  ctx.fillStyle = "rgba(20,22,30,0.55)";
  ctx.fillRect(hx-10, hy-10, hudW+20, 220);
  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.strokeRect(hx-10, hy-10, hudW+20, 220);
  ctx.fillStyle = UI.white;
  ctx.font = "700 22px ui-sans-serif, system-ui";
  ctx.fillText("AR TETRIS", hx, hy+12);
  ctx.font = "600 14px ui-sans-serif, system-ui";
  ctx.fillStyle = UI.sub;
  ctx.fillText(`Score  ${game.score.toLocaleString()}`, hx, hy+40);
  ctx.fillText(`Lines  ${game.lines}`, hx, hy+62);
  ctx.fillText(`Level  ${game.level}`, hx, hy+84);
  ctx.fillStyle = UI.sub;
  ctx.fillText(`Hands  ${obs.hands}`, hx, hy+110);
  ctx.fillText(`Gesture ${obs.gesture}`, hx, hy+132);
  if (game.paused) { ctx.fillStyle = UI.accent; ctx.fillText("PAUSED", hx, hy+160); }
  if (game.over) { ctx.fillStyle = UI.red; ctx.fillText("GAME OVER (open hand to restart)", hx, hy+160); }

  return { ox, oy, cell };
}

function drawLandmarks(lms) {
  const con = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [0,9],[9,10],[10,11],[11,12],
    [0,13],[13,14],[14,15],[15,16],
    [0,17],[17,18],[18,19],[19,20],
    [5,9],[9,13],[13,17],
  ];
  ctx.lineWidth = 6;
  ctx.strokeStyle = "rgba(0,0,0,0.8)";
  for (const [a,b] of con) {
    ctx.beginPath(); ctx.moveTo(lms[a].x*canvas.width, lms[a].y*canvas.height);
    ctx.lineTo(lms[b].x*canvas.width, lms[b].y*canvas.height); ctx.stroke();
  }
  ctx.lineWidth = 3;
  ctx.strokeStyle = UI.green;
  for (const [a,b] of con) {
    ctx.beginPath(); ctx.moveTo(lms[a].x*canvas.width, lms[a].y*canvas.height);
    ctx.lineTo(lms[b].x*canvas.width, lms[b].y*canvas.height); ctx.stroke();
  }
  for (let i=0;i<lms.length;i++){
    const x=lms[i].x*canvas.width, y=lms[i].y*canvas.height;
    ctx.fillStyle = "rgba(0,0,0,0.8)";
    ctx.beginPath(); ctx.arc(x,y,(i===4||i===8)?6:5,0,Math.PI*2); ctx.fill();
    ctx.fillStyle = UI.green;
    ctx.beginPath(); ctx.arc(x,y,(i===4||i===8)?4:3,0,Math.PI*2); ctx.fill();
  }
}

// --- Main loop ---
let landmarker = null;
let lastT = performance.now();

async function init() {
  statusEl.textContent = "Requesting camera…";
  topStatusEl.textContent = "Camera…";
  const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
  video.srcObject = stream;
  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  statusEl.textContent = "Loading MediaPipe Tasks…";
  topStatusEl.textContent = "Model…";
  const fileset = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  const modelUrl = new URL("/static/hand_landmarker.task", window.location.href).toString();
  landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: modelUrl },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minTrackingConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
  });

  statusEl.textContent = "Ready. Controls: index L/R • pinch rotate • fist drop • 2 open hands pause • open hand restart";
  topStatusEl.textContent = "Ready";
  requestAnimationFrame(tick);
}

function tick(t) {
  const dt = Math.min(0.1, (t - lastT) / 1000);
  lastT = t;

  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  const res = landmarker.detectForVideo(video, t);
  const hands = (res?.landmarks?.length) ? res.landmarks : [];

  let gesture = "none";
  const twoOpen = hands.length >= 2 && isOpen(hands[0]) && isOpen(hands[1]);
  if (twoOpen) gesture = "pause";
  if (hands.length === 1) {
    const lm = hands[0];
    const pinch = isPinch(lm);
    const fist = isFist(lm);
    const open = isOpen(lm);
    if (pinch) gesture = "pinch";
    else if (fist) gesture = "fist";
    else if (open) gesture = "open";
    else gesture = "hand";

    // movement
    const idxX = lm[8].x;
    const strength = Math.abs(idxX - 0.5);
    let cooldown = 0.12;
    if (strength > 0.25) cooldown *= 0.55;
    else if (strength > 0.16) cooldown *= 0.75;
    if (!game.paused && !game.over && (t/1000 - lastMoveT) > cooldown) {
      if (idxX < 0.42) { tryMove(-1); lastMoveT = t/1000; }
      else if (idxX > 0.58) { tryMove(1); lastMoveT = t/1000; }
    }

    // rotate edge trigger
    if (!game.paused && !game.over) {
      if (pinch && !pinched && (t/1000 - lastRotT) > 0.25) { tryRotate(); lastRotT = t/1000; }
      pinched = pinch;
    }

    // hard drop fist hold
    if (!game.paused && !game.over) {
      if (fist) {
        if (fistStart == null) fistStart = t/1000;
        if ((t/1000 - fistStart) > 0.16 && (t/1000 - lastDropT) > 0.35) { hardDrop(); lastDropT = t/1000; fistStart = null; }
      } else fistStart = null;
    }

    // restart open hand hold (paused or game over)
    if (open && (game.over || game.paused)) {
      if (openStart == null) openStart = t/1000;
      if ((t/1000 - openStart) > 0.9) { resetGame(); openStart = null; }
    } else openStart = null;

    // soft drop by wrist y
    game.soft = lm[0].y > 0.70;
  } else {
    game.soft = false;
    pinched = false;
    fistStart = null;
    openStart = null;
  }

  if (twoOpen && (t/1000 - lastPauseT) > 0.8) {
    game.paused = !game.paused;
    lastPauseT = t/1000;
  }

  // game update
  if (!game.paused && !game.over) {
    let gravity = 1.0 * (1 + 0.08 * (game.level - 1));
    if (game.soft) gravity *= 12.0;
    game.fallAcc += dt * gravity;
    while (game.fallAcc >= 1.0) {
      game.fallAcc -= 1.0;
      if (stepDown()) game.lockAcc = 0;
      else break;
    }
    const rest = { ...game.active, y: game.active.y + 1 };
    if (!fits(game.board, rest)) { game.lockAcc += dt; lockIfNeeded(); }
    else game.lockAcc = 0;
  }

  // draw
  drawBoard(canvas.width, canvas.height, { hands: hands.length, gesture });
  if (hands.length) drawLandmarks(hands[0]);

  hud.innerHTML = `<div class="mono">Score ${game.score.toLocaleString()} | Lines ${game.lines} | Level ${game.level}</div>
                   <div class="mono">Hands ${hands.length} | ${gesture} ${game.paused ? "| paused" : ""} ${game.over ? "| game over" : ""}</div>
                   <div class="mono">Move: index L/R • Rotate: pinch • Drop: fist • Pause: 2 open hands</div>`;
  topStatusEl.textContent = `${hands.length} hand${hands.length===1?"":"s"} | ${gesture}${game.paused ? " | paused" : ""}${game.over ? " | game over" : ""}`;
  requestAnimationFrame(tick);
}

init().catch((e) => {
  statusEl.textContent = String(e?.message || e);
});
