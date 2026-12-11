import{t as e}from"./engine.DPL5YtXx.js";function t(){let t,n,r,i=new Set,a=new Set,o=-1/0,s=()=>{try{t=e(),n||(n=t.createGain(),n.gain.value=.55,n.connect(t.destination)),t.state!==`running`&&t.resume().catch(()=>{})}catch{}},c=(e,t,n=!1)=>{let r=()=>{try{e.stop()}catch{}for(let e of t)e.disconnect();i.delete(r),a.delete(r)};i.add(r),n&&a.add(r),e.onended=r},l=(e,r,i,a,o=0,s=!1)=>{if(!t||!n||t.state!==`running`)return;let l=t.currentTime+o,u=t.createOscillator(),d=t.createGain();u.type=`sine`,u.frequency.setValueAtTime(e,l),u.frequency.exponentialRampToValueAtTime(r,l+i),d.gain.setValueAtTime(1e-4,l),d.gain.exponentialRampToValueAtTime(a,l+.012),d.gain.exponentialRampToValueAtTime(1e-4,l+i),u.connect(d),d.connect(n),c(u,[u,d],s),u.start(l),u.stop(l+i+.02)},u=(e,i,a,o,s=0,l=!1)=>{if(!t||!n||t.state!==`running`)return;if(!r){r=t.createBuffer(1,t.sampleRate,t.sampleRate);let e=r.getChannelData(0);for(let t=0;t<e.length;t++)e[t]=Math.random()*2-1}let u=t.currentTime+s,d=t.createBufferSource(),f=t.createBiquadFilter(),p=t.createGain();d.buffer=r,f.type=`bandpass`,f.Q.value=.8,f.frequency.setValueAtTime(e,u),f.frequency.exponentialRampToValueAtTime(i,u+a),p.gain.setValueAtTime(1e-4,u),p.gain.exponentialRampToValueAtTime(o,u+Math.min(.04,a/3)),p.gain.exponentialRampToValueAtTime(1e-4,u+a),d.connect(f),f.connect(p),p.connect(n),c(d,[d,f,p],l),d.start(u),d.stop(u+a+.02)},d=()=>{for(let e of[...i])e()};return{unlock:s,crackle:(e=1)=>{u(2900,1700,.06,.13+e*.03),u(3600,1900,.07,.1+e*.03,.1),l(310,170,.12,.03+e*.01),e===3&&l(523,659,.25,.025,.08)},breakShell:()=>{u(5e3,900,.18,.25),l(180,75,.2,.07)},rise:()=>{u(600,3500,.8,.15),l(196,198,.95,.05),l(294,296,.95,.035);for(let[e,t]of[523,659,784,1047,1319,1568].entries())l(t,t*1.006,.7-e*.04,.078,e*.075),l(t*2,t*2.01,.34,.016,e*.075)},wingbeat:()=>{u(1400,280,.2,.24,0,!0),l(150,80,.16,.035,0,!0)},moveEgg:()=>{performance.now()-o<320||(o=performance.now(),u(1300,700,.09,.055,0,!0),l(260,220,.08,.025,0,!0))},stopMovement:()=>{for(let e of[...a])e();o=-1/0},stop:d,dispose:()=>{d(),n?.disconnect()}}}var n=1200,r=[0,280,450];
const owlWingFrames = [
  { offset: -80, restLift: -1, flightLift: -7 },
  { offset: 0, restLift: 0, flightLift: -3 },
  { offset: -160, restLift: 1, flightLift: 2 },
  { offset: 0, restLift: 0, flightLift: -3 },
];
const owlRestFrameMs = 220;
const owlFlightFrameMs = 65;
function c(){let e=window;if(e.__daveHeroPhoenixReady)return;let c=document.querySelector(`[data-hero-phoenix]`);if(!c)return;e.__daveHeroPhoenixReady=!0;let l=c.querySelector(`button`),u=c.querySelector(`[data-phoenix-status]`),d=window.matchMedia(`(prefers-reduced-motion: reduce)`),f=t(),p=null,m=0,h=0,g=1,_=!1,v=!1,y=!1,b=0,x=0,S=-1,C=0,w,T,E=0,D=0,O=0,k=-1,A=0,j=!1,M;l.disabled=!1,l.setAttribute(`aria-label`,`Crack the owl egg (1 of 4)`),l.title=`Click 1 of 4 to crack · Drag to move`;let N=()=>{c.style.setProperty(`--pet-x`,`${m}px`),c.style.setProperty(`--pet-y`,`${h}px`),c.style.setProperty(`--pet-scale`,String(g))},P=()=>{let e=c.dataset.state!==`egg`,t=e?24*g:0,n=e?76*g:52*g,r=e?64*g:0;m=Math.max(8+t,Math.min(m,innerWidth-n-8)),h=Math.max(8+r,Math.min(h,innerHeight-44*g-8))},F=()=>{window.clearTimeout(w),c.dataset.state=`hatched`,l.removeAttribute(`aria-busy`),l.setAttribute(`aria-label`,`Move the owl`),l.title=`Drag to fly · Arrow keys to move`,u.textContent=`A baby owl hatches from the egg. It will stay until you reload.`,_?(P(),N()):R(),W()},I=()=>{let e=b+(v?performance.now()-x:0);if(e>=n){F();return}let t=e>=r[2]?2:+(e>=r[1]);v&&t>S&&(t===0&&f.crackle(),t===1&&f.breakShell(),t===2&&f.rise(),S=t,c.dataset.hatchCue=String(t));let i=r[t+1]??n;v&&(w=window.setTimeout(I,Math.max(1,i-e)))},L=()=>{let t=!!p&&c.dataset.mounted===`true`&&!y&&!document.hidden&&h+44*g>0&&h<innerHeight;v&&!t&&(c.dataset.state===`hatching`&&(b+=performance.now()-x),H(),f.stop()),window.clearTimeout(w),!v&&t&&(x=performance.now()),v=t,c.dataset.running=String(v),c.dataset.state===`hatching`&&(d.matches?F():I()),c.dataset.state===`hatched`&&W()},R=()=>{if(!_&&p?.isConnected){let e=p.getBoundingClientRect();m=e.x,h=e.y,g=e.width/52,c.dataset.state!==`egg`&&(m=Math.min(m+34*g,innerWidth-76*g-8)),c.dataset.mounted=`true`}else _&&P();N(),L()},z=()=>{cancelAnimationFrame(A),A=requestAnimationFrame(R)},B=new ResizeObserver(z),V=()=>{y=!1,p=document.querySelector(`[data-phoenix-anchor]`);let e=!!p;if(c.dataset.mounted=String(e),c.inert=!e,l.disabled=!e,e?c.removeAttribute(`aria-hidden`):c.setAttribute(`aria-hidden`,`true`),B.disconnect(),p){B.observe(p.closest(`.hero`));let e=document.querySelector(`#hero-title`);e&&B.observe(e)}R()},H=()=>{cancelAnimationFrame(E),E=0,D=0,k=-1,c.dataset.flying=`false`,c.dataset.flight=`paused`,c.style.removeProperty(`--wing-frame`),c.style.removeProperty(`--wing-lift`),f.stopMovement()},canAnimateOwlWings=() =>
  v && c.dataset.state === "hatched" && (!d.matches || M?.dragged === true),
U=timestamp=>{
  if (!canAnimateOwlWings()) {
    H();
    return;
  }
  const flying = c.dataset.flying === "true";
  const duration = flying ? owlFlightFrameMs : owlRestFrameMs;
  const elapsed = Math.min(Math.max(timestamp - O, 0), 64);
  D = (D + elapsed / duration) % owlWingFrames.length;
  O = timestamp;
  const index = Math.floor(D);
  const frame = owlWingFrames[index];
  const lift = flying ? frame.flightLift : frame.restLift;
  if (index !== k) {
    c.style.setProperty("--wing-frame", frame.offset + "px");
    c.style.setProperty("--wing-lift", (d.matches ? 0 : lift) + "px");
  }
  if (flying && !d.matches && index === 1 && index !== k) f.wingbeat();
  k = index;
  E = requestAnimationFrame(U);
},W=()=>{if(!canAnimateOwlWings()){H();return}E||=(c.dataset.flight=`idle`,O=performance.now(),requestAnimationFrame(U))},G=()=>{c.dataset.flying=`false`,c.dataset.flight=`idle`,f.stopMovement(),c.dataset.state===`hatched`&&W()},K=()=>{
  if (!canAnimateOwlWings() || c.dataset.flying === "true") return;
  W();
  c.dataset.flying = "true";
  c.dataset.flight = "moving";
  D = 0;
  k = -1;
  O = performance.now();
},q=(x,y)=>{
  if (!_) c.dataset.floating = "true";
  _ = true;
  m = x;
  h = y;
  P();
  N();
  if (!v) L();
  K();
  if (c.dataset.state === "egg") f.moveEgg();
};
let dragFrame = 0;
let dragTarget;
const commitDrag = () => {
  dragFrame = 0;
  if (!dragTarget) return;
  q(dragTarget.x, dragTarget.y);
  dragTarget = undefined;
};
const cancelDrag = () => {
  cancelAnimationFrame(dragFrame);
  dragFrame = 0;
  dragTarget = undefined;
};
const queueDrag = event => {
  const x = event.clientX - M.startX;
  const y = event.clientY - M.startY;
  if (!M.dragged) {
    if (Math.hypot(x, y) < 6) return;
    M.dragged = true;
    c.dataset.dragging = "true";
  }
  dragTarget = { x: M.x + x, y: M.y + y };
  if (!dragFrame) dragFrame = requestAnimationFrame(commitDrag);
};
l.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0) return;
  f.unlock();
  j = false;
  M = { id: event.pointerId, startX: event.clientX, startY: event.clientY, x: m, y: h, dragged: false };
  l.setPointerCapture(event.pointerId);
});
l.addEventListener("pointermove", event => {
  if (M?.id === event.pointerId) queueDrag(event);
});
const finishDrag = event => {
  if (M?.id !== event.pointerId) return;
  if (event.type === "pointerup" && M.dragged) queueDrag(event);
  cancelAnimationFrame(dragFrame);
  commitDrag();
  j = M.dragged;
  M = undefined;
  c.dataset.dragging = "false";
  k = -1;
  G();
};
l.addEventListener("pointerup", finishDrag);
l.addEventListener("pointercancel", finishDrag);
l.addEventListener("lostpointercapture", finishDrag);
l.addEventListener(`click`,e=>{if(j){j=!1,e.preventDefault();return}if(f.unlock(),c.dataset.state!==`hatched`&&c.dataset.state!==`hatching`){if(C<3){C++,c.dataset.cracks=String(C),f.crackle(C),window.clearTimeout(T),c.dataset.cracking=`false`,c.offsetWidth,c.dataset.cracking=`true`,T=window.setTimeout(()=>{delete c.dataset.cracking},320),l.setAttribute(`aria-label`,C===3?`Hatch the owl (4 of 4)`:`Crack the owl egg (${C+1} of 4)`),l.title=C===3?`One more click to hatch · Drag to move`:`Click ${C+1} of 4 to crack · Drag to move`,u.textContent=[``,`A small crack appears. Three more clicks to hatch.`,`The cracks spread. Two more clicks to hatch.`,`The egg glows through its cracks. One more click to hatch.`][C];return}if(window.clearTimeout(T),delete c.dataset.cracking,d.matches){f.rise(),F();return}b=0,x=performance.now(),S=-1,c.dataset.state=`hatching`,l.setAttribute(`aria-busy`,`true`),R()}}),l.addEventListener(`keydown`,e=>{let t=e.shiftKey?40:12,n={ArrowLeft:[-t,0],ArrowRight:[t,0],ArrowUp:[0,-t],ArrowDown:[0,t]}[e.key];n&&(e.preventDefault(),f.unlock(),q(m+n[0],h+n[1]))}),l.addEventListener(`keyup`,e=>{e.key.startsWith(`Arrow`)&&G()}),l.addEventListener(`blur`,G),window.addEventListener(`scroll`,z,{passive:!0}),window.addEventListener(`resize`,z,{passive:!0}),document.addEventListener(`visibilitychange`,L),d.addEventListener(`change`,L),document.addEventListener(`astro:page-load`,V),document.addEventListener(`astro:before-swap`,()=>{y=!0,L(),H(),window.clearTimeout(T),delete c.dataset.cracking,c.dataset.mounted=`false`,c.inert=!0,l.disabled=!0,cancelDrag(),M=void 0,c.dataset.dragging=`false`,B.disconnect(),cancelAnimationFrame(A)}),window.addEventListener(`pagehide`,()=>{y=!0,cancelDrag(),M=void 0,c.dataset.dragging=`false`,L(),B.disconnect()}),window.addEventListener(`pageshow`,e=>{e.persisted&&V()}),document.fonts.ready.then(z),V()}c();