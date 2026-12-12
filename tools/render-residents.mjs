// Original 24px park characters. Strips run vertically, idle / left / right / greet.
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";

const ink = 0x403244, milk = 0xfff6dc, rose = 0xff9588, gold = 0xffbd44;
function paint(name, rows, draw) {
  const buf = Buffer.alloc(24 * 24 * 4 * rows);
  for (let frame = 0; frame < rows; frame++) {
    function rect(x,y,w,h,c) {
      for (let j=y;j<y+h;j++) for(let i=x;i<x+w;i++) {
        if(i>=0 && i<24 && j>=0 && j<24) buf.writeUInt32BE(c * 256 + 255, 4 * (i + (j + 24 * frame) * 24));
      }
    }
    function patch(x,y,w,h,c) {
      rect(x+1,y,w-2,h,ink); rect(x,y+1,w,h-2,ink); rect(x+1,y+1,w-2,h-2,c);
    }
    draw(rect,patch,frame);
  }
  const path = fileURLToPath(new URL("../docs/assets/skills/" + name + ".png", import.meta.url));
  const result = spawnSync(process.argv[2] || "ffmpeg", ["-v","error","-y","-f","rawvideo","-pix_fmt","rgba",
    "-video_size","24x"+24*rows,"-i","pipe:0","-frames:v","1",path],{input:buf});
  if(result.status !== 0) throw result.error || Error(result.stderr.toString());
}

const characters = {
  python: [0x4197ca,gold], rust: [0xf18150,0xffbe78], langchain: [0x46b19c,0xc7f0a5],
  langgraph: [0x8a76da,0xafdef7], pydanticai: [0xf5749d,0xfed984],
  pip: [0xffedd0,0x5da7b3], maple: [0xd9804d,0x729743], nori: [0x6b8fb4,0xffad49],
};
for (const [name,[fur,scarf]] of Object.entries(characters)) {
  paint(name+"-walk",4,(r,p,f)=>{
    const b = f===3 ? -2 : f===1 ? -1 : 0;
    const smile = f===3;
    for(const s of [0,1]) {
      p(6+s*7,19+b-(f===s+1 ? 1 : 0),5,4,0x865041);
      p(s ? 16 : 3,14+b-(s && smile ? 4 : 0),5,5,fur);
    }
    p(6,12+b,12,9,scarf);
    r(8,16+b,8,1,milk);r(11,17+b,2,2,gold);
    const y=6+b;
    if(name==="pip"){
      for(const i of [5,14]){p(i,y-6,5,10,fur);r(i+2,y-4,1,5,rose);}
    } else if(name==="maple"){
      p(4,y-2,6,6,fur);p(14,y-2,6,6,fur);
      p(0,y+5,6,9,fur); r(1,y+8,3,2,milk);
    } else if(name==="rust"){
      for(const i of [1,18]){p(i,y-2,5,7,fur);r(i+2,y-2,1,3,ink);}
      p(9,y-2,6,5,fur);
    } else if(name==="langchain"){
      for(const i of [5,11]){p(i,y-3,8,6,scarf); r(i+2,y-1,4,2,ink);}
    } else if(name==="langgraph"){
      r(6,y-2,12,1,ink); r(11,y-2,2,4,ink);
      for(const i of [3,10,17])p(i,y-4,5,5,i===10 ? gold : scarf);
    } else if(name==="pydanticai"){
      for(const i of [5,16]){r(i,y-3,3,5,ink);r(i+1,y-2,1,4,rose);}
    } else if(name==="nori"){
      p(6,y-3,12,6,scarf);p(4,y,16,3,gold);
    } else p(7,y-3,10,6,fur);
    p(4,y,16,10,fur); r(6,y+1,11,1,0xffffff);
    r(6,y+4,12,5,milk);r(5,y+5,14,3,milk);
    if (name==="python") {r(5,y+7,3,2,gold);r(6,y+9,6,1,gold);r(8,y+10,8,1,gold);}
    if (name==="maple") for (const i of [9,12]) r(i,y+1,2,2,0x98512e);
    if (name==="pydanticai") {r(10,y+2,1,1,milk);r(11,y+3,1,1,milk);r(12,y+2,1,1,milk);r(13,y+1,1,1,milk);}
    for(const x of [8,14]) {
      r(x,y+5,2,smile?1:3,ink);
      r(x-1,y+7,smile?3:1,1,rose);
    }
    r(11,y+7,2,1,ink);
    if(name==="nori") r(10,y+7,4,1,0xf09a27);
    if(smile){r(21,2,1,5,gold);r(19,4,5,1,gold);}
  });
}
for(const [id,color] of Object.entries({minnow:0x4bbed3,koi:0xf48a45,perch:0x8aba5b,ray:0x9383e9})){
  paint(id,1,(r,p)=>{
    p(8,5,8,5,color);p(8,14,6,5,color);
    p(17,7,6,10,color);r(21,10,2,4,0x3b6076);p(2,8,17,9,color);p(4,7,12,11,color);
    r(3,10,14,5,color);r(5,14,10,3,milk);r(5,9,7,1,milk);
    r(6,11,2,2,ink);r(11,12,3,2,gold);
    if(id==="koi"){r(9,8,3,3,milk);r(14,11,3,3,milk);}
    if(id==="ray"){r(11,7,5,1,gold);r(8,12,2,1,milk);}
  });
}
paint("pear",1,(r,p)=>{
  r(11,2,2,6,ink);p(13,2,7,5,0x55ad5e);p(7,6,10,12,0xd0d950);
  p(4,12,16,10,0xb8c83b);r(8,9,8,8,0xd0d950);r(6,14,11,4,0xd0d950);
  r(7,13,2,4,milk);r(9,10,2,3,milk);
});
paint("daisy",1,(r,p)=>{
  r(11,10,2,12,ink);p(12,16,7,4,0x5aac4c);
  for(const [x,y] of [[8,2],[3,6],[13,6],[5,11],[11,11]])p(x,y,8,7,milk);
  p(9,7,6,6,gold);
});
paint("shell",1,(r,p)=>{
  p(8,15,8,6,0xf8a088);
  for (let i=0;i<5;i++){const x=2+3*i, y=4+Math.abs(2-i)*2;p(x,y,7,10,rose);r(x+2,y+1,2,6,milk);}
  r(7,14,11,3,0xffb88d);r(10,17,4,1,milk);
});
