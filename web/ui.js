"use strict";
const el = id => document.getElementById(id);
const names = {distance:"Shortest", barriers:"Barrier-aware", evidence:"Evidence-aware"};
let data, routes, selected="evidence", requestId=0, intersectionNames={}, committed=null;
const closed = new Set();
function addOption(select,value,label){select.add(new Option(label,value));}
function textNode(tag,text){const n=document.createElement(tag); n.textContent=text; return n;}
async function api(path,body){
  const options=body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{};
  const res=await fetch(path,options); const output=await res.json();
  if(!res.ok) throw Error(output.error || "Request failed."); return output;
}
function setPreferences(p){el("step_free").checked=p.step_free;el("smooth").checked=p.smooth;el("max_grade").value=p.max_grade;}
function parameters(){
  return {start:el("start").value,end:el("end").value,profile:el("profile").value,step_free:el("step_free").checked,
    smooth:el("smooth").checked,max_grade:Number(el("max_grade").value),closed:[...closed]};
}
async function compare(){
  const ticket=++requestId;const p=parameters();
  try{const response=await api("/api/compare",p);if(ticket!==requestId)return;
    routes=response;committed=p;render();
  }catch(e){if(ticket===requestId)el("status").textContent=e.message;}
}
function render(){
  const cards=el("routes"); cards.replaceChildren();
  for(const [k,title] of Object.entries(names)){
    const r=routes[k];const btn=document.createElement("button");btn.className="card";
    btn.setAttribute("aria-pressed",String(selected===k));
    btn.append(textNode("span",title),textNode("strong",r?Math.round(r.meters)+" m":"No route"),
      textNode("small",r?r.excluded_on_profile+" excluded by profile":"No matching path"));
    btn.onclick=()=>{selected=k;render()};cards.append(btn);
  }
  const r=routes[selected];
  el("status").textContent=r?(r.ids.length+" segments · "+r.flagged+" with uncertain evidence. "+
    (selected==="distance"?"Distance baseline ignores mobility constraints.":"Reported constraints applied.")):
    "No path satisfies this selection. Inspect the baseline or adjust your preferences.";
  const segment=el("segment");segment.replaceChildren();
  const available=[...new Set([...(r?.ids||[]),...(routes.distance?.ids||[]),...closed])];
  for(const k of available) addOption(segment,k,"Segment "+k+" · "+data.edges[k].way+(closed.has(k)?" · closed":""));
  el("closures").textContent=closed.size?"Simulated closures: "+[...closed].join(", "):"";
  evidence();
}
function evidence(){
  const k=el("segment").value;const box=el("evidence");box.replaceChildren();
  el("close").disabled=!k||closed.has(k);el("reset").disabled=!closed.size;
  if(k){
    const edge=data.edges[k];const info=Object.values(routes).filter(Boolean).flatMap(r=>r.details).find(d=>d.id===k);
    box.append(textNode("p","OSM way "+(edge.osm??"unavailable")+" · estimated maximum grade "+
      (edge.grade===null?"unknown":(100*edge.grade).toFixed(1)+"%")));
    if(info) box.append(textNode("p",[...info.exclusions,...info.flags].join(" · ")||"No flags in available records."));
    const details=document.createElement("details");details.append(textNode("summary",edge.evidence.length+" source observations"));
    for(const obs of edge.evidence){
      details.append(textNode("p",obs.kind+" · "+obs.source+" #"+obs.id+" · imagery "+(obs.date||"undated")+
        " · "+obs.side+" side · "+(obs.confirmed?"validated":"unconfirmed")));
    }
    box.append(details);
  }
  draw();
}
function draw(){
  if(!data||!committed)return;const c=el("map"),w=c.clientWidth,h=c.clientHeight,d=window.devicePixelRatio||1;
  c.width=w*d;c.height=h*d;const ctx=c.getContext("2d");ctx.scale(d,d);
  ctx.fillStyle="#e9eee3";ctx.fillRect(0,0,w,h);
  const [west,south,east,north]=data.bounds,aspect=Math.cos((north+south)*Math.PI/360);
  const scale=Math.min((w-45)/((east-west)*aspect),(h-35)/(north-south));
  const xy=([lon,lat])=>[w/2+(lon-(west+east)/2)*scale*aspect,h/2-(lat-(south+north)/2)*scale];
  function line(e,color,width,dash=[]){ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.lineJoin="round";ctx.lineCap="round";ctx.beginPath();
    e.points.forEach((p,i)=>i?ctx.lineTo(...xy(p)):ctx.moveTo(...xy(p)));ctx.stroke();}
  for(const e of Object.values(data.edges))line(e,"#bdcabc",4);
  for(const e of Object.values(data.edges))line(e,"#fbfcf6",2);
  for(const k of closed)line(data.edges[k],"#aa4a37",3,[4,4]);
  for(const k of routes[selected]?.ids||[])line(data.edges[k],"#14755b",5);
  const inspected=el("segment").value;
  if(inspected)line(data.edges[inspected],"#ad661f",2,[4,4]);
  ctx.setLineDash([]);
  for(const [k,letter] of [[committed.start,"A"],[committed.end,"B"]]){
    const [x,y]=xy(data.nodes[k]);ctx.beginPath();ctx.arc(x,y,10,0,2*Math.PI);
    ctx.fillStyle="#173e35";ctx.fill();ctx.fillStyle="white";ctx.font="bold 12px sans-serif";ctx.textAlign="center";ctx.fillText(letter,x,y+4);
  }
}
async function assist(path){
  try{
    el("trace").textContent=path==="/api/preferences"?"Checking requested edits…":"Consulting local model…";
    const p=path==="/api/ask"?committed:parameters();
    const result=await api(path,{...p,question:el("question").value});
    if(path==="/api/preferences"){
      el("profile").value=result.profile;setPreferences(result);
      el("trace").textContent="Review the proposed settings and press Compare routes."+
        (result.unresolved.length?" Unresolved: "+result.unresolved.join(", "):"");
    }else el("trace").textContent=JSON.stringify(result,null,2);
  }catch(e){el("trace").textContent=e.message;}
}
async function init(){
  data=await api("/api/map");const ordered=Object.keys(data.nodes).sort();
  ordered.forEach((key,i)=>{const n="J"+String(i+1).padStart(3,"0");intersectionNames[key]=n;
    for(const id of ["start","end"])addOption(el(id),key,n+" · "+data.nodes[key].slice().reverse().map(x=>x.toFixed(4)).join(", "));});
  [el("start").value,el("end").value]=data.default;
  Object.keys(data.profiles).forEach(k=>addOption(el("profile"),k,k));setPreferences(data.profiles[el("profile").value]);
  el("network").textContent=ordered.length+" intersections · "+Object.keys(data.edges).length+" street segments";
  el("profile").onchange=()=>setPreferences(data.profiles[el("profile").value]);
  el("form").onsubmit=e=>{e.preventDefault();compare()};el("segment").onchange=evidence;
  el("close").onclick=()=>{closed.add(el("segment").value);compare()};el("reset").onclick=()=>{closed.clear();compare()};
  el("assistant").hidden=false;el("ask").hidden=!data.assistant;el("parse").onclick=()=>assist("/api/preferences");el("ask").onclick=()=>assist("/api/ask");
  window.addEventListener("resize",draw);await compare();
}
init().catch(e=>el("status").textContent=e.message);

