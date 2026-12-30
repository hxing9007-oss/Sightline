"use strict";
const $ = (q, base = document) => base.querySelector(q);
const $$ = (q, base = document) => [...base.querySelectorAll(q)];
const paths = {
  scan:'M9 3H5a2 2 0 0 0-2 2v4m12-6h4a2 2 0 0 1 2 2v4M3 15v4a2 2 0 0 0 2 2h4m12-6v4a2 2 0 0 1-2 2h-4M6 12h12',
  graph:'M4 3v17h17M9 16v-5m5 5V5m5 11V8',
  sliders:'M3 6h3m4 0h11M3 12h11m4 0h3M3 18h5m4 0h9M10 6a2 2 0 1 0-4 0 2 2 0 0 0 4 0m8 6a2 2 0 1 0-4 0 2 2 0 0 0 4 0m-6 6a2 2 0 1 0-4 0 2 2 0 0 0 4 0',
  image:'M5 3.5h14a2 2 0 0 1 2 2v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-13a2 2 0 0 1 2-2ZM3 17l4-4a2 2 0 0 1 3 0l1.5 1.5 4.5-5a2 2 0 0 1 3 0l2 2M10 8a1.5 1.5 0 1 0-3 0 1.5 1.5 0 1 0 3 0',
  film:'M5 3.5h14a2 2 0 0 1 2 2v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-13a2 2 0 0 1 2-2ZM7 4v16M17 4v16M3 9h4m10 0h4M3 15h4m10 0h4M7 12h10',
  camera:'M4 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2Zm12 5 6-4v12l-6-4',
  upload:'M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
  export:'M12 3v13m-5-5 5 5 5-5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
  down:'m6 9 6 6 6-6', right:'m9 6 6 6-6 6',
  expand:'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',
  shrink:'M9 4v5H4m11-5v5h5M4 15h5v5m6 0v-5h5',
  grid:'M4 3h5a1 1 0 0 1 1 1v5a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1Zm11 0h5a1 1 0 0 1 1 1v5a1 1 0 0 1-1 1h-5a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1ZM4 14h5a1 1 0 0 1 1 1v5a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1v-5a1 1 0 0 1 1-1Zm11 0h5a1 1 0 0 1 1 1v5a1 1 0 0 1-1 1h-5a1 1 0 0 1-1-1v-5a1 1 0 0 1 1-1Z',
  repeat:'M3 10a9 9 0 0 1 15-4l3 3M21 4v5h-5M21 14a9 9 0 0 1-15 4l-3-3M3 20v-5h5',
  code:'m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16',
  shield:'M12 2 4 5v6c0 5.2 3.5 8.4 8 11 4.5-2.6 8-5.8 8-11V5ZM8.5 12l2 2L15 9.5',
  search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0ZM15 15l6 6',
  close:'M6 6l12 12M18 6 6 18', stop:'M6 6h12v12H6Z',play:'M6 4l13 8-13 8Z',
  check:'M22 12A10 10 0 1 1 2 12a10 10 0 0 1 20 0Zm-14 0 3 3 5-6',
  info:'M22 12A10 10 0 1 1 2 12a10 10 0 0 1 20 0ZM12 11v5m0-9v.1',
  clock:'M22 12A10 10 0 1 1 2 12a10 10 0 0 1 20 0ZM12 6v6l4 2',
  layers:'M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
  ocr:'M9 3H5a2 2 0 0 0-2 2v4m12-6h4a2 2 0 0 1 2 2v4M3 15v4a2 2 0 0 0 2 2h4m12-6v4a2 2 0 0 1-2 2h-4M8 9V8h8v1m-4-1v8m-2 0h4',
  sparkle:'M10 3c.8 5.2 2.9 7.5 8 8.5-5.1 1-7.2 3.3-8 8.5-.9-5.2-3-7.5-8-8.5C7 10.5 9.1 8.2 10 3ZM19 2v5m-2.5-2.5h5M19 16v5m-2.5-2.5h5',
  box:'m3 7 9-5 9 5v10l-9 5-9-5Zm0 0 9 5 9-5M12 12v10M7.5 4.5l9 5',
};
const icon = (key, cls="") => '<svg aria-hidden="true" class="ico '+cls+'" viewBox="0 0 24 24"><path d="'+paths[key]+'"/></svg>';
const escapeHTML = v => String(v ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = (v,digits=1) => v==null?"—":(100*v).toFixed(digits)+"%";
const ms = v => v==null?"—":v>999?(v/1000).toFixed(2)+" s":v.toFixed(1)+" ms";
const line = v => '<span class="line"><b style="width:'+Math.min(100,Math.max(0,100*v))+'%"></b></span>';
const pair = (k,v) => '<div class="pair"><span>'+escapeHTML(k)+'</span><b>'+escapeHTML(v)+'</b></div>';
const tag = (t,c="") => '<span class="tag '+c+'">'+escapeHTML(t)+'</span>';
const blank = (ico,heading,hint="") => '<div class="panel-empty">'+icon(ico)+'<b>'+escapeHTML(heading)+'</b><span>'+escapeHTML(hint)+'</span></div>';
const PALETTE = ["#75ccff","#5ce3b4","#ffcc63","#c5a3ff","#ff977f","#61e2ef","#ffb3d0","#d8de87"];
const colorOf = (o,i) => PALETTE[(o.track_id?o.track_id-1:i)%PALETTE.length];
const STATUSES = {ok:"本地 Qwen2.5",unavailable:"Ollama 不可用，使用规则",invalid:"输出校验失败，使用规则",timeout:"模型超时，使用规则",disabled:"规则分析",no_evidence:"证据不足，未调用模型"};
const defaults = mode => ({backend:"torch",device:"auto",confidence:mode==="image"?.5:.35,iou:.55,ocr:"sensitive",faces:false,clip:true,llm:true,task:"auto",adaptive:true,reviews:1,cache:true,history:false,rules:{}});
const state = {
  mode:"image", sample:"desk", file:null, options:{image:defaults("image"),video:defaults("video"),camera:defaults("camera")},
  report:null, tab:"objects", selected:null, preview:null, busy:false, stats:null, playing:false, example:true,
  socket:null, job:0, videoUrl:null, total:0, camera:null, metrics:null, progress:"", ready:false,
};
const card = $("#viewer"), picture = $("#picture"), media = $("#media"), overlay = $("#overlay");
const opts = () => state.options[state.mode];
const optionsShown = () => state.report?.options || opts();
const hidden = (q, v) => { $(q).hidden = v; };
const objByID = id => state.report?.objects.find(o=>o.id===id);
function fitMedia() {
  const r = state.report;
  if (!r) return;
  const scale=Math.min(card.clientWidth/r.width,card.clientHeight/r.height);
  media.style.width=r.width*scale+"px";media.style.height=r.height*scale+"px";
}
new ResizeObserver(fitMedia).observe(card);
function region(element,box) {
  const {width:w,height:h}=state.report;
  const [x,y,x2,y2]=box;
  element.style.left=x*100/w+"%";element.style.top=y*100/h+"%";
  element.style.width=(x2-x)*100/w+"%";element.style.height=(y2-y)*100/h+"%";
}
function drawRegions() {
  overlay.replaceChildren();
  const r=state.report;
  if(!r||state.playing) return;
  if(state.mode!=="image")drawZones(optionsShown().rules);
  const dense=r.objects.length>12;
  if($("#showBoxes").checked) {
    // Large boxes are drawn first so nested detections stay clickable.
    const area = a => (a.box[2]-a.box[0])*(a.box[3]-a.box[1]);
    r.objects.map((o,i)=>({o,i})).sort((a,b)=>area(b.o)-area(a.o)).forEach(({o,i})=>{
      const b=document.createElement("button");
      b.className="region"+(o.box[1]/r.height*media.clientHeight<28?" inside":"")+
        (o.box[0]/r.width*media.clientWidth>media.clientWidth-120?" right":"")+(dense?" dense":"");
      b.style.setProperty("--tint",colorOf(o,i)); b.dataset.box=o.id;
      b.title=o.id+" · "+o.name+" "+pct(o.confidence)+(o.warnings.length?" · 待复核":"");
      b.setAttribute("aria-label",b.title); b.type="button";
      const label=dense?o.id:(o.track_id?o.id+" ":"")+o.name+(o.warnings.length?" ?":"");
      b.innerHTML="<span>"+escapeHTML(label)+(dense?"":"<small>"+pct(o.confidence,0)+"</small>")+"</span>";
      region(b,o.box);
      b.onclick=()=>select(o.id,true);
      b.onmouseenter=()=>highlight(o.id);b.onmouseleave=()=>highlight(state.selected);
      overlay.appendChild(b);
    });
  }
  if($("#showOcr").checked) {
    for(const text of r.texts) {
      const area=document.createElement("div");area.className="region ocr"+(text.masked?" risk":"");
      area.dataset.text=text.id;region(area,text.box);overlay.appendChild(area);
    }
  }
  highlight(state.selected);
}
function highlight(id) {
  $$("[data-box]").forEach(el=>{el.classList.toggle("live",el.dataset.box===id);el.classList.toggle("dim",!!id&&el.dataset.box!==id);});
  $$("[data-object]").forEach(el=>el.classList.toggle("hover",el.dataset.object===id));
}
function select(id,scroll=false) {
  if(!objByID(id))return;
  state.tab="objects";
  state.selected=state.selected===id&&!scroll?null:id;
  renderDetails();highlight(state.selected);
  const el=$(".object.selected");
  if(el)el.scrollIntoView({block:"nearest",behavior:"smooth"});
}
function statsBar() {
  const r=state.report, s=r?.stream||state.stats;
  const counts=r?.counts;
  const items = s ? [[s.unique,"累计轨迹"],[counts?.objects,"当前目标"],[s.processing_fps?.toFixed(1),"处理 FPS"]] :
    [[counts?.objects,"识别目标"],[counts?.review,"待复核"],[counts?.redacted,"已遮挡"]];
  $("#numbers").innerHTML=items.map(([v,name])=>'<div class="stat"><strong>'+escapeHTML(v??"—")+'</strong><span>'+name+'</span></div>').join("");
}
function thumbnail(canvas,o) {
  if(!picture.complete||!picture.naturalWidth||!state.report)return;
  const {width:w,height:h}=state.report;
  const [x,y,x2,y2]=o.box;
  const side=Math.max(x2-x,y2-y)*1.06;
  const cw=Math.min(w,side),ch=Math.min(h,side*.86);
  const sx=Math.max(0,Math.min(w-cw,(x+x2-cw)/2)),sy=Math.max(0,Math.min(h-ch,(y+y2-ch)/2));
  const fx=picture.naturalWidth/w,fy=picture.naturalHeight/h;
  canvas.getContext("2d").drawImage(picture,sx*fx,sy*fy,cw*fx,ch*fy,0,0,canvas.width,canvas.height);
}
function evidence(o,r) {
  const clip=o.clip, tokens=r.texts.filter(t=>o.text.includes(t.id)).flatMap(t=>t.terms);
  let rows=pair("检测框 · xyxy",o.box.join(", "))+pair("YOLO 置信度",pct(o.confidence));
  if(o.color)rows+=pair("区域中心色",o.color);
  if(clip){
    rows+=pair("CLIP 最相似类别",clip.name+" · "+clip.score.toFixed(3));
    rows+=pair("类别匹配",{aligned:"一致",conflict:"存在冲突",ambiguous:"区分度不足"}[clip.state]);
    if(clip.detail)rows+=pair("细分类候选",clip.detail+" · "+clip.detail_score.toFixed(3))+
      pair("相似度差值",clip.detail_margin.toFixed(3)+(o.detail?" · 采纳":" · 未采纳"));
    rows+='<div class="note">CLIP 显示余弦相似度，分数越高表示图文越接近。</div>';
  } else rows+=pair("CLIP","未分析此框");
  if(o.evidence?.final)rows+=reviewRows(o.evidence);
  if(tokens.length)rows+=pair("文字线索",tokens.join(" / "));
  if(o.warnings.length)rows+='<div class="warning">'+escapeHTML(o.warnings.join(" · "))+"，不参与收纳推荐。</div>";
  return '<div class="evidence">'+rows+"</div>";
}
function objectsHTML(r) {
  if(!r.objects.length)return blank("scan","未检测到可确认的目标",r.counts.ocr?"可切换到安全审查查看文字区域。":"尝试调低检测置信度，或更换清晰的画面。");
  let html='<div class="subhead"><span>'+(r.stream?"代表帧 #"+r.stream.keyframe:"共 "+r.counts.classes+" 种类别")+'</span><span>检测置信度</span></div>';
  html+=r.objects.map((o,i)=>{
    const active=state.selected===o.id;
    const sub = o.warnings.length?"需复核 · "+o.warnings[0]:o.detail||o.label;
    return '<div class="object'+(active?" selected":"")+'" data-object="'+escapeHTML(o.id)+'" style="--tint:'+colorOf(o,i)+'">'+
      '<button class="object-row" aria-expanded="'+active+'"><canvas class="thumb" width="128" height="112"></canvas>'+
      '<span class="object-info"><span class="object-title"><i class="swatch"></i>'+escapeHTML(o.name)+'<small>'+escapeHTML(o.id)+'</small></span>'+
      '<span class="hint '+(o.warnings.length?"pending":"")+'">'+escapeHTML(sub)+'</span></span>'+
      '<span class="conf"><strong>'+pct(o.confidence)+'</strong>'+line(o.confidence)+'</span><span class="arrow">'+icon("right")+"</span></button>"+
      (active?evidence(o,r):"")+"</div>";
  }).join("");
  if(r.stream)html+='<div class="subhead"><span>全片按轨迹 ID 去重</span><span>'+r.stream.unique+' 条轨迹</span></div>'+
    Object.entries(r.stream.categories).map(([k,v])=>pair(k,v)).join("")+'<p class="note">同一目标长时间离开后重新进入，可能获得新 ID。</p>';
  return html;
}
function planHTML(r) {
  const d=r.decision;
  if(!d)return blank("sparkle","等待语义分析",state.mode==="image"?"检测完成后分析细分类及场景。":"跟踪结束后，在代表帧上生成分析。");
  const groups={};
  for(const item of d.items)(groups[item.zone]??=[]).push(item);
  const html=Object.entries(groups).map(([zone,items])=>
    '<div class="plan-row"><div>'+icon("box")+'</div><div><div class="group-name">'+escapeHTML(zone)+'</div><p>'+
    items.map(o=>'<button class="tag" data-open="'+escapeHTML(o.id)+'" title="查看目标">'+escapeHTML(o.name+" "+o.id)+'</button>').join(" ")+
    '</p><p>'+escapeHTML([...new Set(items.map(o=>o.action))].join(" "))+'</p><p>'+
    escapeHTML(items.map(o=>o.id+" · "+(o.source==="qwen"?"Qwen":"规则")).join("　"))+'</p></div></div>').join("");
  return '<div class="review-box"><div class="review-title">'+icon("sparkle")+escapeHTML(d.scene)+'</div><p>'+escapeHTML(d.summary)+
    '</p><small>'+escapeHTML(STATUSES[d.status])+(d.scene_evidence.length?"　依据 "+escapeHTML(d.scene_evidence.join(" / ")):"")+'</small></div>'+
    (html?'<div class="subhead"><span>收纳建议</span><span>'+d.items.length+" 件可整理物品</span></div>"+html:blank("box","暂无收纳建议","仅对证据足够的可收纳物品生成建议。"))+
    (d.corrections.length?'<div class="subhead">证据校验与修正</div><ul class="review-list">'+d.corrections.map(x=>"<li>"+escapeHTML(x.message)+"</li>").join("")+"</ul>":"");
}
function privacyHTML(r) {
  const options=optionsShown(),s=r.stream||state.stats,off=(r.route?.ocr||options.ocr)==="off";
  const kinds=["策略已关闭","遮挡敏感信息","遮挡检出的全部文字"];
  const choice=kinds[off?0:options.ocr==="all_text"?2:1];
  const rows=r.texts.map(t=>'<button class="privacy-row" data-region="'+escapeHTML(t.id)+'">'+tag(t.id,t.masked?"sec":"")+
    '<span><span class="group-name">'+escapeHTML(t.kinds.join("、")||t.terms.join(" / ")||"普通文字")+'</span><p>'+
    (t.masked?"已遮挡":"未遮挡")+(t.kinds.includes("人脸")||t.score==null?"":" · 识别置信度 "+pct(t.score))+
    (t.owner?" · "+escapeHTML(t.owner):"")+'</p></span></button>').join("");
  const audit=r.decision?.audit;
  return '<div class="review-box '+(!off?"green":"")+'"><div class="review-title">'+icon("shield")+choice+'</div><p>'+
    (off?"文字未脱敏，导出前请人工检查。":"OCR 原文不进入 Qwen 请求和 JSON 报告。可能有漏检，分享前请复核。")+
    (options.faces?" 已启用正面人脸遮挡。":"")+'</p></div>'+
    pair("指令风险区域",off?"未检查":s?s.injection_regions:r.counts.injections)+
    pair(s?"整段视频累计遮挡区域":"已遮挡区域",s?s.redacted_regions:r.counts.redacted)+
    (audit?pair("无依据生成实体",audit.proposed_entities?audit.unsupported_entities+" / "+audit.proposed_entities:"无模型声明"):"")+
    (audit?.unverified_entities!=null?pair("无对应框 · 尚未证实",audit.unverified_entities)+pair("类别矛盾 / 数量修正 / 引用修正",[audit.contradictions,audit.incorrect_counts,audit.invalid_references].join(" / ")):"")+
    '<div class="subhead"><span>'+(s?"当前帧":"图像")+' · 文字与人脸区域</span><span>'+r.texts.length+' 处</span></div>'+
    (rows||'<p class="note">无可展示区域。</p>');
}
function renderDetails() {
  const d=$("#details"), r=state.report;
  const old=d.scrollTop;
  $$("[data-tab]").forEach(b=>{b.classList.toggle("on",b.dataset.tab===state.tab);b.setAttribute("aria-pressed",b.dataset.tab===state.tab);});
  let html=blank("scan",state.busy?"正在处理输入":"等待输入",state.busy?"首次加载模型可能需要一些时间。":"选择本机素材或示例开始分析。");
  if(r)html=({objects:objectsHTML,plan:planHTML,privacy:privacyHTML,events:eventHTML})[state.tab](r);
  d.innerHTML=html+(r?.notes||[]).map(n=>'<div class="warning">'+escapeHTML(n)+'</div>').join("");
  $$("[data-object]",d).forEach(el=>{
    const id=el.dataset.object;
    $(".object-row",el).onclick=()=>select(id);
    el.onmouseenter=()=>highlight(id);el.onmouseleave=()=>highlight(state.selected);
    thumbnail($("canvas",el),objByID(id));
  });
  $$("[data-open]",d).forEach(b=>b.onclick=()=>select(b.dataset.open,true));
  $$("[data-region]",d).forEach(b=>b.onclick=()=>{
    $("#showOcr").checked=true;drawRegions();
    const box=$('[data-text="'+b.dataset.region+'"]');
    if(box)box.animate([{boxShadow:"0 0 0 4px #fff"},{boxShadow:"0 0 0 10px #ffc85900"}],{duration:850,iterations:2});
  });
  $$("[data-event]",d).forEach(b=>b.onclick=()=>openEvent(b.dataset.event));
  d.scrollTop=old;
}
