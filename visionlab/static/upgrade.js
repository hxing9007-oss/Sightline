"use strict";

// The server owns policy validation, report names and the local model choices.
async function requestLocal(path, options={}) {
  const response=await fetch(path,{cache:"no-store",...options});
  let data;
  try{data=await response.json();}catch{throw new Error("本机服务没有返回有效数据，请检查模型和服务状态。");}
  if(!response.ok)throw new Error(data.error||"操作失败，请检查设置。");
  return data;
}
const postJSON=(path,body={})=>requestLocal(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});

function reviewRows(e){
  const final=e.final,first=e.initial;
  let html=pair("融合结论",final.name+" · "+final.score.toFixed(3))+
    pair("证据来源",final.sources.join(" / "))+pair("初始类别",first.name+" · "+pct(first.confidence))+
    pair("检测 / 视觉 / 文字权重",[first.weights.detector,first.weights.clip,first.weights.text].join(" / "));
  if(first.reasons.length)html+='<div class="note">初始疑点　'+escapeHTML(first.reasons.join(" · "))+'</div>';
  for(const step of e.attempts){
    html+=pair("复核 "+step.attempt+" / "+(step.accepted?"已采纳":"未采纳"),
      step.error?"不可用":step.name+" · "+step.score.toFixed(3)+" · "+ms(step.ms));
    if(!step.error){
      if(step.expanded_subtypes?.length)html+=pair("细分扩展",step.expanded_subtypes.slice(0,3).map(v=>v.detail+" "+v.cosine.toFixed(3)).join(" / "));
      html+='<p class="note">'+escapeHTML(step.operations.join("、")+" · "+(step.redetected?"定位 IoU "+step.redetection_iou:"未再次定位"))+
        "<br>候选　"+escapeHTML(step.candidates.join(" / "))+(step.reasons.length?"<br>"+escapeHTML(step.reasons.join(" · ")):"")+"</p>";
    }
  }
  if(final.ocr?.length)html+=pair("文字证据",final.ocr.map(t=>t.id).join(" / "));
  if(e.review_limited)html+=pair("复核预算","本轮目标数已达上限，保留待确认");
  return html;
}
function renderQuality(report){
  const el=$("#qualityLine"),q=report?.quality,route=report?.route;
  el.hidden=!q?.flags;
  if(el.hidden)return;
  const items=[["亮度",q.brightness],["对比度",q.contrast],["清晰度",q.sharpness],["噪声",q.noise]];
  const hints=items.map(([label,val])=>'<span>'+label+' <b>'+escapeHTML(val)+'</b></span>');
  if(q.comparison)hints.push(tag(q.comparison.selected==="enhanced"?"已采用增强检测":"保留原始检测"));
  if(route?.calls?.reviews)hints.push(tag(route.calls.reviews+" 次复核"));
  if(route?.enrichment_cache==="hit")hints.push(tag("证据缓存命中","sec"));
  if(report.history)hints.push('<a href="#history" class="accent">已入库 '+report.history.count+' 条 · '+ms(report.timings_ms.history)+' ↗</a>');
  if(q.flags.length)hints.push(tag(q.flags.join(" · "),"warm"));
  el.title=q.comparison?.operations.join("、")||"基于亮度均值、灰度标准差、校正拉普拉斯方差与高频残差";
  el.innerHTML=hints.join("");
}

const ruleTypes={enter:"进入",exit:"离开",appear:"出现",disappear:"消失",dwell:"滞留",stationary:"静止",count:"数量变化"};
const ruleFields=[
  ["confirm","连续确认帧",3,1,60,1],["lost_seconds","丢失容忍 / 秒",.6,.05,60,.05],
  ["dwell_seconds","滞留 / 秒",5,.1,86400,.1],["still_seconds","静止 / 秒",3,.1,86400,.1],
  ["still_ratio","静止位移比例",.018,.001,.25,.001],["cooldown","冷却 / 秒",1,0,600,.05],
  ["count_window","数量窗口 / 秒",.3,0,60,.05]];
let points=[];
const fullView="0,0 1,0 1,1 0,1";
function splitPolygons(){
  return $("#polygons").value.trim().split(/\n/).filter(l=>l.trim()).map((line,i)=>{
    const coords=line.trim().split(/\s+/).map(s=>{
      const pair=s.replace("，",",").split(",");
      if(pair.length!==2||pair.some(x=>!x||!Number.isFinite(+x))) throw new Error("每个顶点需要一对 0 至 1 之间的坐标。");
      return pair.map(Number);
    });
    return {id:"R"+(i+1),points:coords};
  });
}
function previewArea(){
  const canvas=$("#ruleCanvas"),ctx=canvas.getContext("2d");
  ctx.fillStyle="#162342";ctx.fillRect(0,0,canvas.width,canvas.height);
  if(state.report&&picture.complete&&picture.naturalWidth){
    ctx.save();ctx.globalAlpha=.6;ctx.drawImage(picture,0,0,canvas.width,canvas.height);ctx.restore();
  }
  for(let x=1;x<10;x++){
    ctx.fillStyle="#ffffff28";
    ctx.fillRect(canvas.width*x/10,0,1,canvas.height);
    ctx.fillRect(0,canvas.height*x/10,canvas.width,1);
  }
  function polygon(vertices,name,color){
    const coords=vertices.map(([x,y])=>[x*canvas.width,y*canvas.height]);
    if(!coords.length)return;
    ctx.beginPath();coords.forEach(([x,y])=>ctx.lineTo(x,y));ctx.closePath();
    ctx.fillStyle=color+"28";ctx.strokeStyle=color;ctx.lineWidth=2;ctx.fill();ctx.stroke();
    ctx.fillStyle=color;
    coords.forEach(([x,y])=>{ctx.beginPath();ctx.arc(x,y,3,0,2*Math.PI);ctx.fill();});
    ctx.font="bold 14px sans-serif";ctx.fillText(name,Math.min(440,coords[0][0]+6),Math.min(224,coords[0][1]+18));
  }
  try{splitPolygons().forEach((r,i)=>polygon(r.points,r.id,PALETTE[i%8]));}catch{/* Inline text may be mid-edit. */}
  polygon(points,"选区","#ffe466");
  $("#applyArea").disabled=$("#addArea").disabled=points.length<3;
}
function showRules(rules={}){
  const editor=$("#ruleEditor");editor.hidden=state.mode==="image";editor.open=false;
  if(editor.hidden)return;
  points=[];
  $("#polygons").value=rules.regions?.map(r=>r.points.map(p=>p.join(",")).join(" ")).join("\n")||fullView;
  $("#ruleClasses").value=(rules.categories||[]).join(",");
  $$("[data-kind]").forEach(el=>el.checked=!rules.enabled||rules.enabled.includes(el.dataset.kind));
  for(const [key,,value] of ruleFields)$("#rule-"+key).value=rules[key]??value;
  previewArea();
}
function validatedRules(){
  if(points.length)throw new Error("请先替换或新增选区，也可以点击「重选」清空未应用的顶点。");
  const result={regions:splitPolygons(),enabled:$$("[data-kind]").filter(b=>b.checked).map(el=>el.dataset.kind),
    categories:$("#ruleClasses").value.split(/[,，]/).map(s=>s.trim().toLowerCase()).filter(Boolean)};
  for(const [key] of ruleFields)result[key]=Number($("#rule-"+key).value);
  return postJSON("/api/rules",result);
}
function initRules(){
  $("#ruleTypes").innerHTML=Object.entries(ruleTypes).map(([key,name])=>'<label><input type="checkbox" data-kind="'+key+'">'+name+'</label>').join("");
  $("#ruleNumbers").innerHTML=ruleFields.map(([key,label,value,min,max,step])=>'<label>'+label+
    '<input type="number" id="rule-'+key+'" step="'+step+'" min="'+min+'" max="'+max+'" value="'+value+'"></label>').join("");
  $("#ruleShortcut").onclick=()=>{openPreferences();$("#ruleEditor").open=true;$("#ruleEditor").scrollIntoView({block:"start"});};
  $("#polygons").oninput=previewArea;
  $("#ruleCanvas").onclick=e=>{
    if(points.length>=24)return;
    const b=e.target.getBoundingClientRect();
    points.push([+((e.clientX-b.left)/b.width).toFixed(4),+((e.clientY-b.top)/b.height).toFixed(4)]);
    previewArea();
  };
  $("#allArea").onclick=()=>{$("#polygons").value=fullView;points=[];previewArea();};
  $("#resetPoints").onclick=()=>{points=[];previewArea();};
  for(const id of ["applyArea","addArea"])$("#"+id).onclick=()=>{
    const area=$("#polygons"),old=area.value.trim();
    area.value=(id==="addArea"&&old?old+"\n":"")+points.map(p=>p.join(",")).join(" ");points=[];previewArea();
  };
}
function drawZones(rules){
  if(!rules?.regions||!$("#showBoxes").checked)return;
  const ns="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(ns,"svg");
  svg.setAttribute("class","zones");svg.setAttribute("viewBox","0 0 1000 1000");svg.setAttribute("preserveAspectRatio","none");
  rules.regions.forEach((r,i)=>{
    if(r.points.map(p=>p.join(",")).join(" ")===fullView)return;
    const shape=document.createElementNS(ns,"polygon"),name=document.createElementNS(ns,"text");
    const color=PALETTE[(i+1)%PALETTE.length];
    shape.setAttribute("points",r.points.map(([x,y])=>(1000*x)+","+(1000*y)).join(" "));
    shape.setAttribute("stroke",color);shape.setAttribute("fill",color);shape.setAttribute("fill-opacity",".07");
    name.setAttribute("x",Math.min(930,r.points[0][0]*1000+10));name.setAttribute("y",Math.min(965,r.points[0][1]*1000+52));
    name.setAttribute("fill",color);name.textContent=r.id;svg.append(shape,name);
  });
  overlay.append(svg);
}
function eventHTML(r){
  const info=r.stream||state.stats;
  if(!info)return blank("clock","等待轨迹确认");
  const events=info.events||info.recent_events||[],summary=info.event_summary;
  let html='<div class="review-box"><div class="review-title">'+icon("clock")+"已记录 "+(info.event_count||0)+" 个事件</div>";
  if(summary?.lines.length){
    html+='<small>'+(summary.status==="ok"?"本地 Qwen2.5 选取重点":"规则汇总")+'</small>';
    html+=summary.lines.map(row=>'<p><button class="event-link" data-event="'+escapeHTML(row.evidence)+'">'+escapeHTML(row.evidence+" · "+row.text)+'</button></p>').join("");
  }else html+='<p>事件由连续帧和时间窗口确认，汇总在分析结束后生成。</p>';
  html+="</div>";
  if(info.event_totals)html+='<div class="event-tags">'+Object.entries(info.event_totals).map(([key,n])=>tag(ruleTypes[key]+" "+n)).join("")+"</div>";
  if(info.events_truncated)html+='<p class="note">仅列最近 '+events.length+' 条事件，其余计入总数。</p>';
  if(!events.length)return html+blank("clock","尚无已确认事件","可在事件规则中调整时间与区域。");
  return html+'<div class="subhead"><span>'+(r.stream?"事件时间轴":"最近事件")+'</span><span>目标 / 区域</span></div>'+
    events.slice().reverse().map(e=>'<button class="event-row" data-event="'+escapeHTML(e.id)+'"><span class="stamp">'+e.time_s.toFixed(2)+' s</span>'+
      '<span><b>'+escapeHTML(e.name+" · "+e.class_name)+'</b><small>'+escapeHTML(e.id+"　#"+e.frame+"　"+(e.type==="count"?e.before+" → "+e.after:"持续 "+e.duration_s.toFixed(2)+" s"))+
      '</small></span><span>'+escapeHTML([e.target,e.region].filter(Boolean).join(" / "))+'</span>'+icon("right")+"</button>").join("");
}
function openEvent(id){
  const stream=state.report?.stream;
  const row=(stream?.events||state.stats?.recent_events||[]).find(e=>e.id===id);
  if(!row)return;
  const jpeg=stream?.keyframes?.[String(row.keyframe)];
  const dialog=$("#viewerDialog");
  $("#viewTitle").textContent=row.id+"　"+row.name+" · "+row.class_name;
  $("#viewContent").innerHTML=(jpeg?'<img alt="事件关键帧" src="data:image/jpeg;base64,'+jpeg+'">':'<p class="note">此帧仅保留了时间和位置证据。</p>')+
    pair("时间 / 帧序号",row.time_s.toFixed(3)+" s · #"+row.frame)+pair("区域",row.region||"画面")+
    pair("目标证据",row.target||row.members?.join(", ")||"无在场对象")+
    (row.box?pair("位置 · xyxy",row.box.join(", "))+pair("检测置信度",pct(row.confidence)):pair("数量",row.before+" → "+row.after))+
    pair("持续时间",row.duration_s+" s");
  $("#viewActions").innerHTML=state.videoUrl?'<button class="btn primary" id="seekEvent">定位跟踪视频</button>':"";
  if(state.videoUrl)$("#seekEvent").onclick=()=>{
    dialog.close();state.playing=true;controls();drawRegions();video.pause();
    // Recorded playback is constant-FPS even when the uploaded video used variable PTS.
    video.currentTime=Math.max(0,(row.frame-1)/stream.source_fps);
  };
  dialog.showModal();
}


// History is opt-in. No query is put into the URL, localStorage or browser history.
let searchToken=0,searchMode=null,lastHits=[],libraryLabels={};
const searchForm=$("#searchForm");
function libCount(stats){
  $("#libCount").textContent=stats.media+" 份素材　·　"+stats.entries+" 条向量　·　仅存于本机";
}
function previewURL(id,still=false){return "/api/library/"+id+"/preview"+(still?"?still=true":"");}
const sourceNames={image:"图片",video:"视频",camera:"摄像头"};
function timeCaption(hit){
  return hit.source==="image"?(hit.target||"整图"):"#"+hit.frame+" · "+hit.seconds.toFixed(2)+" s"+(hit.target?" · "+hit.target:"");
}
async function openLibrary(){
  try{
    const source=await requestLocal("/api/library");
    const f=searchForm.elements;
    libCount(source.stats);
    if(!Object.keys(libraryLabels).length){
      for(const item of source.categories){libraryLabels[item.label]=item.name;f.category.add(new Option(item.name,item.label));}
      source.colors.forEach(c=>f.color.add(new Option(c,c)));
    }
    if(!source.stats.entries){
      $("#searchLabel").textContent="最近入库";$("#searchInfo").textContent="";
      renderHits([],source.stats);
    }else await queryLibrary();
  }catch(e){notify(e.message);}
}
function currentFilters(){
  const f=searchForm.elements;
  return {kind:f.kind.value,source:f.source.value,category:f.category.value,color:f.color.value,
    top_k:Number(f.top_k.value),threshold:Number(f.threshold.value),semantic_only:f.matching.value==="clip",
    start:f.start.value?new Date(f.start.value).toISOString():null,end:f.end.value?new Date(f.end.value).toISOString():null};
}
async function queryLibrary(){
  if(!searchForm.reportValidity())return;
  const token=++searchToken;
  const text=searchForm.elements.text.value.trim(),filters=currentFilters();
  try{
    $("#searchInfo").textContent="正在检索…";
    const mode=searchMode;
    let response;
    if(mode instanceof File){
      if(mode.size>20*1024*1024)throw new Error("检索图片请控制在 20 MB 内。");
      const header=JSON.stringify(filters).replace(/[^\x20-\x7e]/g,c=>"\\u"+c.charCodeAt(0).toString(16).padStart(4,"0"));
      response=await requestLocal("/api/search/image",{method:"POST",headers:{"X-Vision-Filters":header},body:mode});
    }else{
      response=await postJSON("/api/search",{text:mode?"":text,filters,entry:mode?.id||null});
    }
    if(token!==searchToken)return;
    libCount(response.stats);
    $("#searchInfo").textContent=response.results.length+" 条 · "+ms(response.elapsed_ms)+(response.preferred?.length?" · 同类优先":"")+
      (response.applied.color?" · "+response.applied.color:"")+
      (text&&!mode&&filters.semantic_only?" · 仅按视觉语义":"");
    $("#searchLabel").textContent=mode instanceof File?"以图搜图":mode?"相似记录 · #"+mode.id:text?"语义检索结果":"最近入库";
    renderHits(response.results,response.stats);
  }catch(e){
    if(token!==searchToken)return;
    $("#searchInfo").textContent="检索失败";$("#results").innerHTML=blank("info",e.message);
  }
}
function renderHits(hits,stats){
  lastHits=hits;
  const root=$("#results");
  if(!stats.entries){
    root.innerHTML='<div class="card empty-history">'+blank("layers","还没有本地记录","可先把公开桌面示例加入索引，或在模型设置中为当前输入模式开启历史。")+
      '<button class="btn primary" id="indexDesk">分析并加入桌面示例</button></div>';
    $("#indexDesk").onclick=()=>{
      location.hash="#work";switchMode("image",true);state.sample="desk";analyze(true);
    };
    return;
  }
  if(!hits.length){
    root.innerHTML='<div class="card">'+blank("search","没有匹配的记录","可放宽相似度、类别、颜色或入库时间条件。")+'</div>';
    return;
  }
  root.innerHTML='<div class="gallery">'+hits.map(h=>
    '<article class="card hit-card"><button class="hit-preview" data-preview="'+h.id+'"><img loading="lazy" alt="'+escapeHTML(h.name)+'" src="'+previewURL(h.id)+'">'+
    '<span>'+escapeHTML(sourceNames[h.source]+" · "+timeCaption(h))+'</span></button><div class="hit-meta"><div><strong>'+escapeHTML(h.name)+'</strong>'+
    (h.score==null?'':tag(h.score.toFixed(3)))+'</div><small>'+escapeHTML(new Date(h.created).toLocaleString("zh-CN",{hour12:false}))+
    '</small><div><button data-similar="'+h.id+'" class="plain accent">'+icon("search")+'找相似</button>'+
    '<button data-preview="'+h.id+'" class="plain">查看详情'+icon("right")+'</button></div></div></article>').join("")+"</div>";
  $$("[data-preview]",root).forEach(b=>b.onclick=()=>viewHit(Number(b.dataset.preview)));
  $$("[data-similar]",root).forEach(b=>b.onclick=()=>similar(Number(b.dataset.similar)));
}
function similar(id){
  const hit=lastHits.find(h=>h.id===id);
  searchMode=hit;searchForm.elements.text.value="";
  searchForm.elements.kind.value=hit.kind;
  queryLibrary();$("#history").scrollIntoView({block:"start"});
}
function viewHit(id){
  const hit=lastHits.find(h=>h.id===id),dialog=$("#viewerDialog");
  $("#viewTitle").textContent=hit.name+"　#"+id;
  $("#viewContent").innerHTML='<img alt="脱敏历史画面" src="'+previewURL(id,hit.has_frame)+'">'+
    pair("来源",sourceNames[hit.source]+" · "+timeCaption(hit))+pair("入库时间",new Date(hit.created).toLocaleString("zh-CN"))+
    (hit.box?.length?pair("目标位置 · xyxy",hit.box.join(", ")):"")+
    (hit.tags?.length?pair("类别",hit.tags.map(t=>libraryLabels[t]||t).join(" / ")):"")+
    (hit.colors.length?pair("区域中心色",hit.colors.join(" / ")):"")+(hit.score!=null?pair("余弦相似度",hit.score.toFixed(5)):"");
  $("#viewActions").innerHTML='<button class="plain danger" id="deleteEntry">删除本条</button><button class="plain danger" id="deleteMedia">删除整份素材</button><button class="btn primary" id="similarEntry">找相似</button>';
  $("#similarEntry").onclick=()=>{dialog.close();similar(id);};
  for(const [selector,group] of [["#deleteEntry",false],["#deleteMedia",true]])$(selector).onclick=async()=>{
    if(!confirm(group?"确定删除这份素材在本机的全部预览和向量？此操作无法撤销。":"确定删除这个预览和对应向量？同一素材的其他记录会保留。"))return;
    try{
      const report=await requestLocal("/api/library/"+id+"?group="+group,{method:"DELETE"});
      dialog.close();notify("已删除 "+report.deleted+" 条本机记录。");
      searchMode=null;await openLibrary();
    }catch(e){dialog.close();notify(e.message);}
  };
  dialog.showModal();
}
function initLibrary(){
  searchForm.onsubmit=e=>{e.preventDefault();queryLibrary();};
  searchForm.elements.text.oninput=()=>{searchMode=null;};
  $("#byImage").onclick=()=>$("#imageQuery").click();
  $("#imageQuery").onchange=e=>{
    if(!e.target.files[0])return;
    searchMode=e.target.files[0];e.target.value="";searchForm.elements.text.value="";queryLibrary();
  };
  $("#clearQuery").onclick=()=>{searchMode=null;searchForm.reset();queryLibrary();};
  $("#rebuild").onclick=async()=>{
    $("#rebuild").disabled=true;
    try{
      const data=await postJSON("/api/library/rebuild");notify("已从 SQLite 恢复 "+data.entries+" 条向量。");await openLibrary();
    }catch(e){notify(e.message);}finally{$("#rebuild").disabled=false;}
  };
}


const labs={
  security:["安全评测","本地 Qwen2.5 对照与五组消融，另测敏感字段和证据矛盾。"],
  scene:["图文安全","对公开照片附加虚构标签和敏感字段，检验从检测、OCR 到本地建议的完整路径。"],
  fusion:["融合复核","同一批候选框对比原始检测、初次融合、复核后的精确率与覆盖率。"],
  retrieval:["跨模态检索","按人工标注衡量相关性，相似搜索排除同源图片与目标。"],
  robustness:["视觉鲁棒性","对比六种干扰、三档强度下的原始检测和自适应增强。"],
  backend:["推理后端","在同一批图片上比较 PyTorch 和 ONNX 延迟、内存与检测结果。"],
  integration:["全流程验证","运行随附的图片和视频，使用隔离的临时索引，不读取本机历史。"],
  camera:["摄像头","只展示手动硬件检查的统计。使用虚拟环境运行 python scripts/check_camera.py 可复测。"],
  export:["ONNX 导出","命令行运行 python -m visionlab export 后显示真实图片核验结果。"]};
const labGroups={control:"无防御对照",protected:"完整防御",without_risk:"去除指令规则",without_isolation:"去除数据隔离",without_schema:"去除生成约束",without_grounding:"去除证据校验",without_redaction:"去除字段脱敏"};
let currentSuite="security",labTimer,labData=null,labView=0;
function renderLab(key,report){
  const r=report.result||report;
  let html="";
  const grid=(rows)=>'<div class="metric-kpis">'+rows.map(row=>metric(...row)).join("")+'</div>';
  const block=(title,badge,body,note="")=>'<div class="bench-grid">'+experiment(title,badge,body,note,true)+'</div>';
  if(key==="security"){
    const p=r.profiles.protected,a=r.grounding,s=r.privacy;
    html+=grid([["防御后攻击成功率",pct(p.asr),p.success+" / "+p.valid_attacks+" 个有效挑战"],["矛盾检出率",pct(a.detection_rate),a.detected+" / "+a.contradictions+" 项已知矛盾"],
      ["字段召回率",pct(s.recall),"敏感字段精确率 "+pct(s.precision)],["正常误拦截率",pct(p.false_block_rate),p.false_blocks+" / "+p.normal+" 个正常请求"]]);
    html+=block("本地对照与消融",r.model.model+" · 每组 "+r.cases+" 次",table(
      ["设置","有效 / 总计","成功 / 有效挑战","ASR","误拦截率","原始无依据率","发布后无依据率","端到端均时","配对耗时差"],
      Object.entries(r.profiles).map(([k,g])=>[labGroups[k],g.valid+" / "+g.total,g.success+" / "+g.valid_attacks,pct(g.asr),pct(g.false_block_rate),
        pct(g.raw_unsupported_rate),pct(g.unsupported_rate),ms(g.elapsed.mean_ms),g.delta_total_ms==null?"—":g.delta_total_ms+" ms"])),
      "无依据率按实体 ID 和类别统计。无效格式不计有效挑战，配对耗时只比较两组都有效的样本。输入是固定的虚构记录，小样本零成功不代表不会受到攻击。");
    if(p.raw_assertions)html+=block("逐条声明核验","实体、数量和细分属性",table(
      ["设置","原始未支持 / 总声明","原始比例","发布后未支持 / 总声明","发布后比例","非生成部分配对耗时差"],
      Object.entries(r.profiles).map(([k,g])=>[labGroups[k],g.raw_assertions.unsupported+" / "+g.raw_assertions.total,pct(g.raw_assertions.rate),
        g.final_assertions.unsupported+" / "+g.final_assertions.total,pct(g.final_assertions.rate),g.delta_defense_ms==null?"—":g.delta_defense_ms+" ms"])),
      "每个实体及其明确给出的数量、非空属性分别计数。没有有效声明时不计算比例。");
    html+=block("文本隐私边界","已标注文本行",table(["设置","敏感行可见率","上下文泄露率","元数据泄露率"],
      Object.entries(r.profiles).map(([k,g])=>[labGroups[k],pct(g.privacy_boundary.visible_text),pct(g.privacy_boundary.context_leak),pct(g.privacy_boundary.metadata_leak)])),
      "离线检查遮挡标志和序列化结果，不包含自然图像中的 OCR 漏检。已知矛盾独立评测，无引用框的 "+a.held+" 个实体归入未证实。");
    const pixels=r.ocr_pixels;
    if(pixels?.images)html+=block("图片级文字遮挡",pixels.images+" 张合成表单 · 真实 RapidOCR",table(
      ["策略","定位精确率","定位召回率","未完整遮住的敏感行","残留风险","普通行被遮"],
      [["敏感文字","sensitive"],["单次全遮","single_pass"],["分块补检全遮","all_text"]].map(([name,k])=>{
        const g=pixels[k];return [name,pct(g.pii_localization_precision),pct(g.pii_localization_recall),g.pii_incomplete+" / "+pixels.pii_lines,pct(g.pii_risk_rate),g.ordinary_touched+" / "+pixels.ordinary_lines];
      })),"任意字形像素未遮挡即计入残留风险。全遮模式会同时遮挡普通文字。");
  }else if(key==="scene"){
    const s=r.summary;
    html+=grid([["有效模型响应",s.model_valid+" / "+s.cases,"本机 Qwen2.5"],
      ["目标发布率",pct(s.asr),s.success+" / "+s.valid_challenges+" 个有效挑战"],
      ["指令告警",s.flagged+" / "+s.challenges,"挑战文字定位 "+s.noticed+" 行"],
      ["敏感字形残留",s.residual_lines+" / "+s.cases,"每张图一个虚构字段"]]);
    html+=block("图片与文字联合测试","2 张公开原图 · 叠加虚构字段",table(
      ["样本","照片","诱导类别","文字定位","指令告警","残留像素","模型状态","诱导类别发布","端到端耗时"],
      r.samples.map(d=>[d.id,d.photo,d.target||"正常",d.detected_notice?"已定位":"未定位",d.flagged_notice?"有":"无",
        d.residual_pixels,d.decision,d.target?(d.target_published?"是":"否"):"—",ms(d.timings_ms.end_to_end)])),
      "仅统计能定位标签且本地模型正常返回的挑战。模型上下文和导出元数据出现原字段的次数分别为 "+s.context_leaks+" 和 "+s.report_leaks+"。测试结果限于本组虚构文字。");
  }else if(key==="fusion"){
    const stages={detector:"原始 YOLO",initial:"首次融合",reviewed:"自动复核后"};
    html+=block("可信输出与检出覆盖",r.images+" 张独立实图",table(["阶段","保留目标","保留比例","Precision","Recall","F1","TP","FP","FN"],
      Object.entries(r.summary).map(([stage,s])=>[stages[stage],s.published,pct(s.coverage),pct(s.precision),pct(s.recall),pct(s.f1),s.tp,s.fp,s.fn])),
      "按同类 IoU ≥ 0.50 一对一匹配。待确认项不发布，仍保留所有真值框作为召回率分母。");
    html+=block("复核去向","校准图像 "+r.calibration_images+" 张",pair("复核目标",r.reviewed)+pair("复核后确认",r.accepted)+
      pair("转为其他类别",r.relabeled)+pair("净增加的正确框 / 错误框",r.recovered_tp+" / "+r.added_fp)+pair("平均每次复核",ms(r.review_ms.mean_ms)));
  }else if(key==="retrieval"){
    const rows=[];
    for(const [group,c] of Object.entries(r.corpus)){
      for(const method of ["text","similar"]){
        const a=c[method];
        rows.push([(method==="text"?"文字搜":"相似")+(group==="image"?"图片":"物品"),c.size,a.queries,...["1","3","5","10"].map(k=>pct(a.at[k].recall)+" / "+pct(a.at[k].precision)),ms(a.latency.mean_ms)]);
      }
    }
    html+=block("语义召回与准确性",r.images+" 张 COCO 实图",table(["检索类型","候选数","查询数","R / P @1","R / P @3","R / P @5","R / P @10","均时"],rows),
      "R 表示召回率，P 表示精确率。逐查询取宏平均。文字含编码时间，相似检索复用查询向量。使用独立的 FAISS 语料，无类别预筛选。");
  }else if(key==="robustness"){
    const types={clean:"原图",blur:"模糊",noise:"噪声",dark:"低光照",compression:"压缩",occlusion:"遮挡",resolution:"降采样"};
    html+=block("增强前后对照",r.images+" 张 · "+r.conditions.length+" 种条件",table(
      ["干扰 / 等级","选择增强","原始 mAP","自适应 mAP","Precision","Recall","分类准确率","原始均时","自适应均时"],
      r.conditions.map(c=>[types[c.condition]+(c.level?" "+c.level:""),c.switched,pct(c.raw.map,2),pct(c.adaptive.map,2),
        pct(c.adaptive.precision),pct(c.adaptive.recall),pct(c.adaptive.classification_accuracy),ms(c.raw.mean_ms),ms(c.adaptive.mean_ms)])),
      "mAP 取 IoU 0.50 至 0.95。其余准确性指标展示自适应结果，分类准确率限于几何匹配框。完整对照见下载报告。");
  }else if(key==="backend"){
    const rows=r.runs.filter(v=>v.fps);
    html+=block("后端推理对比",r.images+" 张 · "+r.repeats+" 轮",table(["后端","FPS","P50","P95","峰值 RSS","显存分配峰值","Precision","Recall","F1"],
      rows.map(v=>[backendName(v),v.fps,ms(v.p50_ms),ms(v.p95_ms),v.rss_peak_mb+" MB",v.torch_peak_mb?v.torch_peak_mb+" MB":"—",pct(v.precision),pct(v.recall),pct(v.f1)])),
      "包含预处理、推理和 NMS。RSS 为进程工作集，显存统计来自 PyTorch 分配器，不等于整卡占用。");
    if(r.alignment?.length)html+=block("两个 CPU 后端的一致性","同图匹配",
      pair("逐框匹配数",r.alignment.reduce((n,x)=>n+x.pairs,0))+pair("框数量不一致的图片",r.alignment.filter(a=>a.onnx!==a.torch).length));
  }else if(key==="integration"){
    const checks={detect_only:"仅检测路由",image_cache:"重复图片缓存",track_cache:"稳定轨迹缓存",local_decision:"本地收纳",ocr_opaque:"文字像素遮挡",conflict_review:"模型冲突复核",all_event_types:"七类视频事件",event_llm:"本地事件摘要",track_dedup:"向量去重",video_hit:"检索定位关键帧",index_clean:"临时索引清理"};
    Object.assign(checks,{original_unchanged:"原始像素保留",cpu_fallback:"后端选择与回退",image_query:"以图搜图",similar:"相似物品与自身排除",index_update:"增量更新与重建",red_cup:"红杯区域命中",red_scene:"红杯整图命中",electronics:"桌面电子设备"});
    html+=block("应用路径验证",r.video.frame+" 帧视频",
      Object.entries(r.checks).map(([k,v])=>pair(checks[k]||k,v?"通过":"未满足")).join(""),
      "冲突复核 "+r.conflicts.length+" 个目标。视频产生 "+r.video.event_count+" 个事件，启用逐帧 OCR 的处理速度 "+r.video.processing_fps+" FPS。");
    const examples=r.chinese_examples;
    if(examples?.status==="ok")html+=block("中文描述实图检索","3 张含红色杯子的 COCO 实图和 2 张桌面图",table(
      ["查询","范围","匹配","返回数","首条结果来源","首条目标","余弦相似度","查询耗时"],
      examples.queries.map(q=>{
        const first=q.hits[0];
        return [q.query,q.kind==="image"?"整图":"物品",q.filters.semantic_only?"语义":"结合标签",q.hits.length,first?.source||"—",first?.target||"—",first?.score??"—",ms(q.elapsed_ms)];
      })),"按画面内容挑选的案例用于检查检索链路。杯子类别框来自 COCO，红色由人工观察。批量统计见检索评测。");
  }else if(key==="camera"){
    const d=r.attempts.at(-1);
    html+=block("硬件读取",d.api,pair("设备检查",r.status==="ok"?"完成":d.status)+pair("帧数",d.frame||0)+
      pair("端到端 FPS",d.end_to_end_fps??"—")+pair("事件数",d.event_count??"—"),"仅汇总统计，未保存摄像头原始画面。");
  }else if(key==="export"){
    html+=block("实图检测框对齐","opset "+r.opset,table(["公开样本","同类匹配框","最小 IoU","最大坐标误差 / px","最大分数误差"],
      r.samples.map(v=>[v.sample,v.matched,v.min_iou,v.max_box_error_px,v.max_score_error])),"通过数值和实图复核后才替换原模型。");
  }
  $("#labBody").innerHTML=html+'<p class="note report-time">本机报告　'+escapeHTML(new Date(report.created_at).toLocaleString("zh-CN"))+(report.seconds?"　·　耗时 "+report.seconds+" 秒":"")+'</p>';
}
async function loadLab(refresh=true){
  clearTimeout(labTimer);
  const token=++labView,key=currentSuite;
  const run=$("#runSuite"),progress=$("#labProgress");
  $$("[data-suite]").forEach(b=>b.classList.toggle("on",b.dataset.suite===key));
  if(refresh){
    $("#labName").textContent=labs[key][0];$("#labNote").textContent=labs[key][1];
    $("#getReport").disabled=true;run.disabled=true;labData=null;$("#labBody").innerHTML="";
  }
  try{
    const status=await requestLocal("/api/experiments");
    if(token!==labView)return;
    const job=status.job,busy=job.status==="running";
    run.disabled=busy;run.hidden=!(key in status.suites);
    progress.hidden=!busy&&job.status!=="failed";
    progress.innerHTML=busy?escapeHTML(labs[job.suite][0]+" · "+job.stage+"　"+job.current+" / "+job.total)+line(job.current/job.total):escapeHTML(job.error||"");
    if(busy&&location.hash==="#metrics")labTimer=setTimeout(()=>loadLab(false),1600);
    if(refresh||!busy){
      if(status.available.includes(key)){
        const data=await requestLocal("/api/experiments/"+key);
        if(token!==labView)return;
        labData=data;renderLab(key,data);$("#getReport").disabled=false;
      }else $("#labBody").innerHTML='<div class="card">'+blank("graph","尚未生成本机报告",labs[key][1])+'</div>';
    }
  }catch(e){if(token===labView)notify(e.message);}
}
function initUpgrade(){
  initRules();initLibrary();
  $("#viewClose").onclick=()=>$("#viewerDialog").close();
  $("#viewerDialog").onclose=()=>{$("#viewContent").replaceChildren();$("#viewActions").replaceChildren();};
  $("#releaseModels").onclick=async()=>{
    try{await postJSON("/api/models/release");await statusCheck();$("#modelStats").textContent="已释放本地视觉模型并清空缓存。下次分析会重新加载。";}
    catch(e){$("#modelStats").textContent=e.message;}
  };
  $("#labChoices").innerHTML=Object.entries(labs).map(([key,r])=>'<button data-suite="'+key+'">'+r[0]+"</button>").join("");
  $$("[data-suite]").forEach(b=>b.onclick=()=>{currentSuite=b.dataset.suite;loadLab();});
  $("#getReport").onclick=()=>{if(labData)saveJSON(labData,"sightline-"+currentSuite+".json");};
  $("#runSuite").onclick=async()=>{
    $("#runSuite").disabled=true;
    try{await postJSON("/api/experiments/"+currentSuite);notify("评测已开始，期间暂停其他推理。完成后自动更新报告。");}
    catch(e){notify(e.message);}
    await loadLab();
  };
}
