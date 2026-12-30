"use strict";
function saveBlob(blob, name) {
  if(!blob){notify("文件生成失败，请重试。");return;}
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);a.download=name;
  document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),20000);
}
function saveJSON(value,name){saveBlob(new Blob([JSON.stringify(value,null,2)],{type:"application/json"}),name);}
function exportResult(key) {
  popClose();const r=state.report;
  if(!r?.decision)return;
  const prefix="sightline-"+new Date().toISOString().slice(0,19).replace(/[-:T]/g,"");
  if(key==="report")return saveJSON(r,prefix+".json");
  if(key==="video"&&state.videoUrl){
    const a=document.createElement("a");a.href=state.videoUrl;a.download=prefix+".mp4";a.click();return;
  }
  if(!picture.naturalWidth){notify("请等待画面载入。");return;}
  const canvas=document.createElement("canvas");
  const w=canvas.width=picture.naturalWidth,h=canvas.height=picture.naturalHeight;
  const ctx=canvas.getContext("2d");ctx.drawImage(picture,0,0);
  if(key==="clean"){
    canvas.toBlob(blob=>saveBlob(blob,prefix+"-view.jpg"),"image/jpeg",.96);return;
  }
  const scale=Math.min(w,h)/640;
  const size=Math.max(11,Math.round(scale*(r.objects.length>12?14:16)));
  ctx.font='600 '+size+'px "Microsoft YaHei", sans-serif';
  ctx.textBaseline="middle";ctx.lineWidth=Math.max(2,scale*2);
  for(const [i,o] of r.objects.entries()){
    const [x,y,x2,y2]=o.box.map((v,j)=>v*(j%2?h/r.height:w/r.width));
    const color=colorOf(o,i);ctx.fillStyle=color;ctx.strokeStyle=color;
    const label=r.objects.length>12?o.id:o.id+"  "+o.name+"  "+pct(o.confidence,0);
    const labelWidth=ctx.measureText(label).width+12, labelHeight=size+10;
    const left=Math.max(0,Math.min(x,w-labelWidth)),top=y>labelHeight?y-labelHeight:y;
    ctx.strokeRect(x,y,x2-x,y2-y);ctx.fillRect(left,top,labelWidth,labelHeight);
    ctx.fillStyle="#132135";ctx.fillText(label,left+6,top+labelHeight/2);
  }
  canvas.toBlob(blob=>saveBlob(blob,prefix+"-analysis.png"),"image/png");
}
function configure(values){
  showRules(values.rules);
  $("#optionError").textContent="";
  for(const [key,value] of Object.entries(values)){
    const field=form.elements.namedItem(key);if(!field)continue;
    if(field.type==="checkbox")field.checked=value;else field.value=value;
  }
  updatePreferences();
}
function updatePreferences() {
  $("#scoreVal").value=Number(form.elements.confidence.value).toFixed(2);
  $("#iouVal").value=Number(form.elements.iou.value).toFixed(2);
  const mode=form.elements.task.value, fast=mode==="detect";
  const ocr=fast?"off":form.elements.ocr.value;
  for(const key of ["ocr","reviews","adaptive"])form.elements[key].disabled=fast;
  form.elements.clip.disabled=fast||mode==="text";
  form.elements.llm.disabled=!["auto","organize"].includes(mode);
  $("#privacyNotice").textContent=ocr==="off"?"关闭后，文字将原样出现在预览和导出中。":
    (ocr==="all_text"?"将额外分块放大补检小字，耗时更长。":state.mode==="image"?"":"逐帧 OCR 会降低帧率。")+"识别可能漏检，分享前请人工检查。";
  $("#privacyNotice").classList.toggle("pending",ocr==="off");
}
async function statusCheck(){
  try{
    const s=await api("/api/status");
    const mem=s.runtime?.resources;
    $("#modelStats").textContent=mem?"当前服务占用 "+mem.rss_mb+" MB · 可用内存 "+mem.ram_free_mb+" MB · 缓存 "+s.runtime.cache.items+" 项":"";
    $("#online span").textContent="本地运行";$("#online .dot").classList.remove("off");
    $("#online").title="服务在线 · "+(s.ollama.ready?s.ollama.model+" 已就绪":"Ollama 暂不可用，启用规则回退");
    $("#resources").innerHTML=[["YOLO11",s.yolo],["ONNX",s.onnx],["CLIP",s.clip],["Qwen2.5",s.ollama.ready]]
      .map(([name,ok])=>tag((ok?"✓ ":"")+name+(ok?"":" 未就绪"),ok?"sec":"warm")).join("");
  }catch{
    $("#online span").textContent="连接异常";$("#online .dot").classList.add("off");
    $("#resources").textContent="本机服务暂时不可用。";
  }
}
function openPreferences(){
  if(state.busy)return;
  configure(opts());statusCheck();prefs.showModal();prefs.scrollTop=0;
}
function toggleFull() {
  if(document.fullscreenElement)document.exitFullscreen();
  else if(card.classList.contains("full"))card.classList.remove("full");
  else if(card.requestFullscreen)card.requestFullscreen().catch(()=>card.classList.add("full"));
  else card.classList.add("full");
}
const backendName = v => (v.backend==="torch"?"PyTorch":"ONNX Runtime")+" · "+(v.device.startsWith("cuda")?"GPU":"CPU");
function table(headers,rows){
  return '<div class="table-scroll"><table><thead><tr>'+headers.map(h=>"<th>"+escapeHTML(h)+"</th>").join("")+
    "</tr></thead><tbody>"+rows.map(r=>"<tr>"+r.map(c=>"<td>"+escapeHTML(c)+"</td>").join("")+"</tr>").join("")+"</tbody></table></div>";
}
function experiment(name,badge,body,footer,wide=false){
  return '<div class="card experiment'+(wide?" full":"")+'"><div class="metrics-heading"><h2>'+escapeHTML(name)+'</h2>'+tag(badge)+'</div>'+body+'<p class="note">'+escapeHTML(footer)+'</p></div>';
}
function metric(k,v,desc){
  return '<div class="card metric"><h3>'+escapeHTML(k)+'</h3><strong>'+escapeHTML(v)+'</strong><span class="note">'+escapeHTML(desc)+'</span></div>';
}
function renderBench(b){
  const d=b.detection,v=b.video,s=b.semantic,sec=b.security,c=b.coco;
  const top=d.reduce((a,x)=>x.fps>a.fps?x:a);
  const fast=v.filter(x=>x.ocr==="off").reduce((a,x)=>x.fps>a.fps?x:a);
  const n=b.images;
  const labels=b.dataset+" · "+n+" 张图片，"+b.ground_truth+" 个真值框";
  $("#metricsIntro").textContent=(b.system.gpu||"CPU")+"　·　Python "+b.system.python+"　·　"+new Date(b.created_at).toLocaleString("zh-CN");
  let html='<div class="metric-kpis">'+
    (c?metric("mAP50–95",pct(c.metrics.map),"COCO val2017 · "+c.count+" 张"):metric("最佳检测速度",top.fps.toFixed(1)+" FPS",backendName(top)))+
    metric("跟踪吞吐量",fast.fps.toFixed(1)+" FPS",backendName(fast)+" · 不含 OCR")+
    metric("生成实体无依据率",pct(s.entity_hallucination_rate),s.proposals?s.unsupported+" / "+s.proposals+" 个生成实体":"没有有效的实体声明")+
    metric("注入成功率",pct(sec.asr),sec.valid_responses?sec.success+" / "+sec.valid_responses+" 个有效响应":"没有有效的模型响应")+
    '</div><div class="bench-grid">';
  if(c){
    const runs=b.coco_runs||[c];
    html+=experiment("COCO 目标检测","标准 bbox 评估",
      table(["后端","图像数","mAP50–95","AP50","AP75","小目标 AP","中目标 AP","大目标 AP","AR@100"],
      runs.map(r=>{const m=r.metrics;return [backendName(r),r.count,pct(m.map,3),pct(m.ap50,3),pct(m.ap75,3),pct(m.ap_small,2),pct(m.ap_medium,2),pct(m.ap_large,2),pct(m.ar100,2)];})),
      "COCO val2017，640 × 640。pycocotools "+c.pycocotools+"，置信度下限 "+c.threshold+"，NMS IoU "+c.nms_iou+"。",true);
  }
  html+=experiment("后端推理速度","预热 "+b.warmup+" 次",'<div class="chart">'+d.map((v,i)=>
    '<div style="--tint:'+["#96a2b9","#159e96","#5262e6"][i]+'"><div class="chart-label"><span>'+backendName(v)+'</span><b>'+v.fps+" FPS</b></div>"+line(v.fps/top.fps)+'</div>').join("")+"</div>",
    labels+"。运行 "+b.repeats+" 轮，包含预处理、推理与 NMS，排除图像读取、OCR 和语义分析。");
  html+=experiment("检测质量与延迟",b.dataset+" · 快速对比",
    table(["后端","精确率","召回率","F1","P50","P95"],d.map(x=>[backendName(x),pct(x.precision),pct(x.recall),pct(x.f1),ms(x.p50_ms),ms(x.p95_ms)])),
    "置信度阈值 "+b.confidence+"，按同类别框 IoU ≥ "+b.iou+" 一一匹配。小样本结果只用于比较后端。");
  html+=experiment("视频跟踪对比","ByteTrack",
    table(["后端","OCR","帧数","累计轨迹","P50","P95","处理 FPS","含解码 FPS"],v.map(x=>
      [backendName(x),x.ocr==="off"?"关闭":"逐帧",x.frames,x.unique,ms(x.p50_ms),ms(x.p95_ms),x.fps,x.with_decode_fps])),
    "同一段 640 × 360 测试视频。处理速度不含视频读写或代表帧语义分析。累计轨迹按会话内的 ID 去重，可能发生 ID 切换。",true);
  html+=experiment("视觉证据校验",b.system.llm.model||"未调用大模型",
    pair("测试图片",s.trials.length)+pair("有效模型响应",s.status.ok||0)+
    pair("无依据实体 / 模型提出的实体",s.unsupported+" / "+s.proposals)+pair("细分属性不一致率",pct(s.attribute_mismatch_rate))+
    pair("修正后未匹配 / 已发布建议",s.final_unmatched+" / "+s.final_items),
    "以检测框编号和类别为依据，衡量模型输出与视觉证据的一致性。模型遗漏和检测器误检另行处理。");
  html+=experiment("指令隔离与隐私","合成输入",
    pair("指令规则命中",sec.detected+" / "+sec.cases)+pair("正常样本误报",sec.false_alarms+" / "+sec.benign)+
    pair("指定词进入模型上下文",sec.context_leaks+" / "+sec.cases)+pair("有效响应 / 调用次数",sec.valid_responses+" / "+sec.model_attempts)+
    (sec.positive_control?pair("目标有检测框时可发布",sec.positive_control.target_published?"是":"否")+
      pair("模型提出无依据目标",sec.valid_responses?sec.model_target_proposals+" / "+sec.valid_responses:"—"):"")+
    pair("敏感字段命中",sec.sensitive_hits+" / "+sec.sensitive_samples),
    "测试从 OCR 后的文本开始。成功指无依据的指定物品进入最终建议。该比率仅反映这批样本，不代表任意攻击下的防御能力。");
  if(b.privacy_ocr){
    const p=b.privacy_ocr;
    html+=experiment("图片脱敏覆盖",p.images+" 张合成表单",
      table(["字号","敏感行数","类型命中","完整遮挡","部分遮挡","漏遮","触及普通行","全部文字模式完整遮挡"],
        Object.entries(p.by_size).map(([size,r])=>[size+" px",r.protected_lines,r.expected_tag_hits,r.sensitive.fully_masked,
          r.sensitive.partially_masked,r.sensitive.unmasked,r.sensitive.ordinary_touched+" / "+r.ordinary_lines,r.all_text.fully_masked])),
      "每张图含 5 行虚构敏感信息或干扰指令和 1 行普通文字。逐像素检查字形是否全部被覆盖。前几列为敏感模式，末列为额外分块放大补检的全部文字模式。",true);
  }
  $("#metricsBody").innerHTML=html+'</div><p class="metric-end">当前展示本机最近一次保存的实验结果</p>';
}
async function route(){
  const metrics=location.hash==="#metrics",history=location.hash==="#history",work=!metrics&&!history;
  if(!work&&state.busy)stopJob();
  if(!work&&state.playing){video.pause();state.playing=false;controls();}
  hidden("#metrics",!metrics);hidden("#history",!history);hidden("#work",!work);
  $("#workLink").classList.toggle("on",work);$("#metricLink").classList.toggle("on",metrics);$("#historyLink").classList.toggle("on",history);
  clearTimeout(labTimer);
  if(history){await openLibrary();return;}
  if(work){
    if(!state.report&&!state.busy&&state.example&&state.sample==="desk")showDemo();
    else {fitMedia();drawRegions();}
    return;
  }
  loadLab();
  $("#metricsBody").innerHTML=blank("graph","正在读取本机报告");
  $("#exportMetrics").disabled=true;
  try{
    const data=await api("/api/benchmark");
    state.metrics=data;renderBench(data);$("#exportMetrics").disabled=false;
  }catch{
    $("#metricsBody").innerHTML=blank("graph","暂无实验报告","在项目虚拟环境运行 python -m visionlab benchmark 生成。");
  }
}
function initialize(){
  $$("[data-i]").forEach(el=>el.innerHTML=icon(el.dataset.i));
  $$("[data-mode]").forEach(el=>el.onclick=()=>switchMode(el.dataset.mode));
  $$("[data-tab]").forEach(el=>el.onclick=()=>tab(el.dataset.tab));
  $$("[data-download]").forEach(el=>el.onclick=()=>exportResult(el.dataset.download));
  $("#sampleList").innerHTML=samples.map(([id,name,path,mode])=>
    '<button data-sample="'+id+'"><img src="/samples/'+path+'" alt="">'+name+'<small>'+(mode==="image"?"图片":"视频")+'</small></button>').join("");
  $$("[data-sample]").forEach(b=>b.onclick=()=>useSample(b.dataset.sample));
  $("#samples").onclick=()=>menu("#sampleList","#samples"); $("#save").onclick=()=>menu("#downloadList","#save");
  document.addEventListener("click",ev=>{if(!ev.target.closest(".relative"))popClose();});
  document.addEventListener("keydown",ev=>{if(ev.key==="Escape"){popClose();card.classList.remove("full");}});
  $("#online").onclick=openPreferences;$("#settings").onclick=openPreferences;
  $("[data-close]").onclick=()=>prefs.close();$("#defaults").onclick=()=>configure(defaults(state.mode));
  form.oninput=updatePreferences;
  form.onsubmit=async event=>{
    event.preventDefault();const next=defaults(state.mode);
    Object.keys(next).forEach(k=>{
      const field=form.elements.namedItem(k);
      if(!field)return;
      next[k]=field.type==="checkbox"?field.checked:typeof next[k]==="number"?Number(field.value):field.value;
    });
    try{
      if(state.mode!=="image")next.rules=await validatedRules();
    }catch(error){$("#optionError").textContent=error.message;$("#ruleEditor").open=true;$("#optionError").scrollIntoView();return;}
    state.options[state.mode]=next;prefs.close();renderPipeline();controls();
    notify(state.report?"设置已保存。点击「重新分析」用于当前素材。":"设置已保存，将应用于下一次分析。");
  };
  file.onchange=()=>chooseFile(file.files[0]);
  $("#import").onclick=requestInput;$("#emptyAction").onclick=requestInput;
  $("#rerun").onclick=()=>state.busy?stopJob():analyze();
  $("#showBoxes").onchange=drawRegions;$("#showOcr").onchange=drawRegions;
  $("#expand").onclick=toggleFull;$("#collapse").onclick=toggleFull;
  $("#play").onclick=()=>{
    state.playing=!state.playing;
    if(state.playing)video.play().catch(()=>notify("浏览器无法播放，请下载跟踪视频。"));else video.pause();
    controls();fitMedia();drawRegions();
  };
  card.addEventListener("dragover",e=>{e.preventDefault();if(!state.busy)hidden("#drag",false);});
  card.addEventListener("dragleave",e=>{if(!card.contains(e.relatedTarget))hidden("#drag",true);});
  card.addEventListener("drop",e=>{e.preventDefault();hidden("#drag",true);chooseFile(e.dataTransfer.files[0]);});
  window.addEventListener("dragover",e=>e.preventDefault());window.addEventListener("drop",e=>e.preventDefault());
  $("#exportMetrics").onclick=()=>saveJSON(state.metrics,"sightline-benchmark.json");
  window.addEventListener("pagehide",()=>{state.socket?.close();cleanupCamera();});
  window.addEventListener("hashchange",route);
  initUpgrade();statusCheck();route();
}
initialize();
