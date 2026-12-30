"use strict";
const samples = [
  ["desk","办公桌面","desk.jpg","image"],
  ["coffee","俯拍工作区","coffee.jpg","image"],
  ["privacy","隐私测试卡","privacy.png","image"],
  ["street","人群轨迹","street.jpg","video"],
];
const file=$("#file"), video=$("#playback"), prefs=$("#preferences"), form=$("#options"), cam=$("#cameraSource");
let timer, tick, startAt=0;
function notify(text) {
  clearTimeout(timer);$("#toast").textContent=text;hidden("#toast",false);
  timer=setTimeout(()=>hidden("#toast",true),4600);
}
function api(path) {
  return fetch(path,{cache:"no-store"}).then(r=>{if(!r.ok)throw new Error("本机服务没有返回有效数据");return r.json();});
}
function popClose() {
  hidden("#sampleList",true);hidden("#downloadList",true);
  $("#samples").setAttribute("aria-expanded","false");$("#save").setAttribute("aria-expanded","false");
}
function menu(key,btn){
  const visible=$(key).hidden;popClose();
  $(key).hidden=!visible;$(btn).setAttribute("aria-expanded",visible?"true":"false");
}
function tab(name){
  state.tab=name;state.selected=null;$("#details").scrollTop=0;renderDetails();drawRegions();
}
function controls() {
  const {mode,busy,report:r,videoUrl}=state;
  $$("[data-mode]").forEach(b=>{b.classList.toggle("on",b.dataset.mode===mode);b.setAttribute("aria-pressed",b.dataset.mode===mode);});
  const isCam=mode==="camera", isImage=mode==="image";
  const action=isCam?(busy?"结束采集":"启动摄像头"):isImage?"导入图片":"导入视频";
  $("#import").innerHTML=icon(isCam?busy?"stop":"camera":"upload")+action;
  $("#import").disabled=busy&&!isCam;
  $("#samples").disabled=busy;
  hidden('[data-tab="events"]',isImage);
  hidden("#ruleShortcut",isImage);
  $("#ruleShortcut").disabled=busy;
  $("#privacyFoot").textContent=opts().history?"已开启本模式检索历史，仅保存脱敏预览与索引":r?.history?"本次已保存脱敏示例，本模式的自动入库仍关闭":"本机分析，当前模式未开启检索历史";
  $("#settings").disabled=busy;$("#online").disabled=busy;
  file.accept=isImage?"image/jpeg,image/png,image/webp,image/bmp":"video/mp4,video/webm,video/quicktime,.avi,.mkv";
  $("#mediaIcon").innerHTML=icon(isCam?"camera":isImage?"image":"film");
  const sample=samples.find(a=>a[0]===state.sample);
  $("#fileName").textContent=sample?.[1]||state.file?.name||(isCam?"本机摄像头":isImage?"图片预览":"视频预览");
  hidden("#example",!state.sample);
  $("#example").textContent=state.example?"示例结果":"示例";
  $("#rerun").innerHTML=icon(busy?"stop":"repeat")+(busy?(isCam?"取消":"停止分析"):"重新分析");
  $("#rerun").classList.toggle("stop",busy);
  $("#rerun").disabled=!busy&&!state.file&&!state.sample&&!isCam;
  $("#save").disabled=busy||!r?.decision;
  hidden('[data-download="video"]',!videoUrl);
  hidden("#play",!videoUrl);
  $("#play").innerHTML=icon(state.playing?"image":"play")+"<span>"+(state.playing?"代表帧":"播放结果")+"</span>";
  $("#showBoxes").disabled=!r||state.playing;
  $("#showOcr").disabled=!r||state.playing||!r.counts.ocr&&!r.counts.redacted;
  $("#expand").disabled=!r;
  hidden("#media",!r||state.playing);hidden("#playback",!state.playing);
  hidden("#empty",!!r||busy);
  if(!r&&!busy){
    $(".empty-icon").innerHTML=icon(isCam?"camera":isImage?"image":"film");
    $("#emptyTitle").textContent=isCam?"使用本机摄像头":isImage?"导入一张图片":"导入视频，追踪移动目标";
    $("#emptyHint").textContent=isCam?"点击后请求摄像头授权，不录音，不保存原始视频。":isImage?"支持拖入 JPG、PNG、WebP、BMP · 最大 20 MB":"支持 MP4、MOV、WebM、AVI、MKV · 80 MB 以内";
    $("#emptyAction").textContent=action;
  }
  $("#dimensions").textContent=r?r.width+" × "+r.height+(r.stream?" · "+r.stream.frame+" 帧":" px"):"";
  hidden("#waiting",!busy);hidden("#progress",!busy||!state.total);
  renderStatus();
}
function renderStatus() {
  const r=state.report,t=r?.timings_ms,s=state.stats;
  const elapsed=busyTime();
  let status="", end="";
  if(state.busy){
    $("#waiting span").textContent=state.progress||"模型加载中";
    status=icon("clock")+escapeHTML(state.progress||"正在分析");
    end=elapsed;
    if(state.total)$("#progressbar").style.width=Math.min(100,(s?.frame||0)/state.total*100)+"%";
  }else if(r?.decision){
    const review=r.counts.review;
    status='<span class="success">'+icon("check")+(state.example?"已载入示例结果":"分析完成")+"</span>";
    end=review?'<span class="pending">'+review+' 个待复核</span>':'<span>'+icon("shield")+'已完成证据校验</span>';
  }else status="尚未开始分析";
  $("#panelStatus").innerHTML="<span>"+status+"</span><span>"+end+"</span>";
  const total=r?.timings_ms?.end_to_end??(r?.stream?r.stream.total_perception_ms+t.attributes+t.decision:t?.total);
  $("#latency").innerHTML=total!=null?(state.example?"示例推理耗时":"推理耗时")+"　<b>"+ms(total)+"</b>":state.busy?"已用 "+elapsed:"按需加载";
  $("#runtime").textContent=(r?.route?.backend||optionsShown().backend).toUpperCase()+"　/　"+(r?.device||optionsShown().device).toUpperCase()+"　·　640 × 640";
}
function busyTime(){return ((performance.now()-startAt)/1000).toFixed(1)+" s";}
function renderPipeline(){
  const r=state.report,t=r?.timings_ms||{}, opt=optionsShown(),d=r?.decision;
  const track=state.mode!=="image";
  const clipDone=r?.objects.some(o=>o.clip);
  const path=r?.route||{ocr:opt.task==="detect"?"off":opt.ocr,clip:opt.clip&&!["detect","text"].includes(opt.task),llm:opt.llm&&["auto","organize"].includes(opt.task)};
  renderQuality(r);
  const nodes=[
    ["scan",track?"YOLO11 · ByteTrack":"YOLO11n",track?"检测跟踪":"目标检测",true,t.detection!=null,t.detection==null?"":ms(t.detection+(t.tracking||0)),"#eef1ff","#4959e9"],
    ["ocr","RapidOCR","文字识别",path.ocr!=="off",r&&path.ocr!=="off",r?ms(t.privacy):"","#e9f8f5","#178f82"],
    ["layers","CLIP","细粒度识别",path.clip,clipDone,clipDone?ms(t.attributes):d?"无分析结果":"","#f1edff","#8854dc"],
    ["sparkle","Qwen2.5",track?"事件与场景":"场景推理",path.llm,d?.status==="ok"||r?.stream?.event_summary?.status==="ok",d?d.status==="ok"||r?.stream?.event_summary?.status==="ok"?ms(t.decision+(t.event_summary||0)):d.status==="no_evidence"?"证据不足":"规则回退":"","#fff2e6","#dc822e"],
  ];
  $("#models").innerHTML=nodes.map(([ico,name,task,enabled,done,duration,bg,color])=>{
    const text=!enabled?"未启用":duration||"待处理";
    return '<div class="flow-node" title="'+escapeHTML(name==="Qwen2.5"&&d?STATUSES[d.status]:task)+'"><div class="model-icon" style="--bg:'+bg+';--tone:'+color+'">'+icon(ico)+
      '</div><div><div class="flow-name">'+name+(done?icon("check"):icon(enabled?"clock":"info","off"))+
      '</div><small>'+task+" · "+text+"</small></div></div>";
  }).join("");
}
function paint(){
  controls();statsBar();fitMedia();drawRegions();renderDetails();renderPipeline();
}
function resetPicture(){
  picture.removeAttribute("src");state.preview=null;state.selected=null;state.tab="objects";
  $("#details").scrollTop=0;
  state.report=null;state.stats=null;state.total=0;state.example=false;
  $("#showOcr").checked=false;$("#showBoxes").checked=true;
  video.pause();video.removeAttribute("src");video.load();
  if(state.videoUrl)URL.revokeObjectURL(state.videoUrl);
  state.videoUrl=null;state.playing=false;
}
function updatePicture(src){
  state.preview=src;picture.src=src;
}
picture.onload=()=>{fitMedia();$$("[data-object]").forEach(el=>{const o=objByID(el.dataset.object);if(o)thumbnail($("canvas",el),o);});};
function cleanupCamera(){
  if(state.camera)state.camera.getTracks().forEach(t=>t.stop());
  state.camera=null;cam.srcObject=null;
  $("#cameraCanvas").width=0;$("#cameraCanvas").height=0;
}
function stopJob(clear=true){
  state.job++;
  if(state.socket)state.socket.close();
  state.socket=null;clearInterval(tick);cleanupCamera();state.busy=false;
  if(clear)resetPicture();
  paint();
}
function switchMode(mode,force=false){
  if(!force&&state.mode===mode)return;
  state.mode=mode;state.sample=null;state.file=null;file.value="";
  stopJob();popClose();
}
function waitForMessage(text){
  state.progress=text;renderStatus();
}
function startCameraRequest(){
  if(!navigator.mediaDevices?.getUserMedia)throw new Error("当前浏览器不支持摄像头，请从本机地址打开。");
  return navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:960},height:{ideal:540},facingMode:{ideal:"environment"}}});
}
function sendFrame(ws,token){
  if(state.job!==token||ws.readyState!==1||!state.camera)return;
  const canvas=$("#cameraCanvas");
  canvas.width=cam.videoWidth;canvas.height=cam.videoHeight;
  if(!canvas.width||!canvas.height){requestAnimationFrame(()=>sendFrame(ws,token));return;}
  canvas.getContext("2d").drawImage(cam,0,0);
  canvas.toBlob(blob=>{
    if(state.job===token&&state.camera&&ws.readyState===1&&blob)ws.send(blob);
  },"image/jpeg",.88);
}
function requestInput(){
  if(state.mode==="camera"){
    if(state.busy){
      if(state.socket?.readyState===1&&state.camera&&state.report){
        cleanupCamera();state.socket.send("stop");waitForMessage("正在汇总代表帧");$("#import").disabled=true;
      } else stopJob();
    } else analyze();
  } else file.click();
}
async function analyze(saveOnce=false){
  if(state.busy)return;
  if(!state.sample&&!state.file&&state.mode!=="camera"){file.click();return;}
  stopJob();const token=state.job;
  state.busy=true;state.progress=state.mode==="camera"?"等待摄像头授权":"正在加载本地模型";
  startAt=performance.now();tick=setInterval(renderStatus,300);paint();
  function failure(message){
    if(token!==state.job)return;
    stopJob();notify(message);
  }
  try {
    if(state.mode==="camera"){
      const stream=await startCameraRequest();
      if(token!==state.job){stream.getTracks().forEach(t=>t.stop());return;}
      state.camera=stream;cam.srcObject=stream;await cam.play();
      if(token!==state.job)return;
    }
    const url=(location.protocol==="https:"?"wss://":"ws://")+location.host+"/api/stream";
    const ws=new WebSocket(url);state.socket=ws;ws.binaryType="blob";
    ws.onopen=()=>{
      if(token!==state.job){ws.close();return;}
      ws.send(JSON.stringify({mode:state.mode,sample:state.sample,options:saveOnce===true?{...opts(),history:true}:opts()}));
      if(state.file)ws.send(state.file);
      waitForMessage(state.mode==="image"?"检测目标并检查隐私":"正在初始化跟踪器");
    };
    ws.onmessage=event=>{
      if(token!==state.job)return;
      if(typeof event.data!=="string"){
        state.videoUrl=URL.createObjectURL(new Blob([event.data],{type:"video/mp4"}));
        video.src=state.videoUrl;return;
      }
      let msg;
      try{msg=JSON.parse(event.data);}catch{return failure("无法解析服务响应。");}
      if(msg.type==="error")return failure(msg.message);
      if(msg.preview)updatePicture("data:image/jpeg;base64,"+msg.preview);
      if(msg.report)state.report=msg.report;
      if(msg.stats)state.stats=msg.stats;
      if(msg.type==="ready"){
        state.total=msg.total;
        if(state.mode==="camera")sendFrame(ws,token);
        waitForMessage("正在检测第一帧");
      }
      if(msg.type==="perception")waitForMessage("正在融合视觉证据与语义");
      if(msg.type==="frame"){
        if(state.selected&&!objByID(state.selected))state.selected=null;
        waitForMessage("正在跟踪 · "+msg.stats.frame+(state.total?" / "+state.total:"")+" 帧");
        if(state.mode==="camera")sendFrame(ws,token);
      }
      if(msg.type==="summarizing")waitForMessage("正在分析代表帧");
      if(msg.type==="result"){
        clearInterval(tick);state.busy=false;state.ready=true;cleanupCamera();
        if(!msg.report.objects.length&&msg.report.texts.length)state.tab="privacy";
        if(!msg.report.objects.length&&msg.report.texts.length)$("#showOcr").checked=true;
        if(msg.report.notes?.length)notify(msg.report.notes[0]);
        state.socket=null;
      }
      paint();
    };
    ws.onerror=()=>failure("连接中断，请检查本机服务。");
    ws.onclose=()=>{if(state.job===token&&state.busy)failure("连接已关闭，分析未完成。");};
  }catch(err){
    const msg=err.name==="NotAllowedError"?"摄像头未获授权。可在浏览器设置中允许访问。":err.name==="NotFoundError"?"没有检测到摄像头。":err.message;
    failure(msg||"请检查输入和本机服务。");
  }
}
function chooseFile(selected){
  if(!selected||state.busy)return;
  const isVid=selected.type.startsWith("video/")||/\.(mp4|mov|avi|webm|mkv)$/i.test(selected.name);
  if(!isVid&&!/\.(jpe?g|png|webp|bmp)$/i.test(selected.name)){notify("请选择支持的图片或视频文件。");return;}
  const limit=isVid?80:20;
  if(!selected.size||selected.size>limit*1024*1024){notify("文件为空或超过 "+limit+" MB。");return;}
  switchMode(isVid?"video":"image",true);state.file=selected;state.sample=null;analyze();
}
async function showDemo(){
  switchMode("image",true);const token=state.job;
  state.example=true;state.sample="desk";state.busy=true;state.progress="正在读取示例结果";startAt=performance.now();paint();
  try{
    const report=await api("/api/demo");
    if(state.job!==token)return;
    state.report=report;state.busy=false;state.ready=true;
    updatePicture("/samples/desk-view.jpg");paint();
  }catch{
    if(state.job!==token)return;
    state.busy=false;state.example=false;paint();
    notify("还没有示例报告，点击重新分析即可生成。");
  }
}
function useSample(key){
  const data=samples.find(a=>a[0]===key);
  if(!data)return;
  switchMode(data[3],true);state.sample=key;analyze();
}
