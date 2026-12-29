// FaultLab V2.0 browser-only public demo. No network, imports, storage or external data.
// Original algorithms adapted into JavaScript for deterministic teaching examples.
export const CASES={ 'bearing-normal':['bearing','正常轴承',0], 'bearing-inner':['bearing','轴承内圈冲击',1], 'bearing-outer':['bearing','轴承外圈冲击',2], 'diesel-normal':['diesel','柴油机正常过程',0], 'diesel-blockage':['diesel','柴油机进气阻力升高',1] };
const LABELS={bearing:['正常','内圈冲击','外圈冲击'],diesel:['正常过程','进气阻力升高']};
const NOTES=[
 ['N1','振动时域特征','轴承 bearing 振动幅值、RMS、峰值因子、峭度用于量化冲击。高峭度可能由瞬态、噪声或其他异常造成，不能单独确定故障位置。'],
 ['N2','轴承包络谱','包络 envelope Hilbert 解调可观察重复冲击。内圈 BPFI、外圈 BPFO 特征频率要根据转速和轴承几何计算，结合谐波、边带及工况核对。模拟频率不是实际轴承特征频率。'],
 ['N3','柴油机进气系统','柴油机 diesel engine 空气滤清器或进气通路阻力升高时，可关注压差、增压压力、负载和排温等多变量变化。应先排除工况改变和传感器漂移。压差升高不足以独立确认堵塞。'],
 ['N4','模型训练与验证','随机森林 random forest 从标注特征学习分类。训练集与测试集应按独立记录或工况划分，避免把同一连续记录的相邻窗口分到两组。准确率、宏平均 F1 与混淆矩阵用于评价。'],
 ['N5','文献检索与引用','TF-IDF 计算查询与文本的词项相似度，检索分数不是事实置信度。RAG 把命中原文交给生成模型；需检查原文、实验对象和适用条件。此公开版只检索原创知识卡，不使用私人论文或在线生成。'],
 ['N6','Agent 工具决策','研究 Agent 先提出任务范围，根据中间证据选择信号分析、模型诊断和知识检索，并记录执行顺序。工具成功不等于诊断正确，证据不足时应标注局限，保留可复核结果。'],
];
export const HISTORY={bearing:{records:12,mean_accuracy:1,macro_f1:1,folds:4},diesel:{records:15,recall:45067/(45067+17810),false_positive:12069/(12069+14522),points:89468},note:'原版 V2.0 历史公开数据实验摘要，不是当前浏览器模拟实验的实时结果。'};

function random(seed){let s=seed>>>0;return()=>{s=(s+0x6D2B79F5)>>>0;let t=Math.imul(s^(s>>>15),1|s);t=(t+Math.imul(t^(t>>>7),61|t))^t;return ((t^(t>>>14))>>>0)/4294967296}}
const range=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
const mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
const std=x=>{const m=mean(x);return Math.sqrt(mean(x.map(v=>(v-m)**2)))};
const uniform=(r,a,b)=>a+(b-a)*r();
function normal(r){return Math.sqrt(-2*Math.log(Math.max(r(),1e-12)))*Math.cos(2*Math.PI*r())}

export function generate(device,label,seed){
 const r=random(seed);
 if(device==='bearing'){
  const fs=2048,n=4096,amp=.14+uniform(r,-.035,.035),freq=uniform(r,27,33),phase=uniform(r,0,Math.PI*2);
  const x=range(n,i=>amp*Math.sin(2*Math.PI*freq*i/fs+phase)+.075*normal(r));
  if(label){const impact=label===1?uniform(r,113,127):uniform(r,76,84),decay=uniform(r,4,7),res=uniform(r,520,630),ring=range(35,i=>Math.exp(-i/decay)*Math.sin(2*Math.PI*res*i/fs));
   for(let t=uniform(r,0,1/impact);t<(n-1)/fs;t+=1/impact){const j=Math.floor(t*fs),a=uniform(r,.28,.52)*(label===1?1+.28*Math.sin(2*Math.PI*30*t):1);for(let k=0;k<ring.length&&j+k<n;k++)x[j+k]+=a*ring[k]}
  }
  return {fs,x};
 }
 if(device!=='diesel')throw Error('未知设备');
 const fs=20,n=1024,base=uniform(r,110,130),step=label?uniform(r,20,35):0,slope=label?uniform(r,25,40):0;
 return {fs,x:range(n,i=>base+2*Math.sin(2*Math.PI*.1*i/fs)+3.5*normal(r)+step+slope*Math.max(0,Math.min(1,(i/fs-12)/20)))};
}

// Iterative radix-2 complex FFT, and normalized inverse FFT.
export function fft(input,imag=null,inverse=false){
 const n=input.length;if(n<2||(n&(n-1)))throw Error('FFT 需要 2 的幂次采样点');
 const re=Float64Array.from(input),im=imag?Float64Array.from(imag):new Float64Array(n);
 for(let i=1,j=0;i<n;i++){let bit=n>>1;while(j&bit){j^=bit;bit>>=1}j^=bit;if(i<j){[re[i],re[j]]=[re[j],re[i]];[im[i],im[j]]=[im[j],im[i]]}}
 for(let len=2;len<=n;len*=2){const angle=(inverse?2:-2)*Math.PI/len,dr=Math.cos(angle),di=Math.sin(angle);for(let i=0;i<n;i+=len){let wr=1,wi=0;for(let j=0;j<len/2;j++){const k=i+j,v=k+len/2,tr=wr*re[v]-wi*im[v],ti=wr*im[v]+wi*re[v];re[v]=re[k]-tr;im[v]=im[k]-ti;re[k]+=tr;im[k]+=ti;const next=wr*dr-wi*di;wi=wr*di+wi*dr;wr=next}}}
 if(inverse){for(let i=0;i<n;i++){re[i]/=n;im[i]/=n}}
 return {re,im};
}
export function spectrum(x,fs){const n=x.length,m=mean(x),w=range(n,i=>.5-.5*Math.cos(2*Math.PI*i/n)),sum=w.reduce((a,b)=>a+b,0),a=fft(x.map((v,i)=>(v-m)*w[i]));const y=range(n/2+1,i=>Math.hypot(a.re[i],a.im[i])*2/sum*(i===0||i===n/2?.5:1));const f=range(y.length,i=>i*fs/n);const peaks=range(y.length,i=>i).filter(i=>i>0&&y[i]>y[i-1]&&(i===y.length-1||y[i]>y[i+1])).sort((a,b)=>y[b]-y[a]).slice(0,6).map(i=>[f[i],y[i]]);return {x:f,y,peaks}}
function envelope(x){const m=mean(x),a=fft(x.map(v=>v-m)),n=x.length;for(let i=1;i<n;i++){const w=i<n/2?2:i===n/2?1:0;a.re[i]*=w;a.im[i]*=w}const z=fft(a.re,a.im,true);return range(n,i=>Math.hypot(z.re[i],z.im[i]))}
function metrics(x){const m=mean(x),s=std(x),peak=Math.max(...x.map(v=>Math.abs(v-m)));return [['均值',m],['RMS',Math.sqrt(mean(x.map(v=>v*v)))],['标准差',s],['去均值峰值',peak],['峰值因子',s>1e-12?peak/s:null],['峭度（Pearson）',s>1e-12?mean(x.map(v=>((v-m)/s)**4)):null],['峰峰值',Math.max(...x)-Math.min(...x)]]}
const signalCache=new Map(),modelCache=new Map(),fitCache=new Map();
function record(caseId){const [dev,name,label]=CASES[caseId];return {dev,name,label,...generate(dev,label,40000+Object.keys(CASES).indexOf(caseId))}}
function signalTool(caseId){if(signalCache.has(caseId))return signalCache.get(caseId);const {dev,name,fs,x}=record(caseId);const result={case:name,fs,points:x.length,unit:dev==='bearing'?'g（模拟）':'Pa（模拟）',stats:metrics(x),wave:{x:range(x.length,i=>i/fs),y:x},fft:spectrum(x,fs),envelope:dev==='bearing'?spectrum(envelope(x),fs):null,resolution:fs/x.length};signalCache.set(caseId,result);return result}

// Bearing features mirror the original 2048-point RMS, peak, kurtosis and 8 normalized spectral bands.
function feature(dev,x){
 if(dev==='diesel'){const q=x.length/4;return [mean(x),std(x),Math.max(...x)-Math.min(...x),mean(x.slice(-q))-mean(x.slice(0,q)),[...x].sort((a,b)=>a-b)[x.length>>1]]}
 const N=2048,rows=[];for(let start=0;start+N<=x.length;start+=N){const raw=x.slice(start,start+N),m=mean(raw),a=raw.map(v=>v-m),rms=Math.sqrt(mean(a.map(v=>v*v))),peak=Math.max(...a.map(Math.abs)),k=mean(a.map(v=>(v/rms)**4))-3;
  const z=fft(a.map((v,i)=>v*(.5-.5*Math.cos(2*Math.PI*i/(N-1))))),bands=range(8,j=>{let s=0;for(let i=j*128;i<(j+1)*128;i++)s+=z.re[i]**2+z.im[i]**2;return s}),total=bands.reduce((s,v)=>s+v,0)||1;rows.push([rms,peak,peak/rms,k,...bands.map(v=>v/total)])}
 return range(rows[0].length,j=>mean(rows.map(r=>r[j])));
}

// Small CART random forest: independently bootstrapped records, random feature subsets,
// weighted node impurity, depth and leaf-size limits. All fitting happens in the visitor's worker.
function counts(rows,k){const c=range(k,()=>0);for(const r of rows)c[r.y]++;return c}
function gini(c,n){return n?1-c.reduce((s,v)=>s+(v/n)**2,0):0}
function tree(rows,r,k,depth=0){const n=rows.length,c=counts(rows,k),base=gini(c,n);if(depth>=7||n<4||base<1e-12)return {p:c.map(v=>v/n)};
 const cols=range(rows[0].x.length,i=>i);for(let i=cols.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[cols[i],cols[j]]=[cols[j],cols[i]]}
 let best=null;for(const col of cols.slice(0,Math.max(1,Math.ceil(Math.sqrt(cols.length))))){const sorted=[...rows].sort((a,b)=>a.x[col]-b.x[col]),lc=range(k,()=>0),rc=[...c];for(let i=0;i<n-1;i++){lc[sorted[i].y]++;rc[sorted[i].y]--;if(i<1||n-i-1<2||sorted[i].x[col]===sorted[i+1].x[col])continue;const w=(i+1)/n,loss=w*gini(lc,i+1)+(1-w)*gini(rc,n-i-1);if(loss<base-1e-10&&(!best||loss<best.loss)){best={col,threshold:(sorted[i].x[col]+sorted[i+1].x[col])/2,loss}}}}
 if(!best)return {p:c.map(v=>v/n)};const left=rows.filter(v=>v.x[best.col]<=best.threshold),right=rows.filter(v=>v.x[best.col]>best.threshold);return {col:best.col,t:best.threshold,l:tree(left,r,k,depth+1),r:tree(right,r,k,depth+1)};
}
function predictTree(t,x){while(!t.p)t=x[t.col]<=t.t?t.l:t.r;return t.p}
function argmax(x){return x.indexOf(Math.max(...x))}
function probabilities(trees,x,k){let p=range(k,()=>0);for(const t of trees)predictTree(t,x).forEach((v,i)=>p[i]+=v/trees.length);return p}
function fit(dev){if(fitCache.has(dev))return fitCache.get(dev);const labels=LABELS[dev],k=labels.length;const group=(seed,num)=>labels.flatMap((_,y)=>range(num,i=>({y,x:feature(dev,generate(dev,y,seed+y*100+i).x)})));const tr=group(1000,20),te=group(9000,8),r=random(42);const trees=range(48,()=>tree(range(tr.length,()=>tr[Math.floor(r()*tr.length)]),r,k));const matrix=range(k,()=>range(k,()=>0));for(const v of te)matrix[v.y][argmax(probabilities(trees,v.x,k))]++;const accuracy=range(k,i=>matrix[i][i]).reduce((s,v)=>s+v,0)/te.length,macro_f1=mean(range(k,i=>{const tp=matrix[i][i],den=matrix[i].reduce((s,v)=>s+v,0)+matrix.reduce((s,row)=>s+row[i],0);return den?2*tp/den:0}));const result={trees,evaluation:{train_count:tr.length,test_count:te.length,labels,matrix,accuracy,macro_f1,method:'浏览器 CART 随机森林 · 48 棵树 · 独立模拟记录划分'}};fitCache.set(dev,result);return result}
function modelTool(caseId){if(modelCache.has(caseId))return modelCache.get(caseId);const {dev,name,label,x}=record(caseId),{trees,evaluation}=fit(dev),labels=LABELS[dev],prob=probabilities(trees,feature(dev,x),labels.length);const out={case:name,prediction:labels[argmax(prob)],simulated_label:labels[label],scores:labels.map((label,i)=>({label,vote:prob[i]})),evaluation};modelCache.set(caseId,out);return out}

function tokenize(s){let v=[];for(const w of s.toLowerCase().match(/[a-z0-9]{2,}|[\u4e00-\u9fff]+/g)||[]){if(/^[a-z0-9]/.test(w))v.push(w);else for(let i=0;i<w.length-1;i++)v.push(w.slice(i,i+2))}return v}
function bag(s){const b=new Map();for(const t of tokenize(s))b.set(t,(b.get(t)||0)+1);return b}
const bags=NOTES.map(x=>bag(x[1]+' '+x[2])),idf=new Map();for(const b of bags)for(const t of b.keys())idf.set(t,(idf.get(t)||0)+1);for(const [k,v]of idf)idf.set(k,Math.log((1+bags.length)/(1+v))+1);
function vector(b){const o=new Map();let n=0;for(const [t,count]of b){if(!idf.has(t))continue;const v=(1+Math.log(count))*idf.get(t);o.set(t,v);n+=v*v}n=Math.sqrt(n)||1;for(const [k,v]of o)o.set(k,v/n);return o}
const vecs=bags.map(vector);
function search(q){const v=vector(bag(q));return vecs.map((m,i)=>{let score=0;for(const [k,w]of v)score+=w*(m.get(k)||0);return {id:NOTES[i][0],title:NOTES[i][1],text:NOTES[i][2],score:Math.min(1,score)}}).filter(v=>v.score>.015).sort((a,b)=>b.score-a.score).slice(0,3)}
function canonical(v){if(Array.isArray(v))return '['+v.map(canonical).join(',')+']';if(v&&typeof v==='object')return '{'+Object.keys(v).sort().map(k=>JSON.stringify(k)+':'+canonical(v[k])).join(',')+'}';return JSON.stringify(v)}
export async function digest(v){const bytes=new TextEncoder().encode(canonical(v));const hash=await crypto.subtle.digest('SHA-256',bytes);return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')}

export async function runTask(caseId,scope='all',question=''){
 if(!Object.hasOwn(CASES,caseId)||!['all','signal','model','retrieval'].includes(scope)||typeof question!=='string'||question.length>120)throw Error('任务参数无效。');
 const [dev,name]=CASES[caseId];question=question.trim()||(dev==='bearing'?'轴承 内圈 外圈 振动 包络谱':'柴油机 进气 压差 多变量');
 const result={case:caseId,case_name:name,scope,question,source:'浏览器端模拟记录 · 实时工具计算',steps:[]};
 async function call(kind,reason,fn){const start=performance.now(),value=fn();const ms=performance.now()-start;result[kind]=value;result.steps.push({tool:kind,reason,sha256:await digest(value),ms:Math.round(ms*100)/100})}
 if(scope==='all'||scope==='signal')await call('signal','首先获得时域、频域与统计特征。',()=>signalTool(caseId));
 if(scope==='all'||scope==='model')await call('model',scope==='all'?'结合独立模拟训练记录的随机森林，补充分类证据。':'执行轻量模型诊断与验证。',()=>modelTool(caseId));
 if(scope==='all'||scope==='retrieval'){const q=question+(scope==='all'?' '+(dev==='bearing'?'轴承 包络谱 振动':'柴油机 进气 压差')+' '+result.model.prediction:'');await call('retrieval',scope==='all'?'依据前序模型结果和研究问题检索知识卡。':'按问题计算 TF-IDF 相似度。',()=>search(q))}
 result.boundary='公开体验：同步模拟记录、浏览器端随机森林、原创知识卡和本地策略编排。不是实际设备诊断或 DeepSeek 在线 Agent。原版实验摘要单独展示；投票比例非校准置信度。访客数据不上传、不保存。';return result;
}

// Dedicated Web Worker interface, deliberately no fetch or remote access.
if(typeof self!=='undefined'&&typeof self.postMessage==='function'&&typeof document==='undefined')self.onmessage=async({data})=>{try{if(data.type!=='run')throw Error('未知请求');const result=await runTask(data.caseId,data.scope,data.question);self.postMessage({ok:true,result})}catch(e){self.postMessage({ok:false,error:String(e.message||e)})}};
