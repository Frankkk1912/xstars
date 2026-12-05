<meta name="claude:viewport-fit-sides" content="cover">
<title>XSTARS v1.5 出图预览</title>
<style>
/* Layout: the proposed Theme tab on the left, the real figure on the right; before/after pairs below */
:root{--bg:#eef1f4;--panel:#fff;--fg:#1b2530;--mut:#5b6875;--line:#d3dae1;--acc:#2f5f9c;--accsoft:#e3ecf7;--paper:#fff;
 --ui:"PingFang SC","Microsoft YaHei","Noto Sans SC",system-ui,sans-serif;--num:"SF Mono",Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#151b21;--panel:#1e262e;--fg:#e6ebf0;--mut:#9aa7b4;--line:#36424d;--acc:#8db6ea;--accsoft:#24364b;--paper:#fff;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#151b21;--panel:#1e262e;--fg:#e6ebf0;--mut:#9aa7b4;--line:#36424d;--acc:#8db6ea;--accsoft:#24364b;--paper:#fff;color-scheme:dark}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font:15px/1.6 var(--ui);padding-block:28px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
main{max-width:1120px;margin:0 auto;display:grid;gap:36px}
h1{font-size:26px;line-height:1.3;margin:0 0 6px;text-wrap:balance}h2{font-size:19px;margin:0 0 4px}p{margin:0;max-width:60em;color:var(--mut)}
.tool{display:grid;grid-template-columns:300px minmax(0,1fr);background:var(--panel);border:1px solid var(--line);border-radius:6px;overflow:hidden}
.ctl{padding:20px;display:grid;gap:18px;align-content:start;border-right:1px solid var(--line)}
fieldset{border:0;margin:0;padding:0;min-width:0}legend{padding:0;font-weight:600;font-size:13px;color:var(--mut);margin-bottom:6px}
.seg{display:flex;flex-wrap:wrap;gap:6px}.col{display:grid;gap:4px}
label.o{display:flex;align-items:center;gap:8px;border:1px solid var(--line);border-radius:4px;padding:5px 10px;cursor:pointer;font-size:14px}
label.o:has(:checked){border-color:var(--acc);background:var(--accsoft)}label.o:has(:focus-visible){outline:2px solid var(--acc);outline-offset:2px}
label.o input{accent-color:var(--acc);margin:0}fieldset:disabled label{opacity:.45;cursor:not-allowed}
.sw{margin-left:auto;display:flex}.sw i{width:16px;height:16px;box-shadow:inset 0 0 0 1px rgb(0 0 0/.14)}
.note{font-size:13px;color:var(--mut)}
.view{display:grid;grid-template-rows:1fr auto;min-width:0}
.paper{background:var(--paper);display:grid;place-items:center;padding:24px;min-height:520px;overflow:auto}
.cap{border-top:1px solid var(--line);padding:10px 20px;display:flex;flex-wrap:wrap;gap:4px 22px;font-size:13px;color:var(--mut);align-items:center}.cap b{font:500 13px var(--num);color:var(--fg)}.cap label{margin-left:auto;cursor:pointer}
.pairs{display:grid;gap:16px;margin-top:14px}
.pair{display:grid;grid-template-columns:1fr 1fr;background:var(--paper);border:1px solid var(--line);border-radius:6px;overflow:hidden}
figure{margin:0;padding:16px;display:grid;gap:8px;grid-template-rows:auto 1fr;min-width:0}figure+figure{border-left:1px solid #d3dae1}
figcaption{font-size:13px;color:#5b6875}figure img{place-self:center;height:auto}
@media(max-width:760px){.tool,.pair{grid-template-columns:minmax(0,1fr)}.ctl{border-right:0;border-bottom:1px solid var(--line)}figure+figure{border-left:0;border-top:1px solid #d3dae1}.paper{min-height:340px;padding:16px}.cap label{margin-left:0}}
</style>
<main>
<header><h1>XSTARS v1.5 出图预览</h1><p>左边是建议的三项主题设置，右边的图由 matplotlib 按所选设置画好。数据是模拟的，只用来看画法。</p></header>
<section class="tool" aria-label="主题设置预览">
<form class="ctl" id="f">
<fieldset><legend>图型</legend><div class="seg" id="chart"></div></fieldset>
<fieldset id="styleset"><legend>风格</legend><div class="seg" id="style"></div><div class="note" id="stylenote" hidden>折线图和剂量曲线没有填充，不受风格影响。</div></fieldset>
<fieldset><legend>尺寸</legend><div class="seg" id="size"></div></fieldset>
<fieldset><legend>配色</legend><div class="col" id="pal"></div></fieldset>
<label class="o"><input type="checkbox" id="frame">显示边框</label>
</form>
<div class="view"><div class="paper"><img id="img" alt="当前设置的示例图" src="__DEF__" width="__DW__" height="__DH__"></div>
<div class="cap"><span>图宽 × 高 <b id="dim"></b></span><span>轴标题 <b id="pt"></b></span><label><input type="checkbox" id="zoom"> 放大到同样宽度</label></div></div>
</section>
<section><h2>默认出图：v1.4 和建议的对比</h2><p>左边是 v1.4 默认，右边是建议的默认（浅色填充、标准尺寸、XSTARS 配色），按实际比例显示。括号数量不能直接比：v1.4 画全部两两比较，右边只画与对照组的比较。两边的模拟数据相同，剂量曲线除外。</p><div class="pairs">__PAIRS__</div></section>
<section><h2>容易出问题的情况</h2><p>只有 2 个组、长组名、中文和 8 个组。左边同样是 v1.4 的现状。</p><div class="pairs">__REAL__</div></section>
</main>
<script src="img-bar.js"></script><script src="img-violin.js"></script><script src="img-box.js"></script><script src="img-line.js"></script><script src="img-dose.js"></script>
<script>
const O={chart:[["bar","柱状"],["violin","小提琴"],["box","箱形（新增）"],["line","折线"],["dose","剂量曲线"]],style:[["tint","浅色填充"],["open","空心"],["solid","实心"]],size:[["paper","论文小图"],["standard","标准"],["slides","幻灯片"]],pal:[["xstars","XSTARS（对照灰）"],["cvd","色盲友好"],["gray","灰度"],["npg","NPG 风格"],["lancet","Lancet 风格"],["nejm","NEJM 风格"]]};
const P=__PALS__,K={paper:.7,standard:1,slides:1.6},D={chart:"bar",style:"tint",size:"standard",pal:"xstars"},$=i=>document.getElementById(i);
for(const g in O)for(const [v,t] of O[g]){const l=document.createElement("label");l.className="o";l.innerHTML=`<input type="radio" name="${g}" id="${g}-${v}" value="${v}" ${D[g]===v?"checked":""}>${t}`+(g==="pal"?`<span class="sw">${P[v].slice(0,5).map(c=>`<i style="background:${c}"></i>`).join("")}</span>`:"");$(g).append(l)}
function show(){const q=n=>document.querySelector(`input[name=${n}]:checked`).value,c=q("chart"),plain=c==="line"||c==="dose",set=window.IMG&&IMG[c];
$("styleset").disabled=plain;$("stylenote").hidden=!plain;if(!set)return;
const st=plain?"any":(document.querySelector("input[name=style]:checked")||{}).value,r=set[[st,q("size"),q("pal"),$("frame").checked?1:0].join("-")],k=K[q("size")],w=$("zoom").checked?480:r[0],i=$("img");
i.src=r[2];i.width=w;i.height=Math.round(r[1]*w/r[0]);i.style.height="auto";$("dim").textContent=Math.round(r[0]/96*25.4)+" × "+Math.round(r[1]/96*25.4)+" mm";$("pt").textContent=(10*k)+" pt"}
$("f").addEventListener("change",show);$("zoom").addEventListener("change",show);$("f").addEventListener("submit",e=>e.preventDefault());show();
</script>
