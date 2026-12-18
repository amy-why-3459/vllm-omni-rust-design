// Run from a checkout with markdown-it, mermaid and Playwright installed.
const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const md = require('markdown-it')({html: true});
const read = name => fs.readFileSync(path.resolve(__dirname, name), 'utf8');
const source = read('../design.md');
const mermaidPath = path.join(path.dirname(require.resolve('mermaid')), 'mermaid.min.js');
const template = read('template.html');
const number = n => String(n).padStart(2, '0');
const esc = md.utils.escapeHtml;
const alias = {background:'summary',workloads:'workloads-1',upstream:'architecture-4',risks:'release-3'};
const views = [['fig-12','Omni 全景'],['fig-30','上游 vLLM'],['fig-37','跨语言交互'],['fig-39','前端架构'],['fig-36','后端架构'],['fig-15','共享内存'],['fig-34','全双工回放'],['fig-35','视频两跳回放'],['fig-21','全双工路径']];
const quick = '<div class="quickstart"><a href="#overall">查看架构全景 →</a><a href="#python-pain">Python 痛点</a><a href="#why-rust">为什么选 Rust</a><a href="#fig-34">全双工回放</a><a href="#fig-35">视频两跳回放</a><a href="#measurements">CPU 实测</a></div>';
const atlas = '<section id="overall" aria-label="架构全景"><div class="atlas" role="group" aria-label="架构图切换"><strong>架构全景</strong>' +
  views.map(([id,label],i)=>'<button type="button" data-view="'+id+'" aria-pressed="'+(i===0)+'">'+label+'</button>').join('')+'</div>';

async function render(){
  const browser=await chromium.launch({headless:true,args:['--disable-gpu'],
    ...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
  const diagrams=[];
  try{
    const page=await browser.newPage({viewport:{width:1900,height:1400}});
    await page.addScriptTag({path:mermaidPath});
    await page.evaluate(()=>mermaid.initialize({
      startOnLoad:false,securityLevel:'strict',theme:'base',deterministicIds:true,
      deterministicIDSeed:'omni-rust',fontFamily:'"Noto Sans CJK SC","Microsoft YaHei",sans-serif',
      themeVariables:{fontSize:'16px',primaryColor:'#e8f1fd',primaryTextColor:'#132f4b',
        primaryBorderColor:'#537da7',lineColor:'#58728b',secondaryColor:'#fff0d9',
        tertiaryColor:'#f5f8fb',clusterBkg:'#f5f9fd',clusterBorder:'#cad9e4',edgeLabelBackground:'#fff',
        pie1:'#206586',pie2:'#168772',pie3:'#c7882f',pie4:'#7460a2',pie5:'#c95253',
        pieSectionTextColor:'#fff',actorBkg:'#e8f1fd',actorBorder:'#537da7',actorTextColor:'#173754',
        noteBkgColor:'#fff1d9',noteBorderColor:'#bc903d',noteTextColor:'#493a1b',
        xyChart:{backgroundColor:'#ffffff',plotColorPalette:'#237c87,#d18642,#687fb3',titleColor:'#173754'}},
      flowchart:{useMaxWidth:false,subGraphTitleMargin:{top:8,bottom:13},htmlLabels:true,curve:'basis',nodeSpacing:30,rankSpacing:38,padding:12,wrappingWidth:290},
      sequence:{useMaxWidth:false,wrap:false,width:175,actorMargin:65,messageMargin:26,diagramMarginY:14},
      pie:{useMaxWidth:false},xyChart:{useMaxWidth:false,width:760,height:330}
    }));
    const raw = Array.from(source.matchAll(/^\x60{3}mermaid\n([\s\S]*?)\n\x60{3}/gm), match=>match[1]);
    for(let i=0;i<raw.length;i++){
      const svg = await page.evaluate(async({src,id})=>{
        const result = (await mermaid.render(id,src)).svg;
        const data = /^\s*bar \[([^\]]+)\]/m.exec(src);
        if(!data) return result;
        const doc = new DOMParser().parseFromString(result,'image/svg+xml');
        const values = data[1].split(',').map(v=>v.trim());
        const bars = doc.querySelectorAll('.bar-plot-0 rect');
        if(bars.length!==values.length)throw new Error('Expected a single series in '+id);
        bars.forEach((bar,j)=>{
          if(src.includes('24k NumPy') && j%2)bar.setAttribute('fill','#136f60');
          if(src.includes('A · C64(撞墙)'))bar.setAttribute('fill',['#c15a3b','#26818c','#136f60','#26818c','#136f60'][j]);
          if(src.includes('A · 现状两跳') && values.length===4)bar.setAttribute('fill',['#55758d','#687fb3','#26818c','#136f60'][j]);
          if(src.includes('400 MiB 离线载荷'))bar.setAttribute('fill',['#55758d','#26818c','#136f60'][j]);
          const label=doc.createElementNS('http://www.w3.org/2000/svg','text');
          const height=Number(bar.getAttribute('height'));
          label.setAttribute('x',Number(bar.getAttribute('x'))+Number(bar.getAttribute('width'))/2);
          label.setAttribute('y',Number(bar.getAttribute('y'))+(height>=35?22:-7));
          label.setAttribute('fill',height>=35?'#fff':'#173754');
          label.setAttribute('text-anchor','middle');
          label.setAttribute('font-size','15');
          label.setAttribute('font-weight','600');
          label.textContent=values[j];
          bar.parentNode.append(label);
        });
        return new XMLSerializer().serializeToString(doc);
      },{src:raw[i],id:'chart'+(i+1)});
      diagrams.push(svg);
    }
  }finally{await browser.close()}
  return diagrams;
}

function build(diagrams){
  const chapterLinks=[], figureLinks=[];
  let body = source.replace(/^\*\*阅读入口\*\*.+$/m,'').replace(/<a id="overall"><\/a>\n\n/,'');
  body = body.replace(/^<a id="([^"]+)"><\/a>\n\n(#{2,4}) (.+)$/gm,(_,id,h,title)=>{
    const parts=title.match(/^(\d+(?:\.\d+)*|附录)\.?\s+(.+)/);
    if(h.length===2 || ['motivation','python-pain','why-rust','benefits','paths','measurements','shm-results','offline-results','principles','upstream-model','architecture-1','cross-lang','services','services-5','transport'].includes(id)){
      const sign=h.length===2 ? (parts[1]==='附录'?'附':number(parts[1])) : (h.length===4?'·':parts[1]);
      const short={architecture:'总体目标架构',decision:'模块决策矩阵与评测口径',modules:'核心模块详细设计',
        release:'构建、打包与多平台 CI/CD',upstream:'与上游双轨 Rust 协同','python-pain':'Python 运行时痛点',measurements:'实测 · 全双工语音与音频',
        'shm-results':'实测 · 实时世界模型两跳','offline-results':'实测 · 离线 Diffusion',paths:'三类场景与实测证据','architecture-1':'Omni 终极目标全景',
        'cross-lang':'全局对比：3 进程与 3 边界',services:'前端重构：音频与编排','services-5':'后端重构：调度与编码',transport:'传输重构：SHM 与协议'}[id]||parts[2];
      chapterLinks.push('<a'+(h.length>2?' class="sub"':'')+' href="#'+id+'"><span>'+sign+'</span><em>'+md.renderInline(short)+'</em></a>');
    }
    const extra=alias[id]?'<div class="alias" id="'+alias[id]+'"></div>\n\n':'';
    return extra+'<h'+h.length+' id="'+id+'">'+md.renderInline(title)+'</h'+h.length+'>';
  });
  const captions=[];
  body=body.replace(/^<a id="(fig-\d+)"><\/a>\n\n\*\*图 (\d+)　(.+?)\*\*(.*)$/gm,(_,id,n,title,desc)=>{
    captions.push({id,n:+n,title,desc:desc.replace(/^（|）$/g,'')});return '';
  });
  assert.equal(captions.length,diagrams.length);
  let index=0;
  const baseFence=md.renderer.rules.fence;
  md.renderer.rules.fence=(tokens,i,options,env,self)=>{
    if(tokens[i].info.trim()!=='mermaid') return baseFence(tokens,i,options,env,self);
    const {id,n,title,desc}=captions[index];
    const customSvg = {'fig-12':'overall.svg','fig-30':'upstream.svg','fig-34':'replay_duplex.svg','fig-35':'replay_video.svg','fig-36':'backend.svg','fig-37':'cross_lang.svg','fig-39':'frontend.svg','fig-15':'transport.svg','fig-24':'build_tracks.svg','fig-25':'canary_rollback.svg','fig-26':'roadmap.svg','fig-27':'world_measure.svg','fig-14':'upstream_fallback.svg'}[id];
    const svg = customSvg ? read(customSvg) : diagrams[index];
    assert.equal(n,++index);
    const [, ,width,height]=svg.match(/viewBox="([-.\d]+ [-.\d]+) ([.\d]+) ([.\d]+)"/);
    const label=esc('图 '+n+'　'+title.replaceAll('\x60',''));
    figureLinks.push('<a href="#'+id+'"><span>'+number(n)+'</span><em>'+md.renderInline(title)+'</em></a>');
    const fig='<figure id="'+id+'"><figcaption><b>图 '+number(n)+'</b><span>'+md.renderInline(title)+'</span><button type="button" data-open="'+n+'" aria-label="放大'+label+'">放大 ↗</button></figcaption>'+
    (desc?'<p class="expl">'+md.renderInline(desc)+'</p>':'')+
    '<button type="button" class="plot" data-open="'+n+'" aria-label="查看'+label+'"><img alt="'+label+'" src="data:image/svg+xml;base64,'+Buffer.from(svg).toString('base64')+'" width="'+Math.ceil(+width)+'" height="'+Math.ceil(+height)+'"></button></figure>';
    return id==='fig-12'?atlas+fig+'<div id="otherView" aria-live="polite" hidden></div></section>':fig;
  };
  const article=md.render(body).replaceAll('<table>','<div class="tablebox" tabindex="0"><table>').replaceAll('</table>','</table></div>').replace('</p>', '</p>'+quick);
  assert.equal(index, diagrams.length);
  const toc='<nav id="sec" aria-label="章节目录">'+chapterLinks.join('')+'</nav><nav id="fig" hidden aria-label="图表目录">'+figureLinks.join('')+'</nav>';
  const values={CONTENT:article,TOC:toc,DOWNLOAD:Buffer.from(source).toString('base64'),N:index};
  const html=template.replace(/@@([A-Z]+)@@/g,(_,key)=>values[key]);
  const ids=Array.from(html.matchAll(/ id="([^"]+)"/g),m=>m[1]);
  assert.equal(new Set(ids).size,ids.length);
  for(const [,id] of html.split('<script>')[0].matchAll(/href="#([^"]+)"/g))assert(ids.includes(id),id);
  fs.writeFileSync(path.resolve(__dirname,'../index.html'),html);
  console.log(index+' charts, '+(html.match(/<table>/g)||[]).length+' tables, '+ids.length+' anchor IDs.');
}
render().then(build).catch(e=>{console.error(e);process.exitCode=1});
