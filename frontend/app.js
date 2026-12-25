/* No remote assets or analytics. File mode only reads the bundled evidence. */
(() => {
  'use strict';
  const data = window.QC_DATA,
    R = data.runs,
    $ = id => document.getElementById(id);
  const names = {
    conflict: '模态冲突',
    normal: '三项均正常',
    oversize: '孔径超差',
    border: '公差边界',
    reject: '外观拒收',
    missing: '缺少录音'
  };
  const pages = {
    desk: '联合检测',
    metrics: '模型实测',
    kb: '质量知识库',
    ledger: '复核台账',
    import: '接入检测'
  };
  const labels = {
    OK: '合格',
    NG: '不合格',
    REVIEW: '待复核',
    normal: '正常',
    abnormal: '异常'
  };
  const modalities = {
    visual: '叶轮外观',
    measurement: '关键尺寸',
    audio: '运行声音'
  };
  const nodeTitles = {
    register: '登记',
    appearance: '外观',
    metrology: '测量',
    acoustic: '声音',
    decision: '融合',
    vision_language: '视觉解读',
    references: '检索',
    review_gate: '复核判断',
    report: '报告'
  };
  const pictures = {
    original: '铸件原图',
    overlay: '结果叠加图',
    attention: 'Grad-CAM 关注图',
    heatmap: '异常热图',
    waveform: '时域波形',
    stft: '短时傅里叶频谱',
    mel: 'Mel 频谱',
    mfcc: '梅尔频率倒谱系数'
  };
  const actions = {
    HOLD: '暂缓判定',
    RETEST: '安排复测',
    REJECT: '确认拒收',
    CONFIRM_OK: '确认合格建议'
  };
  const icons = {
    desk: 'M3 4h18v12H3zM7 20h10m-5-4v4M6 10h3l2-3 3 6 2-3h2',
    metrics: 'M3 3v18h18M7 16v-5m6 5V6m6 10V9',
    kb: 'M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14',
    ledger: 'M8 5H5v16h14V5h-3M9 3h6v4H9zM8 14l3 3 5-6',
    import: 'M12 16V3m-5 5 5-5 5 5M4 14v6h16v-6',
    visual: 'M3 9V4h5m8 0h5v5m0 6v5h-5M8 20H3v-5M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0',
    measurement: 'M3 5h18v14H3zM7 5v6m5-6v4m5-4v6',
    audio: 'M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4',
    export: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
    file: 'M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h6',
    arrow: 'M4 12h15m-6-6 6 6-6 6',
    close: 'M5 5l14 14M5 19 19 5',
    run: 'M6 4v16l14-8z',
    search: 'M4 10a6 6 0 1 0 12 0 6 6 0 1 0-12 0m10 5 6 6'
  };
  const icon = k => `<svg class="ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${icons[k]||''}"/></svg>`;
  const esc = v => String(v ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
  } [ch]));
  const tag = (v, s) => `<span class="status ${esc(v)}"><i class="pnt"></i>${esc(s||labels[v]||v)}</span>`;
  const num = (x, n = 4) => Number.isFinite(x) ? x.toFixed(n) : '—';
  const pct = (x, n = 2) => !Number.isFinite(x) ? '—' : x < 1 && x > 1 - 0.5 * 10 ** (-n - 2) ? '＞' + (100 - 10 ** (-n)).toFixed(n) + '%' : x > 0 && x < 0.5 * 10 ** (-n - 2) ? '＜' + (10 ** (-n)).toFixed(n) + '%' : num(100 * x, n) + '%';
  const lines = a => `<div class="lines">${a.map(([k,v])=>`<div class="line"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('')}</div>`;
  const pretty = o => `<pre>${esc(JSON.stringify(o,null,2))}</pre>`;
  const btn = (op, text, ic = '', cls = '', val = '') => `<button type="button" data-op="${esc(op)}" data-value="${esc(val)}" class="${esc(cls)}">${ic?icon(ic):''}${esc(text)}</button>`;
  const table = (columns, rows) => `<div class="tables"><table><thead><tr>${columns.map(x=>'<th>'+esc(x)+'</th>').join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
  const pageHead = (k, title, sub, buttons = '') => `<div class="pagehead"><div><div class="kicker">${esc(k)}</div><h1>${esc(title)}</h1><p class="sub">${esc(sub)}</p></div><div class="actions">${buttons}</div></div>`;
  const notice = (text, warn = false) => `<div class="note${warn?' warn':''}">${esc(text)}</div>`;
  const image = (url, alt) => typeof url === 'string' && /^data:image\/(jpeg|png);base64,[a-z0-9+/=]+$/i.test(url) ? `<img src="${url}" alt="${esc(alt)}">` : '';
  const item = () => live || data.cases[selected];
  let page = 'desk',
    selected = 'conflict',
    live = null,
    section = 'vision',
    health = null,
    toastID = 0,
    pending = false,
    query = '',
    searchResult = null,
    inputTab = 'inspect',
    filter = 'all',
    listMode = 'bundle',
    currentData = null;
  const apiRoot = '/api/wo03',
    eventPath = id => '/events/' + encodeURIComponent(id);

  function toast(text) {
    clearTimeout(toastID);
    $('toast').textContent = text;
    $('toast').hidden = false;
    toastID = setTimeout(() => $('toast').hidden = true, 5000)
  }

  function modal(title, html) {
    $('dialogBody').innerHTML = `<div class="dialoghead"><h2 id="dlgTitle">${esc(title)}</h2><button type="button" class="quiet" data-op="close" aria-label="关闭对话框">${icon('close')}</button></div><div class="dialogbody">${html}</div>`;
    $('drawer').setAttribute('aria-labelledby', 'dlgTitle');
    if (!$('drawer').open) $('drawer').showModal();
    $('drawer').scrollTop = 0
  }
  async function api(path, options = {}) {
    const response = await fetch(apiRoot + path, {
      cache: 'no-store',
      ...options
    });
    const json = (response.headers.get('content-type') || '').includes('application/json');
    if (!response.ok) {
      const note = json ? (await response.json()).detail : null;
      throw new Error(typeof note === 'string' ? note : (note?.message || `请求未完成（${response.status}），请检查输入格式和服务状态。`))
    }
    return json ? response.json() : response.text();
  }
  async function waitFor(title, task) {
    if (pending) return;
    pending = true;
    $('progress').textContent = title;
    $('busy').hidden = false;
    try {
      await task()
    } catch (e) {
      let msg = e.message === 'Failed to fetch' ? '未连接到本机服务，请检查服务后重试。' : e.message;
      if ($('drawer').open) {
        let el = $('drawer').querySelector('[role=alert]');
        if (!el) {
          el = document.createElement('div');
          el.setAttribute('role', 'alert');
          el.className = 'errorbox';
          $('drawer').querySelector('.dialogbody').prepend(el)
        }
        el.textContent = msg;
        $('drawer').scrollTop = 0
      } else toast(msg)
    } finally {
      pending = false;
      $('busy').hidden = true
    }
  }

  function download(name, content, type = 'application/json') {
    const url = URL.createObjectURL(new Blob([typeof content === 'string' ? content : JSON.stringify(content, null, 2)], {
      type: type + ';charset=utf-8'
    }));
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000)
  }

  function pump() {
    const blades = Array.from({
      length: 8
    }, (_, i) => `<g transform="rotate(${45*i})"><path d="M-10-17C-30-27-30-44-15-53L-5-55C-20-39-14-27-2-20Z" fill="url(#metal)" stroke="#688f99" stroke-width="1.15"/><path d="M-8-19C-23-29-25-42-12-53" stroke="#f6fbfd" stroke-width="1.4" fill="none"/></g>`).join('');
    return `<svg viewBox="0 0 300 150" role="img" aria-label="叶轮结构示意图，未包括原始相片或缺陷定位"><defs><pattern id="grid" width="14" height="14" patternUnits="userSpaceOnUse"><path d="M14 0H0v14" fill="none" stroke="#dae7ea" stroke-width=".8"/></pattern><linearGradient id="metal" x2=".7" y2="1"><stop stop-color="#f7ffff"/><stop offset="1" stop-color="#97b9c0"/></linearGradient><radialGradient id="rim"><stop stop-color="#547a85"/><stop offset=".73" stop-color="#779ba6"/><stop offset="1" stop-color="#3f6875"/></radialGradient></defs><path fill="url(#grid)" d="M0 0h300v150H0z"/><g transform="translate(150 75)"><path d="M-94 0H94M0-74V74" stroke="#91b4be" stroke-dasharray="3 4"/><circle r="63" fill="url(#metal)" stroke="#7396a0"/><circle r="57" fill="url(#rim)" stroke="#eff8fa" stroke-width="2"/>${blades}<circle r="22" fill="url(#metal)" stroke="#4c7482"/><circle r="16" fill="none" stroke="#fff" stroke-width="2"/><circle r="10" fill="#395e68" stroke="#789ea6" stroke-width="2"/><g stroke="#108674" stroke-width="1.6" fill="none"><path d="M-74-40v-20h18m112 0h18v20M-74 40v20h18m112 0h18V40"/></g></g></svg><span class="legend">叶轮结构示意</span>`;
  }

  function gauge(m) {
    const lo = m.lower_mm,
      hi = m.upper_mm,
      mid = m.nominal_mm,
      range = Math.max(1e-7, hi - lo),
      [a, b] = m.interval_mm;
    const x0 = Math.min(lo - range * .28, a - range * .12),
      x1 = Math.max(hi + range * .28, b + range * .12),
      x = z => 18 + 264 * (z - x0) / (x1 - x0),
      pin = x(m.measured_mm),
      color = {
        OK: '#007d70',
        REVIEW: '#bb7620',
        NG: '#c24d48'
      } [m.status];
    return `<svg viewBox="0 0 300 146" role="img" aria-label="测量区间与公差带"><g font-size="11" text-anchor="middle" fill="#566e7b"><rect x="18" y="55" width="264" height="19" rx="4" fill="#e6ebee"/><rect x="${x(lo)}" y="55" width="${x(hi)-x(lo)}" height="19" rx="3" fill="#b8e8d9"/><path stroke="#78959e" d="M${x(lo)} 49v31M${x(hi)} 49v31M${x(mid)} 53v23"/><text x="${x(lo)}" y="95">${num(lo,3)}</text><text x="${x(hi)}" y="95">${num(hi,3)}</text><path d="M${x(a)} 34v12m0-6H${x(b)}m0-6v12M${pin} 40v24" fill="none" stroke="${color}" stroke-width="2"/><circle cx="${pin}" cy="64" r="5" fill="${color}" stroke="white" stroke-width="2"/><text x="${Math.max(37,Math.min(263,pin))}" y="24" font-weight="bold" fill="${color}" font-size="13">${num(m.measured_mm)}</text><rect x="54" y="119" width="13" height="8" rx="2" fill="#9ed8c8"/><text x="90" y="127">公差带</text><path d="M135 123h23" stroke="${color}" stroke-width="2"/><text x="202" y="127">测量区间 / mm</text></g></svg>`;
  }

  function signal(a) {
    const seg = a.segments,
      p = a.prediction,
      values = seg.map(s => s.anomaly_score),
      min = Math.min(...values, p.threshold),
      max = Math.max(...values, p.threshold),
      span = Math.max(max - min, 0.002),
      n = seg.length;
    const x = i => 28 + 244 * (i + .5) / n,
      y = s => 100 - 66 * (s - min) / span,
      ty = y(p.threshold),
      color = p.status === 'normal' ? '#007d70' : '#c35447';
    const path = values.map((v, i) => (i ? 'L' : 'M') + x(i) + ' ' + y(v)).join(' ');
    return `<svg viewBox="0 0 300 146" role="img" aria-label="分段异常分数与文件判定阈值"><defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="${color}" stop-opacity=".2"/><stop offset="1" stop-color="${color}" stop-opacity="0"/></linearGradient></defs><g font-size="10.5" fill="#647c85"><text x="18" y="18">分段异常分数</text><text x="283" y="18" text-anchor="end">时长 ${esc(a.features.duration_seconds)} s</text>${[34,56,78,100].map(yy=>`<path d="M22 ${yy}h256" stroke="#dde7eb"/>`).join('')}<path d="${path} V110 H${x(0)}Z" fill="url(#area)"/><path d="M22 ${ty}h256" stroke="#b27d32" stroke-dasharray="4 4" stroke-width="1.4"/><path d="${path}" fill="none" stroke="${color}" stroke-width="2.2" stroke-linejoin="round"/>${seg.map((v,i)=>`<circle cx="${x(i)}" cy="${y(v.anomaly_score)}" r="${Math.min(4,90/n)}" fill="${color}" stroke="white" stroke-width="1"><title>${v.start_s} – ${v.end_s} s　${num(v.anomaly_score)}</title></circle>${i%Math.ceil(n/6)===0?`<text text-anchor="middle" x="${x(i)}" y="124">${v.start_s}–${v.end_s}s</text>`:''}`).join('')}</g></svg>`
  }

  function tile(k, c) {
    const d = c.diagnosis,
      q = d[k + '_findings'][0],
      pics = c.images?.[k] || {},
      r = q?.inspection_result || q?.prediction;
    const start = `<article class="panel tile"><div class="heading"><div class="cluster"><span class="icon">${icon(k)}</span><h3>${modalities[k]}</h3></div>${q?tag(r.status):tag('REVIEW','待补检')}</div>`;
    if (!q) return start + `<div class="empty" style="flex:1">${icon(k)}<strong>未取得有效${modalities[k]}证据</strong><p class="sub">该项不参与评分，须补检。</p></div></article>`;
    let main, caption, art, rows, unit = '';
    if (k === 'visual') {
      main = pct(r.confidence);
      caption = '分类置信度';
      art = pics.original ? `<div class="twin">${image(pics.original,'铸件原图')+image(pics.overlay,'模型关注区域')}</div><span class="legend">原图 / Grad-CAM</span>` : pump();
      rows = [
        ['不合格概率', pct(r.ng_probability)],
        ['判定阈值', pct(r.threshold, 0)],
        ['辅助解读', ({
          consistent: '与分类一致',
          conflict: '与分类冲突',
          insufficient: '证据不足'
        })[d.vlm_observation.consistency] || '未启用']
      ];
    } else if (k === 'measurement') {
      const m = r.measurements[0];
      main = num(m.measured_mm);
      unit = 'mm';
      caption = m.item;
      art = gauge(m);
      rows = [
        ['规定范围', `${num(m.lower_mm,3)} – ${num(m.upper_mm,3)} mm`],
        ['不确定度', `±${num(m.uncertainty_mm,3)} mm`],
        ['标定来源', q.source.kind === 'synthetic' ? '数值测试靶' : q.source.station]
      ];
    } else {
      main = num(r.anomaly_score);
      caption = '异常分 · 置信度 ' + pct(r.confidence, 1);
      art = signal(q);
      const peak = q.peak_segment;
      rows = [
        ['文件阈值（虚线）', num(r.threshold)],
        ['峰值时段', `${peak.start_s} – ${peak.end_s} s`],
        ['峰值段主频', `${num(peak.dominant_hz,1)} Hz`]
      ];
    }
    return start + `<div class="metric">${esc(main)}${unit?`<i>${unit}</i>`:''}<small>${esc(caption)}</small></div><div class="viz">${art}</div>${lines(rows)}<div class="inspect"><span class="mono">${esc(q.model_version)}</span>${btn('detail','查看证据','','quiet',k)}</div></article>`;
  }

  function citations(rows) {
    return `<div class="citations">${rows.map(row=>btn('source',row.id,'','',row.id)).join('')}</div>`
  }

  function desk() {
    const c = item(),
      d = c.diagnosis,
      f = d.fusion_result,
      p = d.product_info,
      l = d.quality_level;
    const reason = [...new Set([...f.reasons, ...d.review_reasons])];
    const title = {
      conflict: '外观合格，运行声音异常',
      normal: '三项检测均满足演示条件',
      oversize: '孔径测量区间超出上限',
      border: '测量区间与公差边界相交',
      reject: '外观判定不合格，视觉解读有分歧',
      missing: '缺少录音，无法完成联合判定'
    } [selected];
    const cases = Object.entries(names).map(([id, name], i) => `<button type="button" class="case ${!live&&selected===id?'active':''}" data-op="case" data-value="${id}" aria-pressed="${!live&&selected===id}"><small>CASE　0${i+1}</small><span class="spread"><b>${name}</b>${tag(data.cases[id].diagnosis.quality_level)}</span></button>`).join('');
    const reportButtons = btn('json', '导出 JSON', 'export') + btn('report', '下载报告', 'file', 'primary');
    const overview = pageHead('INSPECTION  /  03', '水泵联合检测', `${live?'本机检测记录':'结果回放'}　·　${p.pairing_type==='real'?'已登记现场配对，待验收':'模拟配对，仅限验证'}　·　${d.inspection_id}`, reportButtons);
    const flow = (c.audit || []).map(s => `<div class="${s.exception?'error':''}"><i>${s.exception?'!':'✓'}</i>${esc(nodeTitles[s.node]||s.node)}<small>${s.ms>=1000?num(s.ms/1000,2)+' s':num(s.ms,1)+' ms'}</small></div>`).join('');
    const hero = `<section class="hero" data-level="${esc(l)}"><div class="verdict"><b>${labels[l]}</b><span>${esc(l)}</span></div><div class="reason"><h2>${esc(live?reason[0]||d.inspection_summary:title)}</h2><p class="sub">${esc(live?d.inspection_summary:reason[0])}</p><div class="tags"><em>产品</em> ${esc(p.product_id)} <em>批次</em> ${esc(p.batch_id)}</div></div><div class="hero-cta">${live?btn('review','填写复核意见','ledger','primary'):health?.live_demo?btn('rerun','本机重新检测','run','primary'):btn('how','查看判定规则','file','primary')}${btn(live?'history':'audit',live?'查看复核记录':'查看运行记录','','quiet slim')}</div></section>`;
    const obs = d.vlm_observation,
      clues = d.possible_causes.map(v => v.hypothesis).join(' ');
    return overview + `<div class="layout"><aside class="panel cases"><div class="spread"><strong>验收场景</strong><span class="flag">6 组</span></div><nav aria-label="选择验收场景">${cases}</nav><div class="aside-note">${live?'当前显示本机台账记录。点击场景可切换回内置样例。':'场景采用独立来源的铸件图片、模拟尺寸图和泵声录音。外观示意图不代表缺陷位置。'}</div></aside><div class="stage">${hero}<div class="tiles">${Object.keys(modalities).map(k=>tile(k,c)).join('')}</div><section class="panel insight"><div class="heading"><h2>质量诊断</h2>${btn('how','融合与复核规则','', 'quiet slim')}</div><div class="cols"><div><h4>视觉解读与待查因素</h4><p>${esc(obs.observation?.description||'暂无可用的视觉辅助描述。')} ${esc(clues)}</p><div class="sub desc">${esc(obs.model||'视觉辅助')} · ${esc(({cached:'复用已核对的推理结果',live:'本次推理'})[obs.mode]||'结果不可用')}</div></div><div><h4>处置建议</h4><p>${esc(d.handling_suggestion)}</p>${citations(d.evidence_sources)}</div></div></section><section class="panel insight"><div class="heading"><h2>检测流程</h2>${btn('audit','运行记录','arrow','quiet slim')}</div><div class="flow">${flow}</div></section></div></div>`;
  }

  function stats(rows) {
    return `<div class="stats">${rows.map(([k,v,u,info])=>`<div class="panel"><span class="sub">${esc(k)}</span><b class="number">${esc(v)} <i>${esc(u)}</i></b><div class="tiny muted">${esc(info)}</div></div>`).join('')}</div>`
  }
  const bar = x => `<span class="barbox"><i style="width:${Math.max(0,Math.min(x*100,100))}%"></i></span>`;

  function comparison(rows) {
    return table(['指标', '工单 02', '工单 03', '变化（百分点）', '工单 03 得分'], rows.map(([title, x, y]) => [esc(title), pct(x), pct(y), `<span class="${y>=x?'good':'bad'}">${y>=x?'+':''}${num(100*(y-x),2)}</span>`, bar(y)]))
  }

  function metricTable(rows) {
    return table(['范围', '样本数', 'AUROC', 'AUPRC', 'F1', '召回率', '误报率', '漏检数'], rows.map(([title, m]) => [esc(title), m.n, num(m.AUROC), num(m.AUPRC), num(m.F1), pct(m.Recall), pct(m.FPR), m.confusion_matrix_tn_fp_fn_tp[2]]))
  }

  function panel(title, body, note = '') {
    return `<section class="panel pad stack"><h2>${esc(title)}</h2>${body}${note?`<p class="sub">${esc(note)}</p>`:''}</section>`
  }

  function noiseChart() {
    const source = Object.entries(R.D04c.conditions),
      series = [
        ['F1', '#00796c', 'F1'],
        ['Recall', '#4374a4', '异常召回率'],
        ['Precision', '#b26b1c', '精确率']
      ];
    const x = i => 103 + i * 247,
      y = v => 180 - (v - .8) * 705;
    return `<svg class="chart" viewBox="0 0 700 230" role="img" aria-label="三个信噪比下的 F1、异常召回率和精确率，纵轴从 80% 到 100%"><g font-size="12" fill="#566d78">${[.8,.85,.9,.95,1].map(v=>`<text x="52" y="${y(v)+5}" text-anchor="end">${pct(v,0)}</text><path d="M63 ${y(v)}H658" stroke="#e2eaed"/>`).join('')}${source.map(([s],i)=>`<text x="${x(i)}" y="208" text-anchor="middle">${esc(s)}</text>`).join('')}${series.map(([k,color,name],j)=>`<path d="M${140+j*154} 12h22" stroke="${color}" stroke-width="3"/><text x="${168+j*154}" y="16">${name}</text><path d="${source.map(([,v],i)=>(i?'L':'M')+x(i)+' '+y(v[k])).join(' ')}" stroke="${color}" stroke-width="2.5" fill="none"/>${source.map(([s,v],i)=>`<circle cx="${x(i)}" cy="${y(v[k])}" r="4" stroke="white" fill="${color}"><title>${s} ${name} ${pct(v[k])}</title></circle>`).join('')}`).join('')}</g></svg>`
  }

  function metricBlock() {
    const compare = (name, k, t = k) => [name, R[t].baseline[k], R[t].metrics[k]],
      small = R.D01.size_groups.small,
      other = R.D01.size_groups.other;
    const a = R.D04c,
      cmm = R.CMM.metrics,
      plate = R.PLATE.metrics,
      fu = R.FUSION.metrics,
      rag = R.RAG.metrics,
      ag = R.AGENT.metrics;
    if (section === 'vision') return stats([
      ['PCB 六类缺陷', 332, '对', '另有 168 对隔离'],
      ['未知异常 · 螺钉', 160, '张', '119 张异常，41 张正常'],
      ['叶轮铸件', 715, '张', '453 张 NG，262 张 OK'],
      ['计量验证', 2646, '段', '独立验证位置 1,029 个']
    ]) + panel('同一测试划分的视觉对比', comparison([compare('PCB · mAP50', 'mAP50', 'D01'), compare('PCB · mAP50–95', 'mAP50_95', 'D01'), compare('PCB · 召回率', 'recall', 'D01'), ['PCB · 小目标召回率', small.baseline.recall, small.optimized.recall],
      ['PCB · 其他目标召回率', other.baseline.recall, other.optimized.recall], compare('螺钉 · 图像 AUROC', 'image_AUROC', 'D02'), compare('螺钉 · 像素 AUROC', 'pixel_AUROC', 'D02'), compare('螺钉 · AUPRO', 'AUPRO@FPR0.3', 'D02'), compare('铸件 · NG 召回率', 'recall_NG', 'D03'), compare('铸件 · NG F1', 'f1_NG', 'D03')
    ]), '小目标组有 646 个标注。其他尺寸组的召回率下降。螺钉仍有 4 次误报和 14 次漏检。铸件测试集全对，另一次复训移除了 410 张疑似相似图，仍在原 715 张测试图全部判对，来源待人工确认。') + panel('几何测量与标定', table(['验证来源', '平均绝对误差', '最大绝对误差', '重投影 RMS', '范围'], [
      ['CMM 参考距离', num(cmm.mae_mm, 6) + ' mm', num(cmm.max_abs_mm, 6) + ' mm', num(cmm.max_reprojection_rms_px, 6) + ' px（最大）', '2,646 段'],
      ['实拍点阵板', num(plate.MAE_mm, 6) + ' mm', '—', num(plate.reprojection_rms_px, 6) + ' px', '4 张标定，2 张验证，3 张拦截']
    ]), '参考板误差只适用于本次公开数据。客户工位的重复性、实物标准件与正式公差仍需现场核验。');
    if (section === 'audio') return stats([
      ['+6 dB · F1', pct(a.metrics.F1), '', '同一测试集 128 条'],
      ['+6 dB · 召回率', pct(a.metrics.Recall), '', '64 条异常中漏检 7 条'],
      ['新增独立复验', pct(a.fresh_audit.F1), 'F1', '96 条录音，4 条漏检'],
      ['新工况 · 目标域', num(R.D05c.domains.target.AUROC), 'AUROC', '强制人工复核']
    ]) + panel('不同噪声条件下的表现', noiseChart() + metricTable([
      ['工单 02 · +6 dB', a.baseline],
      ['首版 · +6 dB', R.D04.metrics], ...Object.entries(a.conditions), ['新增独立复验', a.fresh_audit]
    ]), '三个噪声条件来自同一组 128 条录音。首版召回率下降，使用另外 128 条录音重新校准，随后在 96 条独立录音上复验。') + panel('D05 跨工况验证', metricTable([
      ['源域', R.D05c.domains.source],
      ['目标域', R.D05c.domains.target]
    ]) + notice('跨工况效果不足，目标域 30 条正常录音有 22 条误报。未验证工况必须复核。', true));
    if (section === 'fusion') return stats([
      ['模拟训练', R.FUSION.splits.train, '组', '图像和音频独立采集'],
      ['模拟测试', fu.count, '组', '四种组合均衡抽取'],
      ['冲突', fu.conflicts, '组', `共 ${fu.review_flags} 组触发复核`],
      ['现场配对', 0, '组', '真实效果待验证']
    ]) + panel('同一批模拟配对的对比', metricTable([
      ['仅视觉特征', fu.same_pairs.vision],
      ['仅声音特征', fu.same_pairs.audio],
      ['融合特征', fu.same_pairs.joint],
      ['单项异常取并集', fu.same_pairs.logical_or]
    ]), '模拟标签按任一项异常即异常构造。简单并集在该定义下取得最高 F1，当前特征模型只用于模拟联调。') + panel('判定与复核分开记录', table(['合格建议', '不合格', '待复核', '关联完整率'], [
      [fu.decisions.OK, fu.decisions.NG, fu.decisions.REVIEW, pct(fu.association_rate)]
    ]), '明确拒收也可能同时要求复核。因此复核标记数量可以大于 REVIEW 数量。') + notice('必须取得同一产品、同一次事件的图片、尺寸和录音，并补齐独立真值，才能评估真实融合效果。', true);
    return stats([
      ['知识条目', data.kb.length, '条', '每条保留文件与位置'],
      ['检索回归', R.RAG.splits.queries, '题', '内部编写，待独立抽查'],
      ['诊断回归', R.AGENT.splits.golden, '组', '结构化输入'],
      ['完整联调', R.AGENT.splits.integrated_scenarios, '组', '六个固定模拟场景']
    ]) + panel('检索与诊断指标', table(['检查项', '工单目标', '内部实测', '验证方式'], [
      ['上下文召回率', '≥ 90%', pct(rag.context_recall), '26 题来源匹配'],
      ['忠实度', '≥ 95%', pct(rag.faithful), '答案与引用比对'],
      ['答案相关性', '≥ 90%', pct(rag.relevant), '内部自动评测，待人工抽查'],
      ['结构合规率', '100%', pct(ag.schema), '结构校验'],
      ['证据追溯率', '100%', pct(ag.traceability), '核对引用与输入'],
      ['诊断流程成功率', '≥ 90%', pct(ag.agent_success), '20 组预期结果'],
      ['低置信度转人工', '100%', pct(ag.low_confidence_review), '低置信度回归'],
      ['无效指令执行', '0', ag.invalid_actions, ag.untrusted_text_cases + ' 组隔离测试'],
      ['报告字段完整率', '100%', pct(ag.report_fields), '报告结构验证']
    ]), '指标来自固定的内部回归题。未完成人工相关性抽查或独立业务验收。') + panel('诊断门槛 · 模拟校准', table(['门槛', '双项一致且达到门槛', '需复核', '错误合格建议', '错误拒收建议'], data.gate.candidate_results.map(r => [num(r.min_confidence, 2), r.eligible, r.review, r.incorrect_ok, r.incorrect_ng])), `仅使用 ${data.gate.n} 组模拟验证关联。选择 ${num(data.gate.selected,2)} 作为联调门槛。低于 0.60 的样本数量为零，强制复核用规则用例单独检查。`) + panel('自动化测试记录', table(['视觉与尺寸', '声音', '融合', '质量诊断', '合计'], [
      [...Object.values(data.tests), Object.values(data.tests).reduce((a, b) => a + b, 0)]
    ]), '仅统计上述四个模块留存的测试记录，测试通过不代表设备已获生产授权。');
  }

  function tabs(obj, selectedKey, op) {
    return `<div class="tabbar">${Object.entries(obj).map(([k,v])=>btn(op,v,'',selectedKey===k?'active':'',k)).join('')}</div>`
  }

  function metrics() {
    return pageHead('BENCHMARK  /  03', '模型实测', '对照工单 02 的测试划分，保留首版失败记录和独立复验结果。', btn('bench', '导出指标', 'export')) + tabs({
      vision: '03-1  视觉与尺寸',
      audio: '03-2  声音',
      fusion: '03-3  融合',
      agent: '03-4  诊断'
    }, section, 'section') + `<div class="stack">${metricBlock()}</div>`
  }

  function sourceCard(c) {
    return `<div class="panel"><div class="spread"><span class="pulse">${esc(c.id)}</span><span class="flag">${esc(c.location)}</span></div><h3>${esc(c.title)}</h3><p class="sub">${esc(c.body)}</p><div class="tagsline">${(c.tags||[]).slice(0,5).map(v=>`<span class="flag">${esc(v)}</span>`).join('')}</div><div class="spread" style="margin-top:auto"><span class="tiny muted">${esc(c.document)}</span>${btn('source','查看出处','arrow','quiet slim',c.id)}</div></div>`
  }

  function knowledge() {
    const result = searchResult || data.kb;
    return pageHead('KNOWLEDGE  /  03', '质量知识库', `${data.kb.length} 条可追溯资料　·　${health?.local_resources.bge?'本机关键词与向量混合检索':'离线关键词匹配'}　·　教学参考，未经客户签核`) + `<div class="stack"><section class="panel pad stack"><form class="search" id="knowledge"><label>检索质检依据<input type="search" name="q" maxlength="240" minlength="2" placeholder="输入质量问题、检测工位或条目编号" value="${esc(query)}"></label><button class="primary">${icon('search')}检索</button>${btn('clear','全部条目')}</form><div class="actions"><span class="sub">常见问题</span>${['模态冲突','泵声异常','孔径公差','缺少必检项'].map(v=>btn('query',v,'','slim',v)).join('')}</div></section>${result.length?`<div class="spread"><h3>${query?'检索结果':'全部依据'}</h3><span class="sub">${result.length} 条记录</span></div><div class="kb">${result.map(sourceCard).join('')}</div>`:notice('当前资料无法支持该问题，请提供适用于本产品的已批准规范或补充采集证据。',true)}</div>`
  }

  function localSearch(text) {
    if (/(?:iso|gb(?:\s*\/\s*t)?|astm|din|asme|api|iec|jb\/t|en)\s*[-a-z]*\s*\d|客户.{0,8}(标准|公差|图纸)|正式.{0,5}(公差|标准|图纸)|国标|国家标准|行业标准|企业标准|国际标准/i.test(text)) return [];
    const query = text.toLowerCase(),
      words = new Set((query.match(/[a-z0-9.-]+|[\u4e00-\u9fff]+/g) || []).flatMap(w => /[a-z0-9]/.test(w) ? [w] : Array.from({
        length: w.length - 1
      }, (_, i) => w.slice(i, i + 2))));
    return data.kb.map(row => {
      const title = [row.id, row.title, ...row.tags].join(' ').toLowerCase(),
        body = (row.body + ' ' + row.suggestion).toLowerCase();
      let score = title.includes(query) ? 20 : 0;
      for (const word of words) score += title.includes(word) ? 3 : body.includes(word) ? 1 : 0;
      return {
        row,
        score
      }
    }).filter(r => r.score > 0).sort((a, b) => b.score - a.score).slice(0, 8).map(v => v.row);
  }
  async function findSources(q) {
    query = q.trim();
    searchResult = null;
    if (query) {
      const match = data.kb.find(r => r.id.toLowerCase() === query.toLowerCase());
      if (match) searchResult = [match];
      else if (health) searchResult = (await api('/knowledge/search', postJSON({
        query,
        mode: health.local_resources.bge ? 'hybrid' : 'keyword'
      }))).citations;
      else searchResult = localSearch(query)
    }
    render()
  }

  function showSource(key) {
    const s = item().diagnosis.evidence_sources.find(x => x.id === key) || data.kb.find(x => x.id === key);
    if (!s) return toast('没有可用的出处');
    modal(s.title, `<div class="evidence"><span class="pulse">${esc(s.id)}</span><p>${esc(s.body)}</p></div>${notice(s.suggestion)}${lines([['原始资料',s.document],['条款位置',s.location],['版本',s.version],['适用范围',s.scope]])}<div class="evidence"><b>来源文件 SHA-256</b><code>${esc(s.source_sha256)}</code></div>`)
  }

  function history(content) {
    return (content.review_history || []).map(entry => `<section class="panel pad"><div class="heading"><strong>第 ${esc(entry.n)} 次 · ${esc(actions[entry.action]||entry.action)}</strong><span class="sub">${esc(entry.operator)}</span></div><p>${esc(entry.note)}</p><small>${esc(entry.created)}</small></section>`).join('') || notice('尚无复核记录。')
  }

  function showReview() {
    const c = item(),
      d = c.diagnosis,
      opts = Object.entries(actions).filter(([k]) => k !== 'CONFIRM_OK' || (d.quality_level === 'OK' && !d.review_required));
    modal('追加复核意见', `${notice('复核意见保存到本机台账，不改写模型判定。重新检测需使用新的检测编号。')}<div class="spread"><b>${esc(d.inspection_id)}</b>${tag(d.quality_level)}</div><form id="reviewForm" class="formgrid"><label>复核人员编号<input name="reviewer" required maxlength="80" autocomplete="off" placeholder="输入本人姓名或工号"></label><label>处置意见<select name="action">${opts.map(([v,t])=>`<option value="${v}">${t}</option>`).join('')}</select></label><label class="wide">依据与后续处理<textarea name="note" required minlength="2" maxlength="800" placeholder="填写复核依据、复测要求或不合格原因"></textarea></label><div class="actions wide"><button class="primary">保存到本机</button>${btn('close','取消')}</div></form>${history(c)}`)
  }
  const bundle = () => Object.entries(data.cases).map(([key, c]) => ({
    key,
    id: c.diagnosis.inspection_id,
    created: c.created_at,
    pairing: 'synthetic',
    outcome: c.diagnosis.quality_level,
    conflict: c.fusion_result.conflict_detected,
    review: c.diagnosis.review_required,
    signed_entries: 0
  }));

  function ledger() {
    return pageHead('REVIEW  /  03', '复核台账', health ? '复核人和意见按顺序追加，保留原始模型结论。' : '当前为只读演示。连接本机服务后，可对实际运行的检测记录追加意见。', health ? btn('refresh', '刷新台账') : '') + `<div class="spread filters"><div>${tabs(health?{service:'本机记录',bundle:'内置回放'}:{bundle:'内置回放'},listMode,'list')}</div><div>${tabs({all:'全部',review:'需复核',conflict:'模态冲突'},filter,'filter')}</div></div><section class="panel pad" id="records">${listMode==='service'?'正在读取台账…':recordTable(bundle())}</section>`
  }

  function recordTable(src) {
    const rows = src.filter(r => filter === 'all' || r[filter]);
    if (!rows.length) return `<div class="empty"><p>当前筛选条件下没有记录。</p><div>${btn('page','前往联合检测','arrow','quiet','desk')}</div></div>`;
    return table(['检测编号', '检测时间（UTC）', '配对类型', '判定', '冲突', '复核要求', '复核记录', '操作'], rows.map(r => [`<span class="mono">${esc(r.id)}</span>`, esc(r.created.slice(0, 19).replace('T', ' ')), r.pairing === 'real' ? '现场登记' : '模拟', tag(r.outcome), r.conflict ? '有' : '—', r.review ? '<span class="need">须复核</span>' : '未触发', r.signed_entries, btn(r.key ? 'case' : 'event', r.key ? '回放' : '查看', 'arrow', 'quiet slim', r.key || r.id)])) + `<p class="tiny muted topgap">${rows.length} 条${listMode==='service'?' · 最多列出最近 200 条，按检测时间倒序':''}。筛选按自动判定时的标记，历史记录永久保留原判定。</p>`
  }

  function showDetail(k) {
    const c = item(),
      q = c.diagnosis[k + '_findings'][0],
      pics = c.images?.[k] || {},
      r = q.inspection_result || q.prediction;
    let info = '';
    if (k === 'audio') info = `<div class="viz">${signal(q)}</div>${table(['时间 / s','异常分','主频 / Hz','超过文件阈值'],q.segments.map(s=>[`${s.start_s}–${s.end_s}`,num(s.anomaly_score),num(s.dominant_hz,1),s.above_file_threshold?'是':'否']))}${notice('分段结果用于定位可疑时段。最终标签由整段录音的分数与阈值决定。')}`;
    if (k === 'measurement') {
      const m = r.measurements[0];
      info = `<div class="viz">${gauge(m)}</div>` + lines([
        ['测量值', `${num(m.measured_mm)} mm`],
        ['判定区间', m.interval_mm.map(v => num(v)).join(' – ') + ' mm'],
        ['公差依据', m.document_id],
        ['标定编号', q.source.calibration_id],
        ['测量方法', m.method === 'diameter' ? '亚像素圆拟合 · 直径' : '双圆心距']
      ])
    }
    if (k === 'visual') info = notice(q.metadata?.interpretation || '图级分类，不能给出缺陷真实边界。') + `<p>${esc(c.diagnosis.vlm_observation.observation?.description||'没有视觉辅助描述。')}</p>`;
    modal(modalities[k] + ' · 检测证据', `<div class="spread"><span class="mono">${esc(q.sample_id)}</span>${tag(r.status)}</div>${info}${gallery(pics)}${!Object.keys(pics).length?'<p class="sub">离线回放只提供数值与摘要，未附原始媒体。</p>':''}<details><summary>完整单项结果</summary>${pretty(q)}</details>`)
  }

  function gallery(pics) {
    return Object.entries(pics || {}).map(([k, url]) => `<div><h4>${esc(pictures[k]||k)}</h4>${image(url,pictures[k]||k)}</div>`).join('')
  }

  function rules() {
    const d = item().diagnosis,
      f = d.fusion_result,
      head = f.feature_model;
    modal('判定依据与复核规则', `<div class="spread"><b>${esc(f.policy_version)}</b>${tag(d.quality_level)}</div>${notice(f.reasons.join('。'))}${lines([['规则结果',labels[f.quality_status]],['触发的规则',f.rules.join(' / ')],['外观与声音冲突',f.conflict_detected?'是':'否'],['证据加权分',pct(d.confidence_score)],['模拟特征模型',head?`${labels[head.status]} · 异常分 ${num(head.ng_score)}`:'未参与'],['是否要求人工复核',d.review_required?'是':'否']])}<p>外观与声音的分类置信度分别占 ${pct(data.policy.visual_weight,0)} 和 ${pct(data.policy.audio_weight,0)}。加权分只说明两个分类器各自的把握程度，不能解释为整机合格概率。</p><p>关键尺寸明确超差，或外观不合格且置信度达到 ${pct(data.policy.confirmed_visual_ng,0)} 时，保留拒收。模态缺失、判定冲突、置信度不足和未核实的工况会触发复核。</p>${d.review_reasons.length?notice(d.review_reasons.join('。'),true):''}${citations(d.evidence_sources)}<details><summary>关联与融合 JSON</summary>${pretty(f)}</details>`)
  }
  const upload = (name, text, required = false) => `<label>${esc(text)}<input type="file" name="${name}" ${required?'required':''} accept="${name==='audio'?'.wav,audio/wav':'.jpg,.jpeg,.png,.bmp,.webp'}"></label>`;
  const config = () => `<label class="wide">标定、图纸与测量区域 JSON<textarea name="parameters" spellcheck="false" placeholder="请粘贴与本次工位一致的标定与公差参数"></textarea></label><div class="wide actions">${btn('example','填入模拟示例','','slim')}${btn('config','下载配置模板','export','slim')}<small>示例仅用于 1024 × 768 数值测试靶。</small></div>`;

  function tryGauge() {
    return panel('孔径公差试算', `<div class="two trial"><div class="stack"><p class="sub">拖动读数和不确定度，观察测量区间跨越公差边界时，复核要求如何变化。试算不会修改检测记录。</p><label for="trialValue">模拟孔径 <output id="trialValueOut"></output></label><input id="trialValue" type="range" min="19900" max="20100" value="20045" step="1"><label for="trialUncertainty">测量不确定度 <output id="trialUncertaintyOut"></output></label><input id="trialUncertainty" type="range" min="0" max="30" value="10" step="1"><div class="actions">${btn('preset','区间合格','','slim','20030')}${btn('preset','临界复核','','slim','20045')}${btn('preset','明确超差','','slim','20070')}</div></div><div class="stack"><div class="spread"><h3>示范公差带　19.950 – 20.050 mm</h3><span id="trialStatus"></span></div><div id="trialFigure"></div><p id="trialReason" aria-live="polite"></p></div></div>`, '数值试算采用工单 01 的示范公差。正式检测应使用客户批准的图纸、实物图像和工位标定。');
  }

  function recomputeGauge() {
    if (!$('trialValue')) return;
    const v = Number($('trialValue').value),
      u = Number($('trialUncertainty').value),
      lo = v - u,
      hi = v + u;
    const status = lo >= 19950 && hi <= 20050 ? 'OK' : hi < 19950 || lo > 20050 ? 'NG' : 'REVIEW';
    const explanation = {
      OK: '区间完整落在公差带内。',
      NG: '区间完全位于公差带外。',
      REVIEW: '区间触及或跨越边界，不能确定合格。'
    } [status];
    $('trialValueOut').textContent = num(v / 1000, 3) + ' mm';
    $('trialUncertaintyOut').textContent = '±' + num(u / 1000, 3) + ' mm';
    $('trialFigure').innerHTML = gauge({
      ...data.example.spec,
      measured_mm: v / 1000,
      interval_mm: [lo / 1000, hi / 1000],
      status
    });
    $('trialStatus').innerHTML = tag(status);
    $('trialReason').textContent = `${num(lo/1000,3)} – ${num(hi/1000,3)} mm　${explanation}`;
  }
  document.addEventListener('input', e => {
    if (['trialValue', 'trialUncertainty'].includes(e.target.id)) recomputeGauge()
  });

  function intake() {
    const heading = pageHead('INFERENCE  /  03', '接入检测', '运行模型需要本机安装对应资源。未验证工况仅供工程复核。', health ? '<a href="/docs" class="btn" target="_blank" rel="noopener">API 文档</a>' : btn('config', '下载测量模板', 'export'));
    if (!health) return heading + `<div class="stack">${notice('当前打开的是离线回放版，不能对新文件执行推理。网页不会上传你的图片或录音。')}${tryGauge()}<div class="two">${panel('在本机运行',`<div class="form-note">在具备已授权模型和数据的电脑上，按仓库部署说明准备环境，在项目根目录启动服务。</div><pre>python -m uvicorn backend.main:app --host 127.0.0.1 --port 8766</pre><p>浏览器打开 <code>http://127.0.0.1:8766/wo03/</code>，进入「接入检测」。通过本地校验的登记记录可按编号提交。</p>`)}${panel('准备检测资料',lines([['身份信息','唯一检测号、产品号、批次与时间'],['叶轮外观','清晰的铸件照片'],['尺寸证据','测量图、标定参数、受控公差文件'],['运行声音','同工况采集的 WAV 录音'],['配对依据','同一台泵、同一次事件的采集清单']]),'仅通过普通上传的文件按模拟关联处理。')}</div>${panel('先查看演示',`<div class="actions">${btn('case','查看冲突案例','desk','primary','conflict')}${btn('page','查看实测数据','metrics','','metrics')}</div>`)}</div>`;
    const res = health.local_resources;
    const availability = Object.entries({
      pcb: 'PCB',
      screw: '螺钉',
      casting: '铸件',
      pump: '泵声',
      fusion: '融合',
      bge: '知识检索',
      vlm: '视觉解读'
    }).map(([k, v]) => tag(res[k] ? 'OK' : 'REVIEW', v + (res[k] ? ' · 已检测到' : ' · 缺文件'))).join('');
    const options = {
      inspect: '水泵联合检测',
      registered: '已登记现场记录',
      D01: 'PCB 检测',
      D02: '螺钉异常',
      D03: '铸件分类',
      measurement: '尺寸测量',
      audio: '声音检测'
    };
    let fields = '',
      tip = '';
    if (inputTab === 'inspect') {
      fields = `<label>检测编号<input name="inspection_id" required maxlength="80" value="QC-${Date.now()}"></label><label>产品编号<input name="product_id" required maxlength="80" placeholder="PUMP-001"></label><label>产品型号（选填）<input name="product_model" maxlength="80" placeholder="用于本机视觉辅助解读"></label><label>批次编号<input name="batch_id" required maxlength="80" placeholder="BATCH-01"></label><label>采集时间（本地时间）<input type="datetime-local" step="1" name="timestamp" value="${new Date(Date.now()-new Date().getTimezoneOffset()*60000).toISOString().slice(0,19)}" required></label>${upload('visual','叶轮外观图片')}${upload('audio','运行声音 WAV')}${upload('measurement','尺寸测量图')}${config()}<label class="wide">附加备注（须人工确认）<textarea name="note" maxlength="800" placeholder="仅标记有无附加文字，不参与模型决策"></textarea></label>`;
      tip = '普通上传一律标记为模拟关联。允许缺项，缺项必须复核。联合检测结束后会在本机台账保存结果和证据图。';
    } else if (inputTab === 'registered') {
      fields = `<label class="wide">现场登记编号<input name="record_id" required maxlength="80" placeholder="请输入已核验的采集清单记录号"></label>`;
      tip = '按登记编号核对文件摘要、采集时间、批次、关联方式和标定参数。当前版本所有现场记录均须人工复核。';
    } else if (inputTab === 'audio') {
      fields = upload('audio', '泵声录音 WAV', true);
      tip = '单文件上限 32 MiB。新录音按未验证工况分析，返回分段分数、波形和频谱。';
    } else if (inputTab === 'measurement') {
      fields = upload('image', '尺寸测量图', true) + config();
      tip = '一组圆形区域测量直径，两组测量孔距。图像分辨率和标定信息须一致。';
    } else {
      fields = upload('image', '待检图片', true) + (inputTab === 'D01' ? upload('template', '同板无缺陷模板', true) : '') + `<label>产品型号（选填）<input name="product_model" maxlength="80" placeholder="产品型号或零件编号"></label><div class="controls wide"><label><input type="checkbox" name="with_description" value="true">调用本机视觉语言模型，核对外观描述</label></div>`;
      tip = ({
        D01: '待检图片和配准模板均为 640 × 640。',
        D02: '仅验证过螺钉类别，分数为特征距离。',
        D03: '铸件为图级分类，关注区域不能用作缺陷边界。'
      })[inputTab];
    }
    return heading + `<div class="stack"><div class="tagsline">${availability}</div><div class="panel pad">${tabs(options,inputTab,'inputTab')}<div class="stack">${notice(tip)}<form class="formgrid" id="submitTask">${fields}<div class="actions wide"><button class="primary">${icon('run')}开始检测</button><small>图片上限 16 MiB / 张。仅提交已获授权的文件。</small></div></form></div></div>${inputTab==='measurement'?tryGauge():''}</div>`;
  }
  const postJSON = body => ({
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(body)
  });
  async function openEvent(key) {
    live = await api(eventPath(key));
    go('desk')
  }
  async function runRequest(path, body) {
    const v = await api(path, {
      method: 'POST',
      body
    });
    if (v.inspection_id) return openEvent(v.inspection_id);
    currentData = v;
    const {
      images,
      ...record
    } = v;
    modal('单项检测结果', `<div class="spread"><b>${esc(v.sample_id)}</b>${tag((v.prediction||v.inspection_result).status)}</div>${v.review_required?notice(v.review_reasons.join('。'),true):''}${v.metadata?.interpretation?notice(v.metadata.interpretation):''}${v.vlm_observation?notice(v.vlm_observation.observation?.description||'未能取得可靠的模型描述。'):''}${gallery(images)}${btn('single','下载单项结果','export')}${pretty(record)}`)
  }
  async function uploadRequest(form) {
    const fd = new FormData(form);
    for (const [key, v] of [...fd])
      if ((v instanceof File && !v.name) || v === '') fd.delete(key);
    if (inputTab === 'registered') return runRequest('/registered/' + encodeURIComponent(fd.get('record_id').trim()));
    if (inputTab === 'inspect') {
      if (!['visual', 'audio', 'measurement'].some(k => fd.has(k))) throw Error('请先选择至少一个检测文件。');
      const identity = {};
      for (const key of ['inspection_id', 'product_id', 'batch_id', 'timestamp']) {
        identity[key] = fd.get(key).trim();
        fd.delete(key)
      }
      identity.timestamp = new Date(identity.timestamp).toISOString();
      fd.set('identity', JSON.stringify(identity));
    }
    if (fd.has('measurement') || inputTab === 'measurement') {
      if (!fd.has('parameters')) throw Error('已选择尺寸图，请同时填写标定与公差参数。');
      try {
        JSON.parse(fd.get('parameters'))
      } catch {
        throw Error('测量参数不是有效的 JSON。')
      }
    }
    if (inputTab.startsWith('D0')) {
      fd.set('dataset', inputTab);
      return runRequest('/vision', fd)
    }
    return runRequest('/' + inputTab, fd);
  }

  function render() {
    $('tabs').innerHTML = Object.entries(pages).map(([k, title]) => `<button type="button" data-op="page" data-value="${k}" ${k===page?'aria-current="page"':''}>${icon(k)}${title}</button>`).join('');
    $('main').innerHTML = ({
      desk,
      metrics,
      kb: knowledge,
      ledger,
      import: intake
    })[page]();
    recomputeGauge();
    const active = document.querySelector('.case.active');
    if (active) {
      const nav = active.parentElement;
      nav.scrollLeft = Math.max(0, active.offsetLeft - nav.offsetLeft - nav.clientWidth / 2 + active.offsetWidth / 2)
    }
    const nt = $('tabs').querySelector('[aria-current]');
    $('tabs').scrollLeft = Math.max(0, nt.offsetLeft - $('tabs').offsetLeft - $('tabs').clientWidth / 2 + nt.offsetWidth / 2);
    if (page === 'ledger' && listMode === 'service') {
      const el = $('records');
      api('/events?limit=200').then(rows => el.innerHTML = recordTable(rows)).catch(() => el.textContent = '读取台账失败，请刷新后重试。')
    }
  }

  function go(next) {
    page = next;
    $('drawer').close();
    render();
    window.scrollTo(0, 0);
    $('main').focus({
      preventScroll: true
    })
  }

  function getReport() {
    const c = item();
    if (live) return api(eventPath(c.diagnosis.inspection_id) + '/report');
    return c.report.replace('</head>', '<style>' + data.reportCSS + '</style></head>')
  }
  const commands = {
    preset: k => {
      $('trialValue').value = k;
      $('trialUncertainty').value = 10;
      recomputeGauge()
    },
    page: go,
    case: id => {
      live = null;
      selected = id;
      go('desk')
    },
    section: k => {
      section = k;
      render()
    },
    inputTab: k => {
      inputTab = k;
      render()
    },
    filter: k => {
      filter = k;
      render()
    },
    list: k => {
      listMode = k;
      render()
    },
    refresh: render,
    close: () => $('drawer').close(),
    detail: showDetail,
    source: showSource,
    how: rules,
    history: () => modal('复核历史', history(item())),
    review: showReview,
    audit: () => modal('运行记录', `<p class="sub">${esc(item().diagnosis.inspection_id)}　·　时间为 UTC，耗时包括首次模型加载。</p>${item().audit.map((step,i)=>`<details><summary>${i+1}. ${esc(nodeTitles[step.node])}　${num(step.ms,2)} ms ${step.exception?'· 异常':''}</summary>${pretty(step)}</details>`).join('')}`),
    query: t => waitFor('正在查找相关条款', () => findSources(t)),
    clear: () => findSources(''),
    event: k => waitFor('正在读取检测证据', () => openEvent(k)),
    rerun: () => waitFor('正在运行本机检测模型', () => runRequest('/demo/' + selected)),
    report: () => waitFor('正在生成报告', async () => download(item().diagnosis.inspection_id + '-质检报告.html', await getReport(), 'text/html')),
    json: () => {
      const {
        report,
        ...evidence
      } = item();
      download(evidence.diagnosis.inspection_id + '.json', evidence)
    },
    bench: () => download('wo03-benchmark.json', {
      runs: data.runs,
      tests: data.tests,
      gate: data.gate
    }),
    config: () => download('measurement.example.json', data.example),
    example: () => {
      document.querySelector('[name=parameters]').value = JSON.stringify(data.example, null, 2)
    },
    single: () => download(currentData.sample_id + '.json', currentData)
  };
  document.addEventListener('click', e => {
    const node = e.target.closest('button[data-op]');
    if (node && !node.disabled && !pending) commands[node.dataset.op]?.(node.dataset.value)
  });
  document.addEventListener('submit', e => {
    e.preventDefault();
    const form = e.target,
      fd = new FormData(form);
    if (form.id === 'knowledge') return commands.query(fd.get('q'));
    if (form.id === 'submitTask') return waitFor('正在分析检测文件', () => uploadRequest(form));
    if (form.id === 'reviewForm' && live) return waitFor('正在追加复核意见', async () => {
      const key = live.diagnosis.inspection_id;
      const entry = {
        ...Object.fromEntries(fd.entries()),
        previous_sequence: live.review_history.length
      };
      live.review_history = await api(eventPath(key) + '/review', postJSON(entry));
      $('drawer').close();
      render();
      toast('已追加复核意见，原始判定保持不变。')
    });
  });
  render();
  // Only a loopback server is allowed to receive local inspection files.
  if (['http:', 'https:'].includes(location.protocol) && ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)) api('/health').then(r => {
    if (r?.scope !== 'verification' || !r.local_resources || r.equipment_release !== false) return;
    health = r;
    listMode = 'service';
    $('connection').textContent = '本机服务已连接';
    $('connection').classList.add('online');
    if (page !== 'kb' || !query) render()
  }).catch(() => {});
})();
