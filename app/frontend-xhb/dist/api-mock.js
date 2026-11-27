/* 静态预览模式 v2：没有 8765 后端时，用内存仓库 + 任务生命周期模拟跑通全部界面流程。
 *
 * - 默认启用：打开 http://127.0.0.1:5173/ 即可"无后端体验"整个软件
 * - 想连真实后端：URL 加 ?nomock，或 localStorage.setItem('__szr_no_mock__','1')
 * - 生成类任务（视频/配音/字幕/超清…）是**模拟完成**：几秒后变 complete，
 *   结果指向 dist/placeholder/ 下的占位媒体（测试图/测试视频/正弦音）。
 *   这是"体验界面流程"，不是真生成。
 * - 所有数据在内存里，刷新页面即重置。
 *
 * 接口结构对照 backend/ 下各模块真实返回（licensing/store/jobs/longstory/
 * tts_service/subtitle_service/upscale_rebuild/publish_service/publish_auto/
 * video_replicate/auto_assets/infinite_canvas），字段名保持一致。
 */
(function () {
  'use strict';
  if (/[?&]nomock\b/.test(location.search)) return;
  try { if (localStorage.getItem('__szr_no_mock__')) return; } catch (e) { /* ignore */ }

  /* 自动让位：真实后端（8765，经静态服务器的 /api 代理）在线就用真实接口，
   * 不装 mock。探测 /api/health（该端点不走授权中间件、无远程调用，很快）。
   * 后端离线时 xhr.status != 200 → 继续走下面的全功能 mock。 */
  try {
    var probe = new XMLHttpRequest();
    probe.open('GET', '/api/health', false); // 同步探测（本地代理，毫秒级）
    probe.send();
    if (probe.status === 200) {
      console.info('[api-mock] 检测到 8765 后端在线 → 使用真实接口（mock 不启用）。' +
        '离线后会自动回到全功能 mock。');
      return;
    }
  } catch (e) { /* 探测失败 → 走 mock */ }

  /* ================= 基础工具 ================= */
  function uid(n) {
    var out = '', bytes = new Uint8Array(n || 12);
    (self.crypto || window.crypto).getRandomValues(bytes);
    for (var i = 0; i < bytes.length; i++) out += ('0' + bytes[i].toString(16)).slice(-2);
    return out;
  }
  var nowSec = function () { return Date.now() / 1000; };
  var PH = { image: '/placeholder/image.png', video: '/placeholder/video.mp4', audio: '/placeholder/audio.wav' };
  var ALL_MODULES = ['same_style', 'interactive_avatar', 'narrative_comic',
    'basic_video', 'basic_image', 'ecommerce', 'music_mv'];
  var FREE_MODULES = ['basic_image', 'basic_video', 'tts', 'subtitles',
    'upscale', 'same_style', 'video_replicate'];

  function jsonResponse(body, status) {
    return new Response(JSON.stringify(body), {
      status: status || 200,
      headers: { 'Content-Type': 'application/json' },
    });
  }
  function jsonError(message, status) {
    return new Response(JSON.stringify({ detail: message }), {
      status: status || 400,
      headers: { 'Content-Type': 'application/json' },
    });
  }
  // 媒体文件端点：302 到占位文件（<img>/<video>/<a> 都会跟随）
  function mediaRedirect(kind) {
    var loc = kind === 'image' ? PH.image : kind === 'audio' ? PH.audio : PH.video;
    return new Response(null, { status: 302, headers: { Location: loc } });
  }

  /* ================= 内存仓库 ================= */
  var S = {
    settings: {},
    license: { activated: true, mode: 'permanent' },
    projects: {}, lastProject: null,
    jobs: {}, jobOrder: [],          // 全局任务队列
    ttsJobs: {}, ttsOrder: [],
    subJobs: {}, subOrder: [],
    subUploads: {},
    canvases: {},
    longstory: {},
    vr: {},
    upVideos: {}, upJobs: {}, upOrder: [],
    mediaAssets: {}, mediaJobs: {}, mediaOrder: [],
    autoAssets: {},
    publish: { drafts: [], records: [], materials: [], accounts: {}, autoGroups: [], autoRuns: [] },
  };

  /* ================= 任务模拟器 =================
   * queued → running（进度按比例爬升 0..100）→ complete。durationMs 到 complete。
   * onTick(job) 每次进度更新时回调；onDone(job) 完成时回调。 */
  function simulate(job, durationMs, onTick, onDone) {
    var total = Math.max(500, durationMs || 3000);
    var elapsed = 0;
    var timer = setInterval(function () {
      if (job.status === 'complete' || job.status === 'cancelled' || job.status === 'error') {
        clearInterval(timer);
        return;
      }
      elapsed += 400;
      if (job.status !== 'running') job.status = 'running';
      job.progress = Math.min(100, Math.round((elapsed / total) * 100));
      job.updated_at = nowSec();
      if (onTick) onTick(job);
      if (elapsed >= total) {
        job.status = 'complete';
        job.progress = 100;
        job.message = '完成';
        job.error = '';
        job.updated_at = nowSec();
        clearInterval(timer);
        if (onDone) onDone(job);
      }
    }, 400);
    // 第一个 tick 前先把状态从 queued 切到 running，避免界面一直"排队中"
    setTimeout(function () {
      if (job.status === 'queued') { job.status = 'running'; job.message = job.message || '运行中'; }
    }, 300);
  }

  /* ================= 项目文档（对照 store.new_project + main.public_project） ================= */
  function newProjectDoc(name, moduleType) {
    moduleType = moduleType && ALL_MODULES.indexOf(moduleType) >= 0 ? moduleType : 'interactive_avatar';
    var ts = new Date().toISOString();
    var doc = {
      version: 1, id: uid(12), name: String(name || '未命名项目').slice(0, 60),
      module_type: moduleType, created_at: ts, updated_at: ts, revision: 0,
      status: 'draft', step: 1, recovered: false, auto_subtitle: true,
      script: '', audio: null, audio_duration: 0,
      style_mode: 'live_action', style_description: '', subject_description: '',
      style_reference_summary: '', character_reference: null, style_reference: null,
      relay_skill: 'none', relay_reference_images: [], relay_reference_audios: [],
      relay_copy: '', relay_script: '', relay_story_description: '',
      basic_video_mode: 'text_to_video', basic_video_slot_index: 1,
      basic_video_slots: {}, basic_prompt: '', basic_optimized_prompt: '',
      basic_optimized_source: '', basic_duration: 5.0,
      basic_reference_images: [], basic_reference_audios: [], basic_video_result: null,
      basic_image_prompt: '', basic_image_references: [], basic_image_result: null,
      basic_image_slots: {}, global_prompt: '',
      shots: [], storyboard_groups: [],
      product_reference: null, ecom_grid: [], ecom_grid_sheet: null,
      ecom_selected_index: null, ecom_selected_image: null, ecom_framing: 'waist_up',
      ecom_style: '', ecom_segments: [], ecom_video: null, ecom_final_revision: 0,
      ecom_replicate: {}, same_style: {},
      generation: {
        aspect: moduleType === 'seamless_relay' || moduleType === 'basic_video' || moduleType === 'basic_image' ? '16:9' : '9:16',
        resolution: '720p',
        h3: { two_pass: true, first_steps: 6, second_steps: 4, final_mp: 0.9, first_mp: null,
          drama: true, drama_strength: 0.35, action: false, action_loras: {} },
        steps: 8, lora_strength: 1.0, video_quality: 'balanced',
        style_lora: { id: 'cinematic_v04', enabled: false, strength: 0.2 },
        auto_concat: true, state: 'idle', message: '尚未开始',
        completed: 0, total: 0, active_shot: null,
      },
      final_video: null,
    };
    if (moduleType === 'basic_image') {
      for (var i = 1; i <= 9; i++) {
        doc.basic_image_slots[String(i)] = {
          index: i, prompt: '', aspect: '16:9', count: 1,
          references: [], results: [], error: '', generating: false, dirty: false,
        };
      }
    }
    S.projects[doc.id] = doc;
    S.lastProject = doc.id;
    return doc;
  }

  // 对照 main.public_project()：保留整个 generation（视图会读 aspect/resolution/steps 等），
  // 只补规范化的 h3；再把磁盘相对路径换成可访问 URL（静态预览里就是占位文件）
  function pubProject(doc) {
    var r = JSON.parse(JSON.stringify(doc));
    r.generation = Object.assign({}, r.generation || {}, {
      h3: {
        two_pass: true, first_steps: 6, second_steps: 4, final_mp: 0.9, first_mp: null,
        drama: true, drama_strength: 0.35, action: false, action_loras: {},
      },
    });
    function urlOf(rel) { return rel ? PH.video : null; }
    r.audio_url = (doc.audio ? PH.audio : null);
    r.character_reference_url = doc.character_reference ? PH.image : null;
    r.style_reference_url = doc.style_reference ? PH.image : null;
    r.product_reference_url = doc.product_reference ? PH.image : null;
    r.final_video_url = urlOf(doc.final_video);
    r.ecom_grid_sheet_url = doc.ecom_grid_sheet ? PH.image : null;
    r.ecom_selected_image_url = doc.ecom_selected_image ? PH.image : null;
    r.ecom_video_url = urlOf(doc.ecom_video);
    r.extra_subjects = [];
    r.ecom_segments = [];
    if (Array.isArray(doc.shots)) {
      r.shots = doc.shots.map(function (s) {
        var o = Object.assign({}, s);
        o.image_url = o.image ? PH.image : null;
        o.video_url = o.video ? PH.video : null;
        return o;
      });
    }
    return r;
  }

  function queueJob(kind, projectId, durationMs, onDone) {
    var job = {
      id: uid(12), project_id: projectId, kind: kind, tag: null,
      status: 'queued', progress: 0, message: '任务已创建', error: '',
      created_at: nowSec(), updated_at: nowSec(),
    };
    S.jobs[job.id] = job;
    S.jobOrder.push(job.id);
    simulate(job, durationMs, null, function () { if (onDone) onDone(job); });
    return job;
  }

  function finishProjectGeneration(doc) {
    doc.generation.state = 'complete';
    doc.generation.message = '生成完成（静态预览 · 模拟）';
    doc.generation.completed = doc.generation.total || 1;
    doc.final_video = 'final.mp4';
    if (doc.module_type === 'interactive_avatar' || doc.module_type === 'music_mv') {
      doc.audio = 'audio.wav';
      doc.audio_duration = 3.0;
    }
    doc.status = 'complete';
    doc.updated_at = new Date().toISOString();
  }

  /* ================= 各模块数据工厂 ================= */
  function newTtsJob(text, voiceId, voiceName, group) {
    var j = {
      id: uid(12), text: text, text_preview: String(text || '').slice(0, 40),
      voice_id: voiceId || 'default', voice_name: voiceName || '默认声线',
      lang: 'zh', speed: 1.0, beams: 2, group: group || '',
      emo: {}, status: 'queued', progress: 0.0, error: '',
      out: 'placeholder/audio.wav', created_at: nowSec(),
    };
    S.ttsJobs[j.id] = j;
    S.ttsOrder.push(j.id);
    // 模拟 2.5 秒完成（内部进度 0..100，GET 时换算成后端的 0..1）
    simulate(j, 2500, null, function () { j.finished_at = nowSec(); });
    return j;
  }

  function newSubJob(payload) {
    var j = {
      id: uid(12), status: 'queued', message: '排队中', progress: 0, error: '',
      project_id: (payload && payload.project_id) || '', name: '字幕任务',
      video_path: 'placeholder/video.mp4', script: (payload && payload.script) || '',
      lang: 'zh', duration: 3.0, confidence: 0.9, asr_text: '',
      cues: [], srt: '', ass: '', burned: false, burn_seconds: 0,
      created_at: nowSec(), finished_at: null,
      width: 1280, height: 720, align_ms: 0,
      batch_id: (payload && payload.batch_id) || null, batch_index: 0,
      batch_total: 0, batch_name: '', script_from_asr: false,
    };
    S.subJobs[j.id] = j;
    S.subOrder.push(j.id);
    return j;
  }

  function runSubAlign(job) {
    simulate(job, 3000, null, function () {
      job.asr_text = '（模拟识别）这是静态预览下的识别文本。';
      job.confidence = 0.92;
      job.cues = [
        { start: 0.0, end: 1.5, text: '这是静态预览' },
        { start: 1.5, end: 3.0, text: '下的识别文本' },
      ];
      job.srt = '1\n00:00:00,000 --> 00:00:01,500\n这是静态预览\n\n2\n00:00:01,500 --> 00:00:03,000\n下的识别文本\n';
      job.align_ms = 320;
    });
    job.status = 'running';
    job.message = '对齐中';
  }

  function runSubBurn(job) {
    simulate(job, 2500, null, function () {
      job.burned = true;
      job.burn_seconds = 3.0;
      job.finished_at = nowSec();
    });
    job.status = 'running';
    job.message = '烧录中';
  }

  function newVrProject(name, mode) {
    var p = {
      id: uid(12), name: String(name || '视频复刻').slice(0, 60), mode: mode || 'main_replace',
      status: 'draft', updated_at: nowSec(), segments: [],
      uploads: {}, results: {},
    };
    S.vr[p.id] = p;
    return p;
  }

  /* ================= 画布（对照 infinite_canvas.py） ================= */
  function newCanvasDoc(name) {
    var cid = uid(12);
    var c = {
      id: cid, name: String(name || '未命名画布').slice(0, 100) || '未命名画布',
      revision: 0, nodes: [], edges: [],
      viewport: { x: 80, y: 70, zoom: 1 },
      created_at: nowSec(), updated_at: nowSec(), status: 'active',
      history: [], hidden_results: [], jobs: {},
    };
    S.canvases[cid] = c;
    return c;
  }
  function canvasListItems() {
    return Object.keys(S.canvases).map(function (id) {
      var c = S.canvases[id];
      return {
        id: c.id, name: c.name, updated_at: c.updated_at, created_at: c.created_at,
        revision: c.revision, status: c.status || 'active', node_count: c.nodes.length,
        thumbnail: c.nodes && c.nodes.length ? PH.image : null, running_count: 0,
      };
    }).sort(function (a, b) { return b.updated_at - a.updated_at; });
  }

  // 对照 infinite_canvas.models()：image_region 必须让 prices[region] 为真，否则前端过滤后模型全空
  function modelsShape() {
    function opts(values, suffix) {
      return values.map(function (v) { return { value: v, label: suffix ? v + suffix : v }; });
    }
    return {
      images: [{
        id: 'local_moss', endpoint: 'local/moss-image',
        name: '本地出图 · MOSS', display_name: '本地出图 · MOSS',
        params: [
          { fieldKey: 'aspectRatio', type: 'LIST', defaultValue: '1:1', options: opts(['1:1', '3:2', '2:3', '5:4', '4:5', '16:9', '9:16', '21:9', '3:4', '4:3']) },
          { fieldKey: 'resolution', type: 'LIST', defaultValue: '1MP', options: opts(['1MP', '2MP', '4MP']) },
          { fieldKey: 'steps', type: 'LIST', defaultValue: '35', options: opts(['24', '35', '50', '80'], ' 步') },
        ],
        prices: {
          ai: { price: 0, currency: 'USD', priceText: '本地显卡运行 · 0$' },
          cn: { price: 0, currency: 'CNY', priceText: '本地显卡运行 · 0$' },
        },
      }],
      videos: [{
        id: 'local_h3', provider: 'local', name: 'MiniMax H3 · 本地开源',
        family: '本地开源模型', mode: 'reference', price: '本地运行 · 0$', checked_at: '2026-11-07',
      }],
      llm: {},
      image_region: 'ai', text_region: 'ai',
      image_ready: false, text_ready: false,
      loras: [], moss_loras: [],
      moss_local_ready: false, local_caption_ready: false, local_upscale_ready: false,
    };
  }

  /* ================= 授权（对照 licensing.status/_decorate/_result） ================= */
  function licenseStatus() {
    var active = S.license.activated;
    return {
      enforced: true, valid: active,
      mode: active ? S.license.mode : 'free',
      trial: false,
      machine_code: active ? 'XHB-STATIC-PREVIEW' : '----------------',
      features: active ? ['shuzhidaoyan'] : [],
      expires_at: null, offline_until: null, server_url: '',
      offline: false, error: active ? '' : '静态预览：本地模拟未激活态',
      tier: active ? 'full' : 'free',
      modules: active ? ALL_MODULES : FREE_MODULES,
      free_modules: FREE_MODULES,
      same_style_free_daily: 2, basic_video_free_daily: 3,
      upscale_free_daily: 2, video_replicate_free_daily: 1,
      free_tier: true,
    };
  }
  var FREE_DAILY = { same_style: 2, basic_video: 3, upscale: 2, video_replicate: 1 };

  /* ================= 路由表 =================
   * [method, 正则, handler(path, params, body)] → Response；返回 null 继续匹配。 */
  var R = [];
  function add(method, pattern, handler) {
    R.push([method, new RegExp(pattern), handler]);
  }

  /* ---- 授权 ---- */
  add('GET', '^/api/license/status$', function () { return jsonResponse(licenseStatus()); });
  add('POST', '^/api/license/activate$', function (p, m, body) {
    S.license.activated = true;
    S.license.mode = 'permanent';
    console.info('[api-mock] 模拟激活成功（静态预览）');
    return jsonResponse(licenseStatus());
  });
  add('GET', '^/api/license/announcement$', function () {
    return jsonResponse({
      available: false, enabled: false, revision: 0, title: '', body: '',
      download_url: '', latest_version: '', published_at: null,
      current_version: '2.26', update_available: false,
    });
  });
  add('GET', '^/api/license/quota$', function (p) {
    var feature = (p.match(/feature=([a-z_]+)/) || [])[1] || 'same_style';
    var limit = FREE_DAILY[feature] || 0;
    return jsonResponse({ feature: feature, used: 0, limit: limit, remaining: limit, reset_at: null, online: false });
  });

  /* ---- 健康 / 设置 / 引擎 ---- */
  add('GET', '^/api/health$', function () {
    return jsonResponse({
      ok: true, comfy_connected: false,
      comfy_message: '静态预览：ComfyUI 未启动',
      api_configured: false, rh_region: '', rh_llm_base: '', workflow_ready: true,
    });
  });
  add('POST', '^/api/comfy/reconnect$', function () {
    return jsonResponse({ ok: true, comfy_connected: false,
      comfy_message: '静态预览：ComfyUI 未启动', api_configured: false,
      rh_region: '', rh_llm_base: '', workflow_ready: true });
  });
  add('GET', '^/api/settings$', function () { return jsonResponse(S.settings); });
  add('PUT', '^/api/settings$', function (p, m, body) {
    S.settings = body && typeof body === 'object' ? body : {};
    return jsonResponse(S.settings);
  });

  /* ---- 创作项目（对照 store.new_project / main.public_project / jobs.submit） ---- */
  add('GET', '^/api/projects$', function () {
    return jsonResponse(Object.keys(S.projects).map(function (id) { return pubProject(S.projects[id]); }).reverse());
  });
  add('POST', '^/api/projects$', function (p, m, body) {
    var doc = newProjectDoc(body && body.name, body && body.module_type);
    return jsonResponse(pubProject(doc));
  });
  add('GET', '^/api/projects/latest$', function () {
    if (S.lastProject && S.projects[S.lastProject]) return jsonResponse(pubProject(S.projects[S.lastProject]));
    var doc = newProjectDoc('我的第一个数字人项目', 'interactive_avatar');
    return jsonResponse(pubProject(doc));
  });
  add('GET', '^/api/projects/([^/]+)$', function (p, m, body) {
    var doc = S.projects[m[1]];
    if (!doc) return jsonError('项目不存在', 404);
    return jsonResponse(pubProject(doc));
  });
  add('PUT', '^/api/projects/([^/]+)$', function (p, m, body) {
    var doc = S.projects[m[1]];
    if (!doc) return jsonError('项目不存在', 404);
    if (body && typeof body === 'object') {
      var keep = ['name', 'script', 'subject_description', 'style_description', 'global_prompt',
        'basic_prompt', 'basic_image_prompt', 'basic_duration', 'style_mode', 'generation', 'step'];
      for (var i = 0; i < keep.length; i++) if (body[keep[i]] !== undefined) doc[keep[i]] = body[keep[i]];
    }
    doc.revision += 1;
    doc.updated_at = new Date().toISOString();
    return jsonResponse(pubProject(doc));
  });
  add('DELETE', '^/api/projects/([^/]+)$', function (p, m, body) {
    delete S.projects[m[1]];
    if (S.lastProject === m[1]) S.lastProject = null;
    return jsonResponse({ ok: true });
  });
  add('POST', '^/api/projects/([^/]+)/generate$', function (p, m, body) {
    var doc = S.projects[m[1]];
    if (!doc) return jsonError('项目不存在', 404);
    doc.generation.state = 'running';
    doc.generation.message = '排队中';
    doc.generation.completed = 0;
    doc.generation.total = 1;
    var job = queueJob('generate', doc.id, 6000, function () { finishProjectGeneration(doc); });
    return jsonResponse(job);
  });
  add('POST', '^/api/projects/([^/]+)/concat$', function (p, m, body) {
    var doc = S.projects[m[1]];
    if (!doc) return jsonError('项目不存在', 404);
    var job = queueJob('concat', doc.id, 3000, function () {
      doc.final_video = 'final.mp4';
      doc.ecom_video = doc.module_type === 'ecommerce' ? 'ecom.mp4' : doc.ecom_video;
    });
    return jsonResponse(job);
  });
  add('POST', '^/api/projects/([^/]+)/optimize$', function (p, m, body) {
    return jsonResponse({ prompt: '（模拟）主体居中，电影级布光，材质清晰，动作连贯，画面稳定。' });
  });
  add('POST', '^/api/projects/([^/]+)/prepare-video-prompts$', function (p, m, body) {
    var doc = S.projects[m[1]];
    var arr = [];
    if (doc) {
      var n = doc.shots && doc.shots.length ? doc.shots.length : 1;
      for (var i = 0; i < n; i++) arr.push('（模拟）第 ' + (i + 1) + ' 段视频提示词…');
    }
    return jsonResponse({ prompts: arr.length ? arr : ['（模拟）视频提示词…'] });
  });
  add('POST', '^/api/projects/([^/]+)/export$', function (p, m, body) {
    var doc = S.projects[m[1]];
    return new Response(JSON.stringify(doc || {}, null, 2), {
      status: 200,
      headers: {
        'Content-Type': 'application/json',
        'Content-Disposition': 'attachment; filename="project-' + m[1] + '.json"',
      },
    });
  });
  add('POST', '^/api/projects/import$', function () { return jsonResponse({ ok: true }); });
  add('GET', '^/api/projects/[^/]+/storyboards$', function () { return jsonResponse([]); });
  add('GET', '^/api/projects/[^/]+/subjects/[^/]+$', function () { return jsonResponse({ id: '', name: '' }); });
  add('POST', '^/api/projects/[^/]+/shots/[^/]+/image-upload$', function (p, m, body) {
    return jsonResponse({ media_id: uid(8), url: PH.image, name: 'shot.png' });
  });
  add('POST', '^/api/projects/[^/]+/basic/image/slot/[^/]+/generate$', function (p, m, body) {
    var mm = p.match(/^\/api\/projects\/([^/]+)\/basic\/image\/slot\/([^/]+)\/generate$/);
    var doc = S.projects[mm[1]];
    var slotKey = String(mm[2]);
    if (doc && doc.basic_image_slots) {
      doc.basic_image_slots[slotKey] = doc.basic_image_slots[slotKey] || {
        index: Number(slotKey), prompt: '', aspect: '16:9', count: 1,
        references: [], results: [], error: '', generating: false, dirty: false,
      };
      doc.basic_image_slots[slotKey].generating = true;
      doc.basic_image_slots[slotKey].error = '';
      doc.updated_at = new Date().toISOString();
      simulate({ status: 'running', progress: 0 }, 2500, null, function () {
        var slot = doc.basic_image_slots[slotKey];
        slot.results = (slot.results || []).concat('r' + uid(4));
        slot.generating = false;
        doc.updated_at = new Date().toISOString();
      });
    }
    var job = queueJob('basic_image_slot', mm[1], 2500);
    return jsonResponse(job);
  });
  add('GET', '^/api/projects/[^/]+/basic/image/slot/[^/]+/result/[^/]+$', function (p, m, body) { return mediaRedirect('image'); });
  add('POST', '^/api/projects/[^/]+/basic/video/[^/]+/slot/[^/]+/generate$', function (p, m, body) {
    // URL: /api/projects/{id}/basic/video/{mode}/slot/{index}/generate
    var mm = p.match(/^\/api\/projects\/([^/]+)\/basic\/video\/([^/]+)\/slot\/([^/]+)\/generate$/);
    var doc = S.projects[mm[1]];
    var mode = mm[2], slotKey = String(mm[3]);
    var job = null;
    if (doc) {
      doc.basic_video_slots = doc.basic_video_slots || {};
      doc.basic_video_slots[mode] = doc.basic_video_slots[mode] || {};
      doc.basic_video_slots[mode][slotKey] = Object.assign(
        { index: Number(slotKey), prompt: '', optimized_prompt: '', optimized_source: '',
          duration: 5, references: [], audios: [], videos: [],
          generating: false, result: null, result_url: null,
          status: 'queued', error: '', batch_results: [] },
        doc.basic_video_slots[mode][slotKey] || {}
      );
      doc.basic_video_slots[mode][slotKey].generating = true;
      doc.updated_at = new Date().toISOString();
      job = queueJob('basic_video_slot', doc.id, 4000, function (jb) {
        jb.result = 'basic_results/' + mode + '_' + slotKey + '.mp4';
        jb.result_url = PH.video;
        jb.batch_results = [];
        var slot = (doc.basic_video_slots[mode] || {})[slotKey];
        if (slot) {
          slot.generating = false;
          slot.status = 'complete';
          slot.result = jb.result;
          slot.result_url = jb.result_url;
          slot.error = '';
        }
        doc.updated_at = new Date().toISOString();
      });
    }
    return jsonResponse(job || queueJob('basic_video_slot', mm[1], 4000));
  });
  add('POST', '^/api/projects/[^/]+/basic/video/[^/]+/slot/[^/]+/optimize$', function (p, m, body) {
    return jsonResponse({ prompt: '（模拟）优化后的视频提示词…' });
  });
  add('GET', '^/api/projects/[^/]+/basic/video/[^/]+/slot/[^/]+/reference-[^/]+/[^/]+$', function (p) { return mediaRedirect('image'); });
  add('POST', '^/api/projects/[^/]+/basic/.*$', function (p, m, body) {
    // basic 模块其它子端点：素材引用/替换 → 回占位 URL
    return jsonResponse({ ok: true, url: /image|reference/.test(p) ? PH.image : PH.video });
  });
  add('POST', '^/api/projects/[^/]+/ecommerce/.*$', function (p, m, body) {
    var mm = p.match(/^\/api\/projects\/([^/]+)\/ecommerce\/(grid|generate|replicate\/run)$/);
    var doc = mm && S.projects[mm[1]];
    if (doc) {
      if (mm[2] === 'grid') doc.ecom_grid = [{ index: 0, path: 'ecom/grid.png' }];
      if (mm[2] === 'generate' || mm[2] === 'replicate/run') doc.ecom_video = 'ecom.mp4';
      doc.updated_at = new Date().toISOString();
    }
    return jsonResponse({ ok: true });
  });
  add('GET', '^/api/projects/[^/]+/media/.*$', function (p) {
    return mediaRedirect(/image|\.png|\.jpg|\.jpeg|grid|sheet/.test(p) && !/video|mp4/.test(p) ? 'image'
      : /audio|wav|mp3/.test(p) ? 'audio' : 'video');
  });
  add('POST', '^/api/projects/[^/]+/refresh-static-prompts$', function () { return jsonResponse({ ok: true }); });
  add('POST', '^/api/projects/[^/]+/clear-step$', function () { return jsonResponse({ ok: true }); });

  /* ---- 全局任务队列（对照 jobs.py） ---- */
  add('GET', '^/api/render-progress$', function () {
    // 画布在有待渲染任务时会每秒轮询这里；静态预览没有真实渲染进程
    return jsonResponse({ connected: false, active: null, tasks: [] });
  });
  add('GET', '^/api/job-queue$', function () {
    return jsonResponse(S.jobOrder.map(function (id) { return S.jobs[id]; }).filter(function (j) {
      return j.status === 'queued' || j.status === 'running' || j.status === 'complete';
    }));
  });
  add('GET', '^/api/jobs/([^/]+)$', function (p, m) {
    var job = S.jobs[m[1]];
    if (!job) return jsonError('任务不存在', 404);
    return jsonResponse(job);
  });
  add('POST', '^/api/jobs/([^/]+)/stop$', function (p, m) {
    var job = S.jobs[m[1]];
    if (job && (job.status === 'queued' || job.status === 'running')) {
      job.status = 'cancelled';
      job.message = '已取消';
      job.error = '';
    }
    return jsonResponse(job || { id: m[1], status: 'cancelled' });
  });

  /* ---- 长篇剧情（对照 longstory.py） ---- */
  var LONGSTORY_STATUS = {
    comfy_online: false,
    ai_configured: false,
    limits: { min_seconds: 4.0, max_seconds: 15.0, max_segments: 40 },
    running: [],
    options: {
      aspects: ['16:9', '9:16', '21:9', '1:1', '3:4', '4:3'],
      resolutions: ['360p', '480p', '540p', '720p', '900p', '1080p'],
      qualities: [{ value: 'fusion', label: 'H3 融合版', hint: 'b25–49，SelfLift 两阶段采样' }],
      steps: [4, 6, 8, 10],
    },
  };
  function newLongstoryDoc(payload) {
    var p = {
      id: uid(12),
      name: String((payload && payload.name) || '未命名长片').trim().slice(0, 60) || '未命名长片',
      mode: (payload && payload.mode) || 'drama',
      chain_engine: 'legacy',
      story: (payload && payload.story) || '',
      segment_seconds: 8.0, aspect: '16:9', resolution: '480p',
      video_quality: 'balanced',
      h3: { two_pass: false, first_steps: 6, second_steps: 4, final_mp: 0.9, first_mp: null,
        drama: true, drama_strength: 0.35, action: false, action_loras: {} },
      steps: 8, lora_strength: 1.0,
      refs: { images: [], audios: [] },
      segments: [], created_at: nowSec(), updated_at: nowSec(),
      generation: { status: 'idle', progress: 0.0, message: '', active_index: null },
      output_name: '',
    };
    S.longstory[p.id] = p;
    return p;
  }
  function longstoryListItem(p) {
    var segs = p.segments || [];
    return {
      id: p.id, name: p.name, mode: p.mode, updated_at: p.updated_at,
      segment_count: segs.length,
      done: segs.filter(function (s) { return s.status === 'done'; }).length,
      output_name: p.output_name || '',
      generation: p.generation || {},
    };
  }
  add('GET', '^/api/longstory/status$', function () { return jsonResponse(LONGSTORY_STATUS); });
  add('GET', '^/api/longstory/projects$', function () {
    return jsonResponse(Object.keys(S.longstory).map(function (id) { return longstoryListItem(S.longstory[id]); }));
  });
  add('POST', '^/api/longstory/projects$', function (p, m, body) {
    var doc = newLongstoryDoc(body);
    return jsonResponse(doc);
  });
  add('GET', '^/api/longstory/projects/([^/]+)$', function (p, m) {
    var doc = S.longstory[m[1]];
    if (!doc) return jsonError('长片项目不存在', 404);
    return jsonResponse(doc);
  });
  add('DELETE', '^/api/longstory/projects/([^/]+)$', function (p, m) {
    delete S.longstory[m[1]];
    return jsonResponse({ ok: true });
  });
  add('POST', '^/api/longstory/projects/([^/]+)/plan$', function (p, m) {
    var doc = S.longstory[m[1]];
    if (!doc) return jsonError('长片项目不存在', 404);
    doc.segments = [1, 2].map(function (i) {
      return { index: i, prompt: '（模拟）第 ' + i + ' 段剧情…', status: 'pending', media: null };
    });
    doc.updated_at = nowSec();
    return jsonResponse({ ok: true, segments: doc.segments });
  });
  add('POST', '^/api/longstory/projects/([^/]+)/generate$', function (p, m) {
    var doc = S.longstory[m[1]];
    if (!doc) return jsonError('长片项目不存在', 404);
    var sim = { id: uid(8), status: 'queued', progress: 0.0, message: '排队中', project_id: doc.id };
    doc.generation = { status: 'running', progress: 0.0, message: '生成中（模拟）', active_index: 0 };
    simulate(sim, 5000, function (j) {
      doc.generation.progress = j.progress / 100;
      doc.generation.active_index = Math.min((j.progress / 50) | 0, doc.segments.length - 1);
    }, function (j) {
      doc.segments = doc.segments.map(function (s) {
        s.status = 'done';
        s.media = 'segments/' + s.index + '.mp4';
        return s;
      });
      doc.generation = { status: 'complete', progress: 1.0, message: '完成（模拟）', active_index: null };
      doc.output_name = doc.name + '.mp4';
      doc.updated_at = nowSec();
    }, 25);
    return jsonResponse({ job: sim, generation: doc.generation });
  });
  add('POST', '^/api/longstory/projects/[^/]+/(cancel|clear|plan/cancel|manual-plan|export|segments/.*)$', function (p, m, body) {
    var mm = p.match(/^\/api\/longstory\/projects\/([^/]+)\/(.+)$/);
    var doc = mm && S.longstory[mm[1]];
    if (doc && mm[2].indexOf('cancel') === 0) {
      doc.generation = { status: 'idle', progress: 0, message: '已取消', active_index: null };
    }
    if (doc && mm[2] === 'clear') {
      doc.segments = [];
      doc.output_name = '';
    }
    if (doc && mm[2] === 'export') {
      return new Response(JSON.stringify(doc, null, 2), {
        status: 200,
        headers: { 'Content-Type': 'application/json',
          'Content-Disposition': 'attachment; filename="longstory-' + doc.id + '.json"' },
      });
    }
    if (doc && mm[2] === 'manual-plan') {
      return jsonResponse({ plan: doc.segments || [] });
    }
    return jsonResponse({ ok: true });
  });
  add('GET', '^/api/longstory/projects/[^/]+/segments$', function (p, m) {
    var mm = p.match(/^\/api\/longstory\/projects\/([^/]+)\/segments$/);
    var doc = mm && S.longstory[mm[1]];
    return jsonResponse((doc && doc.segments) || []);
  });
  add('GET', '^/api/longstory/projects/[^/]+/.*file.*$', function (p) {
    return mediaRedirect(/image|png|jpg/.test(p) ? 'image' : 'video');
  });
  add('POST', '^/api/longstory/import$', function () { return jsonResponse({ ok: true }); });

  /* ---- 成片列表（字幕 / 发布共用；对照 subtitle_service.list_videos） ---- */
  function completedVideos() {
    var items = [];
    // 外部上传
    Object.keys(S.subUploads).forEach(function (id) {
      var u = S.subUploads[id];
      items.push({
        project_id: 'upload::' + id, upload_id: id, name: u.name, module_type: '',
        script: '', video_path: u.name, duration: u.duration || 3.0,
        updated_at: String(u.created_at || ''), external: true, url: PH.video,
      });
    });
    // 项目成片：final / ecom / 批量视频槽位结果
    Object.keys(S.projects).forEach(function (id) {
      var d = S.projects[id];
      if (d.final_video) {
        items.push({ project_id: id, name: d.name + '（成片）', module_type: d.module_type,
          script: d.script || '', video_path: d.final_video, duration: 3.0,
          updated_at: d.updated_at || '', url: PH.video });
      }
      if (d.ecom_video) {
        items.push({ project_id: id, name: d.name + '（电商）', module_type: 'ecommerce',
          script: '', video_path: d.ecom_video, duration: 3.0,
          updated_at: d.updated_at || '', url: PH.video });
      }
      var slots = d.basic_video_slots || {};
      Object.keys(slots).forEach(function (mode) {
        Object.keys(slots[mode] || {}).forEach(function (sk) {
          var slot = slots[mode][sk];
          if (slot && slot.result) {
            items.push({
              project_id: id, name: d.name + ' · ' + mode + ' 模块' + sk, module_type: 'basic_video',
              script: slot.prompt || '', video_path: slot.result, duration: slot.duration || 3.0,
              updated_at: d.updated_at || '', url: PH.video,
            });
          }
        });
      });
    });
    return items;
  }

  /* ---- 智能配音（对照 tts_service.py） ---- */
  add('GET', '^/api/tts/status$', function () {
    return jsonResponse({
      concurrency: 1, running: 0, queued: 0, workers: 0,
      model_ready: false, video_busy: false, idle_seconds: 300,
      out_dir: '', precision: '', actual_precision: '',
      mode_note: '静态预览：TTS 引擎未加载', gpu: '', vram: 0.0, bf16_ok: false,
    });
  });
  add('POST', '^/api/tts/synthesize$', function (p, m, body) {
    var items = body && body.items;
    if (typeof items === 'string' || !Array.isArray(items)) {
      items = [{ text: body && body.text, voice_id: body && body.voice_id,
        speed: body && body.speed, beams: body && body.beams, lang: body && body.lang }];
    }
    var created = [];
    (items || []).forEach(function (item) {
      var text = String((item && item.text) || '').trim();
      if (!text) return;
      var j = newTtsJob(text, item.voice_id, item.voice_name, item.group);
      created.push(j);
    });
    return jsonResponse({ jobs: created });
  });
  add('GET', '^/api/tts/jobs$', function (p) {
    return jsonResponse(S.ttsOrder.slice().reverse().map(function (id) {
      var j = S.ttsJobs[id];
      // progress 换算成 0..1（后端 _public_job 保留原始 0..1）
      return Object.assign({}, j, { progress: Math.min(1, (j.progress || 0) / 100) },
        j.status === 'complete' ? { finished_at: j.updated_at } : {});
    }));
  });
  add('GET', '^/api/tts/jobs/([^/]+)/audio$', function (p) { return mediaRedirect('audio'); });
  add('GET', '^/api/tts/jobs/([^/]+)$', function (p, m) {
    var j = S.ttsJobs[m[1]];
    if (!j) return jsonError('任务不存在', 404);
    return jsonResponse(Object.assign({}, j, { progress: Math.min(1, (j.progress || 0) / 100) }));
  });
  add('POST', '^/api/tts/jobs/([^/]+)/cancel$', function (p, m) {
    var j = S.ttsJobs[m[1]];
    if (j && j.status !== 'complete') { j.status = 'cancelled'; j.error = '已取消'; }
    return jsonResponse(j || { id: m[1], status: 'cancelled' });
  });
  add('DELETE', '^/api/tts/jobs/([^/]+)$', function (p, m) {
    delete S.ttsJobs[m[1]];
    S.ttsOrder = S.ttsOrder.filter(function (id) { return id !== m[1]; });
    return jsonResponse({ removed: 1 });
  });
  add('POST', '^/api/tts/jobs/clear-all$', function () {
    var n = S.ttsOrder.length;
    S.ttsJobs = {}; S.ttsOrder = [];
    return jsonResponse({ removed: n });
  });
  add('POST', '^/api/tts/jobs/clear$', function (p, m, body) {
    var n = S.ttsOrder.length;
    S.ttsJobs = {}; S.ttsOrder = [];
    return jsonResponse({ removed: n });
  });
  add('POST', '^/api/tts/jobs/clear-group$', function (p, m, body) {
    var group = body && body.group;
    var removed = 0;
    S.ttsOrder = S.ttsOrder.filter(function (id) {
      if (S.ttsJobs[id].group === group) { delete S.ttsJobs[id]; removed++; return false; }
      return true;
    });
    return jsonResponse({ removed: removed });
  });
  add('POST', '^/api/tts/precision$', function (p, m, body) {
    return jsonResponse({ precision: (body && body.precision) || 'auto' });
  });
  add('POST', '^/api/tts/reveal$', function () { return jsonResponse({}); });
  add('GET', '^/api/tts/voices/([^/]+)/audio$', function (p) { return mediaRedirect('audio'); });
  add('GET', '^/api/tts/voices/([^/]+)$', function (p, m) {
    return jsonResponse({ id: m[1], name: m[1], lang: 'zh' });
  });
  add('GET', '^/api/tts/voices$', function () {
    return jsonResponse({
      builtin: [{ id: 'default', name: '默认声线（模拟）', lang: 'zh' }],
      bank: [], user: [],
    });
  });

  /* ---- AI 上字幕（对照 subtitle_service.py） ---- */
  var SUB_STYLE_DEFAULT = {
    font: 'SimHei', size_pct: 5.0, color: '#FFFFFF', outline_color: '#000000',
    outline: 2.0, shadow: 0.0, position: 'bottom', margin_pct: 6.0,
    max_chars: 14, line_spacing: 0.0, letter_spacing: 0.0, bold: false,
  };
  var subStyle = Object.assign({}, SUB_STYLE_DEFAULT);
  add('GET', '^/api/subtitles/status$', function () {
    return jsonResponse({
      model: '', model_ready: false, fonts: [], bold_fonts: [], default_font: 'SimHei',
      style: subStyle, video_gate_active: false,
      jobs: S.subOrder.length,
    });
  });
  add('GET', '^/api/subtitles/videos$', function () {
    return jsonResponse({ videos: completedVideos() });
  });
  add('POST', '^/api/subtitles/upload$', function (p, m, body) {
    var up = {
      upload_id: uid(10), name: '上传视频.mp4', duration: 3.0,
      width: 1280, height: 720, url: PH.video, created_at: nowSec(),
    };
    S.subUploads[up.upload_id] = up;
    return jsonResponse(up);
  });
  add('GET', '^/api/subtitles/uploads/([^/]+)/file$', function (p) { return mediaRedirect('video'); });
  add('GET', '^/api/subtitles/uploads/([^/]+)$', function (p, m) {
    var up = S.subUploads[m[1]];
    if (!up) return jsonError('上传不存在', 404);
    return jsonResponse(up);
  });
  add('GET', '^/api/subtitles/jobs$', function () {
    return jsonResponse(S.subOrder.slice().reverse().map(function (id) { return S.subJobs[id]; }));
  });
  add('POST', '^/api/subtitles/jobs$', function (p, m, body) {
    var j = newSubJob(body || {});
    runSubAlign(j);
    return jsonResponse(j);
  });
  add('GET', '^/api/subtitles/jobs/([^/]+)/file/.*$', function (p) {
    return mediaRedirect('video');
  });
  add('POST', '^/api/subtitles/jobs/([^/]+)/align$', function (p, m) {
    var j = S.subJobs[m[1]];
    if (j && !j.burned) runSubAlign(j);
    return jsonResponse(j || newSubJob({}));
  });
  add('POST', '^/api/subtitles/jobs/([^/]+)/burn$', function (p, m) {
    var j = S.subJobs[m[1]];
    if (!j) j = newSubJob({});
    runSubBurn(j);
    return jsonResponse(j);
  });
  add('DELETE', '^/api/subtitles/jobs/([^/]+)$', function (p, m) {
    delete S.subJobs[m[1]];
    S.subOrder = S.subOrder.filter(function (id) { return id !== m[1]; });
    return jsonResponse({ removed: 1 });
  });
  add('POST', '^/api/subtitles/jobs/clear$', function () {
    var n = S.subOrder.length;
    S.subJobs = {}; S.subOrder = [];
    return jsonResponse({ removed: n });
  });
  add('GET', '^/api/subtitles/jobs/([^/]+)$', function (p, m) {
    var j = S.subJobs[m[1]];
    if (!j) return jsonError('任务不存在', 404);
    return jsonResponse(j);
  });
  add('POST', '^/api/subtitles/batch/([^/]+)/(align|burn)$', function (p, m, body) {
    var j = newSubJob({ batch_id: m[1] });
    if (m[2] === 'align') runSubAlign(j); else runSubBurn(j);
    return jsonResponse(j);
  });
  add('POST', '^/api/subtitles/batch/([^/]+)/delete$', function () { return jsonResponse({ removed: 0 }); });
  add('POST', '^/api/subtitles/batch$', function (p, m, body) {
    var jobs = [];
    var items = (body && body.items) || (body && body.videos) || [];
    if (!Array.isArray(items) || !items.length) items = [{}];
    items.forEach(function (it) {
      var j = newSubJob(Object.assign({ batch_id: uid(8) }, it));
      runSubAlign(j);
      jobs.push(j);
    });
    return jsonResponse({ jobs: jobs });
  });
  add('GET', '^/api/subtitles/style$', function () { return jsonResponse(subStyle); });
  add('PUT', '^/api/subtitles/style$', function (p, m, body) {
    if (body && typeof body === 'object') {
      for (var k in SUB_STYLE_DEFAULT) if (body[k] !== undefined) subStyle[k] = body[k];
    }
    return jsonResponse(subStyle);
  });

  /* ---- 超清重塑（对照 upscale_rebuild.py） ---- */
  add('GET', '^/api/upscale/status$', function () {
    return jsonResponse({
      comfy_online: false, nodes_ready: false, ready: false,
      missing: ['静态预览：ComfyUI 未启动（超清需本地显卡）'],
      resources: {}, active_jobs: 0,
      factors: {}, calibration_samples: 0,
      calibration_tiles: { '512': 0, '256': 0, '128': 0 },
    });
  });
  add('GET', '^/api/upscale/videos$', function () {
    return jsonResponse(Object.keys(S.upVideos).map(function (id) { return S.upVideos[id]; }));
  });
  add('POST', '^/api/upscale/upload$', function (p, m, body) {
    var v = {
      id: uid(10), name: '上传视频.mp4', path: PH.video, created_at: nowSec(),
      duration: 3.0, width: 1280, height: 720, fps: 24, url: PH.video,
    };
    S.upVideos[v.id] = v;
    return jsonResponse(v);
  });
  add('GET', '^/api/upscale/videos/([^/]+)/file$', function (p) { return mediaRedirect('video'); });
  add('PATCH', '^/api/upscale/videos/([^/]+)/settings$', function (p, m, body) {
    var v = S.upVideos[m[1]];
    if (v && body) Object.assign(v, body);
    return jsonResponse(v || {});
  });
  add('DELETE', '^/api/upscale/videos/([^/]+)$', function (p, m) {
    delete S.upVideos[m[1]];
    return jsonResponse({ removed: 1 });
  });
  add('POST', '^/api/upscale/estimate$', function (p, m, body) {
    return jsonResponse({ seconds: 30, note: '（模拟估算）' });
  });
  add('POST', '^/api/upscale/jobs$', function (p, m, body) {
    var j = {
      id: uid(12), video_id: (body && body.video_id) || '', name: '超清任务',
      status: 'queued', progress: 0, message: '任务已创建', error: '',
      created_at: nowSec(), updated_at: nowSec(),
      settings: (body && body.settings) || {},
    };
    S.upJobs[j.id] = j;
    S.upOrder.push(j.id);
    simulate(j, 4000, null, function () { j.output = 'jobs/' + j.id + '/out.mp4'; });
    return jsonResponse(j);
  });
  add('GET', '^/api/upscale/jobs$', function () {
    return jsonResponse(S.upOrder.slice().reverse().map(function (id) { return S.upJobs[id]; }));
  });
  add('GET', '^/api/upscale/jobs/([^/]+)/file$', function (p) { return mediaRedirect('video'); });
  add('GET', '^/api/upscale/jobs/([^/]+)/source$', function (p) { return mediaRedirect('video'); });
  add('POST', '^/api/upscale/jobs/([^/]+)/cancel$', function (p, m) {
    var j = S.upJobs[m[1]];
    if (j && j.status !== 'complete') { j.status = 'cancelled'; j.message = '已取消'; }
    return jsonResponse(j || { id: m[1], status: 'cancelled' });
  });
  add('DELETE', '^/api/upscale/jobs/([^/]+)$', function (p, m) {
    delete S.upJobs[m[1]];
    S.upOrder = S.upOrder.filter(function (id) { return id !== m[1]; });
    return jsonResponse({ removed: 1 });
  });
  add('GET', '^/api/upscale/jobs/([^/]+)$', function (p, m) {
    var j = S.upJobs[m[1]];
    if (!j) return jsonError('任务不存在', 404);
    return jsonResponse(j);
  });

  /* ---- 一键发布（对照 publish_service / publish_auto） ---- */
  function publishVideos() {
    var vids = Object.keys(S.projects).map(function (id) {
      var d = S.projects[id];
      if (!d.final_video && !d.ecom_video) return null;
      return {
        project_id: d.id, name: d.name, video_path: d.ecom_video || d.final_video,
        url: PH.video, duration: 3.0, created_at: d.created_at,
      };
    }).filter(Boolean);
    vids = vids.concat(Object.keys(S.upVideos).map(function (id) {
      var v = S.upVideos[id];
      return { project_id: 'upscale_' + id, name: v.name, video_path: v.path,
        url: PH.video, duration: v.duration || 3.0, created_at: v.created_at };
    }));
    return vids;
  }
  add('GET', '^/api/publish/status$', function () {
    return jsonResponse({
      platforms: [], accounts: S.publish.accounts,
      records: S.publish.records.slice(0, 100), config_path: '',
    });
  });
  add('GET', '^/api/publish/videos$', function () {
    return jsonResponse({ videos: publishVideos(), materials: S.publish.materials });
  });
  add('GET', '^/api/publish/drafts$', function () { return jsonResponse(S.publish.drafts); });
  add('POST', '^/api/publish/drafts$', function (p, m, body) {
    var d = { id: uid(10), created_at: nowSec(), updated_at: nowSec(),
      title: (body && body.title) || '未命名草稿', body: (body && body.body) || '',
      project_id: (body && body.project_id) || '' };
    S.publish.drafts.push(d);
    return jsonResponse(d);
  });
  add('GET', '^/api/publish/records$', function () { return jsonResponse(S.publish.records); });
  add('POST', '^/api/publish/records$', function (p, m, body) {
    var r = { id: uid(10), created_at: nowSec(), platform: (body && body.platform) || '',
      status: 'success', note: '（静态预览模拟）', title: (body && body.title) || '' };
    S.publish.records.push(r);
    return jsonResponse(r);
  });
  add('DELETE', '^/api/publish/records/([^/]+)$', function (p, m) {
    S.publish.records = S.publish.records.filter(function (r) { return r.id !== m[1]; });
    return jsonResponse({ removed: 1 });
  });
  add('POST', '^/api/publish/folder$', function (p, m, body) {
    return jsonResponse({ path: (body && body.path) || '' });
  });
  add('POST', '^/api/publish/materials$', function (p, m, body) {
    var mat = { id: uid(10), name: '素材.mp4', url: PH.video, kind: 'video', created_at: nowSec() };
    S.publish.materials.push(mat);
    return jsonResponse(mat);
  });
  add('POST', '^/api/publish/materials/delete$', function (p, m, body) {
    S.publish.materials = S.publish.materials.filter(function (x) { return x.id !== (body && body.id); });
    return jsonResponse({ removed: 1 });
  });
  add('POST', '^/api/publish/copy/ai$', function (p, m, body) {
    return jsonResponse({
      text: '（模拟文案）三分钟看懂这款产品的三个亮点，本地开源 H3 生成，画质超清。#数字人 #AI创作 #短视频',
    });
  });
  add('POST', '^/api/publish/cover/ai$', function (p, m, body) {
    return jsonResponse({ job_id: uid(10), image: PH.image, status: 'complete' });
  });
  add('POST', '^/api/publish/cover/ai/cancel$', function () { return jsonResponse({ ok: true }); });
  add('GET', '^/api/publish/cover/preview$', function () { return mediaRedirect('image'); });
  add('GET', '^/api/publish/video/preview$', function () { return mediaRedirect('video'); });
  add('POST', '^/api/publish/subtitles/cleanup$', function () { return jsonResponse({ removed: 0 }); });
  add('GET', '^/api/publish/auto/status$', function () {
    return jsonResponse({
      engine: { ready: false, name: '', path: '' },
      groups: S.publish.autoGroups || [], opened: {},
      platforms: [],
    });
  });
  add('GET', '^/api/publish/auto/groups$', function () { return jsonResponse(S.publish.autoGroups || []); });
  add('POST', '^/api/publish/auto/groups$', function (p, m, body) {
    S.publish.autoGroups = S.publish.autoGroups || [];
    var g = { id: uid(10), name: (body && body.name) || '新分组', platforms: (body && body.platforms) || [], accounts: [] };
    S.publish.autoGroups.push(g);
    return jsonResponse(g);
  });
  add('POST', '^/api/publish/auto/groups/([^/]+)/delete$', function (p, m) {
    S.publish.autoGroups = (S.publish.autoGroups || []).filter(function (g) { return g.id !== m[1]; });
    return jsonResponse({ removed: 1 });
  });
  add('POST', '^/api/publish/auto/groups/([^/]+)/rename$', function (p, m, body) {
    (S.publish.autoGroups || []).forEach(function (g) { if (g.id === m[1]) g.name = (body && body.name) || g.name; });
    return jsonResponse({ ok: true });
  });
  add('POST', '^/api/publish/auto/groups/([^/]+)/accounts$', function (p, m, body) {
    var acc = { id: uid(10), name: (body && body.name) || '账号', platform: (body && body.platform) || '' };
    return jsonResponse(acc);
  });
  add('GET', '^/api/publish/auto/runs/[^/]+$', function () { return jsonError('任务不存在', 404); });
  add('GET', '^/api/publish/auto/runs$', function () { return jsonResponse([]); });
  add('POST', '^/api/publish/auto/(open|close|fill)$', function () {
    return jsonResponse({ ok: true, note: '静态预览：未启动浏览器引擎' });
  });

  /* ---- 视频复刻（对照 video_replicate.py） ---- */
  function vrListItem(p) {
    return {
      id: p.id, name: p.name || '视频复刻', updated_at: p.updated_at,
      mode: p.mode, status: p.status,
      segment_count: (p.segments || []).length,
    };
  }
  add('GET', '^/api/video-replicate/projects$', function () {
    return jsonResponse(Object.keys(S.vr).map(function (id) { return vrListItem(S.vr[id]); }));
  });
  add('POST', '^/api/video-replicate/projects$', function (p, m, body) {
    var doc = newVrProject((body && body.name), (body && body.mode));
    return jsonResponse(doc);
  });
  add('GET', '^/api/video-replicate/projects/([^/]+)$', function (p, m) {
    var doc = S.vr[m[1]];
    if (!doc) return jsonError('复刻项目不存在', 404);
    return jsonResponse(doc);
  });
  add('PATCH', '^/api/video-replicate/projects/([^/]+)$', function (p, m, body) {
    var doc = S.vr[m[1]];
    if (!doc) return jsonError('复刻项目不存在', 404);
    if (body && typeof body === 'object') {
      ['name', 'mode', 'script'].forEach(function (k) { if (body[k] !== undefined) doc[k] = body[k]; });
    }
    doc.updated_at = nowSec();
    return jsonResponse(doc);
  });
  add('DELETE', '^/api/video-replicate/projects/([^/]+)$', function (p, m) {
    delete S.vr[m[1]];
    return jsonResponse({ removed: 1 });
  });
  add('POST', '^/api/video-replicate/projects/([^/]+)/uploads/.*$', function (p, m, body) {
    var rec = { id: uid(8), kind: 'video', url: PH.video, name: '原片.mp4', created_at: nowSec() };
    var doc = S.vr[m[1]];
    if (doc) { doc.uploads = doc.uploads || {}; doc.uploads[rec.id] = rec; }
    return jsonResponse(rec);
  });
  add('POST', '^/api/video-replicate/projects/([^/]+)/run$', function (p, m) {
    var doc = S.vr[m[1]];
    if (!doc) return jsonError('复刻项目不存在', 404);
    doc.status = 'running';
    doc.updated_at = nowSec();
    var sim = { id: uid(8), status: 'queued', progress: 0, project_id: doc.id };
    simulate(sim, 5000, null, function () {
      doc.status = 'complete';
      doc.results = { final: 'result.mp4' };
      doc.updated_at = nowSec();
    });
    return jsonResponse({ job: sim, status: doc.status });
  });
  add('POST', '^/api/video-replicate/projects/([^/]+)/cancel$', function (p, m) {
    var doc = S.vr[m[1]];
    if (doc) { doc.status = 'cancelled'; doc.updated_at = nowSec(); }
    return jsonResponse({ ok: true });
  });
  add('GET', '^/api/video-replicate/projects/([^/]+)/export$', function (p, m) {
    var doc = S.vr[m[1]] || {};
    return new Response(JSON.stringify(doc, null, 2), {
      status: 200,
      headers: { 'Content-Type': 'application/json',
        'Content-Disposition': 'attachment; filename="replicate-' + m[1] + '.json"' },
    });
  });
  add('POST', '^/api/video-replicate/import$', function () { return jsonResponse({ ok: true }); });

  /* ---- 自动资产（对照 auto_assets.py） ---- */
  add('GET', '^/api/auto-assets/projects$', function () {
    return jsonResponse(Object.keys(S.autoAssets).map(function (id) {
      var p = S.autoAssets[id];
      var pub = Object.assign({}, p, {
        script_preview: String(p.script || '').slice(0, 180),
        characters: (p.characters || []).map(function (c) {
          return Object.assign({}, c, { image_url: c.image ? PH.image : '', audio_url: '' });
        }),
      });
      return pub;
    }));
  });
  add('POST', '^/api/auto-assets/projects$', function (p, m, body) {
    var proj = {
      id: uid(12), name: (body && body.name) || '自动资产项目',
      status: 'analyzing', updated_at: nowSec(), created_at: nowSec(),
      script: '', characters: [], scenes: [], progress: 0.3,
    };
    S.autoAssets[proj.id] = proj;
    return jsonResponse(proj);
  });
  add('POST', '^/api/auto-assets/analyze$', function (p, m, body) {
    var proj = {
      id: uid(12), name: '分析项目', status: 'done', updated_at: nowSec(),
      script: '（模拟脚本）主角走进工作室…', characters: [
        { id: uid(8), name: '角色 A' }, { id: uid(8), name: '角色 B' },
      ], scenes: [{ id: uid(8), name: '场景：工作室' }], progress: 1.0,
    };
    S.autoAssets[proj.id] = proj;
    return jsonResponse(proj);
  });
  add('POST', '^/api/auto-assets/projects/from-media$', function (p, m, body) {
    var ids = (body && body.media_ids) || [];
    var proj = {
      id: uid(12), name: '自动资产', status: 'pending',
      media_count: ids.length, updated_at: nowSec(), created_at: nowSec(),
    };
    S.autoAssets[proj.id] = proj;
    return jsonResponse(proj);
  });
  add('GET', '^/api/auto-assets/projects/([^/]+)/canvas-plan$', function (p, m) {
    return jsonResponse({ nodes: [], edges: [] });
  });
  add('POST', '^/api/auto-assets/projects/([^/]+)/(import|stop|regenerate)$', function (p, m, body) {
    var proj = S.autoAssets[m[1]];
    if (proj) proj.status = m[2] === 'stop' ? 'stopped' : 'ready';
    return jsonResponse(proj || { ok: true });
  });
  add('GET', '^/api/auto-assets/projects/([^/]+)/file/.*$', function (p) { return mediaRedirect('image'); });
  add('GET', '^/api/auto-assets/projects/([^/]+)$', function (p, m) {
    var proj = S.autoAssets[m[1]];
    if (!proj) return jsonError('资产项目不存在', 404);
    return jsonResponse(proj);
  });
  add('PATCH', '^/api/auto-assets/projects/([^/]+)$', function (p, m, body) {
    var proj = S.autoAssets[m[1]];
    if (!proj) return jsonError('资产项目不存在', 404);
    if (body && typeof body === 'object') {
      ['name', 'status'].forEach(function (k) { if (body[k] !== undefined) proj[k] = body[k]; });
    }
    proj.updated_at = nowSec();
    return jsonResponse(proj);
  });
  add('DELETE', '^/api/auto-assets/projects/([^/]+)$', function (p, m) {
    delete S.autoAssets[m[1]];
    return jsonResponse({ removed: 1 });
  });

  /* ---- 一键同款（对照 same_style.py） ---- */
  add('GET', '^/api/same-style/templates$', function () {
    return jsonResponse([
      {
        id: 'mock_commerce_01', name: '产品特写 · 电商', category: 'commerce',
        aspect: '16:9', accent: '#4f7cff', poster_url: PH.image,
        local_preview_url: PH.video, preview_aspect: '16/9',
        local_sample: { notes: '静态预览模拟样本', resolution: '720p', steps: 8, language: 'zh', duration: 5 },
        prompt: '产品居中特写，柔和影棚光，缓慢推近…',
        description: '（模拟）电商产品特写模板：3 秒展示 + 2 秒细节 + 2 秒收尾。',
        tags: ['电商', '产品', '特写'],
      },
      {
        id: 'mock_commerce_02', name: '人物口播 · 带货', category: 'commerce',
        aspect: '9:16', accent: '#22c55e', poster_url: PH.image,
        local_preview_url: PH.video, preview_aspect: '9/16',
        local_sample: { notes: '静态预览模拟样本', resolution: '720p', steps: 8, language: 'zh', duration: 8 },
        prompt: '人物半身口播，产品手持展示，竖屏…',
        description: '（模拟）竖屏口播带货模板：开场口播 + 手持展示 + 结尾引导。',
        tags: ['口播', '带货', '竖屏'],
      },
      {
        id: 'mock_creative_01', name: '创意动画 · 开场', category: 'creative',
        aspect: '16:9', accent: '#f59e0b', poster_url: PH.image,
        local_preview_url: PH.video, preview_aspect: '16/9',
        local_sample: { notes: '静态预览模拟样本', resolution: '720p', steps: 8, language: 'zh', duration: 6 },
        prompt: '抽象图形开场动画，节奏感强…',
        description: '（模拟）创意动画开场模板：图形律动 + 品牌落版。',
        tags: ['动画', '开场', '创意'],
      },
    ]);
  });
  add('GET', '^/api/same-style/samples/.*$', function (p) { return mediaRedirect('video'); });

  /* ---- 素材管理（对照 media_manager.py） ---- */
  add('GET', '^/api/media_manager/assets$', function () {
    return jsonResponse(Object.keys(S.mediaAssets).map(function (id) { return S.mediaAssets[id]; }));
  });
  add('POST', '^/api/media_manager/assets$', function (p, m, body) {
    var kind = (body && body.kind) || 'clip';
    var a = {
      id: uid(10), kind: kind, name: '上传素材.' + (kind === 'main' ? 'png' : 'mp4'),
      duration: 3.0, width: 1280, height: 720, fps: 24,
      has_audio: true, created: nowSec(),
      url: kind === 'main' ? PH.image : PH.video,
    };
    S.mediaAssets[a.id] = a;
    return jsonResponse(a);
  });
  add('DELETE', '^/api/media_manager/assets/([^/]+)$', function (p, m) {
    delete S.mediaAssets[m[1]];
    return jsonResponse({ removed: 1 });
  });
  add('DELETE', '^/api/media_manager/assets$', function () {
    var n = Object.keys(S.mediaAssets).length;
    S.mediaAssets = {};
    return jsonResponse({ removed: n });
  });
  add('GET', '^/api/media_manager/assets/([^/]+)/file$', function (p, m) {
    var a = S.mediaAssets[m[1]];
    return mediaRedirect(a && a.kind === 'main' ? 'image' : 'video');
  });
  add('POST', '^/api/media_manager/jobs$', function (p, m, body) {
    var j = {
      id: uid(12), status: 'queued', progress: 0, message: '任务已创建', error: '',
      created_at: nowSec(), updated_at: nowSec(),
      kind: (body && body.kind) || 'concat',
    };
    S.mediaJobs[j.id] = j;
    S.mediaOrder.push(j.id);
    simulate(j, 3000, null, function () { j.output = 'outputs/' + j.id + '.mp4'; });
    return jsonResponse(j);
  });
  add('GET', '^/api/media_manager/jobs/([^/]+)/file$', function (p) { return mediaRedirect('video'); });
  add('GET', '^/api/media_manager/jobs/([^/]+)$', function (p, m) {
    var j = S.mediaJobs[m[1]];
    if (!j) return jsonError('任务不存在', 404);
    return jsonResponse(j);
  });
  add('GET', '^/api/media_manager/jobs$', function () {
    return jsonResponse(S.mediaOrder.slice().reverse().map(function (id) { return S.mediaJobs[id]; }));
  });
  add('GET', '^/api/media_manager/outputs/([^/]+)/file$', function (p) { return mediaRedirect('video'); });
  add('GET', '^/api/media_manager/outputs$', function () { return jsonResponse([]); });

  /* ---- 无限画布（对照 infinite_canvas.py） ---- */
  add('GET', '^/api/infinite-canvas/canvases$', function () { return jsonResponse(canvasListItems()); });
  add('POST', '^/api/infinite-canvas/canvases$', function (p, m, body) {
    var c = newCanvasDoc(body && body.name);
    return jsonResponse(c);
  });
  add('POST', '^/api/infinite-canvas/canvases/([^/]+)/duplicate$', function (p, m) {
    var src = S.canvases[m[1]];
    if (!src) return jsonError('画布不存在', 404);
    var d = newCanvasDoc(src.name + ' · 副本');
    d.nodes = JSON.parse(JSON.stringify(src.nodes));
    d.edges = JSON.parse(JSON.stringify(src.edges));
    d.viewport = { x: 80, y: 70, zoom: 1 };
    return jsonResponse(d);
  });
  add('PATCH', '^/api/infinite-canvas/canvases/([^/]+)/metadata$', function (p, m, body) {
    var mc = S.canvases[m[1]];
    if (!mc) return jsonError('画布不存在', 404);
    if (body && typeof body.name === 'string' && body.name.trim()) mc.name = body.name.trim().slice(0, 100);
    if (body && ['active', 'archived', 'trash'].indexOf(body.status) >= 0) mc.status = body.status;
    mc.revision += 1;
    mc.updated_at = nowSec();
    return jsonResponse(mc);
  });
  add('GET', '^/api/infinite-canvas/canvases/([^/]+)$', function (p, m) {
    var c2 = S.canvases[m[1]];
    if (!c2) {
      c2 = newCanvasDoc('未命名画布');
      c2.id = m[1];
      S.canvases[m[1]] = c2;
    }
    return jsonResponse(c2);
  });
  add('PUT', '^/api/infinite-canvas/canvases/([^/]+)$', function (p, m, body) {
    var c2 = S.canvases[m[1]] || (S.canvases[m[1]] = newCanvasDoc('未命名画布'));
    c2.id = m[1];
    if (body && Array.isArray(body.nodes)) c2.nodes = body.nodes;
    if (body && Array.isArray(body.edges)) c2.edges = body.edges;
    if (body && body.viewport) c2.viewport = body.viewport;
    if (body && typeof body.name === 'string') c2.name = body.name.slice(0, 100);
    if (body && Array.isArray(body.hidden_results)) c2.hidden_results = body.hidden_results;
    c2.revision += 1;
    c2.updated_at = nowSec();
    return jsonResponse(c2);
  });
  add('GET', '^/api/infinite-canvas/canvases/[^/]+/export$', function (p, m) {
    var mm = p.match(/^\/api\/infinite-canvas\/canvases\/([^/]+)\/export/);
    var c = S.canvases[mm && mm[1]] || {};
    return new Response(JSON.stringify(c, null, 2), {
      status: 200,
      headers: { 'Content-Type': 'application/json',
        'Content-Disposition': 'attachment; filename="canvas-' + (mm && mm[1]) + '.json"' },
    });
  });
  add('POST', '^/api/infinite-canvas/import$', function () { return jsonResponse({ ok: true }); });
  add('GET', '^/api/infinite-canvas/models$', function () { return jsonResponse(modelsShape()); });
  add('GET', '^/api/infinite-canvas/media$', function () { return jsonResponse([]); });
  add('GET', '^/api/infinite-canvas/assets$', function () { return jsonResponse([]); });
  add('GET', '^/api/infinite-canvas/media/[^/]+$', function (p) { return mediaRedirect('image'); });
  add('PATCH', '^/api/infinite-canvas/media/[^/]+$', function (p, m, body) {
    return jsonResponse(Object.assign({ id: m[1], name: '素材' }, body || {}));
  });
  add('POST', '^/api/infinite-canvas/upload$', function (p, m, body) {
    var rec = { id: uid(8), name: '上传素材.png', kind: 'image', url: PH.image, created_at: nowSec() };
    return jsonResponse(rec);
  });
  add('POST', '^/api/infinite-canvas/download$', function () {
    // 最小空 zip（EOCD）
    var b = new Uint8Array([0x50, 0x4b, 0x05, 0x06, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    return new Response(b, {
      status: 200,
      headers: { 'Content-Type': 'application/zip', 'Content-Disposition': 'attachment; filename="canvas-media.zip"' },
    });
  });
  add('GET', '^/api/infinite-canvas/video-price/[^/]+$', function () {
    return jsonResponse({ price: '本地运行 · 0$', tables: {} });
  });
  add('POST', '^/api/infinite-canvas/quote$', function (p, m, body) {
    return jsonResponse({ text: '（模拟）本地开源 H3 · 0 元/条' });
  });
  add('POST', '^/api/infinite-canvas/canvases/([^/]+)/generate$', function (p, m, body) {
    var c = S.canvases[m[1]] || (S.canvases[m[1]] = newCanvasDoc('未命名画布'));
    c.id = m[1];
    var jid = uid(8);
    c.jobs = c.jobs || {};
    c.jobs[jid] = { id: jid, status: 'queued', progress: 0, message: '排队中', kind: 'generate' };
    var sim = c.jobs[jid];
    simulate(sim, 4000, null, function () {
      sim.status = 'complete';
      sim.progress = 100;
      sim.message = '完成（模拟）';
      c.nodes = (c.nodes || []).concat([{
        id: 'gen_' + jid, type: 'generate', x: 480, y: 240,
        media_id: 'ph_image', result_kind: 'image',
      }]);
      c.revision += 1;
      c.updated_at = nowSec();
    });
    return jsonResponse(sim);
  });
  add('POST', '^/api/infinite-canvas/canvases/[^/]+/jobs/[^/]+/(stop|resume)$', function (p, m, body) {
    var mm = p.match(/^\/api\/infinite-canvas\/canvases\/([^/]+)\/jobs\/([^/]+)\//);
    var c = S.canvases[mm[1]];
    if (c && c.jobs && c.jobs[mm[2]]) c.jobs[mm[2]].status = m[1] === 'stop' ? 'cancelled' : 'running';
    return jsonResponse({ ok: true });
  });
  add('POST', '^/api/infinite-canvas/tools/upscale/[^/]+/cancel$', function () {
    return jsonResponse({ ok: true });
  });
  add('POST', '^/api/infinite-canvas/tools$', function (p, m, body) {
    return jsonResponse({
      request_id: uid(8), status: 'complete',
      result: PH.image, note: '（模拟）超分完成',
    });
  });

  /* ---- 用户项目导出/导入 ---- */
  add('GET', '^/api/user-projects/export$', function () {
    return new Response(JSON.stringify({ projects: Object.keys(S.projects).map(function (id) { return S.projects[id]; }) }, null, 2), {
      status: 200,
      headers: { 'Content-Type': 'application/json',
        'Content-Disposition': 'attachment; filename="user-projects.json"' },
    });
  });
  add('POST', '^/api/user-projects/import$', function () { return jsonResponse({ imported: 0 }); });

  /* ================= 兜底（长尾接口，消灭 502） ================= */
  var LIST_HINTS = /\b(jobs|projects|videos|assets|drafts|records|runs|groups|templates|segments|media|stories|outputs|uploads|canvases|templates|materials|platforms)\b/;
  function catchAll(method, path, body) {
    if (method === 'GET') {
      var m = path.split('/').pop();
      return jsonResponse(LIST_HINTS.test(m) ? [] : {});
    }
    return jsonResponse(Object.assign({ ok: true }, body && typeof body === 'object' ? body : {}));
  }

  /* ================= 拦截入口 ================= */
  var originalFetch = window.fetch ? window.fetch.bind(window) : null;
  if (!originalFetch) return;

  var mockCount = 0;
  window.fetch = function (input, init) {
    var url = typeof input === 'string' ? input : (input && input.url) || '';
    var rawPath = String(url).split('?')[0].replace(/^https?:\/\/[^/]+/, '');
    var fullUrl = String(url);
    var method = String((init && init.method) || (typeof input === 'object' && input && input.method) || 'GET').toUpperCase();
    var body = null;
    if (init && typeof init.body === 'string') {
      try { body = JSON.parse(init.body); } catch (e) { /* 非 JSON（FormData/文件）保持 null */ }
    }

    // 只拦 /api/；静态资源（占位媒体等）走正常请求
    if (rawPath.indexOf('/api/') !== 0) return originalFetch(input, init);

    for (var i = 0; i < R.length; i++) {
      var rule = R[i];
      if (rule[0] !== method) continue;
      var matched = rawPath.match(rule[1]);
      if (!matched) continue;
      var resp = rule[2](fullUrl, matched, body);
      if (resp === null || resp === undefined) continue; // 交给后面的规则
      mockCount++;
      if (mockCount <= 80) console.debug('[api-mock] ' + method + ' ' + rawPath + ' → mock');
      return Promise.resolve(resp);
    }
    // 长尾兜底
    var fallback = catchAll(method, rawPath, body);
    if (mockCount === 0) {
      console.info('[api-mock] 静态预览模式 v2：全部接口 mock（生成结果为占位媒体）。加 ?nomock 连真实后端。');
    }
    mockCount++;
    return Promise.resolve(fallback);
  };
})();
