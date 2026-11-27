"""Independent canvas storage, media tools and generation adapters.

No project-store or relay state is written by this module. GPU work joins the
existing job manager and video gate; cloud work uses independent API jobs.
"""
from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
import requests
from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask
from PIL import Image, ImageOps, ImageDraw
from .config import DATA_DIR, RESOURCES_DIR, FFMPEG, FFPROBE, COMFY_ROOT, settings_store, read_resource_text
from .rh_api import active_key, active_region, image_region, image_base_url, llm_base_url
from .rh_image import rh_image_client
from . import rh_video
from . import local_image_tools, moss_local
from .jobs import job_manager
from .runtime_limits import video_gate, llm_gate, image_gate
from .comfy import comfy_client, inject_basic_video_workflow, trim_video_with_audio_for_concat
from .config import BASIC_T2V_WORKFLOW_PATH, BASIC_REF2V_WORKFLOW_PATH, BASIC_I2V_WORKFLOW_PATH
from .style_lora import STYLE_PRESETS, style_preset_status
from .h3_pipeline import project_h3
from .h3_timing import H3_CHAIN_CONTEXT_FRAMES

router = APIRouter(prefix='/api/infinite-canvas', tags=['infinite-canvas'])
BASE = DATA_DIR / 'infinite_canvas'
LOCK = threading.RLock()
TOOL_CANCEL_EVENTS: dict[str, threading.Event] = {}
RELAY_QUEUE_WAKES: dict[tuple[str, str], threading.Timer] = {}
MAX_MEDIA_BYTES = 512 * 1024 * 1024
MAX_CANVAS_PACKAGE_BYTES = 8 * 1024 ** 3
MAX_CANVAS_EXPANDED_BYTES = 8 * 1024 ** 3
MAX_CANVAS_MANIFEST_BYTES = 32 * 1024 * 1024
# Backward-compatible name used by asset registration and older tests.
MAX_BYTES = MAX_MEDIA_BYTES
MAX_IMAGE_PIXELS = 160_000_000
ACTIVE = {'queued', 'running'}
RELAY_QUEUE_SETTLE_SECONDS = 1.0
EXTS = {'.png':'image','.jpg':'image','.jpeg':'image','.webp':'image','.bmp':'image','.gif':'image',
        '.mp4':'video','.webm':'video','.mov':'video','.mkv':'video', '.wav':'audio','.mp3':'audio','.m4a':'audio','.ogg':'audio','.flac':'audio'}
LORAS = STYLE_PRESETS
NO_SAMPLING_CONTROLS: set[str] = set()

def ident(value: str) -> str:
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',value):raise HTTPException(400,'无效编号')
    return value

def read(path: Path, fallback: Any = None) -> Any:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else deepcopy(fallback)

def write(path: Path, data: Any):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8');temp.replace(path)

def canvas_path(cid):return BASE/'canvases'/f'{ident(cid)}.json'

def normalize_canvas(c):
    """Fill fields from older or migrated canvases before any caller reads them."""
    if not isinstance(c,dict):return c
    for key,default in (
        ('nodes',[]),('edges',[]),('history',[]),('hidden_results',[]),('jobs',{}),
    ):
        if not isinstance(c.get(key),type(default)):c[key]=deepcopy(default)
    if not isinstance(c.get('revision'),int):c['revision']=0
    if not isinstance(c.get('viewport'),dict):c['viewport']={'x':80,'y':70,'zoom':1}
    return c

def load(cid):
    result=normalize_canvas(read(canvas_path(cid)))
    if result is None:raise HTTPException(404,'画布不存在')
    return result

def media_all():return read(BASE/'media.json',{})

def media(mid):
    result=media_all().get(ident(mid))
    if not result:raise HTTPException(404,'素材不存在')
    return result

def media_path(mid):
    m=media(mid);path=BASE/'media'/m['filename']
    if not path.is_file():raise HTTPException(404,'素材文件不存在')
    return path

def unique_name(name, items, exclude=None):
    base=str(name).strip()[:90] or '素材'
    names={name for key,m in items.items() if key!=exclude for name in [m['name'],*m.get('aliases',[])]}
    candidate=base;index=2
    while candidate in names:candidate=f'{base} ({index})';index+=1
    return candidate

def _dedupe_media_allowed(m:dict[str,Any])->bool:
    return not m.get('auto_project_id') or bool(m.get('library_asset'))


def _file_sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def _find_duplicate_media(data:bytes,kind:str,name:str,digest:str)->dict[str,Any] | None:
    size=len(data)
    with LOCK:
        candidates=[
            (mid,deepcopy(m)) for mid,m in media_all().items()
            if m.get('kind')==kind and int(m.get('size') or -1)==size and _dedupe_media_allowed(m)
        ]
    match_id=""
    for mid,m in candidates:
        existing=str(m.get('sha256') or '')
        if not re.fullmatch(r'[0-9a-f]{64}',existing):
            path=BASE/'media'/str(m.get('filename') or '')
            if not path.is_file():continue
            existing=_file_sha256(path)
        if existing==digest:
            match_id=mid;break
    if not match_id:return None
    with LOCK:
        items=media_all();current=items.get(match_id)
        if not current or not _dedupe_media_allowed(current):return None
        current['sha256']=digest
        base=str(name).strip()[:90]
        if base and base!=current['name']:
            current['aliases']=list(dict.fromkeys([*current.get('aliases',[]),base]))
        items[match_id]=current;write(BASE/'media.json',items)
        return deepcopy(current)


def _json_contains_media_id(value:Any,mid:str)->bool:
    if isinstance(value,str):return value==mid
    if isinstance(value,dict):return any(_json_contains_media_id(item,mid) for item in value.values())
    if isinstance(value,list):return any(_json_contains_media_id(item,mid) for item in value)
    return False


def _media_reference_sources(mid:str,items:dict[str,Any])->list[str]:
    sources=[]
    if any(other_id!=mid and str(m.get('audio_id') or '')==mid for other_id,m in items.items()):
        sources.append('素材绑定音频')
    media_index=(BASE/'media.json').resolve()
    for path in DATA_DIR.rglob('*.json'):
        try:
            if path.resolve()==media_index:continue
            text=path.read_text(encoding='utf-8')
            if mid not in text:continue
            try:value=json.loads(text)
            except Exception:
                sources.append(str(path.relative_to(DATA_DIR)))
                continue
            if _json_contains_media_id(value,mid):
                sources.append(str(path.relative_to(DATA_DIR)))
        except (OSError,ValueError):
            continue
    return list(dict.fromkeys(sources))


def _probe_video_media_info(path: Path) -> dict[str, Any]:
    payload=json.loads(command([
        FFPROBE,'-v','error','-show_entries',
        'stream=codec_type,width,height,r_frame_rate,duration:format=duration','-of','json',str(path),
    ]))
    streams=payload.get('streams') or []
    video=next((item for item in streams if item.get('codec_type')=='video'),None)
    if not video:raise ValueError('文件里没有视频画面')
    num,_,den=str(video.get('r_frame_rate') or '0/1').partition('/')
    try:fps=float(num)/max(float(den or 1),1.0)
    except (TypeError,ValueError,ZeroDivisionError):fps=0.0
    duration=float(video.get('duration') or (payload.get('format') or {}).get('duration') or 0)
    return {
        'width':int(video.get('width') or 0),'height':int(video.get('height') or 0),
        'fps':fps if math.isfinite(fps) and fps>0 else 24.0,
        'duration':duration if math.isfinite(duration) and duration>0 else 0.0,
        'has_audio':any(item.get('codec_type')=='audio' for item in streams),
    }

def register(
    data: bytes,
    name: str,
    ext: str,
    *,
    asset=False,
    max_pixels=MAX_IMAGE_PIXELS,
    auto_project_id: str | None = None,
    auto_project_name: str | None = None,
    category: str | None = None,
    audio_id: str | None = None,
    dedupe: bool = False,
):
    if ext not in EXTS:raise HTTPException(400,'支持图片、视频和音频文件')
    mid=uuid.uuid4().hex;filename=mid+ext
    if len(data)>MAX_MEDIA_BYTES:raise HTTPException(413,'单个素材不能超过512MB')
    kind=EXTS[ext];digest=hashlib.sha256(data).hexdigest()
    if dedupe:
        duplicate=_find_duplicate_media(data,kind,name,digest)
        if duplicate:return duplicate
    m={'id':mid,'name':name[:100],'kind':kind,'filename':filename,'url':f'/api/infinite-canvas/media/{mid}',
       'size':len(data),'created_at':time.time(),'asset':asset,'library_asset':False,'audio_id':None,'sha256':digest}
    if auto_project_id:
        m.update(auto_project_id=str(auto_project_id), auto_project_name=str(auto_project_name or '自动资产'))
    if category:
        m['category']=category
    if audio_id:
        m['audio_id']=audio_id
    if m['kind']=='image':
        try:
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(data)));im.load()
            if im.width*im.height>max_pixels:raise ValueError('图片过大')
            m.update(width=im.width,height=im.height)
        except Exception as e:raise HTTPException(400,f'图片无法读取：{e}')
    elif m['kind']=='video':
        (BASE/'media').mkdir(parents=True,exist_ok=True)
        (BASE/'media'/filename).write_bytes(data)
        try:
            info=_probe_video_media_info(BASE/'media'/filename)
            m.update(width=info['width'],height=info['height'],duration=info['duration'],fps=info['fps'])
        except Exception:
            pass
    with LOCK:
        (BASE/'media').mkdir(parents=True,exist_ok=True)
        if m['kind']!='video':(BASE/'media'/filename).write_bytes(data)
        items=media_all();m['name']=unique_name(name,items);items[mid]=m;write(BASE/'media.json',items)
    return m

def new_canvas(name='未命名画布'):
    cid=uuid.uuid4().hex
    c={'id':cid,'name':str(name)[:100] or '未命名画布','revision':0,'nodes':[],'edges':[],
       'viewport':{'x':80,'y':70,'zoom':1},'created_at':time.time(),'updated_at':time.time(),'history':[],'hidden_results':[],'jobs':{}}
    write(canvas_path(cid),c);return c

@router.get('/canvases')
def list_canvases():
    with LOCK:
        items=[]
        ms=media_all()
        for path in (BASE/'canvases').glob('*.json'):
            c=normalize_canvas(read(path))
            if not c:continue
            images=[n.get('media_id') for n in c['nodes'] if ms.get(n.get('media_id'),{}).get('kind')=='image']
            images += [h.get('media_id') for h in reversed(c['history']) if ms.get(h.get('media_id'),{}).get('kind')=='image']
            items.append({'id':c['id'],'name':c['name'],'updated_at':c['updated_at'],'created_at':c['created_at'],
                'revision':c['revision'],'status':c.get('status','active'),'node_count':len(c['nodes']),
                'thumbnail':ms[images[0]]['url'] if images else None,
                'running_count':sum(j.get('status') in ACTIVE for j in get_canvas(c['id'])['jobs'].values())})
        return sorted(items,key=lambda x:x['updated_at'],reverse=True)

@router.patch('/canvases/{cid}/metadata')
def canvas_metadata(cid:str,payload:dict=Body(...)):
    with LOCK:
        c=load(cid)
        if payload.get('revision',c['revision'])!=c['revision']:raise HTTPException(409,'画布已更新，请刷新列表重试')
        status=payload.get('status',c.get('status','active'))
        if status not in {'active','archived','trash'}:raise HTTPException(400,'画布状态无效')
        name=str(payload.get('name',c['name'])).strip()[:100]
        if not name:raise HTTPException(400,'请填写画布名称')
        c.update(status=status,name=name,revision=c['revision']+1,updated_at=time.time())
        write(canvas_path(cid),c);return c

@router.delete('/canvases/{cid}')
def delete_trashed_canvas(cid: str, revision: int):
    with LOCK:
        path = canvas_path(cid)
        if not path.is_file():
            return {'ok': True}
        canvas = get_canvas(cid)
        if canvas.get('status') != 'trash' or canvas['revision'] != revision:
            raise HTTPException(409, '画布状态已变更，请刷新列表后重试')
        if any(job['status'] in ACTIVE for job in canvas['jobs'].values()):
            raise HTTPException(409, '画布还有生成任务，请等任务结束后删除')
        # Media are shared across canvases and the asset library.
        path.unlink()
    return {'ok': True}

@router.post('/canvases/{cid}/duplicate')
def duplicate_canvas(cid:str):
    with LOCK:
        source=load(cid);c=new_canvas(source['name']+' · 副本')
        for key in ['nodes','edges','viewport','history','hidden_results']:c[key]=deepcopy(source.get(key,c.get(key)))
        write(canvas_path(c['id']),c);return c

@router.post('/canvases')
def create_canvas(payload:dict=Body(default={})):
    with LOCK:return new_canvas(payload.get('name','未命名画布'))

@router.get('/canvases/{cid}')
def get_canvas(cid:str):
    with LOCK:
        c=load(cid)
        changed=False
        removed={n['id'] for n in c.get('nodes',[]) if n.get('type')=='three_scene'}
        if removed:
            c['nodes']=[n for n in c.get('nodes',[]) if n.get('id') not in removed]
            c['edges']=[e for e in c.get('edges',[]) if e.get('source') not in removed and e.get('target') not in removed]
            c['revision']=int(c.get('revision') or 0)+1
            changed=True
        # JobManager is authoritative while this process owns the jobs.
        for j in c['jobs'].values():
            if j['status'] in ACTIVE and j.get('manager_id'):
                try:
                    live=job_manager.get(j['manager_id']);changed=changed or j['status']!=live['status'];j['status']=live['status'];j['message']=live.get('error') or live['message']
                except KeyError:pass
        if changed:write(canvas_path(cid),c)
        for j in c['jobs'].values():
            if j.get('kind')=='h3' and j.get('message')=='H3格式或音频引用角色不符合当前模式，原提示词已保留，请重试':
                j['message']='文本模型的返回内容未通过 H3 校验，原提示词已保留，请重试'
        return c

def history_matches_kind(item:dict,kind:str)->bool:
    return item.get('kind')==kind or (kind=='text' and item.get('kind')=='h3')

@router.delete('/canvases/{cid}/history/{hid}')
def delete_canvas_history(cid:str,hid:str):
    hid=ident(hid)
    with LOCK:
        c=load(cid)
        history=[item for item in c.get('history',[]) if isinstance(item,dict)]
        item=next((entry for entry in history if str(entry.get('id') or '')==hid),None)
        if item is None:raise HTTPException(404,'历史记录不存在或已删除')
        c['history']=[entry for entry in history if str(entry.get('id') or '')!=hid]
        c['hidden_results']=[value for value in c.get('hidden_results',[]) if str(value)!=hid]
        c['revision']=int(c.get('revision') or 0)+1
        c['updated_at']=time.time()
        write(canvas_path(cid),c)
        return c

@router.delete('/canvases/{cid}/history')
def clear_canvas_history(cid:str,kind:str):
    if kind not in {'image','video','text'}:raise HTTPException(400,'历史记录分类无效')
    with LOCK:
        c=load(cid)
        history=[item for item in c.get('history',[]) if isinstance(item,dict)]
        removed=[entry for entry in history if history_matches_kind(entry,kind)]
        if removed:
            removed_ids={str(entry.get('id') or '') for entry in removed}
            c['history']=[entry for entry in history if str(entry.get('id') or '') not in removed_ids]
            c['hidden_results']=[value for value in c.get('hidden_results',[]) if str(value) not in removed_ids]
            c['revision']=int(c.get('revision') or 0)+1
            c['updated_at']=time.time()
            write(canvas_path(cid),c)
        return c

def check_graph(nodes,edges):
    if not isinstance(nodes,list) or len(nodes)>1000:raise HTTPException(400,'每张画布最多1000个节点')
    ids=set()
    for n in nodes:
        if not isinstance(n,dict) or n.get('type') not in {'image','video','audio','text','generate','storyboard','group','auto_assets'}:raise HTTPException(400,'节点格式无效')
        nid=ident(str(n.get('id','')))
        if nid in ids:raise HTTPException(400,'节点编号重复')
        ids.add(nid)
        for key in ['x','y']:
            if not isinstance(n.get(key), (int,float)) or not math.isfinite(n[key]) or abs(n[key])>1e7:raise HTTPException(400,'节点位置无效')
        if n.get('media_id'):media(n['media_id'])
        if n.get('preview_media_id'):media(n['preview_media_id'])
        if n.get('grid_media'):
            if not isinstance(n['grid_media'],list) or len(n['grid_media'])>16:raise HTTPException(400,'拼图素材无效')
            for mid in n['grid_media']:
                if mid:media(mid)
    if not isinstance(edges,list) or len(edges)>3000 or any(not isinstance(e,dict) or e.get('source') not in ids or e.get('target') not in ids or e['source']==e['target'] for e in edges):raise HTTPException(400,'连线无效')
    by_id={n['id']:n for n in nodes}
    chain=[e for e in edges if e.get('sourceHandle')=='chain']
    if len({e['target'] for e in chain})!=len(chain) or len({e['source'] for e in chain})!=len(chain):
        raise HTTPException(400,'接龙必须是一条单向链，不能分叉或合流')
    for edge in chain:
        for node_id in (edge['source'],edge['target']):
            node=by_id[node_id]
            if node.get('type')!='generate' or node.get('kind')!='video' or str(node.get('video_model') or 'local_h3')!='local_h3':
                raise HTTPException(400,'接龙只能连接本地 H3 视频节点')
    by_target={e['target']:e['source'] for e in chain}
    for edge in chain:
        seen=set();current=edge['source']
        while current:
            if current in seen or current==edge['target']:raise HTTPException(400,'接龙不能形成循环')
            seen.add(current);current=by_target.get(current,'')

def check_viewport(v):
    if not isinstance(v,dict) or not all(isinstance(v.get(k),(int,float)) and math.isfinite(v[k]) for k in ['x','y','zoom']) or not .1<=v['zoom']<=3:raise HTTPException(400,'画布视口无效')

@router.put('/canvases/{cid}')
def save_canvas(cid:str,payload:dict=Body(...)):
    with LOCK:
        c=load(cid)
        if payload.get('revision')!=c['revision']:raise HTTPException(409,'画布已更新，请重新加载后保存')
        nodes=payload.get('nodes',[]);edges=payload.get('edges',[]);check_graph(nodes,edges)
        check_viewport(payload.get('viewport',c['viewport']))
        c.update(nodes=nodes,edges=edges,viewport=payload.get('viewport',c['viewport']),name=str(payload.get('name',c['name']))[:100],revision=c['revision']+1,updated_at=time.time())
        c['hidden_results']=list(dict.fromkeys(str(x) for x in payload.get('hidden_results',c.get('hidden_results',[]))))[:10000]
        write(canvas_path(cid),c)
    job_manager.recheck_waiting('canvas_'+cid)
    return c

@router.post('/upload')
async def upload(file:UploadFile=File(...)):
    chunks=[];size=0
    while chunk:=await file.read(1024*1024):
        size+=len(chunk)
        if size>MAX_MEDIA_BYTES:raise HTTPException(413,'单个素材不能超过512MB')
        chunks.append(chunk)
    return register(
        b''.join(chunks),Path(file.filename or '素材').stem,Path(file.filename or '').suffix.lower(),
        max_pixels=60_000_000,dedupe=True,
    )

@router.get('/media/{mid}')
def serve_media(mid:str):return FileResponse(media_path(mid))

@router.get('/assets')
def assets():
    with LOCK:return [m for m in media_all().values() if m.get('asset') and (not m.get('auto_project_id') or m.get('library_asset'))]


def remove_auto_project_media(project_id: str) -> int:
    """Remove imported media belonging to one auto-asset project and its files."""
    with LOCK:
        items=media_all();keep={};removed=[]
        for mid,m in items.items():
            if str(m.get('auto_project_id') or '')==str(project_id):
                removed.append(m)
            else:
                keep[mid]=m
        for m in removed:
            (BASE/'media'/str(m.get('filename') or '')).unlink(missing_ok=True)
        write(BASE/'media.json',keep)
        return len(removed)

@router.get('/media')
def list_media():
    with LOCK:return list(media_all().values())

@router.post('/download')
def download_media(payload:dict=Body(...)):
    ids=payload.get('media_ids')
    if not isinstance(ids,list) or not 1<=len(ids)<=10000 or any(not isinstance(mid,str) for mid in ids):
        raise HTTPException(400,'请选择要下载的图片或视频（最多10000个素材）')
    ids=list(dict.fromkeys(ident(mid) for mid in ids))
    files=[];names=set();root=(BASE/'media').resolve()
    with LOCK:
        items=media_all()
        for mid in ids:
            m=items.get(mid)
            if not m:raise HTTPException(404,'选中的素材已不存在，请刷新画布后重试')
            if m.get('kind') not in {'image','video'}:raise HTTPException(400,'批量下载仅支持图片和视频')
            path=(root/m['filename']).resolve()
            if path.parent!=root:raise HTTPException(400,'素材路径无效')
            if not path.is_file():raise HTTPException(404,f'素材文件不存在：{m["name"]}')
            ext=path.suffix
            name=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',str(m.get('name') or '素材')).strip(' .')[:120] or '素材'
            if name.lower().endswith(ext.lower()):name=name[:-len(ext)].rstrip(' .') or '素材'
            if re.fullmatch(r'(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])',name,re.I):name='素材_'+name
            entry=name+ext;index=2
            while entry.casefold() in names:entry=f'{name} ({index}){ext}';index+=1
            names.add(entry.casefold());files.append((path,entry))
    with tempfile.NamedTemporaryFile(prefix='szy-canvas-',suffix='.zip',delete=False) as temp:
        archive=Path(temp.name)
    try:
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
            for path,entry in files:z.write(path,entry)
    except Exception:
        archive.unlink(missing_ok=True)
        raise
    return FileResponse(archive,media_type='application/zip',filename='画布素材.zip',
                        background=BackgroundTask(archive.unlink,missing_ok=True))

@router.patch('/media/{mid}')
def update_media(mid:str,payload:dict=Body(...)):
    with LOCK:
        items=media_all();m=media(mid)
        if 'name' in payload:
            previous=m['name'];m['name']=unique_name(payload['name'] or previous,items,mid)
            if m['name']!=previous:m['aliases']=list(dict.fromkeys([*m.get('aliases',[]),previous]))
        if 'asset' in payload:
            m['asset']=bool(payload['asset'])
            if not m['asset']:m['library_asset']=False
        if 'library_asset' in payload:m['library_asset']=bool(payload['library_asset'])
        if 'category' in payload:
            if m['kind']!='image' or payload['category'] not in {'character','scene','other'}:raise HTTPException(400,'图片分类请选择角色、场景或其他')
            m['category']=payload['category']
        if 'audio_id' in payload:
            if payload['audio_id'] and media(payload['audio_id'])['kind']!='audio':raise HTTPException(400,'只能绑定音频')
            m['audio_id']=payload['audio_id']
        items[mid]=m;write(BASE/'media.json',items);return m


@router.delete('/media/{mid}')
def delete_media(mid:str):
    key=ident(mid)
    with LOCK:
        items=media_all();m=items.get(key)
        if not m:raise HTTPException(404,'素材不存在')
        references=_media_reference_sources(key,items)
        if references:
            raise HTTPException(409,f'该素材仍被 {len(references)} 个画布、项目或素材绑定引用，不能永久删除')
        root=(BASE/'media').resolve();path=(root/str(m.get('filename') or '')).resolve()
        if path.parent!=root:raise HTTPException(400,'素材路径无效')
        path.unlink(missing_ok=True)
        items.pop(key,None);write(BASE/'media.json',items)
        return {'ok':True,'id':key,'name':m.get('name') or ''}


@router.get('/canvases/{cid}/export')
def export_canvas(cid:str):
    with LOCK:
        c=load(cid);ids={n['media_id'] for n in c['nodes'] if n.get('media_id')}
        ids.update(h['media_id'] for h in c['history'] if h.get('media_id'))
        for n in c['nodes']:
            ids.update(n.get('references',[]));ids.update(mid for mid in n.get('grid_media',[]) if mid)
            if n.get('preview_media_id'):ids.add(n['preview_media_id'])
        for mid in list(ids):
            if media(mid).get('audio_id'):ids.add(media(mid)['audio_id'])
        ms={mid:media(mid) for mid in ids};out=io.BytesIO()
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('canvas.json',json.dumps({'version':1,'canvas':c,'media':ms},ensure_ascii=False))
            for mid,m in ms.items():z.write(media_path(mid),'media/'+m['filename'])
        return Response(out.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="canvas.zip"'})

@router.post('/import')
async def import_canvas(file:UploadFile=File(...)):
    mapping={}
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(prefix='szy-canvas-import-',suffix='.zip',delete=False) as temp:
            temporary=Path(temp.name);size=0
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>MAX_CANVAS_PACKAGE_BYTES:
                    raise HTTPException(413,'画布包不能超过8GB')
                temp.write(chunk)
        with zipfile.ZipFile(temporary) as z:
            infos=z.infolist()
            if sum(i.file_size for i in infos)>MAX_CANVAS_EXPANDED_BYTES or len(infos)>2001:
                raise ValueError('画布包解压后不能超过8GB，且最多包含2001个文件')
            if z.getinfo('canvas.json').file_size>MAX_CANVAS_MANIFEST_BYTES:
                raise ValueError('画布清单不能超过32MB')
            data=json.loads(z.read('canvas.json'));source=data['canvas'];oldmedia=data['media']
            check_viewport(source.get('viewport',{'x':80,'y':70,'zoom':1}))
            for old,m in oldmedia.items():
                name=str(m['filename'])
                if Path(name).name!=name or '/' in name or '\\' in name:raise ValueError('素材路径无效')
                member=z.getinfo('media/'+name)
                if member.file_size>MAX_MEDIA_BYTES:raise ValueError(f'画布中的单个素材不能超过512MB：{name}')
                mapping[old]=register(z.read('media/'+name),m['name'],Path(name).suffix)['id']
            for old,m in oldmedia.items():
                audio_id=mapping.get(m.get('audio_id'))
                if audio_id:update_media(mapping[old],{'audio_id':audio_id})
                if m.get('category') and m['kind']=='image':update_media(mapping[old],{'category':m['category']})
            nodes=deepcopy(source['nodes'])
            aliases={name:media(mapping[old])['name'] for old,m in oldmedia.items() for name in [m['name'],*m.get('aliases',[])]}
            for n in nodes:
                if n.get('media_id'):n['media_id']=mapping[n['media_id']]
                n['references']=[mapping[i] for i in n.get('references',[])]
                if n.get('preview_media_id'):n['preview_media_id']=mapping[n['preview_media_id']]
                if n.get('grid_media'):n['grid_media']=[mapping[mid] if mid else None for mid in n['grid_media']]
                for field in ['prompt','original_prompt']:
                    if isinstance(n.get(field),str):n[field]=re.sub('@('+ '|'.join(re.escape(s) for s in sorted(aliases,key=len,reverse=True))+')',lambda m:'@'+aliases[m.group(1)],n[field]) if aliases else n[field]
            check_graph(nodes,source.get('edges',[]))
        with LOCK:
            c=new_canvas(source['name']+' · 导入');c.update(nodes=nodes,edges=source.get('edges',[]),viewport=source.get('viewport',c['viewport']))
            c['history']=[{**h,'media_id':mapping[h['media_id']]} if h.get('media_id') else h for h in source.get('history',[])]
            c['hidden_results']=source.get('hidden_results',[])
            write(canvas_path(c['id']),c);return c
    except Exception as e:
        with LOCK:
            items=media_all()
            for mid in mapping.values():
                m=items.pop(mid,None)
                if m:(BASE/'media'/m['filename']).unlink(missing_ok=True)
            write(BASE/'media.json',items)
        if isinstance(e,HTTPException):raise
        raise HTTPException(400,f'画布包无法导入：{e}')
    finally:
        if temporary:temporary.unlink(missing_ok=True)

@router.get('/models')
def models():
    d=json.loads(read_resource_text(RESOURCES_DIR/'infinite_canvas/models.json'));s=settings_store.load()
    region=active_region(s)
    video_rates=d.pop('video_price_tables',{}).get(region,{})
    videos=rh_video.catalog(region)
    for video in videos:
        if rate:=video_rates.get(video['id']):
            video.update(price=rate['summary'],checked_at=rate['checked_at'])
    local_image={'endpoint':'local/moss-image','display_name':'本地出图 · MOSS','params':[
        {'fieldKey':'aspectRatio','type':'LIST','defaultValue':'1:1','options':[{'value':v,'label':v} for v in ['1:1','3:2','2:3','5:4','4:5','16:9','9:16','21:9','3:4','4:3']]},
        {'fieldKey':'resolution','type':'LIST','defaultValue':'1MP','options':[{'value':v,'label':v} for v in ['1MP','2MP','4MP']]},
        {'fieldKey':'steps','type':'LIST','defaultValue':'35','options':[{'value':v,'label':v+' 步'} for v in ['24','35','50','80']]},
    ],'prices':{'ai':{'price':0,'currency':'USD','priceText':'本地显卡运行 · 0$'},'cn':{'price':0,'currency':'CNY','priceText':'本地显卡运行 · 0$'}}}
    images=[m for m in d.get('images',[]) if m.get('endpoint')!='local/moss-image']+[local_image]
    return {**d,'images':images,'videos':[{'id':'local_h3','provider':'local','name':'MiniMax H3 · 本地开源','family':'本地开源模型','mode':'reference','price':'本地运行 · 0$','checked_at':'2026-11-07'}, *videos],'image_region':image_region(s),'text_region':region,'image_ready':bool(active_key(s,image_region(s))),
            'text_ready':bool(active_key(s)), 'loras':[style_preset_status(k) for k in LORAS],
            'moss_local_ready':moss_local.files_ready(),
            'local_caption_ready':local_image_tools.caption_ready(),
            'local_upscale_ready':local_image_tools.upscale_ready(),
            'moss_loras':[{'id':key,'name':value[0],'default':value[2]} for key,value in moss_local.LORAS.items()]}


@router.get('/video-price/{model_id}')
def video_price(model_id:str):
    settings=settings_store.load()
    catalog=json.loads(read_resource_text(RESOURCES_DIR/'infinite_canvas/models.json'))
    snapshot=catalog.get('video_price_tables',{}).get(active_region(settings),{}).get(model_id)
    if snapshot:return snapshot
    try:
        return rh_video.price_table(settings,model_id)
    except (requests.RequestException,ValueError,RuntimeError) as exc:
        raise HTTPException(502,str(exc)) from exc


@router.post('/quote')
def quote(payload:dict=Body(...)):
    """Match image settings against the bundled, verified regional rates."""
    settings=settings_store.load()
    catalog=json.loads(read_resource_text(RESOURCES_DIR/'infinite_canvas/models.json'))
    if payload.get('video_model'):
        model_id=str(payload.get('video_model') or '')
        region=active_region(settings)
        if model_id=='local_h3':return {'text':'本地运行 · 0$'}
        rate=catalog.get('video_price_tables',{}).get(region,{}).get(model_id)
        return {'text':rate['summary'] if rate else rh_video.price_text(model_id,region)}
    region=image_region(settings)
    if payload.get('endpoint')=='local/moss-image':
        return {'text':'本地显卡运行 · 0$','currency':'CNY','price':0}
    row=next((m for m in catalog['images'] if m['endpoint']==payload.get('endpoint')),None)
    if not row:return {'text':'请选择图片模型'}
    if row.get('retired'):return {'text':'模型已下线'}
    rate=row['prices'].get(region)
    if not rate:return {'text':'当前站点未提供'}
    if rate.get('priceMode')=='TOKEN':
        return {'text':rate['priceText'],'detail':rate['priceDetail']}
    values={p['fieldKey']:p.get('defaultValue') for p in row['params']}
    if isinstance(payload.get('params'),dict):
        values.update({k:v for k,v in payload['params'].items() if v is not None and v!=''})
    if payload.get('resolution'):values['resolution']=payload['resolution']
    if payload.get('aspect'):values['aspectRatio']=payload['aspect']
    price=next((
        rule['price'] for rule in rate.get('conditionRuleDetails') or []
        if isinstance(rule.get('conditions'),dict)
        and all(str(values.get(key)).lower()==str(expected).lower() for key,expected in rule['conditions'].items())
    ),rate.get('price'))
    if price is None:return {'text':'','detail':'价格随当前参数变化，请查看模型报价'}
    symbol='$' if rate['currency']=='USD' else '¥'
    unit='张' if rate.get('priceMode')=='UNIT' else '次'
    text=f'{symbol}{price:g} / {unit}'
    if rate.get('referencePrice') is not None:
        return {'text':text+' 起','detail':f'每张成图 {symbol}{price:g}，另收 {symbol}{rate["referencePrice"]:g} / 张参考图。'}
    return {'text':text,'currency':rate['currency'],'price':price}

def command(args):
    r=subprocess.run([str(x) for x in args],capture_output=True,timeout=120,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if r.returncode:raise HTTPException(400,'素材处理失败：'+r.stderr.decode('utf-8',errors='replace')[-500:])
    return r.stdout

def _merge_video_media(ids:list[str],name:str)->dict[str,Any]:
    if not 2<=len(ids)<=20:raise HTTPException(400,'合并视频需要选择 2–20 段')
    paths=[]
    for mid in ids:
        item=media(mid)
        if item.get('kind')!='video':raise HTTPException(400,'合并只支持视频素材')
        paths.append(media_path(mid))
    infos=[]
    for path in paths:
        try:infos.append(_probe_video_media_info(path))
        except Exception as exc:raise HTTPException(400,f'视频无法读取：{exc}') from exc
    first=infos[0]
    if first['width']<=0 or first['height']<=0:raise HTTPException(400,'无法读取第一段视频尺寸')
    min_area=min(max(1,item['width']*item['height']) for item in infos)
    ratio=first['width']/first['height']
    scale=min(1.0,math.sqrt(min_area/(first['width']*first['height'])))
    width=max(2,int(math.floor(first['width']*scale/2))*2)
    height=max(2,int(math.floor(width/ratio/2))*2)
    fps=first['fps'] or 24.0
    filter_parts=[];concat_inputs=[];total_duration=0.0
    for index,(path,info) in enumerate(zip(paths,infos)):
        duration=max(.04,float(info['duration'] or 0));total_duration+=duration
        filter_parts.append(
            f"[{index}:v]fps={fps:.6f},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,format=yuv420p,settb=1/{fps:.6f},setpts=N[v{index}]"
        )
        if info['has_audio']:
            filter_parts.append(
                f"[{index}:a]aresample=48000,aformat=sample_rates=48000:channel_layouts=stereo,"
                f"atrim=duration={duration:.6f},asetpts=PTS-STARTPTS,"
                f"apad=whole_dur={duration:.6f}[a{index}]"
            )
        else:
            filter_parts.append(f"anullsrc=r=48000:cl=stereo:d={duration:.6f}[a{index}]")
        concat_inputs.append(f"[v{index}][a{index}]")
    filter_parts.append(''.join(concat_inputs)+f"concat=n={len(paths)}:v=1:a=1[picture][sound]")
    output=BASE/'media'/f'{uuid.uuid4().hex}.mp4';output.parent.mkdir(parents=True,exist_ok=True)
    args=[str(FFMPEG),'-y','-hide_banner','-loglevel','error']
    for path in paths:args.extend(['-i',str(path)])
    args.extend([
        '-filter_complex',';'.join(filter_parts),'-map','[picture]','-map','[sound]',
        '-c:v','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p',
        '-c:a','aac','-b:a','192k','-movflags','+faststart',str(output),
    ])
    result=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',errors='replace',
                          timeout=3600,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        if result.returncode!=0 or not output.is_file() or output.stat().st_size==0:
            raise HTTPException(400,'视频合并失败：'+(result.stderr or '')[-500:])
        merged=register(output.read_bytes(),str(name or '合并视频'),'.mp4')
        merged.update(width=width,height=height,duration=round(total_duration,3),fps=fps)
        with LOCK:
            items=media_all()
            if merged['id'] in items:
                items[merged['id']].update(width=width,height=height,duration=round(total_duration,3),fps=fps)
                write(BASE/'media.json',items)
        return merged
    finally:
        output.unlink(missing_ok=True)

@router.post('/tools')
def tool(payload:dict=Body(...)):
    if payload.get('operation')=='merge_videos':
        ids=payload.get('media_ids') or []
        if not isinstance(ids,list):raise HTTPException(400,'合并视频列表无效')
        return [_merge_video_media(list(dict.fromkeys(str(value) for value in ids if value)),str(payload.get('name') or '合并视频'))]
    if payload.get('operation')=='compose_grid':
        rows=int(payload.get('rows',3));cols=int(payload.get('cols',3));ids=payload.get('media_ids') or []
        if not 1<=rows<=4 or not 1<=cols<=4 or not isinstance(ids,list) or len(ids)>16:raise HTTPException(400,'拼图网格无效')
        ratios={'16:9':16/9,'9:16':9/16,'1:1':1,'4:3':4/3,'3:4':3/4};ratio=ratios.get(payload.get('aspect','16:9'))
        if ratio is None or not any(ids[:rows*cols]):raise HTTPException(400,'请选择图片和拼图比例')
        # Size each cell from its source pixels, never from the canvas preview.
        aspect_w,aspect_h=map(int,payload.get('aspect','16:9').split(':'))
        images=[];units=1
        for i,mid in enumerate(ids[:rows*cols]):
            if not mid:continue
            if media(mid)['kind']!='image':raise HTTPException(400,'格子仅支持图片')
            path=media_path(mid)
            with Image.open(path) as source:
                w,h=source.size
                if source.getexif().get(274) in {5,6,7,8}:w,h=h,w
            units=max(units,math.ceil(w/aspect_w),math.ceil(h/aspect_h))
            images.append((i,path))
        cell_w,cell_h=aspect_w*units,aspect_h*units
        width,height=cell_w*cols,cell_h*rows
        # Reject excessive allocations explicitly instead of silently shrinking.
        max_pixels=MAX_IMAGE_PIXELS
        if width*height>max_pixels:raise HTTPException(400,'合成图片超过1.6亿像素，请减少格子数量或使用较小图片')
        result=Image.new('RGB',(width,height),'#ffffff')
        for i,path in images:
            with Image.open(path) as source:
                im=ImageOps.exif_transpose(source).convert('RGB')
            left=(i%cols)*cell_w;top=(i//cols)*cell_h
            # No source is downsampled; smaller images may expand to match the preview.
            fitted=ImageOps.contain(im,(cell_w,cell_h),method=Image.Resampling.LANCZOS)
            result.paste(fitted,(left+(cell_w-fitted.width)//2,top+(cell_h-fitted.height)//2))
        out=io.BytesIO();result.save(out,'PNG');return [register(out.getvalue(),str(payload.get('name') or '分镜格子')+' · 合成','.png',max_pixels=max_pixels)]
    op=payload.get('operation');mid=payload.get('media_id');m=media(mid);path=media_path(mid)
    if op=='extract_frames':
        if m['kind']!='video':raise HTTPException(400,'请选择视频')
        duration=float(json.loads(command([FFPROBE,'-v','error','-show_entries','format=duration','-of','json',path]))['format']['duration'])
        if not math.isfinite(duration) or duration<=0:raise HTTPException(400,'无法读取视频时长')
        mode=payload.get('frame_mode')
        if mode=='last':
            # Decode the bounded tail and reverse it to select the last actual frame.
            raw=command([FFMPEG,'-v','error','-sseof',str(-min(1,duration)),'-i',path,'-vf','reverse','-frames:v','1','-f','image2pipe','-vcodec','png','-'])
            return [register(raw,m['name']+' · 尾帧','.png')]
        count=max(1,min(24,int(payload.get('count',6))));times=payload.get('times') or [duration*i/count for i in range(count)]
        if mode=='first':times=[0]
        elif mode=='current':
            sec=float(payload.get('current_time',0))
            if not math.isfinite(sec):raise HTTPException(400,'当前播放时间无效')
            sec=max(0,min(sec,duration));start=max(0,sec-1)
            # Select the frame being displayed at this time, not the next frame.
            raw=command([FFMPEG,'-v','error','-ss',str(start),'-t',str(sec-start+.0001),'-i',path,
                         '-vf',f'select=lte(t\\,{sec-start+.00001}),reverse','-frames:v','1','-f','image2pipe','-vcodec','png','-'])
            return [register(raw,f"{m['name']} · 当前帧 {sec:.2f}秒",'.png')]
        elif mode is not None:raise HTTPException(400,'不支持的抽帧方式')
        if len(times)>24:raise HTTPException(400,'最多抽取24帧')
        result=[]
        for sec in times:
            sec=float(sec)
            if not math.isfinite(sec) or not 0<=sec<duration:raise HTTPException(400,'抽帧时间超出视频时长')
            raw=command([FFMPEG,'-v','error','-ss',str(sec),'-i',path,'-frames:v','1','-f','image2pipe','-vcodec','png','-'])
            label='首帧' if mode=='first' else f'当前帧 {sec:.2f}秒' if mode=='current' else f'{sec:.2f}秒'
            result.append(register(raw,f"{m['name']} · {label}",'.png'))
        return result
    if m['kind']!='image':raise HTTPException(400,'请选择图片')
    if op=='upscale':
        request_id=ident(str(payload.get('request_id') or '')) if payload.get('request_id') else ''
        cancel_event=threading.Event() if request_id else None
        if request_id:
            with LOCK:
                if request_id in TOOL_CANCEL_EVENTS:raise HTTPException(409,'超分任务编号重复，请重试')
                TOOL_CANCEL_EVENTS[request_id]=cancel_event
        try:
            with video_gate.slot():
                if cancel_event is not None and cancel_event.is_set():raise HTTPException(409,'超分放大已取消')
                data=local_image_tools.upscale_image(
                    path,
                    cancel_check=(lambda:bool(cancel_event and cancel_event.is_set())) if cancel_event else None,
                )
            return [register(data,m['name']+' · 超分放大','.png')]
        except RuntimeError as exc:
            if cancel_event is not None and cancel_event.is_set():raise HTTPException(409,'超分放大已取消') from exc
            raise
        finally:
            if request_id:
                with LOCK:TOOL_CANCEL_EVENTS.pop(request_id,None)
    im=ImageOps.exif_transpose(Image.open(path)).convert('RGBA')
    if op=='grid_crop':
        rows=max(1,min(8,int(payload.get('rows',2))));cols=max(1,min(8,int(payload.get('cols',2))));result=[]
        for y in range(rows):
            for x in range(cols):
                part=im.crop((round(x*im.width/cols),round(y*im.height/rows),round((x+1)*im.width/cols),round((y+1)*im.height/rows)))
                b=io.BytesIO();part.save(b,'PNG');result.append(register(b.getvalue(),f"{m['name']} · {y+1}-{x+1}",'.png'))
        return result
    if op=='crop':
        box=payload.get('box',[0,0,1,1])
        if len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box):raise HTTPException(400,'裁剪坐标无效')
        x,y,w,h=box
        if x<0 or y<0 or w<=0 or h<=0 or x+w>1.001 or y+h>1.001:raise HTTPException(400,'裁剪框超出图片')
        im=im.crop((round(x*im.width),round(y*im.height),round((x+w)*im.width),round((y+h)*im.height)))
    elif op=='draw':
        strokes=payload.get('strokes',[])
        if len(strokes)>500:raise HTTPException(400,'笔画过多')
        draw=ImageDraw.Draw(im)
        for s in strokes:
            points=s.get('points',[])
            if len(points)>5000:raise HTTPException(400,'笔画过长')
            xy=[(max(0,min(1,float(a)))*im.width,max(0,min(1,float(b)))*im.height) for a,b in points]
            if len(xy)>1:draw.line(xy,fill=s.get('color','#ef4444'),width=max(1,min(100,int(s.get('width',5)))),joint='curve')
    elif op=='rotate':im=im.rotate(float(payload.get('degrees',90)),expand=True)
    else:raise HTTPException(400,'不支持的素材工具')
    out=io.BytesIO();im.save(out,'PNG');return [register(out.getvalue(),m['name']+' · '+{'crop':'裁剪','draw':'涂鸦','rotate':'旋转'}[op],'.png')]


@router.post('/tools/upscale/{request_id}/cancel')
def cancel_upscale(request_id:str):
    request_id=ident(request_id)
    with LOCK:event=TOOL_CANCEL_EVENTS.get(request_id)
    if event:event.set()
    return {'ok':True}

def video_references(refs,mode,limits=None):
    if mode not in {'multi_reference','text_to_video','first_frame','last_frame','first_last'}:raise ValueError('视频模式无效')
    images=[m for m in refs if m['kind']=='image']
    if mode=='text_to_video':return []
    if mode=='first_frame':return images[:1]
    if mode=='last_frame':return images[1:2] if len(images)>1 else images[:1]
    if mode=='first_last':return images[:2]
    limits=limits or {'image':9,'audio':3,'video':3}
    counts={'image':0,'audio':0,'video':0};result=[]
    for m in refs:
        counts[m['kind']]+=1
        if counts[m['kind']]<=limits[m['kind']]:result.append(m)
    return result

def references(payload):
    ids=list(dict.fromkeys(payload.get('references',[])))
    video=payload.get('kind') in {'video','h3'};mode=payload.get('mode','multi_reference')
    result=[media(i) for i in ids]
    limits=rh_video.model(str(payload.get('video_model') or '')).get('reference_limits') if video else None
    if video:result=video_references(result,mode,limits)
    maximum=sum(limits.values()) if limits else 15
    if len(result)>maximum:raise ValueError(f'参考素材最多{maximum}个')
    return result

def replace_mentions(prompt, refs):
    counts={'image':0,'audio':0,'video':0};tags={}
    for m in refs:
        counts[m['kind']]+=1;tag=f"<{ {'image':'Picture','audio':'Audio','video':'Video'}[m['kind']] } {counts[m['kind']]}>"
        for name in [m['name'],*m.get('aliases',[])]:tags[name]=tag
    for name in sorted(tags,key=len,reverse=True):prompt=prompt.replace('@'+name,tags[name])
    return prompt

def h3_contract(payload,refs):
    """Match the basic-video mode envelopes without overriding an audio's role."""
    mode=payload.get('mode','multi_reference');duration=float(payload.get('duration',8))
    if mode not in {'multi_reference','text_to_video','first_frame','last_frame','first_last'} or not math.isfinite(duration) or not 4<=duration<=15:raise ValueError('视频模式或时长无效')
    images=[m for m in refs if m['kind']=='image']
    if mode in {'first_frame','last_frame','first_last'} and len(images)<(2 if mode=='first_last' else 1):raise ValueError('请连接当前模式所需的首帧或尾帧图片')
    if mode=='multi_reference' and not refs:mode='text_to_video'
    fields='integrated_multimodal_description, overall_soundscape, non_diegetic_music'
    if mode=='multi_reference':
        contract='Ref2VA: output exactly these six sections in order: subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music. Define references by their actual roles; images defining a character or scene belong in a Subject definition citing Picture N, not an invented concrete keyframe. detailed_description normally contains 350-500 English words.'
    elif mode=='text_to_video':contract=f'T2VA: start directly with integrated_multimodal_description: [Shot 1] and output exactly {fields}, in order. No Picture, Audio or Video labels or image-alignment line.'
    elif mode=='first_frame':contract=f"I2VA: exact first line: For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced. Then one blank line and exactly {fields}. Preserve the actual first-frame composition and develop forward."
    elif mode=='first_last':contract=f'FL2VA: first line: How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the {duration:.2f}-second mark of the target video. Replace N with the actual final shot number (1 for a continuous shot). Then one blank line and exactly {fields}. Describe a continuous visible path between the two frames.'
    else:contract=f'L2VA: first line: How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the {duration:.2f}-second mark of the target video. Replace N with the actual final shot number (1 for a continuous shot). Then one blank line and exactly {fields}. Infer the earlier state and converge on the real last frame.'
    if any(m['kind']=='audio' for m in refs):
        rules=read_resource_text(RESOURCES_DIR/'prompts/h3_ref2va_rules.txt')
        audio_contract=(
            'Each referenced audio needs a compatible retention_analysis line. Audio presence alone never implies speech, '
            'lip-sync or copying. Decide each audio role from the user intent: voice/timbre/声线/音色 reference means reference '
            'and [audio reference], not fully_copy or audio reuse. Do not import the sample recording\'s words, music or noise '
            'into that role. Speak only the user\'s specified dialogue; after it finishes the mouth closes and no extra words follow. '
            'Without requested dialogue/narration/singing or explicit audio replay, characters remain silent with closed mouths '
            'even if a voice sample is attached. Only explicit reuse/replay of the original audio permits fully_copy '
            '(entire final soundtrack) or partially_copy (selected layers/parts); synchronize lips only when the user '
            'requests the visible subject to perform it. Never combine new user dialogue with a contradictory requirement '
            'to fully copy an unrelated sample recording. Audio samples are not transcribed here: do not guess their words. '
            'Never create Audio N from a video merely because it contains sound. For a timbre-only role, '
            'use [audio reference] in summary and the exact retention marker "<Audio N>: reference -".'
        )
    else:
        # The shared rules assume a supplied recording and default to copying it.
        rules=(
            'Convert the user’s intent into a MiniMax H3 video prompt. Preserve the specified subjects, '
            'actions, camera, lighting, setting and timing. Use the attached pictures or videos according to their '
            'specified roles, and use only the reference labels listed in the request. Describe visible action in '
            'chronological order and keep the requested shot boundaries.'
        )
        audio_contract=(
            'No audio reference is attached. Use no Audio labels, audio-reference tags or audio-reuse tags. '
            'Describe requested ambience and sound effects in overall_soundscape. Keep requested dialogue or singing '
            'in the shot and attribute it to the correct speaker. A video that contains sound is still a Video reference.'
        )
    system=(
        rules+'\n\nMODE CONTRACT (the current mode determines the envelope):\n'+contract
        +f'\nTarget duration: {duration:.2f} seconds. Output only the final English prompt, no fences, title or explanation, '
        '<=7000 characters. Use one continuous [Shot 1] unless the user explicitly requests cuts. Preserve the exact original '
        'dialogue/lyrics in <d>[Language] ...</d>, with the same speaker ID at every vocal event. Do not invent speech, narration, '
        'lyrics, subtitles or reference labels. Non-requested background score is N/A.\nAUDIO ROLE CONTRACT: '+audio_contract
    )
    return system,mode

_CANVAS_SPEECH_CUE = re.compile(
    r'(?:说道|说|问道|问|喊道|喊|高喊|大喊|齐喊|喝道|答道|回答|笑道|冷笑|低语|'
    r'低声道|沉声道|厉声道|宣布|念道|唱道|喃喃|自语|骂道|吼道|补充道|解释道|'
    r'开口说|开口|响起|内心独白|旁白|画外音)'
    r'[^"“”\n]{0,16}[:：]\s*["“]([^"”\n]{1,180})'
)

def _canvas_source_dialogue_items(source:str)->list[tuple[int,str]]:
    """Extract high-confidence Chinese spoken lines with their source shot number."""
    from .story_prompt_validation import dialogue_key

    items=[];seen=set()
    for match in _CANVAS_SPEECH_CUE.finditer(str(source or '')):
        text=match.group(1).strip().strip('"“”')
        key=dialogue_key(text)
        if not key or key in seen or not re.search(r'[\u4e00-\u9fff]',text):
            continue
        headings=list(re.finditer(r'\[(?:镜头|Shot)\s*(\d+)\]',str(source or '')[:match.start()],re.I))
        shot=int(headings[-1].group(1)) if headings else 1
        seen.add(key);items.append((shot,text))
    return items

def _canvas_source_dialogue_lines(source:str)->list[str]:
    return [line for _,line in _canvas_source_dialogue_items(source)]

_CANVAS_DIALOGUE_TAG = re.compile(r'<d>\s*(?:\[([^\]\n]+)\])?\s*(.*?)\s*</d>',re.S)
_CHINESE_LANGUAGE_TAGS={'chinese','zh','中文','汉语'}

def _canvas_missing_dialogues(text:str,source:str)->list[tuple[int,str]]:
    from .story_prompt_validation import dialogue_key

    valid={
        dialogue_key(body)
        for language,body in _CANVAS_DIALOGUE_TAG.findall(text)
        if str(language or '').strip().lower() in _CHINESE_LANGUAGE_TAGS
    }
    missing=[]
    for shot,line in _canvas_source_dialogue_items(source):
        key=dialogue_key(line)
        if not any(key in tagged or tagged in key for tagged in valid):
            missing.append((shot,line))
    return missing

def _repair_canvas_dialogue_tags(text:str,source:str)->str:
    """Wrap exact Chinese dialogue already present in the timeline without translation."""
    from .story_prompt_validation import dialogue_key

    lines=_canvas_source_dialogue_lines(source)
    if not lines:return text
    start=text.find('detailed_description:')
    end=text.find('overall_soundscape:',start+1)
    if start<0 or end<0:return text
    section=text[start:end]
    for line in lines:
        key=dialogue_key(line)
        if not any(shot_line==line for _,shot_line in _canvas_missing_dialogues(section,source)):
            continue
        replaced=False
        for match in list(_CANVAS_DIALOGUE_TAG.finditer(section)):
            language,body=match.groups()
            if str(language or '').strip().lower() in _CHINESE_LANGUAGE_TAGS:
                continue
            body_key=dialogue_key(body)
            if key in body_key or body_key in key:
                section=section[:match.start()]+f'<d>[Chinese] {line}</d>'+section[match.end():]
                replaced=True
                break
        if replaced:continue
        for quoted in (f'"{line}"',f'“{line}”'):
            if quoted in section:
                section=section.replace(quoted,f'<d>[Chinese] {line}</d>',1)
                break
    return text[:start]+section+text[end:]

def _insert_canvas_dialogue_tags(text:str,source:str)->str:
    """Deterministic final fallback: insert missing source lines into their nearest shot."""
    missing=_canvas_missing_dialogues(text,source)
    if not missing:return text
    start=text.find('detailed_description:')
    end=text.find('overall_soundscape:',start+1)
    if start<0 or end<0:return text
    section=text[start:end]
    shots=list(re.finditer(r'\[Shot\s+(\d+)\]',section,re.I))
    if not shots:return text
    for source_shot,line in missing:
        target=next((match for match in shots if int(match.group(1))==source_shot),shots[-1])
        following=next((match for match in shots if match.start()>target.start()),None)
        position=following.start() if following else len(section)
        while position>target.end() and section[position-1] in '\r\n \t':
            position-=1
        section=section[:position]+f'\n<d>[Chinese] {line}</d>\n'+section[position:]
        shots=list(re.finditer(r'\[Shot\s+(\d+)\]',section,re.I))
    return text[:start]+section+text[end:]


def _canvas_voice_reference_only(source:str)->bool:
    voice=bool(re.search(r'声线|音色|voice[ -]?(?:timbre|quality|reference|clon)',source,re.I))
    if not voice:
        return False
    if re.search(
        r'(?:不要|不得|禁止|无需|不能).{0,10}(?:复用|照抄|播放|使用).{0,10}(?:原音频|原音轨|录音)|'
        r'\b(?:do\s+not|don\'t|never|must\s+not)\b.{0,24}\b(?:reuse|copy|replay)\b',
        source,
        re.I,
    ):
        return True
    replay=bool(re.search(
        r'复用|照着.*音频|原音频.*(?:播放|配音)|完整.*(?:音轨|录音)|'
        r'fully_copy|partially_copy|audio reuse|replay|copy.*audio',
        source,
        re.I,
    ))
    return not replay


def _repair_canvas_audio_reference(text:str,source:str)->str:
    if not _canvas_voice_reference_only(source):
        return text
    text=re.sub(
        r'(\[[^\]\n]*?)\baudio\s+reuse\b([^\]\n]*\])',
        lambda match:match.group(1)+'audio reference'+match.group(2),
        text,
        flags=re.I,
    )
    text=re.sub(
        r'(?mi)^([ \t]*(?:[-*•]\s*)?<Audio\s+\d+>[^\n:]*:\s*)'
        r'(?:fully_copy|partially_copy|audio[_\s]+reuse|\[audio\s+reuse\])',
        r'\1reference',
        text,
    )
    return re.sub(r'\breused source signal\b','referenced source signal',text,re.I)


def _h3_validation_error(text,mode,duration,refs,source,finish_reason=None)->tuple[str,str] | None:
    from .ai_service import _valid_h3_prompt, _valid_h3_base_prompt, _H3_FIELDS

    if finish_reason=='length':
        return '文本模型的返回内容被截断','Shorten the prose and finish every required section.'
    if not text:
        return '文本模型未返回提示词','Output the complete final H3 prompt directly.'
    if len(text)>7000:
        return '转换结果超过 7000 字符','Shorten the prompt to 7000 characters or fewer and retain all sections.'
    if mode=='multi_reference':
        if not _valid_h3_prompt(text) or not text.startswith('subject_definitions:') or any(text.count(k)!=1 for k in _H3_FIELDS) or '[Shot 1]' not in text or '```' in text:
            return '文本模型的返回内容不符合 H3 多参格式','Start with subject_definitions:. Include each of the six sections once in order and put [Shot 1] in the timeline.'
    elif not _valid_h3_base_prompt(text,mode,float(duration)):
        return '文本模型的返回内容不符合当前视频模式的 H3 格式','Use the exact opening and three sections specified in MODE CONTRACT for this video mode.'
    allowed={(kind.title() if kind!='image' else 'Picture',index+1) for kind in ['image','audio','video'] for index,_ in enumerate(m for m in refs if m['kind']==kind)}
    actual={(kind,int(index)) for kind,index in re.findall(r'<(Picture|Audio|Video)\s+(\d+)>',text)}
    if unknown:=actual-allowed:
        labels=', '.join(f'<{kind} {index}>' for kind,index in sorted(unknown)[:3])
        return f'转换结果引用了未连接的素材 {labels}','Remove unsupported labels such as '+labels+' and use only the listed references.'
    if mode=='multi_reference' and (missing:=allowed-actual):
        labels=', '.join(f'<{kind} {index}>' for kind,index in sorted(missing))
        return f'转换结果遗漏了参考素材 {labels}','Include the missing reference labels exactly as written: '+labels+'.'
    missing_dialogues=_canvas_missing_dialogues(text,source)
    if missing_dialogues:
        exact='；'.join(line for _,line in missing_dialogues[:4])
        return (
            '转换结果丢失、翻译或改写了中文台词',
            'Keep these source dialogue lines verbatim in Chinese inside '
            '<d>[Chinese] ...</d> in detailed_description at the matching shot: '+exact
        )
    # Explicit timbre-only intent must not turn into replay of a sample recording.
    if _canvas_voice_reference_only(source) and re.search(r'<Audio\s+\d+>[^\n:]*:\s*(?:fully_copy|partially_copy)\b|\[.*audio reuse',text,re.I):
        return '转换结果把音色参考写成了原声复用','Use the requested timbre reference only and remove sample replay or reuse.'
    return None

def h3_valid(text,mode,duration,refs,source):
    return _h3_validation_error(text,mode,duration,refs,source) is None

def llm(settings,payload,refs,system):
    catalog=models()['llm'][active_region(settings)];model=next((m for m in catalog if m['modelKey']==payload.get('text_model')),None)
    if not model:raise ValueError('请选择当前站点支持的文本模型')
    imgs=[m for m in refs if m['kind']=='image']
    if len(imgs)>9:raise ValueError('文本视觉理解最多9张参考图片')
    if imgs and not model['capabilities'].get('vision'):raise ValueError('参考图片需要支持视觉的文本模型')
    content=[{'type':'text','text':payload['prompt']}]
    for index,m in enumerate(imgs,1):
        im=ImageOps.exif_transpose(Image.open(media_path(m['id'])));im.thumbnail((1200,1200));b=io.BytesIO();im.convert('RGB').save(b,'JPEG')
        label=f'Reference image <Picture {index}>' if payload.get('kind')=='h3' else '参考图片：@'+m['name']
        content.extend([{'type':'text','text':label},{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()}}])
    key=active_key(settings)
    if not key:raise ValueError('请在设置中填写当前 RunningHub 站点 API Key')
    model_key=str(model['modelKey'])
    controls_ok=model_key not in NO_SAMPLING_CONTROLS
    body={'model':model_key,'messages':[{'role':'system','content':system},{'role':'user','content':content}], 'max_tokens':24000 if payload.get('kind')=='h3' else 6000,'stream':False,**({'temperature':.18} if payload.get('kind')=='h3' and controls_ok else {})}
    # 画布的文本创作 / H3 转换默认关掉隐藏思考（与软件其它模块一致：更快、更省，
    # 也避免 reasoning 吃满 token 导致空回复）；节点上显式选了「开启思考」才用各家默认。
    if payload.get('thinking') is not True and controls_ok:body['thinking']={'type':'disabled'}
    def submit():
        return requests.post(llm_base_url(settings)+'/chat/completions',headers={'Authorization':'Bearer '+key},json=dict(body),timeout=180)
    with llm_gate.slot():
        try:response=submit()
        except requests.RequestException as e:raise ValueError('文本服务连接失败，请检查网络后重试；原始提示词已保留') from e
        if response.status_code==400 and ('thinking' in body or 'temperature' in body):
            # Some reasoning models expose OpenAI-compatible chat completions
            # but reject both sampling temperature and the thinking switch.
            # Remove both optional controls once and retry with model defaults.
            NO_SAMPLING_CONTROLS.add(model_key)
            body.pop('thinking',None);body.pop('temperature',None)
            try:response=submit()
            except requests.RequestException as e:raise ValueError('文本服务连接失败，请检查网络后重试；原始提示词已保留') from e
        if not response.ok:
            try:detail=str(response.json().get('error',{}).get('message') or response.text[:500])
            except Exception:detail=response.text[:500]
            raise ValueError(f'RunningHub 文本请求失败（{response.status_code}）：{detail}')
        body=response.json();text=body['choices'][0]['message']['content']
        if isinstance(text,list):text='\n'.join(p.get('text','') for p in text if isinstance(p,dict))
        if not text and payload.get('kind')!='h3':raise ValueError('文本模型返回为空，请更换模型或重试')
        usage=body.get('usage',{})
        if payload.get('kind')=='h3':usage={**usage,'finish_reason':body['choices'][0].get('finish_reason')}
        return text or '',usage

def generate_image(settings,payload,refs,on_task,stop):
    region=image_region(settings)
    row=next((m for m in models()['images'] if m['endpoint']==payload.get('image_model')),None)
    if not row:raise ValueError('生图模型无效')
    task_id=payload.get('remote_task_id')
    if row.get('retired') and not task_id:raise ValueError('该图片模型已下线，请选择其他模型')
    image_refs=[m for m in refs if m['kind']=='image']
    if payload.get('reverse') and row['endpoint']!='local/moss-image':
        # 反推会把参考图变成文字描述，最终是纯文生图；不能继续使用
        # 因“已连接图片”而自动选中的图生图端点，否则会把刚清空的参考图
        # 误报成“没有连接图片”。
        family=row['endpoint'].rsplit('/',1)[0]
        text_models=[
            m for m in models()['images']
            if m['endpoint'].rsplit('/',1)[0]==family
            and not any(p['type']=='IMAGE' and p.get('required') for p in m['params'])
            and m['prices'].get(region)
        ]
        if text_models:row=text_models[0]
    if row['endpoint']=='local/moss-image':
        if any(m['kind']!='image' for m in refs) or image_refs:
            raise ValueError('本地 MOSS 仅支持文生图，请断开参考图片')
        params=payload.get('params') or {}
        try:steps=int(params.get('steps') or 35)
        except (TypeError,ValueError):steps=35
        loras={key:float(params.get(key) or 0) for key in moss_local.LORAS}
        data=moss_local.generate(
            replace_mentions(payload['prompt'],refs),
            aspect=payload.get('aspect','1:1'),
            resolution=payload.get('resolution','1MP'),
            steps=steps,
            seed=payload.get('seed') if isinstance(payload.get('seed'),int) else None,
            loras=loras,
            cancel_check=stop,
        )
        return [register(data,'MOSS生成图片','.png')]
    if not row['prices'].get(region) and not task_id:raise ValueError('当前站点没有该模型的公开报价，请选择本站模型')
    if any(m['kind']!='image' for m in refs):raise ValueError('生图仅支持参考图片')
    fields={p['fieldKey']:p for p in row['params']};image_fields=[k for k,v in fields.items() if v['type']=='IMAGE']
    if image_refs and not image_fields:
        candidates=[m for m in models()['images'] if m['endpoint'].rsplit('/',1)[0]==row['endpoint'].rsplit('/',1)[0] and any(p['type']=='IMAGE' for p in m['params']) and m['prices'].get(region)]
        if not candidates:raise ValueError('当前端点为文生图，请选择参考图编辑端点')
        row=candidates[0];fields={p['fieldKey']:p for p in row['params']};image_fields=[k for k,v in fields.items() if v['type']=='IMAGE']
    if not image_refs and any(fields[k].get('required') for k in image_fields):raise ValueError('请连接或@至少一张参考图片')
    body={};values={**payload.get('params',{}),'prompt':replace_mentions(payload['prompt'],refs),'aspectRatio':payload.get('aspect','1:1'),'resolution':payload.get('resolution','2k')}
    for k,schema in fields.items():
        if schema['type']=='IMAGE':continue
        v=values.get(k,schema.get('defaultValue'))
        if v is None and schema.get('required'):raise ValueError('缺少模型参数：'+k)
        if v is None or (v=='' and not schema.get('required')):continue
        options=[x['value'] for x in (schema.get('options') or [])]
        if options and str(v) not in {str(x) for x in options}:raise ValueError('模型参数不支持：'+k+'='+str(v))
        body[k]=int(v) if schema['type']=='INT' else float(v) if schema['type']=='FLOAT' else v
        if schema['type'] in {'INT','FLOAT'}:
            if not math.isfinite(body[k]) or body[k]<(schema.get('min') if schema.get('min') is not None else -1e20) or body[k]>(schema.get('max') if schema.get('max') is not None else 1e20):raise ValueError('参数超出允许范围：'+k)
    key=active_key(settings,region)
    if not key:raise ValueError('请在设置中填写生图站点 API Key')
    base=image_base_url(settings);headers={'Authorization':'Bearer '+key}
    endpoint=row.get('apiEndpoints',{}).get(region,row['endpoint'])
    with image_gate.slot():
        if stop():raise ValueError('任务已取消')
        if not task_id:
            for k in image_fields:
                schema=fields[k];limit=int(schema.get('maxCount') or 10)
                if len(image_refs)>limit:raise ValueError(f'当前端点最多支持{limit}张参考图')
                urls=[rh_image_client._cached_upload(media_path(m['id']),base,headers,120) for m in image_refs]
                if urls:body[k]=urls[0] if k=='imageUrl' else urls
            r=requests.post(base+'/openapi/v2/'+endpoint,headers=headers,json=body,timeout=120)
            if not r.ok:raise ValueError(f'RunningHub 生图提交失败（{r.status_code}）')
            b=r.json();task_id=b.get('taskId') or b.get('task_id') or (b.get('data') or {}).get('taskId')
            if not task_id:raise ValueError('RunningHub 没有返回任务编号')
        on_task(task_id)
        deadline=time.monotonic()+900
        while time.monotonic()<deadline:
            if stop():raise ValueError('任务已取消；已提交的云端任务可能仍计费')
            try:
                r=requests.post(base+'/openapi/v2/query',headers=headers,json={'taskId':task_id},timeout=45);r.raise_for_status();b=r.json()
            except requests.RequestException:time.sleep(3);continue
            b=b.get('data') if isinstance(b.get('data'),dict) else b
            state=str(b.get('status','')).upper()
            if state in {'FAILED','ERROR','CANCEL','CANCELLED'}:raise ValueError('RunningHub 生图任务失败：'+str(b.get('errorMessage') or state))
            urls=[x.get('url') or x.get('outputUrl') for x in (b.get('results') or []) if isinstance(x,dict) and (x.get('url') or x.get('outputUrl'))]
            if urls:
                result=[]
                for url in urls[:9]:
                    r=requests.get(url,timeout=120);r.raise_for_status();im=Image.open(io.BytesIO(r.content));out=io.BytesIO();im.save(out,'PNG');result.append(register(out.getvalue(),'生成图片','.png'))
                return result
            time.sleep(3)
    raise ValueError('生图等待超时；请使用查询已有任务重试，避免重复计费')

def _canvas_relay_path(c: dict, node_id: str) -> tuple[str, ...]:
    local = {n['id'] for n in c['nodes'] if n['type'] == 'generate' and n.get('kind') == 'video'
             and (n.get('video_model') or 'local_h3') == 'local_h3'}
    parents = {e['target']: e['source'] for e in c['edges'] if e.get('sourceHandle') == 'chain'
               and e['source'] in local and e['target'] in local}
    if node_id not in parents and node_id not in parents.values():
        return ()
    path = [node_id]
    while path[-1] in parents:
        previous = parents[path[-1]]
        if previous in path:
            raise ValueError('接龙不能形成循环')
        path.append(previous)
    return tuple(reversed(path))


def _canvas_relay_preflight(c: dict, node_id: str) -> dict[str, Any]:
    """Find the earliest upstream clip that lacks a valid native relay context.

    A chain may contain more than one continuation. Checking only the immediate
    parent is insufficient: reconnecting a generated subtree to a new root also
    invalidates every old chain index below that join.
    """
    try:
        path = _canvas_relay_path(c, node_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if len(path) < 2:
        return {'needs_rebuild': False, 'blocked': False, 'blocked_status': '',
                'required_node_ids': [],
                'required_node_names': [], 'from_index': 0,
                'from_node_id': '', 'from_node_name': '', 'reason': ''}

    root = path[0]
    context_dir = f"h3_context/canvas/{ident(str(c.get('id') or 'canvas'))}/{ident(root)}"
    nodes = {str(node.get('id')): node for node in c.get('nodes', [])}
    latest: dict[str, dict[str, Any]] = {}
    latest_any: dict[str, dict[str, Any]] = {}
    for job in c.get('jobs', {}).values():
        if job.get('kind') != 'video':
            continue
        upstream_id = str(job.get('node_id') or '')
        if not upstream_id:
            continue
        stamp = float(job.get('created_at') or 0)
        current_any = latest_any.get(upstream_id)
        if current_any is None or stamp >= float(current_any.get('created_at') or 0):
            latest_any[upstream_id] = job
        if job.get('status') != 'complete':
            continue
        current = latest.get(upstream_id)
        if current is None or stamp >= float(current.get('created_at') or 0):
            latest[upstream_id] = job

    previous_index = len(path) - 1
    previous_id = path[-2]
    previous_job = latest_any.get(previous_id) or {}
    if previous_job.get('status') in {'error', 'cancelled'}:
        required = list(path[-2:])
        names = [
            str(nodes.get(item, {}).get('name') or f"第 {offset} 段视频")
            for offset, item in enumerate(path, start=1)
            if item in required
        ]
        return {
            'needs_rebuild': False,
            'blocked': True,
            'blocked_status': str(previous_job.get('status') or ''),
            'chain_root': root,
            'required_node_ids': required,
            'required_node_names': names,
            'from_index': previous_index,
            'from_node_id': previous_id,
            'from_node_name': names[0],
            'reason': f'上游第 {previous_index} 段未完成，请先重跑该段',
        }

    for index, upstream_id in enumerate(path[:-1], start=1):
        job = latest.get(upstream_id) or {}
        payload = job.get('payload') if isinstance(job.get('payload'), dict) else {}
        try:
            job_index = int(payload.get('chain_index') or 0)
        except (TypeError, ValueError):
            job_index = 0
        chain_matches = (
            payload.get('chain') is True
            and str(payload.get('chain_root') or '') == root
            and job_index == index
        )
        try:
            context_exists = comfy_client.chain_context_exists(context_dir, index)
        except Exception:
            context_exists = False
        if chain_matches and context_exists:
            continue

        required = list(path[index - 1:])
        names = [
            str(nodes.get(item, {}).get('name') or f"第 {offset} 段视频")
            for offset, item in enumerate(path, start=1)
            if item in required
        ]
        from_name = str(nodes.get(upstream_id, {}).get('name') or f"第 {index} 段视频")
        reason = (
            f"第 {index} 段接龙上下文文件缺失"
            if chain_matches else
            f"第 {index} 段不是在当前接龙链路中生成"
        )
        return {
            'needs_rebuild': True,
            'blocked': False,
            'blocked_status': '',
            'chain_root': root,
            'required_node_ids': required,
            'required_node_names': names,
            'from_index': index,
            'from_node_id': upstream_id,
            'from_node_name': from_name,
            'reason': reason,
        }
    return {'needs_rebuild': False, 'blocked': False, 'blocked_status': '',
            'chain_root': root,
            'required_node_ids': [], 'required_node_names': [],
            'from_index': 0, 'from_node_id': '', 'from_node_name': '',
            'reason': ''}


@router.get('/canvases/{cid}/relay-preflight')
def relay_preflight(cid:str, node_id:str):
    return _canvas_relay_preflight(get_canvas(cid), ident(node_id))


def _canvas_relay_input(c: dict, jid: str, path: tuple[str, ...]) -> tuple[str | None, str]:
    if _canvas_relay_path(c, path[-1]) != path:
        raise ValueError('接龙连线已变更，请重新提交')
    if len(path) == 1:
        return None, ''

    upstream = {job.get('node_id'): job for job in c['jobs'].values() if job['kind'] == 'video'}
    for index, node_id in enumerate(path[:-1], 1):
        if upstream.get(node_id, {}).get('status') in ACTIVE:
            return f'等待第 {index} 段生成完成', ''
    previous = path[-2]
    latest = upstream.get(previous, {})
    if latest.get('status') in {'error', 'cancelled'}:
        raise ValueError(f'上游第 {len(path)-1} 段未完成，请先重跑该段')

    videos = [h for h in c['history'] if h.get('node_id') == previous and h['kind'] == 'video' and h.get('media_id')]
    if latest.get('finished_at', 0) >= c['jobs'][jid]['created_at']:
        # A rerun completed while this job was waiting. Use its result even
        # when the node still previews one of its earlier takes.
        fresh = next((h['media_id'] for h in reversed(videos) if h.get('job_id') == latest.get('id')), '')
        if fresh:
            return None, fresh
    node = next(n for n in c['nodes'] if n['id'] == previous)
    selected = next((h['media_id'] for h in videos if h['id'] == node.get('selected_result_id')), '')
    mid = node.get('replacement_media_id') or node.get('media_id') or selected or (
        videos[-1]['media_id'] if videos else node.get('preview_media_id'))
    if mid:
        return None, str(mid)
    context, index = _canvas_relay_context(c['jobs'][jid]['payload'])
    if comfy_client.chain_context_exists(context, index-1):
        return None, ''
    return f'等待第 {len(path)-1} 段生成', ''


def _collect_relay_clicks(cid: str, root: str) -> None:
    # Called under LOCK after persisting the request. A short window lets
    # successive clicks join the same chain even if earlier previews exist.
    key = (cid, root)
    previous = RELAY_QUEUE_WAKES.get(key)
    if previous is not None:
        previous.cancel()

    def recheck():
        with LOCK:
            if RELAY_QUEUE_WAKES.get(key) is not wake:
                return
            RELAY_QUEUE_WAKES.pop(key)
        job_manager.recheck_waiting('canvas_'+cid)

    wake = threading.Timer(RELAY_QUEUE_SETTLE_SECONDS, recheck)
    wake.daemon = True
    RELAY_QUEUE_WAKES[key] = wake
    wake.start()


def _canvas_relay_context(payload:dict[str,Any])->tuple[str,int]:
    canvas_id=ident(str(payload.get('canvas_id') or 'canvas'))
    root_id=ident(str(payload.get('chain_root') or payload.get('node_id') or 'root'))
    try:index=max(1,int(payload.get('chain_index') or 1))
    except (TypeError,ValueError):index=1
    return f"h3_context/canvas/{canvas_id}/{root_id}",min(index,200)

def _canvas_relay_prompt(prompt:str,index:int)->str:
    if index<=1:
        rule="Continuity lock: keep one continuous shot and preserve the same subject identity, wardrobe, scene, lighting and lens. Do not reset the pose or environment at the end."
    else:
        rule="Continuity lock: continue directly from the supplied 22-frame Motion Context. Preserve the same subject identity, wardrobe, scene, lighting, camera direction and lens. Do not cut, reset, or start a new pose."
    return prompt.rstrip()+'\n\n'+rule

def _canvas_audio_mode(prompt:str)->str:
    """Canvas audio is a timbre reference unless the user explicitly asks for reuse."""
    if re.search(
        r'(?:不要|不得|禁止|无需|不能).{0,8}(?:复用|使用|保留).{0,10}'
        r'(?:参考音频|原音频|原音轨|原始录音)|'
        r'\b(?:do\s+not|don\'t|never|must\s+not)\b.{0,24}'
        r'\b(?:reuse|use)\b.{0,24}\b(?:source|reference)\s+audio',
        prompt,
        re.I,
    ):
        return 'reference_only'
    if re.search(
        r'\b(?:fully_copy|partially_copy)\b|\[(?:audio reuse|reuse)\b|'
        r'\b(?:reuse|use)\b.{0,32}\b(?:source|reference)\s+audio(?:\s+track)?\b',
        prompt,
        re.I,
    ):
        return 'lock_source'
    if re.search(
        r'(?:复用|使用|保留|直接采用).{0,10}(?:参考音频|原音频|原音轨|原始录音)|'
        r'(?:原音频|原音轨|原始录音).{0,10}(?:原样|完整|直接).{0,10}(?:播放|复用|使用)',
        prompt,
    ):
        return 'lock_source'
    return 'reference_only'

def _canvas_relay_audio_mode(prompt:str,index:int)->str:
    # Canvas references describe timbre. Reusing the source recording verbatim
    # makes the model repeat the sample and leaves electrical tails after it ends.
    return 'reference_only'

def _extract_canvas_relay_seed(source:Path,destination:Path)->None:
    """Extract the final 22 frames at 24 fps as a usable Motion Context seed."""
    command([
        FFMPEG,'-y','-hide_banner','-loglevel','error','-sseof','-1.25','-i',source,
        '-map','0:v:0','-an','-vf',f'fps=24,scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1,'
        f'reverse,trim=end_frame={H3_CHAIN_CONTEXT_FRAMES},reverse,setpts=N/(24*TB)',
        '-c:v','libx264','-preset','veryfast','-crf','18',
        '-pix_fmt','yuv420p','-movflags','+faststart',destination,
    ])
    if not destination.is_file() or destination.stat().st_size==0:
        raise ValueError('无法从上一段视频提取 22 帧接龙参考')

def canvas_video(payload,refs,progress,stop):
    video_model=str(payload.get('video_model') or 'local_h3')
    relay=bool(payload.get('chain'))
    if video_model!='local_h3':
        if relay:raise ValueError('本地 H3 才能使用接龙')
        data,suffix=rh_video.generate(settings_store.load(),payload,refs,media_path,
                                      lambda task: payload.get('_on_task',lambda _:None)(task),stop)
        if stop():
            raise ValueError('任务已取消')
        if suffix not in {'.mp4','.webm','.mov'}:
            suffix='.mp4'
        return [register(data,rh_video.model(video_model).get('name') or 'API生成视频',suffix)]
    mode=payload.get('mode','multi_reference')
    if mode=='multi_reference' and not refs:mode='text_to_video'
    grouped={k:[media_path(m['id']) for m in refs if m['kind']==k] for k in ['image','audio','video']}
    if len(grouped['image'])>9 or len(grouped['audio'])>3 or len(grouped['video'])>3:raise ValueError('H3最多9图片、3音频、3视频参考')
    if mode=='text_to_video' and refs:raise ValueError('文生视频模式不使用参考素材，请移除素材或切换模式')
    if mode!='multi_reference' and (grouped['audio'] or grouped['video']):raise ValueError('音视频参考请使用多参模式')
    if mode in {'first_frame','last_frame'} and len(grouped['image'])!=1:raise ValueError('首帧/尾帧模式需要一张图片')
    if mode=='first_last' and len(grouped['image'])!=2:raise ValueError('首尾帧模式需要两张图片')
    duration=float(payload.get('duration',8));steps=int(payload.get('steps',8))
    if payload.get('quality','full') not in {'full','balanced','pruned'} or payload.get('aspect','16:9') not in {'16:9','9:16','1:1','4:3','3:4','21:9'} or payload.get('resolution','480p') not in {'360p','480p','540p','720p','1080p'}:raise ValueError('视频版本、比例或分辨率无效')
    strength=float(payload.get('accel_strength',1))
    if not math.isfinite(strength) or not 0<=strength<=2:raise ValueError('加速LoRA强度需在0–2之间')
    if not 4<=duration<=15 or steps not in [4,6,8,10]:raise ValueError('H3支持4–15秒和4/6/8/10步')
    selected=payload.get('lora','none')
    if selected!='none' and selected not in LORAS:raise ValueError('LoRA预设无效')
    style_lora=None if selected=='none' else {'enabled':True,'id':selected,**({'strengths':payload['lora_strengths']} if payload.get('lora_strengths') is not None else {})}
    if payload.get('audio_mode'):
        audio_mode=str(payload['audio_mode']).lower()
    elif relay and grouped['audio']:
        audio_mode='reference_only'
    else:
        audio_mode='native'
    if audio_mode not in {'native','reference_only','lock_source','remix_source'}:
        raise ValueError('画布音频驱动模式无效')
    if relay:
        context_dir,chain_index=_canvas_relay_context(payload)
        prompt=replace_mentions(payload['prompt'],[m for m in refs if m['kind']=='image'])
        seed_dir=None
        seed_path=None
        try:
            if chain_index>1 and not comfy_client.chain_context_exists(context_dir,chain_index-1):
                previous_media_id=str(payload.get('chain_previous_media') or '').strip()
                if not previous_media_id:
                    raise ValueError('上游接龙视频还没有生成，请先生成上一段')
                previous=media(previous_media_id)
                if previous.get('kind')!='video':
                    raise ValueError('上游接龙节点里没有可用视频')
                previous_path=media_path(previous_media_id)
                seed_dir=tempfile.TemporaryDirectory(prefix='canvas_relay_seed_')
                seed_path=Path(seed_dir.name)/'tail_22f.mp4'
                _extract_canvas_relay_seed(previous_path,seed_path)
            path,_=comfy_client.generate_chain_segment(
                index=chain_index,prompt_mode=mode,prompt=_canvas_relay_prompt(prompt,chain_index),
                reference_images=[Path(value) for value in grouped['image']],
                audio=Path(grouped['audio'][0]) if grouped['audio'] else None,
                extra_audios=[Path(value) for value in grouped['audio'][1:3]],
                motion_context_video=seed_path,
                audio_mode=audio_mode,
                duration=duration,aspect=payload.get('aspect','16:9'),resolution=payload.get('resolution','480p'),
                seed=int(payload.get('seed') or 0),context_dir=context_dir,chain=True,steps=steps,
                lora_strength=float(payload.get('accel_strength',1)),video_quality=payload.get('quality','full'),
                style_lora=style_lora,save_prefix=f"shuziren_canvas_relay_{ident(str(payload.get('node_id') or 'node'))}_{chain_index:03d}",
                progress=progress,stop_requested=stop,h3=project_h3(payload),
            )
        finally:
            if seed_dir is not None:
                seed_dir.cleanup()
    else:
        workflow=json.loads(read_resource_text(BASIC_T2V_WORKFLOW_PATH if mode=='text_to_video' else BASIC_REF2V_WORKFLOW_PATH if mode=='multi_reference' else BASIC_I2V_WORKFLOW_PATH))
        workflow=inject_basic_video_workflow(workflow,mode=mode,prompt=replace_mentions(payload['prompt'],refs),
            image_names=[comfy_client._copy_input(p,f'canvas_image_{i+1}') for i,p in enumerate(grouped['image'])],
            audio_names=[comfy_client._copy_input(p,f'canvas_audio_{i+1}') for i,p in enumerate(grouped['audio'])],
            video_names=[comfy_client._copy_input(p,f'canvas_video_{i+1}') for i,p in enumerate(grouped['video'])],duration=duration,
            aspect=payload.get('aspect','16:9'),resolution=payload.get('resolution','480p'),steps=steps,
            lora_strength=float(payload.get('accel_strength',1)),video_quality=payload.get('quality','full'),seed=payload.get('seed'),style_lora=style_lora,h3=project_h3(payload))
        path,_=comfy_client._submit_video_workflow(workflow,'无限画布',progress,stop)
    if stop():
        try:
            path.unlink(missing_ok=True)
        finally:
            comfy_client._unload_models()
            raise ValueError('用户已停止生成')
    out=BASE/'media'/f'{uuid.uuid4().hex}.mp4';out.parent.mkdir(parents=True,exist_ok=True)
    trim_video_with_audio_for_concat(path,duration,out)
    # Keep every generated video under data so backup/restore covers it.
    m=register(out.read_bytes(),'H3接龙视频' if relay else 'H3生成视频','.mp4');out.unlink();return [m]

def patch_job(cid,jid,**changes):
    with LOCK:
        c=load(cid);c['jobs'][jid].update(changes);write(canvas_path(cid),c)

@router.post('/canvases/{cid}/generate')
def generate(cid:str,payload:dict=Body(...)):
    return submit_generation(cid,payload)

def submit_generation(cid,payload,recovery_count=None,recovery_indices=None,recovery_tasks=None):
    kind=payload.get('kind','image')
    if kind not in {'image','text','video','h3','angle'}:raise HTTPException(400,'生成类型无效')
    raw_prompt=str(payload.get('prompt',''))
    reverse=bool(payload.get('reverse')) and kind=='image'
    optional_prompt=kind=='video' and payload.get('mode') in {'first_frame','first_last'} and rh_video.model(str(payload.get('video_model') or '')).get('prompt_optional')
    if not raw_prompt.strip() and not reverse and not optional_prompt:raise HTTPException(400,'请填写提示词')
    if len(raw_prompt)>20000:raise HTTPException(400,'提示词过长')
    count=recovery_count if recovery_count is not None else payload.get('batch_count',1)
    allowed={1,2,3,4} if recovery_count is not None and kind=='image' and (payload.get('remote_task_id') or recovery_tasks) else {1,2,4}
    if type(count) is not int or count not in allowed or kind not in {'image','video'} and count!=1:raise HTTPException(400,'生成数量支持1、2或4；文本和提示词转换每次生成1份')
    try:refs=references(payload)
    except ValueError as e:raise HTTPException(400,str(e))
    payload=deepcopy(payload);payload['canvas_id']=cid;settings=settings_store.load();jid=uuid.uuid4().hex
    split_prompts=None
    if kind=='image' and payload.get('batch_split') and recovery_count is None:
        split_prompts=[part.strip() for part in re.split(r'\r?\n[\t \u3000]*\r?\n(?:[\t \u3000]*\r?\n)*',raw_prompt) if part.strip()]
        if not split_prompts:raise HTTPException(400,'空行拆分后没有可用提示词')
        if len(split_prompts)>100:raise HTTPException(400,'每次最多拆分100段提示词')
        if any(len(part)>16000 for part in split_prompts):raise HTTPException(400,'每段提示词最多16000字符')
    total=len(split_prompts) if split_prompts else count
    if reverse:
        if len(refs)!=1 or refs[0]['kind']!='image':raise HTTPException(400,'反推需要且只允许连接一张图片')
        if total!=1:raise HTTPException(400,'反推每次只生成一张，请关闭空行拆分并将生成数量设为1')
    payload['batch_count']=count
    if split_prompts:payload['split_prompts']=split_prompts
    if recovery_count is None:payload.update(batch_total=total,batch_offset=0,batch_id=jid)
    indices=list(recovery_indices) if recovery_indices is not None else list(range(total))
    if kind in {'image','angle'}:
        payload.setdefault('image_region',image_region(settings))
        if payload['image_region'] not in {'ai','cn'}:raise HTTPException(400,'生图站点无效')
        settings={**settings,'rh_image_region':payload['image_region']}
    project_id = 'canvas_'+cid
    local_h3_video = kind == 'video' and (payload.get('video_model') or 'local_h3') == 'local_h3'
    relay_path = ()
    with LOCK:
        c=get_canvas(cid)
        if any(j['status'] in ACTIVE and j.get('node_id')==payload.get('node_id') for j in c['jobs'].values()):raise HTTPException(409,'该节点正在生成')
        if local_h3_video:
            relay_path = _canvas_relay_path(c, str(payload.get('node_id') or ''))
            payload.update(chain=bool(relay_path), chain_previous_media='')
            if relay_path:
                payload.update(chain_root=relay_path[0], chain_index=len(relay_path),
                               chain_previous=relay_path[-2] if len(relay_path)>1 else '',
                               chain_role='root' if len(relay_path)==1 else 'continuation',
                               uses_previous_context=len(relay_path)>1)
                payload['audio_mode'] = (
                    _canvas_relay_audio_mode(str(payload.get('prompt') or ''), len(relay_path))
                    if any(item['kind'] == 'audio' for item in refs)
                    else 'native'
                )
            else:
                payload['audio_mode'] = 'native'
        c['jobs'][jid]={'id':jid,'kind':kind,'node_id':payload.get('node_id'),'status':'queued','message':'排队中','payload':payload,'created_at':time.time()};write(canvas_path(cid),c)
        if relay_path:
            _collect_relay_clicks(cid, relay_path[0])

    def wait_for_relay():
        if (cid, relay_path[0]) in RELAY_QUEUE_WAKES:
            return '接龙任务排队中'
        try:
            # The canvas is atomically replaced. Read it without LOCK while
            # the shared queue is deciding which ready job to start.
            c = load(cid)
            message, _ = _canvas_relay_input(c, jid, relay_path)
            return message
        except (HTTPException, OSError, ValueError):
            # The worker reports invalid or changed inputs as a job error.
            pass
        return None

    def work(manager_id):
        stop=lambda:job_manager.stopped(manager_id)
        generation_refs=list(refs)
        def request(index):
            p=deepcopy(payload)
            task=(recovery_tasks or {}).get(str(index)) or (p.get('remote_task_id') if index==indices[0] else None)
            p.pop('remote_task_id',None)
            if task:p['remote_task_id']=task
            parts=p.get('split_prompts')
            if isinstance(parts,list) and 0<=index<len(parts):
                p['prompt']=str(parts[index])
                p['batch_split']=False
            if isinstance(p.get('seed'),int) and p['seed']>=0:p['seed']+=index
            if isinstance(p.get('params',{}).get('seed'),int) and p['params']['seed']>=0:p['params']['seed']+=index
            return p
        def remote_task(index,task):
            with LOCK:
                c=load(cid);j=c['jobs'][jid];j.setdefault('remote_tasks',{})[str(index)]=task
                j['remote_task_id']=next(iter(j['remote_tasks'].values()),None);write(canvas_path(cid),c)
        def record_media(result,index,media_kind,prompt=None):
            with LOCK:
                c=load(cid)
                for m in result:c['history'].append({'kind':media_kind,'media_id':m['id'],'id':uuid.uuid4().hex,'node_id':payload.get('node_id'),'job_id':jid,'batch_id':payload.get('batch_id',jid),'created_at':time.time(),'prompt':str(prompt if prompt is not None else payload['prompt']),'batch_count':payload.get('batch_total',total),'batch_index':payload.get('batch_offset',0)+index})
                j=c['jobs'][jid];j.setdefault('completed_indices',[]).append(index);j.setdefault('remote_tasks',{}).pop(str(index),None)
                j.update(batch_completed=len(j['completed_indices']),remote_task_id=next(iter(j['remote_tasks'].values()),None));write(canvas_path(cid),c)
        def progress(index,msg):
            message=(f'{index+1}/{total} · ' if total>1 else '')+msg
            patch_job(cid,jid,message=message);job_manager.update(manager_id,message=message)
        try:
            patch_job(cid,jid,status='running',message='生成中')
            if kind=='video':
                video_model=str(payload.get('video_model') or 'local_h3')
                previous_media = ''
                if relay_path:
                    message, previous_media = _canvas_relay_input(load(cid), jid, relay_path)
                    if message:
                        raise ValueError(message)
                for index in range(count):
                    if stop():return
                    item_payload=request(index)
                    if relay_path:item_payload['chain_previous_media']=previous_media
                    item_payload['_on_task']=lambda task,idx=index:remote_task(idx,task)
                    if video_model=='local_h3':
                        with video_gate.slot():
                            result=canvas_video(item_payload,refs,lambda msg:progress(index,msg),stop)
                    else:
                        result=canvas_video(item_payload,refs,lambda msg:progress(index,msg),stop)
                    record_media(result,index,'video')
                history=[]
            elif kind in {'text','h3'}:
                system='你是创作助手。按用户要求输出可直接使用的中文文本，参考图片只用于视觉理解。'
                if kind=='h3':
                    from .ai_service import _normalize_section_headings, _H3_FIELDS, _H3_BASE_FIELDS
                    source=payload['prompt'];system,prompt_mode=h3_contract(payload,refs)
                    counts={'image':0,'audio':0,'video':0};available=[]
                    for m in refs:
                        counts[m['kind']]+=1;label=f"<{ {'image':'Picture','audio':'Audio','video':'Video'}[m['kind']] } {counts[m['kind']]}>"
                        available.append({'label':label,'name':m['name'],'kind':m['kind']})
                    payload['prompt']=replace_mentions(source,refs)+'\nAvailable references (only these labels exist): '+json.dumps(available,ensure_ascii=False)
                    for attempt in range(2):
                        text,usage=llm(settings,payload,refs,system)
                        text=_normalize_section_headings(text,_H3_FIELDS if prompt_mode=='multi_reference' else _H3_BASE_FIELDS)
                        text=_repair_canvas_dialogue_tags(text,source)
                        text=_repair_canvas_audio_reference(text,source)
                        error=_h3_validation_error(text,prompt_mode,payload.get('duration',8),refs,source,usage.get('finish_reason'))
                        if error is None:break
                        message,repair=error
                        if attempt==1:
                            fallback=_insert_canvas_dialogue_tags(text,source)
                            fallback=_repair_canvas_audio_reference(fallback,source)
                            if fallback!=text and _h3_validation_error(
                                fallback,prompt_mode,payload.get('duration',8),refs,source,usage.get('finish_reason')
                            ) is None:
                                text=fallback
                                break
                            raise ValueError(message+'，原提示词已保留，请重试')
                        payload['prompt']+='\nRewrite the complete H3 prompt using the same intent, mode and available references. '+repair
                else:text,usage=llm(settings,payload,refs,system)
                history=[{'kind':kind,'text':text,'usage':usage}]
            else:
                if kind=='angle':
                    if len(refs)!=1 or refs[0]['kind']!='image':raise ValueError('转角度需要一张参考图片')
                    az=float(payload.get('azimuth',0));el=float(payload.get('elevation',0));distance=float(payload.get('distance',1))
                    if not all(math.isfinite(v) for v in [az,el,distance]) or not -180<=az<=180 or not -60<=el<=60 or not .5<=distance<=3:raise ValueError('相机角度或距离超出范围')
                    view='rear view' if abs(az)>135 else 'side profile view' if abs(az)>65 else 'three-quarter side view' if abs(az)>20 else 'front view'
                    payload['prompt']=f"Re-render the same scene by physically moving the CAMERA around the stationary subject, not by rotating the image. Orbit the camera {'clockwise' if az>=0 else 'counter-clockwise'} {abs(az)} degrees relative to the input view; show a distinct {view} with changed background parallax. Keep the subject's original body orientation in world space, do not make it turn toward the new camera. Camera elevation {el} degrees ({'look down from above' if el>5 else 'look up from below' if el<-5 else 'eye level'}), distance factor {distance} ({'close-up, move closer and crop tightly around the subject' if distance<.9 else 'wide shot, move further away to show more surrounding scene' if distance>1.2 else 'medium shot'}). The new viewpoint must visibly differ from the reference; reconstruct side or rear surfaces and rearrange foreground/background occlusions. Do not merely rotate, stretch, mirror or copy the source frame. Preserve subject identity, clothes, props, lighting and art style, show plausible newly exposed surfaces. " + payload['prompt']
                if reverse:
                    progress(0,'正在根据参考图反推提示词')
                    with video_gate.slot():
                        caption=local_image_tools.caption_image(
                            media_path(generation_refs[0]['id']),
                            guidance=replace_mentions(str(payload.get('prompt') or ''),generation_refs),
                            cancel_check=stop,
                        )
                    payload['prompt']=caption
                    # The generated picture is reconstructed from the caption,
                    # not edited against the source; this also keeps local MOSS
                    # on its supported text-to-image path.
                    generation_refs=[]
                    patch_job(cid,jid,payload=payload)
                    progress(0,'反推完成，正在生成图片')
                def generate_one(index):
                    if stop():return
                    item_payload=request(index)
                    result=generate_image(settings,item_payload,generation_refs,lambda task:remote_task(index,task),stop)
                    if item_payload.get('upscale'):
                        upscaled=[]
                        for source_media in result:
                            if stop():return
                            progress(index,'正在本地超分')
                            with video_gate.slot():
                                data=local_image_tools.upscale_image(
                                    media_path(source_media['id']),
                                    cancel_check=stop,
                                    seed=int(item_payload.get('seed') or 42),
                                )
                            upscaled.append(register(data,source_media['name']+' · 超分','.png'))
                        result=upscaled
                    record_media(result,index,'image',item_payload['prompt'])
                errors=[]
                batch_label='空行拆分' if split_prompts else '并发生图' if total>1 else '生成图片'
                message=f'{batch_label} · 0/{total}' if total>1 else batch_label
                patch_job(cid,jid,message=message);job_manager.update(manager_id,message=message)
                sequential=bool(reverse or payload.get('upscale') or payload.get('image_model')=='local/moss-image')
                workers=1 if sequential else max(1,min(4,total))
                with ThreadPoolExecutor(max_workers=workers,thread_name_prefix='canvas-image') as pool:
                    futures=[pool.submit(generate_one,index) for index in indices]
                    for future in as_completed(futures):
                        try:future.result()
                        except Exception as e:errors.append(str(e))
                        with LOCK:completed=load(cid)['jobs'][jid].get('batch_completed',0)
                        message=f'{batch_label} · {completed}/{total}' if total>1 else batch_label
                        patch_job(cid,jid,message=message);job_manager.update(manager_id,message=message)
                        if stop():
                            for pending in futures:pending.cancel()
                if errors:raise ValueError('；'.join(dict.fromkeys(errors)))
                if payload.get('image_model')=='local/moss-image':
                    progress(0,'图片批次完成，正在释放本地 MOSS 显存')
                    moss_local.free_models()
                history=[]
            if stop():return
            with LOCK:
                c=load(cid)
                for h in history:c['history'].append({**h,'id':uuid.uuid4().hex,'node_id':payload.get('node_id'),'job_id':jid,'created_at':time.time(),'prompt':payload['prompt']})
                c['jobs'][jid].update(status='complete',message=f'已完成 · {total}份' if total>1 else '已完成',finished_at=time.time());write(canvas_path(cid),c)
            return {'canvas_id':cid,'job_id':jid}
        except Exception as e:
            if payload.get('image_model')=='local/moss-image':
                moss_local.free_models()
            patch_job(cid,jid,status='cancelled' if stop() else 'error',message=str(e));raise
    # Existing kinds preserve scheduling in other modules without changing Jobs.
    local_moss=kind in {'image','angle'} and payload.get('image_model')=='local/moss-image'
    manager_kind='moss_image' if local_moss else 'basic_video_slot' if kind=='video' else 'basic_image_slot'
    managed=job_manager.submit(project_id,manager_kind,work,tag=jid,wait_for=wait_for_relay if relay_path else None)
    if local_h3_video:
        def cancel_local_video():
            patch_job(cid,jid,status='cancelled',message='已停止')
            job_manager.recheck_waiting(project_id)
        job_manager.on_cancel(managed['id'],cancel_local_video)
    job_name='本地生图' if local_moss else '视频' if kind=='video' else '文本' if kind in {'text','h3'} else '图片'
    name=f'无限画布·接龙第 {len(relay_path)} 段' if relay_path else '无限画布·'+job_name+'项目'
    job_manager.update(managed['id'],name=name)
    patch_job(cid,jid,manager_id=managed['id']);return {'id':jid,'manager_id':managed['id']}

@router.post('/canvases/{cid}/jobs/{jid}/stop')
def stop_job(cid:str,jid:str):
    c=load(cid);j=c['jobs'].get(jid)
    if not j:raise HTTPException(404,'任务不存在')
    if j.get('manager_id'):job_manager.stop(j['manager_id'])
    patch_job(cid,jid,status='cancelled',message='已停止');return {'ok':True}

def reset_interrupted():
    with LOCK:
        for p in (BASE/'canvases').glob('*.json'):
            c=normalize_canvas(read(p))
            if not c:continue
            for j in c['jobs'].values():
                if j['status'] in ACTIVE:j.update(status='error',message='软件重启后任务已中断；云端任务可查询已有编号后恢复')
            write(p,c)

@router.post('/canvases/{cid}/jobs/{jid}/resume')
def resume_cloud(cid:str,jid:str):
    with LOCK:
        j=load(cid)['jobs'].get(jid)
        if not j or j['kind'] not in {'image','angle','video'} or not j.get('remote_task_id'):raise HTTPException(400,'没有可查询的云端任务')
        if j['status'] in ACTIVE:raise HTTPException(409,'任务仍在查询中')
        if j.get('remote_tasks'):
            tasks=deepcopy(j['remote_tasks']);indices=sorted(int(i) for i in tasks)
            return submit_generation(cid,deepcopy(j['payload']),recovery_count=len(indices),recovery_indices=indices,recovery_tasks=tasks)
        p=deepcopy(j['payload']);p['remote_task_id']=j['remote_task_id']
        remaining=max(1,int(p.get('batch_count',1))-int(j.get('batch_completed',0)))
        # Recovery queries the unfinished remote task only; completed outputs remain.
        completed=int(j.get('batch_completed',0))
        p['batch_offset']=int(p.get('batch_offset',0))+completed
        if isinstance(p.get('seed'),int) and p['seed']>=0:p['seed']+=completed
        if isinstance(p.get('params',{}).get('seed'),int) and p['params']['seed']>=0:p['params']['seed']+=completed
    return submit_generation(cid,p,recovery_count=remaining)
