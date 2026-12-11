"""
CineVault PSA — Fully Automatic Kaggle GPU Worker (Auto-Start & Auto-Shutdown)
Processes all 'queued' jobs in Google Drive queue.json using /tmp/ (50-70 GB) + GPU NVENC,
uploads Multi-Audio 4K/1080p/720p/480p HLS to Google Drive, updates library.json, and EXITS
so Kaggle immediately stops billing/using your 30 hrs/week free GPU quota!
"""
import os, re, json, time, shutil, requests, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from kaggle_secrets import UserSecretsClient

# Load Google Drive credentials from Kaggle Secrets (Add-ons -> Secrets in Kaggle)
sc = UserSecretsClient()
GD_CLIENT_ID     = sc.get_secret('GD_CLIENT_ID')
GD_CLIENT_SECRET = sc.get_secret('GD_CLIENT_SECRET')
GD_REFRESH_TOKEN = sc.get_secret('GD_REFRESH_TOKEN')
GD_ROOT_FOLDER   = sc.get_secret('GD_ROOT_FOLDER').strip()
# Accept a full Drive folder URL as well as a bare ID
_m = re.search(r'folders/([A-Za-z0-9_-]+)', GD_ROOT_FOLDER)
if _m: GD_ROOT_FOLDER = _m.group(1)
GD_CLIENT_ID, GD_CLIENT_SECRET, GD_REFRESH_TOKEN = GD_CLIENT_ID.strip(), GD_CLIENT_SECRET.strip(), GD_REFRESH_TOKEN.strip()

subprocess.run(['apt-get', '-qq', 'update'], check=False)
subprocess.run(['apt-get', '-qq', 'install', '-y', 'aria2', 'ffmpeg'], check=True)
subprocess.run(['pip', '-q', 'install', '-U', 'gdown', 'yt-dlp', 'requests'], check=True)

WORK_ROOT  = '/tmp/cinevault'
VIDEO_EXTS = ('.mp4', '.mkv', '.mov', '.webm', '.avi', '.m4v')
QUALITY_PROFILES = [
    ('2160p', 2160, 3840, 1.40),
    ('1080p', 1080, 1920, 0.95),
    ('720p',   720, 1280, 0.55),
    ('480p',   480,  854, 0.30),
]
AUDIO_KBPS   = 128
NVENC_PRESET = 'p4'
LANG_MAP = {'tam':'Tamil','ta':'Tamil','tel':'Telugu','te':'Telugu','hin':'Hindi','hi':'Hindi','mal':'Malayalam','kan':'Kannada','eng':'English','en':'English'}

gpu_lines = [l for l in subprocess.run('nvidia-smi -L || true', shell=True, capture_output=True, text=True).stdout.splitlines() if 'GPU ' in l]
NUM_GPUS = len(gpu_lines)
print(f'Active GPUs: {NUM_GPUS} | /tmp free: {shutil.disk_usage("/tmp").free / (1024**3):.1f} GB')

import random
def http(method, url, **kw):
    """requests call that retries Drive rate limits (403 rateLimit / 429) and 5xx, and shows Google's reason on failure."""
    kw.setdefault('timeout', 120)
    for attempt in range(7):
        r = requests.request(method, url, **kw)
        body = r.text[:400] if not r.ok else ''
        retry = r.status_code in (429, 500, 502, 503, 504) or (r.status_code == 403 and 'ateLimit' in body)
        if r.ok or not retry or attempt == 6:
            if not r.ok:
                raise RuntimeError(f'Drive {method} {r.status_code}: {body}')
            return r
        wait = min(60, 2 ** attempt) + random.random()
        print(f'  Drive busy ({r.status_code}), retrying in {wait:.0f}s...')
        time.sleep(wait)

_tok = {'val': None, 'exp': 0}
def get_token():
    if _tok['val'] and time.time() < _tok['exp']: return _tok['val']
    r = requests.post('https://oauth2.googleapis.com/token', data={
        'client_id': GD_CLIENT_ID, 'client_secret': GD_CLIENT_SECRET,
        'refresh_token': GD_REFRESH_TOKEN, 'grant_type': 'refresh_token'
    }, timeout=20)
    r.raise_for_status()
    d = r.json()
    _tok['val'] = d['access_token']; _tok['exp'] = time.time() + d.get('expires_in', 3600) - 120
    return _tok['val']

def gd_find(parent_id, name, folder_only=False):
    safe = name.replace('\\', '\\\\').replace("'", "\\'")
    q = f"'{parent_id}' in parents and name='{safe}' and trashed=false"
    if folder_only: q += " and mimeType='application/vnd.google-apps.folder'"
    r = http('GET', 'https://www.googleapis.com/drive/v3/files', params={'q': q, 'fields': 'files(id,name)', 'pageSize': 1}, headers={'Authorization': f'Bearer {get_token()}'}, timeout=30)
    fs = r.json().get('files', [])
    return fs[0]['id'] if fs else None

def gd_mkdir(parent_id, name):
    fid = gd_find(parent_id, name, folder_only=True)
    if fid: return fid
    r = http('POST', 'https://www.googleapis.com/drive/v3/files', headers={'Authorization': f'Bearer {get_token()}', 'Content-Type': 'application/json'}, json={'name': name, 'mimeType': 'application/vnd.google-apps.folder', 'parents': [parent_id]}, timeout=30)
    return r.json()['id']

def gd_read_json(name, fallback):
    fid = gd_find(GD_ROOT_FOLDER, name)
    if not fid: return fallback
    r = http('GET', f'https://www.googleapis.com/drive/v3/files/{fid}?alt=media', headers={'Authorization': f'Bearer {get_token()}'}, timeout=30)
    try: return r.json()
    except Exception: return fallback

def gd_upload_bytes(parent_id, name, data_bytes, mime='application/octet-stream', known_new=False):
    fid = None if known_new else gd_find(parent_id, name)
    hdr = {'Authorization': f'Bearer {get_token()}'}
    if fid:
        http('PATCH', f'https://www.googleapis.com/upload/drive/v3/files/{fid}?uploadType=media', headers={**hdr, 'Content-Type': mime}, data=data_bytes)
    else:
        meta = json.dumps({'name': name, 'parents': [parent_id]}).encode()
        b = b'cv_auto_boundary'
        body = b'--'+b+b'\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n'+meta+b'\r\n--'+b+b'\r\nContent-Type: '+mime.encode()+b'\r\n\r\n'+data_bytes+b'\r\n--'+b+b'--'
        http('POST', 'https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart', headers={**hdr, 'Content-Type': 'multipart/related; boundary=cv_auto_boundary'}, data=body)

def gd_write_json(name, obj):
    gd_upload_bytes(GD_ROOT_FOLDER, name, json.dumps(obj, indent=2).encode('utf-8'), 'application/json')

def gd_list_names(parent_id):
    names, page = set(), None
    while True:
        params = {'q': f"'{parent_id}' in parents and trashed=false", 'fields': 'nextPageToken,files(name)', 'pageSize': 1000}
        if page: params['pageToken'] = page
        d = http('GET', 'https://www.googleapis.com/drive/v3/files', params=params, headers={'Authorization': f'Bearer {get_token()}'}).json()
        names |= {f['name'] for f in d.get('files', [])}
        page = d.get('nextPageToken')
        if not page: return names

def gd_upload_tree(local_dir, remote_parent_id, on_progress=None):
    fmap = {local_dir: remote_parent_id}
    tasks = []
    for r, dirs, fs in os.walk(local_dir):
        pid = fmap[r]
        for d in sorted(dirs): fmap[os.path.join(r, d)] = gd_mkdir(pid, d)
        have = gd_list_names(pid)          # resume: skip segments uploaded by an earlier try
        for fn in sorted(fs):
            if fn == 'meta.json': continue
            if fn.endswith('.m3u8') or fn not in have: tasks.append((pid, fn, os.path.join(r, fn), fn not in have))
    total, done = len(tasks), [0]
    print(f'  Uploading {total} file(s) to Drive...')
    def _up(item):
        pid, fn, fp, new = item
        mime = 'application/vnd.apple.mpegurl' if fn.endswith('.m3u8') else 'video/mp2t'
        with open(fp, 'rb') as f: gd_upload_bytes(pid, fn, f.read(), mime, known_new=new)
        done[0] += 1
        if on_progress and (done[0] % 50 == 0 or done[0] == total): on_progress(done[0], total)
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(_up, tasks))

def update_job(jid, **fields):
    q = gd_read_json('queue.json', [])
    for j in q:
        if j.get('id') == jid: j.update(fields); break
    gd_write_json('queue.json', q)

def fmt_time(sec):
    sec = max(0, int(sec)); h, r = divmod(sec, 3600); m, s = divmod(r, 60)
    return f'{h:02d}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'

def folder_size_gb(folder):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(folder) for f in fs) / (1024 ** 3)

def fetch_source(url, dl_dir):
    if os.path.exists(dl_dir): shutil.rmtree(dl_dir)
    os.makedirs(dl_dir, exist_ok=True)
    if 'youtube.com' in url or 'youtu.be' in url:
        subprocess.run(['yt-dlp', '-f', 'bestvideo+bestaudio/best', '--merge-output-format', 'mkv', '-o', os.path.join(dl_dir, '%(title)s.%(ext)s'), url], check=True)
    elif 'drive.google.com' in url:
        subprocess.run(['gdown', '--fuzzy', '-O', dl_dir + '/', url], check=True)
    elif url.startswith('magnet:?') or url.lower().endswith('.torrent'):
        subprocess.run(['aria2c', '--seed-time=0', '-d', dl_dir, url], check=True)
    else:
        subprocess.run(['aria2c', '-x', '16', '-s', '16', '-k', '4M', '-d', dl_dir, url], check=True)
    best, best_sz = None, 0
    for r, _, fs in os.walk(dl_dir):
        for fn in fs:
            if fn.lower().endswith(VIDEO_EXTS):
                fp = os.path.join(r, fn); sz = os.path.getsize(fp)
                if sz > best_sz: best, best_sz = fp, sz
    if not best: raise RuntimeError('No video file found')
    return best

def probe_media(path):
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', path]).decode())
    dur = max(10.0, float(info.get('format', {}).get('duration', 7200)))
    height, audios, a_idx = 2160, [], 0
    for st in info.get('streams', []):
        if st.get('codec_type') == 'video' and height == 2160 and st.get('height'): height = int(st['height'])
        elif st.get('codec_type') == 'audio':
            tags = st.get('tags') or {}
            lc = (tags.get('language') or 'und').lower()[:3]
            nm = (tags.get('title') or '').strip() or LANG_MAP.get(lc, f'Audio {a_idx+1}')
            audios.append({'idx': a_idx, 'lang': lc, 'name': nm[:24].replace('"', '')}); a_idx += 1
    return dur, height, audios

def encode_one(src_path, local_dir, dur_sec, prof, gpu_idx):
    ql, qh, qw, tgb = prof
    qd = os.path.join(local_dir, ql); os.makedirs(qd, exist_ok=True)
    vk = max(250, int((tgb * 8388608 * 0.96) / dur_sec))
    hls_a = ['-map', '0:v:0', '-an', '-hls_time', '6', '-hls_playlist_type', 'vod', '-hls_segment_filename', os.path.join(qd, 'seg_%04d.ts'), os.path.join(qd, 'index.m3u8')]
    rc = 1
    if NUM_GPUS > 0:
        gid = str(gpu_idx % NUM_GPUS)
        rc = subprocess.run(['ffmpeg','-y','-v','error','-hwaccel','cuda','-hwaccel_device',gid,'-hwaccel_output_format','cuda','-i',src_path,'-vf',f'scale_cuda=-2:{qh}','-c:v','h264_nvenc','-gpu',gid,'-profile:v','high','-preset',NVENC_PRESET,'-rc','vbr','-b:v',f'{vk}k','-maxrate',f'{int(vk*1.35)}k','-bufsize',f'{int(vk*2)}k','-spatial-aq','1'] + hls_a).returncode
        if rc != 0:
            rc = subprocess.run(['ffmpeg','-y','-v','error','-hwaccel','cuda','-hwaccel_device',gid,'-i',src_path,'-vf',f'scale=-2:{qh}:flags=fast_bilinear,format=yuv420p','-c:v','h264_nvenc','-gpu',gid,'-profile:v','high','-preset',NVENC_PRESET,'-rc','vbr','-b:v',f'{vk}k','-maxrate',f'{int(vk*1.35)}k','-bufsize',f'{int(vk*2)}k','-spatial-aq','1'] + hls_a).returncode
    if rc != 0:
        rc = subprocess.run(['ffmpeg','-y','-v','error','-i',src_path,'-vf',f'scale=-2:{qh}:flags=fast_bilinear,format=yuv420p','-c:v','libx264','-preset','veryfast','-b:v',f'{vk}k'] + hls_a).returncode
        if rc != 0: raise RuntimeError(f'Encode failed on {ql}')
    return ql, qh, qw, vk

def process_job(job):
    jid = job['id']; t0 = time.time()
    dl_dir = os.path.join(WORK_ROOT, f'dl_{jid}')
    update_job(jid, status='downloading', progress=5, stage='Kaggle GPU Booted! Downloading 4K...', eta='01:00')
    src_path = fetch_source(job['url'], dl_dir)
    fname = os.path.basename(src_path)
    title = job.get('title', '').strip() or os.path.splitext(fname)[0].replace('.', ' ').replace('_', ' ').strip()
    slug = re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_') or f'movie_{int(time.time())}'
    local_dir = os.path.join(WORK_ROOT, f'hls_{slug}')
    meta_path = os.path.join(local_dir, 'meta.json')
    orig_gb = os.path.getsize(src_path) / (1024 ** 3)
    master_path = os.path.join(local_dir, 'master.m3u8')
    if not os.path.exists(meta_path) and os.path.exists(master_path):
        # encode finished in an earlier try (older script without meta.json): rebuild the summary from the files
        mtxt = open(master_path, encoding='utf-8').read()
        quals = [q[0] for q in QUALITY_PROFILES if os.path.exists(os.path.join(local_dir, q[0], 'index.m3u8'))]
        if quals:
            json.dump({'qualities': quals, 'audios': re.findall(r'TYPE=AUDIO[^\n]*?NAME="([^"]*)"', mtxt)}, open(meta_path, 'w'))
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        print(f'  Reusing earlier encode of "{title}" from this session')
        update_job(jid, status='syncing', progress=85, stage='Re-using earlier encode, uploading to Google Drive...', eta='--:--')
        return finish_job(jid, t0, slug, title, local_dir, dl_dir, orig_gb, meta['qualities'], meta['audios'])
    if os.path.exists(local_dir): shutil.rmtree(local_dir)
    os.makedirs(local_dir, exist_ok=True)

    dur_sec, src_h, audios = probe_media(src_path)
    active_q = [p for p in QUALITY_PROFILES if p[1] <= src_h + 60] or [QUALITY_PROFILES[-1]]

    master = ['#EXTM3U', '#EXT-X-VERSION:3']
    update_job(jid, status='encoding', progress=15, stage='Encoding Multi-Audio tracks...', eta='03:00')
    enc_audios = []
    for i, a in enumerate(audios):
        ad = os.path.join(local_dir, f'audio_{i}'); os.makedirs(ad, exist_ok=True)
        if subprocess.run(['ffmpeg','-y','-v','error','-i',src_path,'-vn','-map',f'0:a:{a["idx"]}','-c:a','aac','-b:a',f'{AUDIO_KBPS}k','-ac','2','-hls_time','6','-hls_playlist_type','vod','-hls_segment_filename',os.path.join(ad,'seg_%04d.ts'),os.path.join(ad,'index.m3u8')]).returncode == 0:
            master.append(f'#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="audio",NAME="{a["name"]}",LANGUAGE="{a["lang"]}",DEFAULT={"YES" if i==0 else "NO"},AUTOSELECT=YES,URI="audio_{i}/index.m3u8"')
            enc_audios.append(a['name'])

    update_job(jid, status='encoding', progress=30, stage='Encoding 4K/1080p/720p/480p on Kaggle GPU...', eta='02:30')
    audio_attr = ',AUDIO="audio"' if enc_audios else ''
    results = {}
    with ThreadPoolExecutor(max_workers=max(1, NUM_GPUS)) as ex:
        futs = {ex.submit(encode_one, src_path, local_dir, dur_sec, prof, idx): prof[0] for idx, prof in enumerate(active_q)}
        done_q = 0
        for fut in as_completed(futs):
            ql, qh, qw, vk = fut.result(); results[ql] = (qh, qw, vk); done_q += 1
            update_job(jid, status='encoding', progress=30 + int((done_q/len(active_q))*50), stage=f'Completed {ql} ({done_q}/{len(active_q)})', eta=fmt_time((len(active_q)-done_q)*45))

    for ql, _, _, _ in active_q:
        qh, qw, vk = results[ql]
        master.append(f'#EXT-X-STREAM-INF:BANDWIDTH={(vk+AUDIO_KBPS)*1000},RESOLUTION={qw}x{qh},NAME="{ql}"{audio_attr}')
        master.append(f'{ql}/index.m3u8')
    open(os.path.join(local_dir, 'master.m3u8'), 'w', encoding='utf-8').write('\n'.join(master) + '\n')
    json.dump({'qualities': [p[0] for p in active_q], 'audios': enc_audios}, open(meta_path, 'w'))
    return finish_job(jid, t0, slug, title, local_dir, dl_dir, orig_gb, [p[0] for p in active_q], enc_audios)

def finish_job(jid, t0, slug, title, local_dir, dl_dir, orig_gb, qualities, enc_audios):
    update_job(jid, status='syncing', progress=85, stage='Uploading to Google Drive...', eta='--:--')
    gd_upload_tree(local_dir, gd_mkdir(GD_ROOT_FOLDER, slug),
                   on_progress=lambda d, t: update_job(jid, status='syncing', progress=85 + int(d / t * 14), stage=f'Uploading to Google Drive ({d}/{t})', eta='--:--'))

    out_gb = folder_size_gb(local_dir)
    lib = [m for m in gd_read_json('library.json', []) if m.get('id') != slug]
    lib.insert(0, {'id': slug, 'title': title, 'origSizeGB': round(orig_gb,2), 'compSizeGB': round(out_gb,2), 'codec': 'H.264 ' + ('GPU' if NUM_GPUS else 'CPU') + ' ABR', 'resolution': ' / '.join(qualities), 'audios': enc_audios, 'streamPath': f'/hls/{slug}/master.m3u8'})
    gd_write_json('library.json', lib)

    shutil.rmtree(dl_dir, ignore_errors=True); shutil.rmtree(local_dir, ignore_errors=True)
    update_job(jid, status='done', progress=100, stage=f'Live 24/7! ({fmt_time(time.time()-t0)})', eta='00:00')
    print(f'DONE: {title} in {fmt_time(time.time()-t0)}')

# === AUTO-RUN ONCE & AUTO-SHUTDOWN (Saves your 30 hrs/week GPU quota!) ===
os.makedirs(WORK_ROOT, exist_ok=True)

# Startup check: prove we are looking at the same Drive folder and queue as the Worker
try:
    _fr = http('GET', f'https://www.googleapis.com/drive/v3/files/{GD_ROOT_FOLDER}', params={'fields': 'name,mimeType'}, headers={'Authorization': f'Bearer {get_token()}'}, timeout=30)
except Exception as e:
    raise SystemExit(f'Cannot open GD_ROOT_FOLDER ({GD_ROOT_FOLDER[:6]}...): {e}  -> check the Kaggle secrets match the Cloudflare ones')
_q0 = gd_read_json('queue.json', None)
print(f"Drive folder: {_fr.json().get('name')} | queue.json: " + ('NOT FOUND' if _q0 is None else f"{len(_q0)} job(s), statuses: {[j.get('status') for j in _q0]}"))
while True:
    pending = [j for j in gd_read_json('queue.json', []) if j.get('status') == 'queued']
    if not pending:
        print('All queued jobs finished! Shutting down Kaggle GPU automatically.')
        break
    for job in pending:
        try: process_job(job)
        except Exception as e:
            print('Job error:', e)
            try: update_job(job['id'], status='error', stage=str(e)[:120], eta='--:--')
            except Exception as e2: print('Could not mark job as error:', e2)
