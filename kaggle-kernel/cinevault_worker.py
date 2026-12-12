"""
CineVault - Kaggle encoder (GPU when available, CPU otherwise). Auto-start & auto-shutdown.

Takes every 'queued' job from Google Drive queue.json, downloads the video, and builds an HLS
stream in Google Drive:
  * video ladder 2160p / 1080p / 720p / 480p (never above the source, capped by the job's maxRes)
  * every audio track (multi-language) as AAC
  * subtitles: text tracks inside the file + an optional .srt/.vtt URL from the job -> WebVTT
Speed:
  * GPU: each GPU decodes the source ONCE (NVDEC) and scales + encodes every rung on the GPU
    (scale_cuda + h264_nvenc). With 2 GPUs, 4K runs on one and the smaller rungs on the other.
  * Audio and subtitles are extracted on the CPU at the same time as the video encode.
  * Each rung is ONE .ts file with byte ranges (hls single_file) -> a 3-hour film is ~10 files,
    not ~10,000, so the Drive upload is fast and not rate-limited. Big files use resumable upload.
Job mode 'compress' instead makes ONE small high-quality HEVC (H.265) .mp4 for keeping / downloading
(family videos, camera footage): GPU hevc_nvenc 10-bit constant-quality, all audio tracks, subtitles inside.
Then it updates library.json and EXITS so Kaggle stops using your quota.
"""
import os, re, json, time, math, shutil, random, threading, requests, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
# ---------------------------------------------------------------- secrets: Kaggle (Add-ons -> Secrets),
# Google Colab (key icon -> Secrets, "Notebook access" ON) or plain environment variables
def _secret_reader():
    try:
        from kaggle_secrets import UserSecretsClient
        c = UserSecretsClient(); return 'Kaggle', lambda n: c.get_secret(n)
    except Exception: pass
    try:
        from google.colab import userdata
        return 'Colab', lambda n: userdata.get(n)
    except Exception: pass
    return 'env', lambda n: os.environ.get(n, '')
PLATFORM, _read = _secret_reader()
def _secret(name):
    try: return (_read(name) or '').strip()
    except Exception as e: raise SystemExit(f'Secret {name} missing on {PLATFORM}: {e}')
GD_CLIENT_ID, GD_CLIENT_SECRET = _secret('GD_CLIENT_ID'), _secret('GD_CLIENT_SECRET')
GD_REFRESH_TOKEN, GD_ROOT_FOLDER = _secret('GD_REFRESH_TOKEN'), _secret('GD_ROOT_FOLDER')
_m = re.search(r'folders/([A-Za-z0-9_-]+)', GD_ROOT_FOLDER)   # accept a full folder URL too
if _m: GD_ROOT_FOLDER = _m.group(1)

subprocess.run(['apt-get', '-qq', 'update'], check=False)
subprocess.run(['apt-get', '-qq', 'install', '-y', 'aria2', 'ffmpeg'], check=True)
subprocess.run(['pip', '-q', 'install', '-U', 'gdown', 'yt-dlp', 'requests'], check=True)

# ---------------------------------------------------------------- settings
WORK_ROOT  = '/tmp/cinevault'
VIDEO_EXTS = ('.mp4', '.mkv', '.mov', '.webm', '.avi', '.m4v', '.ts', '.m2ts')
SEG_SEC    = 6
# name, width, video kbps.  Total ~11.4 Mbps with 4K = ~5 GB per hour of film in Drive.
LADDER = [('2160p', 3840, 6000), ('1080p', 1920, 3000), ('720p', 1280, 1600), ('480p', 854, 800)]
AUDIO_KBPS   = 128
NVENC_PRESET = 'p2'          # p1 = fastest ... p7 = best quality
# compress mode: (NVENC constant quality, x265 CRF) - lower = better quality, bigger file
COMPRESS_Q   = {'high': (24, 22), 'balanced': (28, 25), 'small': (32, 28)}
COPY_AUDIO   = {'aac', 'ac3', 'eac3', 'mp3', 'alac'}
TEXT_SUBS    = {'subrip', 'srt', 'ass', 'ssa', 'mov_text', 'webvtt', 'text'}
LANG_MAP = {'tam': 'Tamil', 'ta': 'Tamil', 'tel': 'Telugu', 'te': 'Telugu', 'hin': 'Hindi', 'hi': 'Hindi',
            'mal': 'Malayalam', 'kan': 'Kannada', 'eng': 'English', 'en': 'English'}

def _gpu_count():
    out = subprocess.run('nvidia-smi -L || true', shell=True, capture_output=True, text=True).stdout
    return len([l for l in out.splitlines() if 'GPU ' in l])

CUDA_FMT = True   # does scale_cuda accept format= ? (ffmpeg 5+; Colab's ffmpeg 4.4 does not)
def _gpu_pipeline_ok(g):
    """Prove upload + scale_cuda + NVENC really work on this GPU before relying on them."""
    global CUDA_FMT
    def _try(vf):
        return subprocess.run(['ffmpeg', '-v', 'error', '-init_hw_device', f'cuda=cu:{g}', '-filter_hw_device', 'cu',
                               '-f', 'lavfi', '-i', 'testsrc2=s=640x360:d=1', '-vf', vf, '-c:v', 'h264_nvenc', '-f', 'null', '-'],
                              capture_output=True, text=True)
    r = _try('format=nv12,hwupload,scale_cuda=320:180:format=yuv420p')
    if r.returncode == 0: return True
    r2 = _try('format=nv12,hwupload,scale_cuda=320:180')
    if r2.returncode == 0:
        CUDA_FMT = False; return True
    print(f'  GPU {g} pipeline test failed: {r2.stderr.strip()[:200]}')
    return False

def cuda_scale(w, h, fmt):
    return f'scale_cuda={w}:{h}:format={fmt}' if CUDA_FMT else f'scale_cuda={w}:{h}'

NUM_GPUS = _gpu_count()
GPU_IDS  = [g for g in range(NUM_GPUS) if _gpu_pipeline_ok(g)]
print(f'Platform: {PLATFORM} | ffmpeg {subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split()[2]} | '
      f'scale_cuda format: {CUDA_FMT}')
print(f'Active GPUs: {NUM_GPUS} (usable for NVENC: {len(GPU_IDS)}) | CPU cores: {os.cpu_count()} | '
      f'/tmp free: {shutil.disk_usage("/tmp").free / (1024**3):.1f} GB')

# ---------------------------------------------------------------- Google Drive
def http(method, url, **kw):
    """requests call that retries Drive rate limits (403 rateLimit / 429) and 5xx, and shows Google's reason on failure."""
    kw.setdefault('timeout', 120)
    for attempt in range(7):
        try:
            r = requests.request(method, url, **kw)
        except requests.RequestException as e:
            if attempt == 6: raise
            print(f'  network error ({e.__class__.__name__}), retrying...'); time.sleep(2 ** attempt); continue
        body = r.text[:400] if r.status_code >= 400 else ''
        retry = r.status_code in (429, 500, 502, 503, 504) or (r.status_code == 403 and 'ateLimit' in body)
        if r.status_code < 400 or not retry or attempt == 6:
            if r.status_code >= 400:
                raise RuntimeError(f'Drive {method} {r.status_code}: {body}')
            return r
        wait = min(60, 2 ** attempt) + random.random()
        print(f'  Drive busy ({r.status_code}), retrying in {wait:.0f}s...')
        time.sleep(wait)

_tok = {'val': None, 'exp': 0}
_tok_lock = threading.Lock()
def get_token():
    with _tok_lock:
        if _tok['val'] and time.time() < _tok['exp']: return _tok['val']
        r = requests.post('https://oauth2.googleapis.com/token', data={
            'client_id': GD_CLIENT_ID, 'client_secret': GD_CLIENT_SECRET,
            'refresh_token': GD_REFRESH_TOKEN, 'grant_type': 'refresh_token'}, timeout=30)
        r.raise_for_status()
        d = r.json()
        _tok['val'] = d['access_token']; _tok['exp'] = time.time() + d.get('expires_in', 3600) - 300
        return _tok['val']

def auth(): return {'Authorization': f'Bearer {get_token()}'}

def gd_find(parent_id, name, folder_only=False):
    safe = name.replace('\\', '\\\\').replace("'", "\\'")
    q = f"'{parent_id}' in parents and name='{safe}' and trashed=false"
    if folder_only: q += " and mimeType='application/vnd.google-apps.folder'"
    r = http('GET', 'https://www.googleapis.com/drive/v3/files', params={'q': q, 'fields': 'files(id,name)', 'pageSize': 1}, headers=auth(), timeout=30)
    fs = r.json().get('files', [])
    return fs[0]['id'] if fs else None

def gd_mkdir(parent_id, name):
    fid = gd_find(parent_id, name, folder_only=True)
    if fid: return fid
    r = http('POST', 'https://www.googleapis.com/drive/v3/files', headers={**auth(), 'Content-Type': 'application/json'},
             json={'name': name, 'mimeType': 'application/vnd.google-apps.folder', 'parents': [parent_id]}, timeout=30)
    return r.json()['id']

def gd_list_names(parent_id):
    names, page = set(), None
    while True:
        params = {'q': f"'{parent_id}' in parents and trashed=false", 'fields': 'nextPageToken,files(name)', 'pageSize': 1000}
        if page: params['pageToken'] = page
        d = http('GET', 'https://www.googleapis.com/drive/v3/files', params=params, headers=auth()).json()
        names |= {f['name'] for f in d.get('files', [])}
        page = d.get('nextPageToken')
        if not page: return names

def gd_read_json(name, fallback):
    fid = gd_find(GD_ROOT_FOLDER, name)
    if not fid: return fallback
    r = http('GET', f'https://www.googleapis.com/drive/v3/files/{fid}?alt=media', headers=auth(), timeout=30)
    try: return r.json()
    except Exception: return fallback

def gd_upload_bytes(parent_id, name, data_bytes, mime='application/octet-stream', known_new=False):
    fid = None if known_new else gd_find(parent_id, name)
    if fid:
        http('PATCH', f'https://www.googleapis.com/upload/drive/v3/files/{fid}?uploadType=media',
             headers={**auth(), 'Content-Type': mime}, data=data_bytes)
    else:
        meta = json.dumps({'name': name, 'parents': [parent_id]}).encode()
        b = b'cv_auto_boundary'
        body = (b'--' + b + b'\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n' + meta + b'\r\n--' + b +
                b'\r\nContent-Type: ' + mime.encode() + b'\r\n\r\n' + data_bytes + b'\r\n--' + b + b'--')
        http('POST', 'https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart',
             headers={**auth(), 'Content-Type': 'multipart/related; boundary=cv_auto_boundary'}, data=body)

CHUNK = 64 * 1024 * 1024   # multiple of 256 KiB, as Drive requires
SMALL_FILE = 5 * 1024 * 1024   # up to this size: one multipart request
def gd_upload_file(parent_id, name, path, mime, known_new=False):
    size = os.path.getsize(path)
    if size <= SMALL_FILE:
        with open(path, 'rb') as f: return gd_upload_bytes(parent_id, name, f.read(), mime, known_new)
    fid = None if known_new else gd_find(parent_id, name)
    hdr = {**auth(), 'Content-Type': 'application/json; charset=UTF-8', 'X-Upload-Content-Type': mime, 'X-Upload-Content-Length': str(size)}
    if fid:
        r = http('PATCH', f'https://www.googleapis.com/upload/drive/v3/files/{fid}?uploadType=resumable', headers=hdr, data='{}')
    else:
        r = http('POST', 'https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable', headers=hdr,
                 data=json.dumps({'name': name, 'parents': [parent_id]}))
    session = r.headers['Location']
    offset, failures = 0, 0
    with open(path, 'rb') as f:
        while offset < size:
            f.seek(offset); chunk = f.read(CHUNK); end = offset + len(chunk) - 1
            if not chunk: raise RuntimeError(f'{name}: file shorter than expected while uploading')
            try:
                r = requests.put(session, data=chunk, allow_redirects=False, timeout=600,
                                 headers={'Content-Length': str(len(chunk)), 'Content-Range': f'bytes {offset}-{end}/{size}'})
            except requests.RequestException:
                r = None
            if r is not None and r.status_code in (200, 201):
                return
            if r is not None and r.status_code == 308:
                rng = r.headers.get('Range')
                offset = int(rng.split('-')[1]) + 1 if rng else 0
                failures = 0
                continue
            failures += 1
            if failures > 8 or (r is not None and r.status_code in (400, 401, 403, 404) and 'ateLimit' not in r.text):
                raise RuntimeError(f'Drive resumable upload of {name} failed: {r.status_code if r is not None else "network"} {r.text[:300] if r is not None else ""}')
            time.sleep(min(60, 2 ** failures))
            try:   # ask Drive how much it already has
                s = requests.put(session, headers={'Content-Length': '0', 'Content-Range': f'bytes */{size}'}, allow_redirects=False, timeout=60)
                if s.status_code in (200, 201): return
                if s.status_code == 308:
                    rng = s.headers.get('Range'); offset = int(rng.split('-')[1]) + 1 if rng else 0
            except requests.RequestException:
                pass

def gd_write_json(name, obj):
    gd_upload_bytes(GD_ROOT_FOLDER, name, json.dumps(obj, indent=2).encode('utf-8'), 'application/json')

def mime_for(fn):
    if fn.endswith('.m3u8'): return 'application/vnd.apple.mpegurl'
    if fn.endswith('.vtt'):  return 'text/vtt'
    if fn.endswith('.mp4'):  return 'video/mp4'
    return 'video/mp2t'

def gd_upload_tree(local_dir, remote_parent_id, on_progress=None):
    fmap = {local_dir: remote_parent_id}
    tasks = []
    for r, dirs, fs in os.walk(local_dir):
        pid = fmap[r]
        for d in sorted(dirs): fmap[os.path.join(r, d)] = gd_mkdir(pid, d)
        have = gd_list_names(pid)          # resume: skip media already uploaded by an earlier try
        for fn in sorted(fs):
            if fn == 'meta.json': continue
            if fn.endswith('.m3u8') or fn not in have: tasks.append((pid, fn, os.path.join(r, fn), fn not in have))
    tasks.sort(key=lambda t: -os.path.getsize(t[2]))          # big files first
    total_bytes = sum(os.path.getsize(t[2]) for t in tasks) or 1
    sent, lock = [0], threading.Lock()
    print(f'  Uploading {len(tasks)} file(s), {total_bytes / 1024**3:.2f} GB to Drive...')
    def _up(item):
        pid, fn, fp, new = item
        gd_upload_file(pid, fn, fp, mime_for(fn), known_new=new)
        with lock:
            sent[0] += os.path.getsize(fp)
            if on_progress: on_progress(sent[0] / total_bytes)
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_up, tasks))

# ---------------------------------------------------------------- queue helpers
_job_lock = threading.Lock()
def update_job(jid, **fields):
    with _job_lock:
        q = gd_read_json('queue.json', [])
        for j in q:
            if j.get('id') == jid: j.update(fields); break
        gd_write_json('queue.json', q)

class Throttle:
    """Write progress to Drive at most every `every` seconds (Drive is slow and rate-limited)."""
    def __init__(self, jid, every=20): self.jid, self.every, self.last = jid, every, 0
    def __call__(self, force=False, **fields):
        if force or time.time() - self.last >= self.every:
            self.last = time.time()
            try: update_job(self.jid, **fields)
            except Exception as e: print('  (progress update skipped:', str(e)[:80], ')')

def fmt_time(sec):
    sec = max(0, int(sec)); h, r = divmod(sec, 3600); m, s = divmod(r, 60)
    return f'{h:02d}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'

def folder_size_gb(folder):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(folder) for f in fs) / (1024 ** 3)

# ---------------------------------------------------------------- download + probe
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
        subprocess.run(['aria2c', '-x', '16', '-s', '16', '-k', '4M', '--summary-interval=30', '-d', dl_dir, url], check=True)
    best, best_sz = None, 0
    for r, _, fs in os.walk(dl_dir):
        for fn in fs:
            if fn.lower().endswith(VIDEO_EXTS):
                fp = os.path.join(r, fn); sz = os.path.getsize(fp)
                if sz > best_sz: best, best_sz = fp, sz
    if not best: raise RuntimeError('No video file found in the download')
    return best

def probe_media(path):
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', path]).decode())
    dur = max(1.0, float(info.get('format', {}).get('duration') or 0) or 7200.0)
    vid, audios, subs = None, [], []
    a_idx = s_idx = 0
    for st in info.get('streams', []):
        t = st.get('codec_type'); tags = st.get('tags') or {}
        lc = (tags.get('language') or 'und').lower()[:3]
        if t == 'video' and vid is None and st.get('width') and (st.get('disposition') or {}).get('attached_pic', 0) == 0:
            num, den = (st.get('avg_frame_rate') or st.get('r_frame_rate') or '24/1').split('/')
            fps = float(num) / float(den) if float(den or 0) else 24.0
            vid = {'w': int(st['width']), 'h': int(st['height']), 'fps': fps if 1 < fps < 121 else 24.0, 'codec': st.get('codec_name'),
                   'ten_bit': '10' in (st.get('pix_fmt') or '') or '12' in (st.get('pix_fmt') or '')}
        elif t == 'audio':
            nm = (tags.get('title') or '').strip() or LANG_MAP.get(lc, f'Audio {a_idx + 1}')
            audios.append({'idx': a_idx, 'lang': lc, 'name': nm[:24].replace('"', ''), 'codec': st.get('codec_name')}); a_idx += 1
        elif t == 'subtitle':
            if st.get('codec_name') in TEXT_SUBS:
                nm = (tags.get('title') or '').strip() or LANG_MAP.get(lc, f'Subtitle {s_idx + 1}')
                subs.append({'idx': s_idx, 'lang': lc, 'name': nm[:24].replace('"', '')})
            s_idx += 1
    if not vid: raise RuntimeError('No video stream in the file')
    return dur, vid, audios, subs

def even(x): return max(2, int(round(x / 2.0)) * 2)

def plan_rungs(vid, max_res):
    """Pick ladder rungs by WIDTH (so 3840x1600 scope films still get 4K) and keep the source aspect ratio."""
    cap = {2160: 3840, 1440: 2560, 1080: 1920, 720: 1280, 480: 854}.get(int(max_res or 2160), 3840)
    rungs = []
    for name, w, kbps in LADDER:
        if w > cap or w > vid['w'] + 64: continue
        ow = even(min(w, vid['w'])); oh = even(vid['h'] * ow / vid['w'])
        rungs.append({'name': name, 'w': ow, 'h': oh, 'kbps': kbps})
    if not rungs:   # tiny source: one rung at source size
        rungs = [{'name': f"{even(vid['h'])}p", 'w': even(vid['w']), 'h': even(vid['h']), 'kbps': LADDER[-1][2]}]
    return rungs

# ---------------------------------------------------------------- ffmpeg runner with progress
def run_ffmpeg(cmd, dur, on_frac=None, label=''):
    """Run ffmpeg with -progress, report 0..1, return (returncode, stderr tail)."""
    full = cmd[:1] + ['-nostats', '-progress', 'pipe:1'] + cmd[1:]
    p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    err_tail = []
    def _drain():
        for line in p.stderr:
            err_tail.append(line.rstrip()); del err_tail[:-20]
    t = threading.Thread(target=_drain, daemon=True); t.start()
    for line in p.stdout:
        if line.startswith('out_time_us=') and on_frac:
            try: on_frac(min(1.0, int(line.split('=')[1]) / 1e6 / dur))
            except ValueError: pass
    p.wait(); t.join(timeout=5)
    if p.returncode: print(f'  ffmpeg {label} failed: ' + ' | '.join(err_tail[-4:]))
    return p.returncode, '\n'.join(err_tail)

def hls_out(qd, kind):
    return ['-f', 'hls', '-hls_time', str(SEG_SEC), '-hls_playlist_type', 'vod', '-hls_flags', 'single_file',
            '-hls_segment_type', 'mpegts', '-hls_segment_filename', os.path.join(qd, f'{kind}.ts'), os.path.join(qd, 'index.m3u8')]

def video_out_args(r, enc, gop, qd):
    k = r['kbps']
    common = ['-b:v', f'{k}k', '-maxrate', f'{int(k * 1.5)}k', '-bufsize', f'{k * 2}k',
              '-g', str(gop), '-force_key_frames', f'expr:gte(t,n_forced*{SEG_SEC})']
    if enc == 'nvenc':
        codec = ['-c:v', 'h264_nvenc', '-preset', NVENC_PRESET, '-tune', 'hq', '-profile:v', 'high', '-rc', 'vbr', '-forced-idr', '1', '-bf', '2']
    else:
        codec = ['-c:v', 'libx264', '-preset', 'veryfast', '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-keyint_min', str(gop), '-sc_threshold', '0']
    return codec + common + hls_out(qd, 'video')

def encode_group(src, rungs, mode, gpu, vid, dur, local_dir, on_frac):
    """One ffmpeg = one decode of the source, N scaled outputs. mode: 'gpu' | 'gpu_enc' | 'cpu'."""
    gop = max(12, int(round(vid['fps'] * SEG_SEC)))
    n = len(rungs)
    labels = ''.join(f'[s{i}]' for i in range(n))
    if mode == 'gpu':      # NVDEC decode -> CUDA frames -> scale_cuda -> NVENC (no copies to CPU)
        head = ['ffmpeg', '-y', '-v', 'error', '-hwaccel', 'cuda', '-hwaccel_device', str(gpu), '-hwaccel_output_format', 'cuda',
                '-extra_hw_frames', '8', '-i', src]
        pre = f'[0:v:0]split={n}{labels}' if n > 1 else '[0:v:0]null[s0]'
        scale = lambda i, r: f'[s{i}]{cuda_scale(r["w"], r["h"], "yuv420p")}[o{i}]'
        enc = 'nvenc'
    elif mode == 'gpu_enc':  # CPU decode (e.g. AV1 on T4) -> upload once -> scale_cuda -> NVENC
        head = ['ffmpeg', '-y', '-v', 'error', '-init_hw_device', f'cuda=cu:{gpu}', '-filter_hw_device', 'cu', '-i', src]
        pre = f'[0:v:0]format=nv12,hwupload,split={n}{labels}' if n > 1 else '[0:v:0]format=nv12,hwupload[s0]'
        scale = lambda i, r: f'[s{i}]{cuda_scale(r["w"], r["h"], "yuv420p")}[o{i}]'
        enc = 'nvenc'
    else:                  # all CPU, still a single decode
        head = ['ffmpeg', '-y', '-v', 'error', '-i', src]
        pre = f'[0:v:0]split={n}{labels}' if n > 1 else '[0:v:0]null[s0]'
        scale = lambda i, r: f'[s{i}]scale={r["w"]}:{r["h"]}:flags=bicubic,format=yuv420p[o{i}]'
        enc = 'x264'
    fc = ';'.join([pre] + [scale(i, r) for i, r in enumerate(rungs)])
    cmd = head + ['-filter_complex', fc]
    for i, r in enumerate(rungs):
        qd = os.path.join(local_dir, r['name']); shutil.rmtree(qd, ignore_errors=True); os.makedirs(qd)
        cmd += ['-map', f'[o{i}]', '-an', '-sn'] + video_out_args(r, enc, gop, qd)
    return run_ffmpeg(cmd, dur, on_frac, label=f'{mode} {"/".join(r["name"] for r in rungs)}')[0] == 0

def encode_video(src, rungs, vid, dur, local_dir, on_frac):
    """Split rungs over the usable GPUs, fall back gpu -> gpu_enc -> cpu per group."""
    if GPU_IDS:
        if len(GPU_IDS) >= 2 and len(rungs) >= 2:
            big = [r for r in rungs if r['w'] >= 3000]          # 4K alone on GPU 0 when present
            groups = [(GPU_IDS[0], big), (GPU_IDS[1], [r for r in rungs if r not in big])] if big else \
                     [(GPU_IDS[0], rungs[:1]), (GPU_IDS[1], rungs[1:])]
        else:
            groups = [(GPU_IDS[0], rungs)]
        full_gpu_ok = CUDA_FMT or not vid.get('ten_bit')
        modes = ['gpu', 'gpu_enc', 'cpu'] if full_gpu_ok and vid['codec'] in ('h264', 'hevc', 'vp9', 'mpeg2video', 'mpeg4', 'vc1', 'vp8') else ['gpu_enc', 'cpu']
    else:
        groups, modes = [(None, rungs)], ['cpu']
    fracs = [0.0] * len(groups)
    def _run(gi, gpu, grp):
        for mode in modes:
            def cb(f, gi=gi): fracs[gi] = f; on_frac(sum(fracs) / len(fracs), mode)
            print(f'  Video {"/".join(r["name"] for r in grp)} on {"GPU " + str(gpu) if mode != "cpu" else "CPU"} ({mode})')
            if encode_group(src, grp, mode, gpu, vid, dur, local_dir, cb): return mode
        raise RuntimeError(f'Video encode failed for {"/".join(r["name"] for r in grp)}')
    with ThreadPoolExecutor(max_workers=len(groups)) as ex:
        return [f.result() for f in [ex.submit(_run, gi, g, grp) for gi, (g, grp) in enumerate(groups)]]

def encode_audio(src, audios, local_dir):
    """All audio tracks in ONE pass over the file."""
    if not audios: return []
    cmd = ['ffmpeg', '-y', '-v', 'error', '-i', src]
    for i, a in enumerate(audios):
        qd = os.path.join(local_dir, f'audio_{i}'); shutil.rmtree(qd, ignore_errors=True); os.makedirs(qd)
        cmd += ['-map', f'0:a:{a["idx"]}', '-vn', '-sn', '-c:a', 'aac', '-b:a', f'{AUDIO_KBPS}k', '-ac', '2'] + hls_out(qd, 'audio')
    if subprocess.run(cmd).returncode == 0: return audios
    ok = []   # one bad track should not lose the others
    for i, a in enumerate(audios):
        qd = os.path.join(local_dir, f'audio_{i}')
        if subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', src, '-map', f'0:a:{a["idx"]}', '-vn', '-sn', '-c:a', 'aac',
                           '-b:a', f'{AUDIO_KBPS}k', '-ac', '2'] + hls_out(qd, 'audio')).returncode == 0: ok.append(a)
        else: shutil.rmtree(qd, ignore_errors=True)
    return ok

def extract_subtitles(src, subs, job, dl_dir, local_dir):
    """Embedded text subtitles + optional external .srt/.vtt URL -> sub_N.vtt files. Returns list of tracks."""
    out = []
    for s in subs:
        vtt = os.path.join(local_dir, f'_sub_{len(out)}.vtt')
        if subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', src, '-map', f'0:s:{s["idx"]}', '-c:s', 'webvtt', vtt]).returncode == 0:
            out.append({**s, 'file': vtt})
    sub_url = (job.get('subUrl') or '').strip()
    if sub_url:
        try:
            raw = os.path.join(dl_dir, 'external_sub')
            if 'drive.google.com' in sub_url:
                subprocess.run(['gdown', '--fuzzy', '-O', raw, sub_url], check=True)
            else:
                r = requests.get(sub_url, timeout=60); r.raise_for_status(); open(raw, 'wb').write(r.content)
            data = open(raw, 'rb').read()
            for enc in ('utf-8-sig', 'utf-16', 'cp1252', 'latin-1'):   # normalise to UTF-8 for ffmpeg
                try: text = data.decode(enc); break
                except UnicodeDecodeError: continue
            ext = '.vtt' if text.lstrip().startswith('WEBVTT') else '.srt'
            open(raw + ext, 'w', encoding='utf-8').write(text)
            vtt = os.path.join(local_dir, f'_sub_{len(out)}.vtt')
            if subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', raw + ext, '-c:s', 'webvtt', vtt]).returncode == 0:
                lang = (job.get('subLang') or 'und').lower()[:3]
                out.append({'idx': -1, 'lang': lang, 'name': (job.get('subName') or LANG_MAP.get(lang) or 'Subtitles')[:24].replace('"', ''), 'file': vtt})
            else:
                print('  External subtitle could not be converted; skipping it')
        except Exception as e:
            print('  External subtitle skipped:', e)
    return out

def write_subtitle_playlists(subs, local_dir, dur, ts_offset):
    """Each subtitle = one WebVTT file + a one-segment playlist, aligned to the video's MPEG-TS clock."""
    tracks = []
    for i, s in enumerate(subs):
        qd = os.path.join(local_dir, f'subs_{i}'); shutil.rmtree(qd, ignore_errors=True); os.makedirs(qd)
        body = open(s['file'], encoding='utf-8').read()
        body = re.sub(r'^﻿?WEBVTT[^\n]*\n', '', body, count=1)
        open(os.path.join(qd, 'sub.vtt'), 'w', encoding='utf-8').write(
            f'WEBVTT\nX-TIMESTAMP-MAP=MPEGTS:{ts_offset},LOCAL:00:00:00.000\n' + body)
        open(os.path.join(qd, 'index.m3u8'), 'w').write(
            f'#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:{math.ceil(dur)}\n#EXT-X-MEDIA-SEQUENCE:0\n'
            f'#EXT-X-PLAYLIST-TYPE:VOD\n#EXTINF:{dur:.3f},\nsub.vtt\n#EXT-X-ENDLIST\n')
        os.remove(s['file'])
        tracks.append({'lang': s['lang'], 'name': s['name']})
    return tracks

def ts_start_ticks(ts_path):
    try:
        st = float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=start_time', '-of', 'csv=p=0', ts_path]).decode().strip())
        return int(round(st * 90000))
    except Exception:
        return 126000   # ffmpeg's usual 1.4 s MPEG-TS start

def write_master(local_dir, rungs, audios, sub_tracks):
    m = ['#EXTM3U', '#EXT-X-VERSION:4', '#EXT-X-INDEPENDENT-SEGMENTS']
    for i, a in enumerate(audios):
        m.append(f'#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="audio",NAME="{a["name"]}",LANGUAGE="{a["lang"]}",'
                 f'DEFAULT={"YES" if i == 0 else "NO"},AUTOSELECT=YES,URI="audio_{i}/index.m3u8"')
    for i, s in enumerate(sub_tracks):
        m.append(f'#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="subs",NAME="{s["name"]}",LANGUAGE="{s["lang"]}",'
                 f'DEFAULT=NO,AUTOSELECT=YES,FORCED=NO,URI="subs_{i}/index.m3u8"')
    extra = (',AUDIO="audio"' if audios else '') + (',SUBTITLES="subs"' if sub_tracks else '')
    for r in rungs:
        peak = (int(r['kbps'] * 1.5) + (AUDIO_KBPS if audios else 0)) * 1000
        avg = (r['kbps'] + (AUDIO_KBPS if audios else 0)) * 1000
        m.append(f'#EXT-X-STREAM-INF:BANDWIDTH={peak},AVERAGE-BANDWIDTH={avg},RESOLUTION={r["w"]}x{r["h"]},NAME="{r["name"]}"{extra}')
        m.append(f'{r["name"]}/index.m3u8')
    open(os.path.join(local_dir, 'master.m3u8'), 'w', encoding='utf-8').write('\n'.join(m) + '\n')

# ---------------------------------------------------------------- compress mode (one HEVC .mp4)
def compress_file(src, vid, audios, sub_files, out_path, max_res, quality, dur, on_frac):
    cq, crf = COMPRESS_Q.get(quality, COMPRESS_Q['balanced'])
    cap_w = {2160: 3840, 1440: 2560, 1080: 1920, 720: 1280}.get(int(max_res or 2160), 3840)
    ow = even(min(cap_w, vid['w'])); oh = even(vid['h'] * ow / vid['w'])
    inputs = ['-i', src]
    for sfile in sub_files: inputs += ['-i', sfile['file']]
    maps = ['-map', '0:v:0']
    for i, a in enumerate(audios):
        maps += ['-map', f'0:a:{a["idx"]}', f'-metadata:s:a:{i}', f'language={a["lang"]}', f'-metadata:s:a:{i}', f'title={a["name"]}']
        maps += [f'-c:a:{i}', 'copy'] if a.get('codec') in COPY_AUDIO else [f'-c:a:{i}', 'aac', f'-b:a:{i}', '192k']
    for j, sfile in enumerate(sub_files):
        maps += ['-map', f'{j + 1}:s:0', f'-metadata:s:s:{j}', f'language={sfile["lang"]}', f'-metadata:s:s:{j}', f'title={sfile["name"]}']
    if sub_files: maps += ['-c:s', 'mov_text']
    tail = maps + ['-map_metadata', '0', '-tag:v', 'hvc1', '-movflags', '+faststart', '-f', 'mp4', out_path]
    nv_good = ['-c:v', 'hevc_nvenc', '-preset', 'p6', '-tune', 'hq', '-rc', 'vbr', '-cq', str(cq), '-b:v', '0',
               '-spatial-aq', '1', '-rc-lookahead', '20', '-bf', '3']
    nv_safe = ['-c:v', 'hevc_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', str(cq), '-b:v', '0']
    attempts = []
    gpu = GPU_IDS[0] if GPU_IDS else None
    hw_decode = vid['codec'] in ('h264', 'hevc', 'vp9', 'mpeg2video', 'mpeg4', 'vc1', 'vp8')
    if gpu is not None:
        dec = ['-hwaccel', 'cuda', '-hwaccel_device', str(gpu), '-hwaccel_output_format', 'cuda', '-extra_hw_frames', '8']
        up  = ['-init_hw_device', f'cuda=cu:{gpu}', '-filter_hw_device', 'cu']
        if hw_decode and CUDA_FMT:
            attempts.append(('GPU 10-bit', dec, cuda_scale(ow, oh, 'p010le'), nv_good + ['-profile:v', 'main10']))
            attempts.append(('GPU 8-bit', dec, cuda_scale(ow, oh, 'yuv420p'), nv_safe + ['-profile:v', 'main']))
        elif hw_decode:   # old ffmpeg: frames keep the source bit depth
            prof = 'main10' if vid.get('ten_bit') else 'main'
            attempts.append((f'GPU {"10" if vid.get("ten_bit") else "8"}-bit', dec, cuda_scale(ow, oh, ''), nv_good + ['-profile:v', prof]))
        attempts.append(('GPU 10-bit upload', up, f'format=p010le,hwupload,{cuda_scale(ow, oh, "p010le")}', nv_safe + ['-profile:v', 'main10']))
        attempts.append(('GPU encode', up, f'format=nv12,hwupload,{cuda_scale(ow, oh, "nv12")}', nv_safe + ['-profile:v', 'main']))
    attempts.append(('CPU x265', [], f'scale={ow}:{oh}:flags=lanczos,format=yuv420p10le',
                     ['-c:v', 'libx265', '-preset', 'fast', '-crf', str(crf), '-x265-params', 'log-level=error']))
    for label, pre, vf, venc in attempts:
        print(f'  Compress {ow}x{oh} with {label} (quality: {quality})')
        if os.path.exists(out_path): os.remove(out_path)
        cmd = ['ffmpeg', '-y', '-v', 'error'] + pre + inputs + ['-vf', vf] + venc + tail
        if run_ffmpeg(cmd, dur, lambda f, label=label: on_frac(f, label), label=label)[0] == 0:
            return label, ow, oh
    raise RuntimeError('Compress failed with every encoder')

# ---------------------------------------------------------------- one job
def process_job(job):
    jid = job['id']; t0 = time.time()
    progress = Throttle(jid)
    dl_dir = os.path.join(WORK_ROOT, f'dl_{jid}')
    update_job(jid, status='downloading', progress=3, stage='Downloading source...', eta='--:--')
    src_path = fetch_source(job['url'], dl_dir)
    fname = os.path.basename(src_path)
    title = job.get('title', '').strip() or os.path.splitext(fname)[0].replace('.', ' ').replace('_', ' ').strip()
    slug = re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_') or f'movie_{int(time.time())}'
    local_dir = os.path.join(WORK_ROOT, f'hls_{slug}')
    meta_path = os.path.join(local_dir, 'meta.json')
    orig_gb = os.path.getsize(src_path) / (1024 ** 3)
    print(f'  Downloaded {fname} ({orig_gb:.2f} GB) in {fmt_time(time.time() - t0)}')

    if os.path.exists(meta_path):   # finished encode from an earlier try in this session -> upload only
        meta = json.load(open(meta_path))
        print(f'  Reusing earlier encode of "{title}" from this session')
        return finish_job(jid, t0, slug, title, local_dir, dl_dir, orig_gb, meta)

    if os.path.exists(local_dir): shutil.rmtree(local_dir)
    os.makedirs(local_dir, exist_ok=True)
    dur, vid, audios, subs = probe_media(src_path)
    if job.get('mode') == 'compress':
        return compress_job(job, jid, t0, slug, title, src_path, dl_dir, local_dir, orig_gb, dur, vid, audios, subs)
    rungs = plan_rungs(vid, job.get('maxRes') or 2160)
    print(f'  Source {vid["w"]}x{vid["h"]} {vid["codec"]} {vid["fps"]:.2f}fps, {fmt_time(dur)}, '
          f'{len(audios)} audio, {len(subs)} text subtitle track(s) -> {", ".join(r["name"] for r in rungs)}')

    t_enc = time.time()
    def on_video(frac, mode):
        el = time.time() - t_enc
        eta = fmt_time(el / frac - el) if frac > 0.02 else '--:--'
        speed = f'{frac * dur / el:.1f}x' if el > 0 else ''
        progress(status='encoding', progress=10 + int(frac * 70), eta=eta,
                 stage=f'Encoding {"/".join(r["name"] for r in rungs)} on {"GPU" if mode != "cpu" else "CPU"} ({speed} realtime)')
    progress(force=True, status='encoding', progress=10, stage=f'Encoding {"/".join(r["name"] for r in rungs)}...', eta='--:--')

    with ThreadPoolExecutor(max_workers=3) as ex:          # video (GPU) + audio + subtitles (CPU) together
        f_video = ex.submit(encode_video, src_path, rungs, vid, dur, local_dir, on_video)
        f_audio = ex.submit(encode_audio, src_path, audios, local_dir)
        f_subs  = ex.submit(extract_subtitles, src_path, subs, job, dl_dir, local_dir)
        modes = f_video.result(); enc_audios = f_audio.result(); sub_files = f_subs.result()
    print(f'  Encoded in {fmt_time(time.time() - t_enc)} ({dur / max(1, time.time() - t_enc):.1f}x realtime, {", ".join(modes)})')

    offset = ts_start_ticks(os.path.join(local_dir, rungs[0]['name'], 'video.ts'))
    sub_tracks = write_subtitle_playlists(sub_files, local_dir, dur, offset)
    write_master(local_dir, rungs, enc_audios, sub_tracks)
    meta = {'qualities': [r['name'] for r in rungs], 'audios': [a['name'] for a in enc_audios],
            'subtitles': [s['name'] for s in sub_tracks], 'gpu': any(m != 'cpu' for m in modes)}
    json.dump(meta, open(meta_path, 'w'))
    return finish_job(jid, t0, slug, title, local_dir, dl_dir, orig_gb, meta)

def compress_job(job, jid, t0, slug, title, src_path, dl_dir, local_dir, orig_gb, dur, vid, audios, subs):
    progress = Throttle(jid)
    quality = job.get('quality') if job.get('quality') in COMPRESS_Q else 'balanced'
    print(f'  Source {vid["w"]}x{vid["h"]} {vid["codec"]} {vid["fps"]:.2f}fps, {fmt_time(dur)} -> compress ({quality})')
    progress(force=True, status='encoding', progress=10, stage='Preparing subtitles...', eta='--:--')
    sub_files = extract_subtitles(src_path, subs, job, dl_dir, local_dir)
    out_name = f'{slug}.mp4'
    out_path = os.path.join(local_dir, out_name)
    t_enc = time.time()
    def on_frac(frac, label):
        el = time.time() - t_enc
        eta = fmt_time(el / frac - el) if frac > 0.02 else '--:--'
        progress(status='encoding', progress=10 + int(frac * 70), eta=eta,
                 stage=f'Compressing to HEVC on {label} ({frac * dur / max(el, 1):.1f}x realtime)')
    label, ow, oh = compress_file(src_path, vid, audios, sub_files, out_path, job.get('maxRes') or 2160, quality, dur, on_frac)
    for sfile in sub_files:
        try: os.remove(sfile['file'])
        except OSError: pass
    out_gb = os.path.getsize(out_path) / 1024 ** 3
    print(f'  Compressed {orig_gb:.2f} GB -> {out_gb:.2f} GB in {fmt_time(time.time() - t_enc)} ({label})')
    meta = {'type': 'file', 'file': out_name, 'qualities': [f'{oh}p HEVC'], 'audios': [a['name'] for a in audios],
            'subtitles': [s['name'] for s in sub_files], 'gpu': label.startswith('GPU')}
    json.dump(meta, open(os.path.join(local_dir, 'meta.json'), 'w'))
    return finish_job(jid, t0, slug, title, local_dir, dl_dir, orig_gb, meta)

def finish_job(jid, t0, slug, title, local_dir, dl_dir, orig_gb, meta):
    progress = Throttle(jid)
    progress(force=True, status='syncing', progress=82, stage='Uploading to Google Drive...', eta='--:--')
    t_up = time.time()
    gd_upload_tree(local_dir, gd_mkdir(GD_ROOT_FOLDER, slug),
                   on_progress=lambda f: progress(status='syncing', progress=82 + int(f * 17), stage=f'Uploading to Google Drive ({int(f * 100)}%)', eta='--:--'))
    out_gb = folder_size_gb(local_dir)
    print(f'  Uploaded {out_gb:.2f} GB in {fmt_time(time.time() - t_up)}')
    lib = [m for m in gd_read_json('library.json', []) if m.get('id') != slug]
    is_file = meta.get('type') == 'file'
    lib.insert(0, {'id': slug, 'title': title, 'origSizeGB': round(orig_gb, 2), 'compSizeGB': round(out_gb, 2),
                   'type': 'file' if is_file else 'hls',
                   'codec': ('HEVC ' if is_file else 'H.264 ') + ('GPU' if meta.get('gpu') else 'CPU') + ('' if is_file else ' ABR'),
                   'resolution': ' / '.join(meta['qualities']),
                   'audios': meta.get('audios', []), 'subtitles': meta.get('subtitles', []),
                   'streamPath': f'/hls/{slug}/{meta["file"]}' if is_file else f'/hls/{slug}/master.m3u8'})
    gd_write_json('library.json', lib)
    shutil.rmtree(dl_dir, ignore_errors=True); shutil.rmtree(local_dir, ignore_errors=True)
    update_job(jid, status='done', progress=100, stage=f'Live 24/7! ({fmt_time(time.time() - t0)})', eta='00:00')
    print(f'DONE: {title} in {fmt_time(time.time() - t0)}')

# ---------------------------------------------------------------- main (runs once, then exits)
if __name__ == '__main__' or os.environ.get('CINEVAULT_RUN', '1') == '1':
    os.makedirs(WORK_ROOT, exist_ok=True)
    try:
        _fr = http('GET', f'https://www.googleapis.com/drive/v3/files/{GD_ROOT_FOLDER}', params={'fields': 'name,mimeType'}, headers=auth(), timeout=30)
    except Exception as e:
        raise SystemExit(f'Cannot open GD_ROOT_FOLDER ({GD_ROOT_FOLDER[:6]}...): {e}  -> check the Kaggle secrets match the Cloudflare ones')
    _q0 = gd_read_json('queue.json', None)
    print(f"Drive folder: {_fr.json().get('name')} | queue.json: " + ('NOT FOUND' if _q0 is None else f"{len(_q0)} job(s), statuses: {[j.get('status') for j in _q0]}"))
    while True:
        pending = [j for j in gd_read_json('queue.json', []) if j.get('status') == 'queued']
        if not pending:
            print('All queued jobs finished! Shutting down automatically.')
            break
        for job in pending:
            try: process_job(job)
            except Exception as e:
                print('Job error:', e)
                try: update_job(job['id'], status='error', stage=str(e)[:120], eta='--:--')
                except Exception as e2: print('Could not mark job as error:', e2)
