# Colab: app gọi prepare() rồi watch() lặp lại tới khi xong. Máy này: chạy thẳng file, đóng stdin là dừng
import json, math, os, re, shutil, subprocess, sys, threading, time, urllib.request

ROOT = os.environ.get("KS_ROOT", "/content/ks")
MODELS = os.environ.get("KS_MODELS", os.path.join(ROOT, "models"))
UV = os.environ.get("KS_UV")
COMMIT = "f7362118d67db1045f4374428a0f5c814c7d0b7a"
ZIP = f"https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/archive/{COMMIT}.zip"
SRC = os.path.join(ROOT, "seedvr2")
BIN = os.path.join(ROOT, "bin")
MAC = sys.platform == "darwin"
TORCH = ["torch==2.11.0", "torchvision==0.26.0"] + ([] if MAC else ["--index-url", "https://download.pytorch.org/whl/cu128"])
DEPS = ["omegaconf>=2.3.0", "diffusers>=0.33.1", "peft>=0.17.0", "rotary_embedding_torch>=0.5.3", "gguf", "einops", "safetensors", "psutil", "tqdm", "matplotlib", "opencv-python-headless", "imageio-ffmpeg"]
# GB, số khối, file
FP16 = {"3b": (6.8, 32, "seedvr2_ema_3b_fp16.safetensors"), "7b": (16.5, 36, "seedvr2_ema_7b_sharp_fp16.safetensors")}
FP8_7B = (8.5, 36, "seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors")
NTSC = {23.98: "24000/1001", 29.97: "30000/1001", 59.94: "60000/1001"}
# T4, RTX 20: dùng fp16
PATCH = ("src/optimization/compatibility.py", "BFLOAT16_SUPPORTED = _probe_bfloat16_support()\n",
         "BFLOAT16_SUPPORTED = _probe_bfloat16_support() and not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8)\n")
PART = 16 << 20
PHASES = [("Encoding", 0.0, 0.2), ("Upscaling", 0.2, 0.4), ("Decoding", 0.6, 0.35), ("Post-processing", 0.95, 0.05)]
PROC = {}
OUT = sys.stdout
RUN = {"p": None, "stop": False}


def d(job, *p):
    return os.path.join(ROOT, job["id"], *p)


def put(job, **kw):
    if "dst" in job:
        print("KS " + json.dumps(kw), file=OUT, flush=True)
        return
    with open(d(job, "status.tmp"), "w") as f:
        json.dump(kw, f)
    os.replace(d(job, "status.tmp"), d(job, "status.json"))


def get(job):
    try:
        with open(d(job, "status.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def prepare(job):
    shutil.rmtree(d(job), ignore_errors=True)
    os.makedirs(d(job, "in"))
    os.makedirs(d(job, "out"))
    print("KS " + json.dumps({"s": "ready"}), flush=True)


def watch(job, secs=45):
    """In trạng thái mỗi 2 giây; gọi lại bao nhiêu lần cũng được"""
    lock = d(job, "started")
    if not os.path.exists(lock):
        open(lock, "w").close()
        put(job, s="setup", p=0)
        with open(d(job, "log.txt"), "wb") as log:
            PROC[job["id"]] = subprocess.Popen([sys.executable, os.path.abspath(__file__), json.dumps(job)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while True:
        p = PROC.get(job["id"])
        dead = p is not None and p.poll() is not None
        st = get(job)
        if dead and st.get("s") not in ("done", "error"):
            st = {"s": "error", "e": "Máy Colab hết RAM, chọn độ phân giải nhỏ hơn"}
        print("KS " + json.dumps(st), flush=True)
        if st.get("s") in ("done", "error") or time.time() - t0 > secs:
            return
        time.sleep(2)


def start(cmd, **kw):
    if RUN["stop"]:
        raise RuntimeError("Đã dừng")
    RUN["p"] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", **kw)
    return RUN["p"]


def follow():
    """App tắt hoặc bấm Dừng thì stdin đóng: tắt cả cây tiến trình"""
    sys.stdin.buffer.read()
    RUN["stop"], p = True, RUN["p"]
    if p and p.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdin=subprocess.DEVNULL, capture_output=True)
        else:
            p.kill()
    os._exit(1)


def sh(*cmd):
    p = start(cmd)
    text = p.communicate()[0]
    if p.returncode:
        raise RuntimeError(f"{os.path.basename(cmd[0])}: {text.strip()[-400:]}")
    return text


def parse(text):
    """Rộng, cao, fps từ dòng Video của ffmpeg -i"""
    m = re.search(r"Stream #.*?: Video: (.*)", text)
    wh = m and re.search(r"\b(\d{2,5})x(\d{2,5})\b", m[1])
    if not wh:
        raise RuntimeError("File không có hình")
    def num(unit):
        x = re.search(r"([\d.]+)(k?) " + unit, m[1])
        return float(x[1]) * (1000 if x[2] else 1) if x else 0.0
    return int(wh[1]), int(wh[2]), rate(num("tbr"), num("fps"))


def probe(path):
    return parse(start(["ffmpeg", "-hide_banner", "-i", path]).communicate()[0])


def rate(r, a):
    """fps cố định; số lạ hoặc quá 60 thì theo fps trung bình"""
    x = r if 0 < r <= 60 and (not a or abs(r - a) / r < 0.02) else min(a or 30, 60)
    return NTSC.get(x, f"{x:g}")


def gpu():
    """Card còn nhiều VRAM trống nhất: (GB, số thứ tự). Mac: Metal dùng được ~70% RAM"""
    if MAC:
        if os.uname().machine != "arm64":
            raise RuntimeError("Cần Mac chip Apple, máy Intel thì chọn Google Colab")
        return int(sh("sysctl", "-n", "hw.memsize")) / 2**30 * 0.7, 0
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Không thấy card NVIDIA, chọn Google Colab")
    free = [float(x) / 1024 for x in sh("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits").split()]
    return max((g, i) for i, g in enumerate(free))


def ram():
    import psutil
    return psutil.virtual_memory().available / 2**30


def plan(kind, vram, free_ram, w, h, short, mac=MAC):
    """File model, số khối để ở RAM, số khung mỗi cụm, mỗi đoạn"""
    # ponytail: hệ số ước lượng, sai thì upscale() tự giảm khi hết bộ nhớ
    k = short / min(w, h)
    mp = w * k * h * k / 1e6
    size, blocks, name = FP16[kind]
    # Mac dùng chung RAM: không để bớt model ra ngoài được, fp8 cũng nở lại thành fp16
    if mac:
        if vram < size + 3:
            raise RuntimeError("Máy không đủ RAM, chọn " + ("3B hoặc Google Colab" if kind == "7b" else "Google Colab"))
        blocks, on, free_ram = 0, size, free_ram - 4
    elif kind == "7b" and size > vram - 7 and free_ram < 24:
        size, blocks, name = FP8_7B
    if not mac:
        on = min(size, max(0.0, vram - (7 if free_ram < 24 else 10)))
    swap = math.ceil(blocks * (1 - on / size))
    batch = max(5, min(33, int((vram - on - 0.5) * 4.5 / mp - 1) // 4 * 4 + 1))
    # RAM đỉnh ~36 byte mỗi điểm ảnh ra
    chunk = int(max(1.0, free_ram - size + (0 if mac else on)) * 0.5 * 2**30 / (mp * 1e6 * 36))
    step = batch - overlap(batch)
    return name, blocks, swap, batch, max(batch, min(chunk, 240) // step * step)


def overlap(batch):
    return 0 if batch < 9 else 3


def progress(line, st):
    """Cập nhật (đoạn, tổng đoạn, tiến độ trong đoạn) theo log của SeedVR2"""
    m = re.search(r"Chunk (\d+)/(\d+)", line)
    if m:
        st.update(chunk=int(m[1]), chunks=int(m[2]), inner=0.0)
    for name, base, span in PHASES:
        m = re.search(name + r" batch (\d+)/(\d+)", line)
        if m:
            st["inner"] = base + span * (int(m[1]) - 1) / max(int(m[2]), 1)
    return (st["chunk"] - 1 + st["inner"]) / st["chunks"]


def setup(job):
    if UV:
        gpu()
    ok, stamp = os.path.join(SRC, ".ok"), json.dumps([COMMIT, TORCH, DEPS, PATCH])
    os.environ["PATH"] = BIN + os.pathsep + os.environ["PATH"]
    if os.path.exists(ok) and open(ok).read() == stamp:
        return
    tmp = SRC + ".tmp"
    for x in (SRC, tmp, BIN):
        shutil.rmtree(x, ignore_errors=True)
    os.makedirs(tmp)
    urllib.request.urlretrieve(ZIP, os.path.join(tmp, "src.zip"))
    shutil.unpack_archive(os.path.join(tmp, "src.zip"), tmp)
    os.replace(os.path.join(tmp, f"ComfyUI-SeedVR2_VideoUpscaler-{COMMIT}"), SRC)
    shutil.rmtree(tmp)
    file, old, new = PATCH
    with open(os.path.join(SRC, file), encoding="utf-8") as f:
        text = f.read()
    if text.count(old) != 1:
        raise RuntimeError("Mã SeedVR2 không khớp bản vá")
    with open(os.path.join(SRC, file), "w", encoding="utf-8") as f:
        f.write(text.replace(old, new))
    put(job, s="setup", p=0.1)
    if UV:
        sh(UV, "pip", "install", "--python", sys.executable, *TORCH)
        put(job, s="setup", p=0.7)
        sh(UV, "pip", "install", "--python", sys.executable, "--exclude-newer", os.environ["KS_FREEZE"], *DEPS)
    else:
        sh(sys.executable, "-m", "pip", "install", "-q", *DEPS)
    ff = sh(sys.executable, "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())").strip().splitlines()[-1]
    os.makedirs(BIN)
    shutil.copy(ff, os.path.join(BIN, "ffmpeg.exe" if os.name == "nt" else "ffmpeg"))
    with open(ok, "w") as f:
        f.write(stamp)


def upscale(job, src, dst, w, h):
    vram, card = gpu()
    name, blocks, swap, batch, chunk = plan(job["model"], vram, ram(), w, h, job["short"])
    if job.get("preview"):
        batch = chunk = 1
    tile = 768 if vram >= 14 else 512
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(card)}
    while True:
        # đường dẫn tương đối: thư mục người dùng có dấu vẫn chạy
        cmd = [sys.executable, "-u", os.path.join(SRC, "inference_cli.py"), src, "--output", dst, "--output_format", "mp4", "--video_backend", "ffmpeg",
               "--model_dir", MODELS, "--dit_model", name, "--resolution", str(job["short"]), "--batch_size", str(batch), "--uniform_batch_size",
               "--chunk_size", str(chunk), "--temporal_overlap", str(overlap(batch)), "--color_correction", "lab",
               "--vae_encode_tiled", "--vae_decode_tiled", "--vae_decode_tile_size", str(tile), "--vae_encode_tile_size", str(tile)]
        if swap:
            cmd += ["--dit_offload_device", "cpu", "--blocks_to_swap", str(swap)]
        print("RUN", f"{vram:.1f} GB", cmd, flush=True)
        st, tail, t0, pct = {"chunk": 1, "chunks": 1, "inner": 0.0}, [], None, -1
        put(job, s="model", p=0)
        p = start(cmd, cwd=d(job), env=env)
        for line in p.stdout:
            m = re.search(r"\.safetensors:\s+(\d+)%", line)
            if m:
                if int(m[1]) != pct:
                    pct = int(m[1])
                    put(job, s="model", p=pct / 100, vae="vae" in line)
                continue
            print(line, end="", flush=True)
            tail = (tail + [line.strip()])[-40:]
            f = progress(line, st)
            if t0 is None and "Encoding batch" in line:
                t0 = time.time()
            if t0 and " batch " in line:
                left = (time.time() - t0) * (1 - f) / f if f > 0.02 else None
                put(job, s="run", p=f, left=left)
        if p.wait() == 0 and os.path.exists(d(job, dst)):
            return
        text = "\n".join(tail)
        full = re.search(r"out of memory|OutOfMemory|Allocation on device", text)
        # hết RAM (Linux giết bằng -9): chia đoạn ngắn hơn
        if (p.returncode == -9 or not full and re.search(r"not enough memory|paging file|MemoryError", text)) and chunk > batch:
            chunk = max(batch, chunk // 2)
            continue
        if not full:
            errs = [x for x in tail if "rror" in x]
            raise RuntimeError((errs or tail or ["SeedVR2 dừng giữa chừng"])[-1][-400:])
        # hết VRAM: ở VAE thì giảm ô, ở DiT thì giảm cụm rồi đẩy bớt khối sang RAM
        if tile > 256 and not 0.2 <= st["inner"] < 0.6:
            tile = 512 if tile > 512 else 256
        elif batch > 5:
            batch = max(5, (batch // 2 - 1) // 4 * 4 + 1)
        elif swap < blocks:
            swap = min(blocks, swap + 16)
        else:
            raise RuntimeError("Không đủ VRAM, chọn độ phân giải nhỏ hơn")


def normalize(src, dst, fps):
    # ponytail: video HDR chưa tone-map; cv2 đọc YUV theo bt601, nên đổi ma trận trước
    sh("ffmpeg", "-y", "-v", "error", "-i", src, "-map", "0:v:0", "-vf", "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2:out_color_matrix=bt601:out_range=tv,setsar=1,fps=" + fps,
       "-c:v", "libx264", "-preset", "ultrafast", "-crf", "4", "-pix_fmt", "yuv420p", dst)


def finish(video, src, dst):
    tag = ["-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=6:video_full_range_flag=0", "-movflags", "+faststart"]
    base = ["ffmpeg", "-y", "-v", "error", "-i", video, "-i", src, *tag]
    try:
        sh(*base, "-c:a", "copy", dst)
    except RuntimeError:
        sh(*base, "-c:a", "aac", "-b:a", "320k", dst)


def pair(before, after, dst):
    """Ảnh ghép: trái là gốc phóng thường, phải là SeedVR2"""
    w, h = probe(after)[:2]
    sh("ffmpeg", "-y", "-v", "error", "-i", before, "-i", after, "-filter_complex",
       f"[0:v]scale={w}:{h}:flags=lanczos,format=rgb24[a];[1:v]format=rgb24[b];[a][b]hstack", "-frames:v", "1", "-f", "image2", "-c:v", "png", dst)


def main(job):
    here = "dst" in job
    if here:
        shutil.rmtree(d(job), ignore_errors=True)
        os.makedirs(d(job))
    src = job["src"] if here else d(job, "src")
    norm, up, out = d(job, "norm.mp4"), d(job, "up.mp4"), d(job, "final.mp4")
    if not here:
        with open(src, "wb") as f:
            for n in range(job["parts"]):
                with open(d(job, "in", f"{n:05}"), "rb") as p:
                    shutil.copyfileobj(p, f)
        if os.path.getsize(src) != job["size"]:
            raise RuntimeError("File gửi lên bị thiếu")
        shutil.rmtree(d(job, "in"))
    put(job, s="setup", p=0)
    setup(job)
    put(job, s="setup", p=0.9)
    normalize(src, norm, probe(src)[2])
    upscale(job, "norm.mp4", "up.mp4", *probe(norm)[:2])
    put(job, s="run", p=0.99)
    if job.get("preview"):
        pair(norm, up, out)
    else:
        finish(up, src, out)
    if here:
        shutil.copyfile(out, job["dst"])
        shutil.rmtree(d(job), ignore_errors=True)
        put(job, s="done")
        return
    size, n = os.path.getsize(out), 0
    with open(out, "rb") as f:
        while b := f.read(PART):
            with open(d(job, "out", f"{n:05}"), "wb") as p:
                p.write(b)
            n += 1
    for x in (src, norm, up, out):
        os.remove(x)
    put(job, s="done", parts=n, size=size)


if __name__ == "__main__":
    j = json.loads(sys.argv[1])
    if "dst" in j:
        sys.stdout = sys.stderr = open(os.path.join(ROOT, "log.txt"), "w", encoding="utf-8", buffering=1)
        threading.Thread(target=follow, daemon=True).start()
    try:
        main(j)
    except Exception as e:
        import traceback
        traceback.print_exc()
        put(j, s="error", e=str(e) or type(e).__name__)
