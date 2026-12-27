use crate::engine::{CANCELLED, Msg, Status, VIDEO, models_dir};
use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, mpsc};
use std::time::Duration;

const UV: &str = "0.14.0";
const CLI: &str = "google-colab-cli==0.8.1";
/// Chỉ lấy gói phát hành trước ngày này
const FREEZE: &str = "2026-12-27";
const SESSION: &str = "kickscale";
const PART: u64 = 16 << 20;
pub const NEED_LOGIN: &str = "Chưa đăng nhập Google";
pub const EXTS: [&str; 8] = ["mp4", "mov", "mkv", "avi", "webm", "m4v", "wmv", "flv"];
pub const GPUS: [(&str, &str); 3] = [
    ("T4 · miễn phí, chỉ 3B", "T4"),
    ("L4 · Colab Pro", "L4"),
    ("A100 · Colab Pro", "A100"),
];
/// Tên, mã, đầu tên file, dung lượng fp16
pub const MODELS: [(&str, &str, &str, u64); 2] = [
    ("SeedVR2-3B", "3b", "seedvr2_ema_3b", 6_783_018_808),
    ("SeedVR2-7B Sharp", "7b", "seedvr2_ema_7b_sharp", 16_479_334_424),
];
/// VAE đi kèm model video
pub const VAE: (&str, u64) = ("ema_vae_fp16.safetensors", 501_324_814);
/// Đang giữ máy Colab
static OPEN: AtomicBool = AtomicBool::new(false);
/// Loại máy đang giữ
static HELD: AtomicUsize = AtomicUsize::new(0);
/// Cạnh ngắn của video ra
pub const SIZES: [(&str, u32); 3] = [("1080p", 1080), ("2K · 1440p", 1440), ("4K · 2160p", 2160)];

#[cfg(windows)]
const PKG: &str = "uv-x86_64-pc-windows-msvc.zip";
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const PKG: &str = "uv-aarch64-apple-darwin.tar.gz";
#[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
const PKG: &str = "uv-x86_64-apple-darwin.tar.gz";
#[cfg(all(unix, not(target_os = "macos")))]
const PKG: &str = "uv-x86_64-unknown-linux-gnu.tar.gz";

fn dir() -> PathBuf {
    models_dir().with_file_name("colab")
}

/// Chỗ chạy SeedVR2 trên máy này
fn home() -> PathBuf {
    models_dir().with_file_name("video")
}

fn weights() -> PathBuf {
    models_dir().join("seedvr2-video")
}

/// Máy này + 3B + Windows thì chạy ONNX
pub fn onnx(local: bool, model: usize) -> bool {
    cfg!(windows) && local && model == 0
}

pub fn ready(model: usize) -> bool {
    if onnx(true, model) {
        return VIDEO.ready();
    }
    std::fs::read_dir(weights()).into_iter().flatten().flatten().any(|f| {
        let n = f.file_name().to_string_lossy().into_owned();
        n.starts_with(MODELS[model].2) && n.ends_with(".safetensors")
    })
}

pub fn vae_ready() -> bool {
    weights().join(VAE.0).is_file()
}

fn uv() -> PathBuf {
    dir().join(format!("uv-{UV}")).join(if cfg!(windows) { "uv.exe" } else { "uv" })
}

pub fn hide(c: &mut Command) -> &mut Command {
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(c, 0x0800_0000);
    c
}

/// Tải uv (~20 MB) ở lần đầu
fn ensure_uv() -> Result<()> {
    let bin = uv();
    if bin.is_file() {
        return Ok(());
    }
    let tmp = dir().join("uv.tmp");
    std::fs::remove_dir_all(&tmp).ok();
    std::fs::create_dir_all(&tmp)?;
    let pkg = tmp.join(PKG);
    let r = ureq::get(format!("https://github.com/astral-sh/uv/releases/download/{UV}/{PKG}")).call()?;
    std::io::copy(&mut r.into_body().into_reader(), &mut std::fs::File::create(&pkg)?)?;
    // tar của Windows giải nén được zip, tar của Git thì không
    let tar = if cfg!(windows) { PathBuf::from(std::env::var_os("SystemRoot").unwrap_or("C:\\Windows".into())).join("System32").join("tar.exe") } else { "tar".into() };
    let mut c = Command::new(tar);
    c.arg("-xf").arg(&pkg).arg("-C").arg(&tmp);
    if !cfg!(windows) {
        c.args(["--strip-components", "1"]);
    }
    if !hide(&mut c).status()?.success() {
        bail!("Giải nén uv lỗi");
    }
    std::fs::remove_file(&pkg).ok();
    let home = bin.parent().unwrap();
    std::fs::remove_dir_all(home).ok();
    std::fs::rename(&tmp, home)?;
    Ok(())
}

/// Colab CLI chính thức của Google, chạy qua uv
fn cmd(args: &[&str]) -> Command {
    let mut c = Command::new(uv());
    c.args(["tool", "run", "--quiet", "--python", "3.12", "--exclude-newer", FREEZE, "--from", CLI, "colab", "--config"]).arg(dir().join("sessions.json")).args(args);
    c.env("PYTHONUTF8", "1").env("PYTHONUNBUFFERED", "1").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    hide(&mut c);
    c
}

/// Lỗi của Colab CLI → câu dễ hiểu
fn explain(t: &str) -> String {
    let has = |s: &str| t.contains(s);
    if has("invalid_grant") {
        "Mã không đúng hoặc đã hết hạn".into()
    } else if has("Allocation refused") {
        "Colab chưa cho thêm máy: hết lượt GPU hoặc đang mở máy khác".into()
    } else if has("rejected accelerator") {
        "Tài khoản này chưa dùng được GPU đã chọn, cần Colab Pro".into()
    } else if has("while allocating") || has("Allocation request for") {
        "Colab chưa cấp được máy, thử lại sau. Tài khoản mới thì mở colab.research.google.com một lần để đồng ý điều khoản".into()
    } else if has(&format!("Session '{SESSION}'")) {
        "Colab đã thu hồi máy".into()
    } else {
        t.lines().map(str::trim).rfind(|l| !l.is_empty()).unwrap_or("Colab không trả lời").trim_start_matches("[colab] ").into()
    }
}

/// Chạy lệnh, đưa từng dòng stdout cho line; trả (thành công, chữ in ra).
/// Không có input thì giữ stdin mở, huỷ thì đóng để worker tự dọn
fn pump(mut c: Command, input: Option<&str>, cancel: &AtomicBool, line: &mut dyn FnMut(&str)) -> Result<(bool, String)> {
    hide(&mut c);
    let mut ch = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let mut stdin = ch.stdin.take();
    if let Some(t) = input {
        stdin.take().unwrap().write_all(t.as_bytes()).ok();
    }
    let mut err = ch.stderr.take().unwrap();
    let errs = std::thread::spawn(move || {
        let mut v = vec![];
        err.read_to_end(&mut v).ok();
        String::from_utf8_lossy(&v).into_owned()
    });
    let out = BufReader::new(ch.stdout.take().unwrap());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for l in out.lines().map_while(|l| l.ok()) {
            if tx.send(l).is_err() {
                break;
            }
        }
    });
    let mut text = String::new();
    loop {
        if cancel.load(Relaxed) {
            if stdin.take().is_some() {
                for _ in 0..50 {
                    if ch.try_wait()?.is_some() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
            }
            ch.kill().ok();
            ch.wait().ok();
            bail!(CANCELLED);
        }
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(l) => {
                line(&l);
                text.push_str(&l);
                text.push('\n');
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let ok = ch.wait()?.success();
    text.push_str(&errs.join().unwrap_or_default());
    Ok((ok, text))
}

/// Chạy 1 lệnh colab
fn run(args: &[&str], input: &str, cancel: &AtomicBool, line: &mut dyn FnMut(&str)) -> Result<()> {
    let (ok, text) = pump(cmd(args), Some(input), cancel, line)?;
    if text.contains("https://accounts.google.com/") {
        bail!(NEED_LOGIN);
    }
    if !ok {
        bail!(explain(&text));
    }
    Ok(())
}

pub enum LoginMsg {
    Url(String, ChildStdin),
    Done,
    Fail(String),
}

/// Đăng nhập: CLI in link, người dùng dán lại mã. Bỏ ChildStdin là CLI tự thoát
pub fn login(wake: impl Fn() + Send + 'static) -> mpsc::Receiver<LoginMsg> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let go = || -> Result<()> {
            ensure_uv()?;
            let mut ch = cmd(&["usage"]).spawn()?;
            let mut stdin = ch.stdin.take();
            let mut text = String::new();
            for l in BufReader::new(ch.stderr.take().unwrap()).lines().map_while(|l| l.ok()) {
                if let Some(p) = l.find("https://accounts.google.com/") {
                    if let Some(i) = stdin.take() {
                        tx.send(LoginMsg::Url(l[p..].trim().into(), i)).ok();
                        wake();
                    }
                } else {
                    text.push_str(&l);
                    text.push('\n');
                }
            }
            if !ch.wait()?.success() {
                bail!(explain(&text));
            }
            Ok(())
        };
        let r = go();
        tx.send(r.map_or_else(|e| LoginMsg::Fail(format!("{e:#}")), |_| LoginMsg::Done)).ok();
        wake();
    });
    rx
}

pub fn logout() {
    std::thread::spawn(|| run(&["logout"], "", &AtomicBool::new(false), &mut |_| {}));
}

fn close() -> Result<()> {
    OPEN.store(false, Relaxed);
    run(&["stop", "-s", SESSION], "", &AtomicBool::new(false), &mut |_| {})
}

/// Xem thử xong mà không chạy: trả máy
pub fn release() {
    if OPEN.load(Relaxed) {
        std::thread::spawn(close);
    }
}

/// Lúc thoát app: trả máy Colab, không chờ
pub fn close_detached() {
    if !OPEN.load(Relaxed) {
        return;
    }
    cmd(&["stop", "-s", SESSION]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok();
}

/// Gọi hàm trong ks_worker.py trên máy Colab
fn worker(call: &str, cancel: &AtomicBool, line: &mut dyn FnMut(&str)) -> Result<()> {
    let code = format!("import sys\nsys.path.insert(0, '/content')\nimport ks_worker\nks_worker.{call}\n");
    run(&["exec", "-s", SESSION, "--timeout", "90"], &code, cancel, line)
}

pub struct Job {
    pub items: Vec<(usize, PathBuf)>,
    pub local: bool,
    pub model: usize,
    pub gpu: usize,
    pub size: usize,
    pub out: Option<PathBuf>,
    /// chỉ nâng 1 khung để xem thử
    pub preview: bool,
}

pub fn spawn(job: Job, tx: mpsc::Sender<Msg>, cancel: Arc<AtomicBool>, wake: impl Fn() + Send + 'static) {
    std::thread::spawn(move || {
        let send = |m: Msg| {
            tx.send(m).ok();
            wake();
        };
        let step = |i: usize, t: &str, f: f32| send(Msg::Item(i, Status::Step(t.into(), f)));
        let first = job.items[0].0;
        let mut prep = |t: &str| step(first, t, 0.0);
        let r = match job.local {
            true if onnx(true, job.model) => Ok(()),
            true => venv(&cancel, &mut prep),
            false => open(job.gpu, &cancel, &mut prep),
        };
        let fail = r.err().map(|e| format!("{e:#}"));
        let mut ok = fail.is_none();
        for (k, (i, path)) in job.items.iter().enumerate() {
            if cancel.load(Relaxed) {
                send(Msg::Item(*i, Status::Wait));
                continue;
            }
            let r = match &fail {
                Some(e) => Err(anyhow!(e.clone())),
                None if job.local => here(path, &job, &cancel, &mut |t, f| step(*i, t, f)),
                None => one(&format!("v{k}"), path, &job, &cancel, &mut |t, f| step(*i, t, f)),
            };
            ok &= r.is_ok();
            send(Msg::Item(*i, match r {
                Ok(p) => Status::Done(p),
                Err(_) if cancel.load(Relaxed) => Status::Wait,
                Err(e) => Status::Err(format!("{e:#}")),
            }));
        }
        // trả máy để không tốn compute unit; xem thử thì giữ để chạy tiếp
        if !job.local && fail.as_deref() != Some(NEED_LOGIN) && !(job.preview && ok) {
            close().ok();
        }
        send(Msg::Finished);
    });
}

/// uv, Python riêng và worker cho chạy trên máy này
fn venv(cancel: &AtomicBool, step: &mut dyn FnMut(&str)) -> Result<()> {
    step("Chuẩn bị");
    ensure_uv()?;
    std::fs::create_dir_all(home())?;
    std::fs::write(home().join("ks_worker.py"), include_str!("../colab/ks_worker.py"))?;
    let mut c = Command::new(uv());
    c.args(["venv", "--quiet", "--allow-existing", "--python", "3.12"]).arg(home().join("py"));
    let (ok, text) = pump(c, Some(""), cancel, &mut |_| {})?;
    if !ok {
        bail!(explain(&text));
    }
    Ok(())
}

/// ffmpeg lấy qua uv, tải ở lần đầu
pub fn ffmpeg() -> Result<PathBuf> {
    ensure_uv()?;
    let mut c = Command::new(uv());
    c.args(["run", "--quiet", "--no-project", "--python", "3.12", "--exclude-newer", FREEZE, "--with", "imageio-ffmpeg", "python", "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"]);
    let mut out = PathBuf::new();
    let (ok, text) = pump(c, Some(""), &AtomicBool::new(false), &mut |l| out = l.trim().into())?;
    if !ok {
        bail!(explain(&text));
    }
    Ok(out)
}

/// Giây, từ chữ của ffmpeg -i
fn seconds(text: &str) -> f64 {
    let t = text.split_once("Duration: ").and_then(|(_, t)| t.split(',').next());
    t.and_then(|t| t.trim().split(':').try_fold(0.0, |a, x| x.parse::<f64>().ok().map(|x| a * 60.0 + x))).unwrap_or(0.0)
}

pub fn duration(ff: &Path, path: &Path) -> f64 {
    let mut c = Command::new(ff);
    c.args(["-hide_banner", "-i"]).arg(path);
    hide(&mut c).output().map_or(0.0, |o| seconds(&String::from_utf8_lossy(&o.stderr)))
}

/// 1 khung ở giây at, PNG; width để thu nhỏ
pub fn frame(ff: &Path, path: &Path, at: f64, width: Option<u32>) -> Result<Vec<u8>> {
    let mut c = Command::new(ff);
    c.args(["-v", "error", "-ss", &at.max(0.0).to_string(), "-i"]).arg(path).args(["-frames:v", "1"]);
    if let Some(w) = width {
        c.args(["-vf", &format!("scale=min({w}\\,iw):-2")]);
    }
    let o = hide(&mut c).args(["-f", "image2pipe", "-c:v", "png", "-"]).output()?;
    if o.stdout.is_empty() {
        bail!("Không lấy được khung hình");
    }
    Ok(o.stdout)
}

/// Nâng 1 video ngay trên máy này
fn here(path: &Path, job: &Job, cancel: &AtomicBool, step: &mut dyn FnMut(&str, f32)) -> Result<PathBuf> {
    let dst = target(path, job)?;
    let part = PathBuf::from(format!("{}.part", dst.display()));
    if onnx(true, job.model) {
        let r = ffmpeg().and_then(|ff| crate::video::run(&ff, path, &part, SIZES[job.size].1, job.preview, cancel, step));
        let r = r.and_then(|_| Ok(std::fs::rename(&part, &dst)?));
        if r.is_err() {
            std::fs::remove_file(&part).ok();
        }
        return r.map(|_| dst);
    }
    let j = json!({ "id": "job", "src": path, "dst": part, "model": MODELS[job.model].1, "short": SIZES[job.size].1, "preview": job.preview as u8 }).to_string();
    let mut c = Command::new(home().join(if cfg!(windows) { "py/Scripts/python.exe" } else { "py/bin/python" }));
    c.arg("-u").arg(home().join("ks_worker.py")).arg(j);
    c.env("PYTHONUTF8", "1").env("KS_ROOT", home()).env("KS_MODELS", weights()).env("KS_UV", uv()).env("KS_FREEZE", FREEZE);
    let mut end = None;
    let r = pump(c, None, cancel, &mut |l| end = end.take().or(report(l, step)));
    let r = r.and_then(|_| match end {
        Some(v) if v["s"] == "done" => Ok(std::fs::rename(&part, &dst)?),
        Some(v) => bail!("{}", v["e"].as_str().unwrap_or_default()),
        None => bail!("SeedVR2 dừng giữa chừng"),
    });
    if r.is_err() {
        std::fs::remove_file(&part).ok();
    }
    r.map(|_| dst)
}

fn open(gpu: usize, cancel: &AtomicBool, step: &mut dyn FnMut(&str)) -> Result<()> {
    step("Chuẩn bị");
    ensure_uv()?;
    let py = dir().join("ks_worker.py");
    std::fs::write(&py, include_str!("../colab/ks_worker.py"))?;
    let send = || run(&["upload", "-s", SESSION, &py.to_string_lossy(), "content/ks_worker.py"], "", cancel, &mut |_| {});
    if OPEN.load(Relaxed) && HELD.load(Relaxed) == gpu && send().is_ok() {
        return Ok(());
    }
    step("Mở máy Colab");
    close().ok();
    // không ngắt giữa chừng, kẻo máy mở rồi mà app không biết
    OPEN.store(true, Relaxed);
    HELD.store(gpu, Relaxed);
    run(&["new", "-s", SESSION, "--gpu", GPUS[gpu].1], "", &AtomicBool::new(false), &mut |_| {})?;
    send()
}

/// Chạy f cho từng mảnh, 4 luồng, mỗi mảnh thử tối đa 3 lần
fn transfer(n: usize, cancel: &AtomicBool, prog: &mut dyn FnMut(f32), f: &(dyn Fn(usize) -> Result<()> + Sync)) -> Result<()> {
    let next = &AtomicUsize::new(0);
    std::thread::scope(|s| {
        let (tx, rx) = mpsc::channel();
        for _ in 0..n.min(4) {
            let tx = tx.clone();
            s.spawn(move || {
                loop {
                    let k = next.fetch_add(1, Relaxed);
                    if k >= n {
                        break;
                    }
                    let mut r = f(k);
                    for _ in 0..2 {
                        if r.is_ok() || cancel.load(Relaxed) {
                            break;
                        }
                        std::thread::sleep(Duration::from_secs(2));
                        r = f(k);
                    }
                    if r.is_err() {
                        next.store(n, Relaxed);
                    }
                    tx.send(r).ok();
                }
            });
        }
        drop(tx);
        let mut done = 0;
        for r in rx {
            r?;
            done += 1;
            prog(done as f32 / n as f32);
        }
        Ok(())
    })
}

/// Byte bắt đầu và độ dài của mảnh k
fn piece(size: u64, k: usize) -> (u64, u64) {
    let at = k as u64 * PART;
    (at, PART.min(size.saturating_sub(at)))
}

pub fn left(secs: f64) -> String {
    match (secs / 60.0).ceil() as u64 {
        0 | 1 => "còn 1 phút".into(),
        m if m < 60 => format!("còn {m} phút"),
        m => format!("còn {} giờ {} phút", m / 60, m % 60),
    }
}

/// File ra
fn target(path: &Path, job: &Job) -> Result<PathBuf> {
    if job.preview {
        std::fs::create_dir_all(dir())?;
        return Ok(dir().join("preview.png"));
    }
    let out = job.out.clone().unwrap_or_else(|| path.parent().map(Path::to_path_buf).unwrap_or_default());
    std::fs::create_dir_all(&out)?;
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    Ok(out.join(format!("{stem}_seedvr2-{}_{}p.mp4", MODELS[job.model].1, SIZES[job.size].1)))
}

/// Dòng trạng thái của worker → tiến độ; xong hoặc lỗi thì trả về
fn report(l: &str, step: &mut dyn FnMut(&str, f32)) -> Option<Value> {
    let v: Value = serde_json::from_str(l.strip_prefix("KS ")?).ok()?;
    let p = v["p"].as_f64().unwrap_or(0.0) as f32;
    match v["s"].as_str()? {
        "setup" => step("Cài SeedVR2", p),
        "model" if v["vae"] == true => step("Tải VAE", p),
        "model" if p > 0.0 => step("Tải model", p),
        "model" => step("Nạp model", 0.0),
        "run" => step(&v["left"].as_f64().map_or("Đang nâng".into(), |s| format!("Đang nâng · {}", left(s))), p),
        "done" | "error" => return Some(v),
        _ => {}
    }
    None
}

fn one(id: &str, path: &Path, job: &Job, cancel: &AtomicBool, step: &mut dyn FnMut(&str, f32)) -> Result<PathBuf> {
    let size = std::fs::metadata(path)?.len();
    if size == 0 {
        bail!("File rỗng");
    }
    let parts = size.div_ceil(PART) as usize;
    let j = json!({ "id": id, "parts": parts, "size": size, "model": MODELS[job.model].1, "short": SIZES[job.size].1, "preview": job.preview as u8 }).to_string();
    step("Gửi video", 0.0);
    worker(&format!("prepare({j})"), cancel, &mut |_| {})?;
    let tmp = dir().join("tmp");
    std::fs::create_dir_all(&tmp)?;
    transfer(parts, cancel, &mut |p| step("Gửi video", p), &|k| {
        let f = tmp.join(format!("up{k}"));
        let (at, len) = piece(size, k);
        let mut src = std::fs::File::open(path)?;
        src.seek(SeekFrom::Start(at))?;
        std::io::copy(&mut src.take(len), &mut std::fs::File::create(&f)?)?;
        let r = run(&["upload", "-s", SESSION, &f.to_string_lossy(), &format!("content/ks/{id}/in/{k:05}")], "", cancel, &mut |_| {});
        std::fs::remove_file(&f).ok();
        r
    })?;

    let (mut end, mut fails) = (None, 0);
    while end.is_none() {
        let r = worker(&format!("watch({j})"), cancel, &mut |l| end = end.take().or(report(l, step)));
        match r {
            Ok(()) => fails = 0,
            Err(e) if end.is_none() && (cancel.load(Relaxed) || fails >= 5) => return Err(e),
            Err(_) => {
                fails += 1;
                std::thread::sleep(Duration::from_secs(5));
            }
        }
    }
    let end = end.unwrap_or_default();
    if let Some(e) = end["e"].as_str() {
        bail!("{e}");
    }

    let size = end["size"].as_u64().unwrap_or(0);
    let dst = target(path, job)?;
    let part = PathBuf::from(format!("{}.part", dst.display()));
    std::fs::File::create(&part)?.set_len(size)?;
    step("Tải về", 0.0);
    let r = transfer(size.div_ceil(PART) as usize, cancel, &mut |p| step("Tải về", p), &|k| {
        let f = tmp.join(format!("dn{k}"));
        let (at, len) = piece(size, k);
        run(&["download", "-s", SESSION, &format!("content/ks/{id}/out/{k:05}"), &f.to_string_lossy()], "", cancel, &mut |_| {})?;
        let mut w = std::fs::OpenOptions::new().write(true).open(&part)?;
        w.seek(SeekFrom::Start(at))?;
        let n = std::io::copy(&mut std::fs::File::open(&f)?, &mut w)?;
        std::fs::remove_file(&f).ok();
        if n != len {
            bail!("Tải về thiếu, mảnh {k}");
        }
        Ok(())
    });
    if let Err(e) = r {
        std::fs::remove_file(&part).ok();
        return Err(e);
    }
    std::fs::rename(&part, &dst)?;
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_cover_file() {
        let size = PART * 2 + 5;
        let n = size.div_ceil(PART) as usize;
        assert_eq!((0..n).map(|k| piece(size, k)).collect::<Vec<_>>(), vec![(0, PART), (PART, PART), (PART * 2, 5)]);
    }

    #[test]
    fn transfer_retries() {
        let tries = AtomicUsize::new(0);
        let no = AtomicBool::new(false);
        transfer(3, &no, &mut |_| {}, &|k| if k == 1 && tries.fetch_add(1, Relaxed) == 0 { bail!("x") } else { Ok(()) }).unwrap();
        assert_eq!(tries.load(Relaxed), 2);
        assert!(transfer(0, &no, &mut |_| {}, &|_| Ok(())).is_ok());
    }

    #[test]
    fn worker_lines() {
        let mut seen = vec![];
        let mut step = |t: &str, p: f32| seen.push((t.to_string(), p));
        assert!(report("RUN python", &mut step).is_none());
        assert!(report(r#"KS {"s":"run","p":0.5,"left":61}"#, &mut step).is_none());
        assert_eq!(report(r#"KS {"s":"error","e":"x"}"#, &mut step).unwrap()["e"], "x");
        assert_eq!(seen, vec![("Đang nâng · còn 2 phút".to_string(), 0.5)]);
    }

    #[test]
    fn duration_parsed() {
        assert_eq!(seconds("  Duration: 01:02:03.50, start: 0.0"), 3723.5);
        assert_eq!(seconds("Duration: N/A, bitrate"), 0.0);
    }

    #[test]
    fn errors_readable() {
        assert!(explain("[colab] Backend rejected accelerator 'L4'. You").contains("Colab Pro"));
        assert_eq!(explain("a\n[colab] Upload failed: 500\n\n"), "Upload failed: 500");
        assert_eq!(left(3700.0), "còn 1 giờ 2 phút");
    }
}
