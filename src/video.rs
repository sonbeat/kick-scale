//! SeedVR2-3B video bằng ONNX
use crate::colab::{duration, frame, hide, left};
use crate::engine::{CANCELLED, Rng, SCALE, VIDEO, blur5, download, infer, is_oom, session, shrink, tiled, window_inputs};
use anyhow::{Result, anyhow, bail};
use image::{ImageFormat, RgbImage, imageops};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

/// Số đợt cho mỗi lần nạp model
const CHUNK: usize = 8;

/// ffmpeg bị bỏ giữa chừng thì tắt
struct Ff(Child);

impl Drop for Ff {
    fn drop(&mut self) {
        self.0.kill().ok();
        self.0.wait().ok();
    }
}

/// (khung mỗi đợt, khung chồng), khung = 4n+1
fn batches(short: u32, preview: bool) -> (usize, usize) {
    match (preview, short <= 1080) {
        (true, _) => (1, 0),
        (false, true) => (9, 3),
        (false, false) => (5, 1),
    }
}

/// Tốc độ khung, từ chữ của ffmpeg -i
fn rate(text: &str) -> String {
    let f = text.split(" fps").next().and_then(|t| t.rsplit([' ', ',']).next()).and_then(|x| x.parse::<f64>().ok());
    match f {
        Some(f) if (f - 23.98).abs() < 0.005 => "24000/1001".into(),
        Some(f) if (f - 29.97).abs() < 0.005 => "30000/1001".into(),
        Some(f) if (f - 59.94).abs() < 0.005 => "60000/1001".into(),
        Some(f) if f > 0.0 => f.to_string(),
        _ => "30".into(),
    }
}

fn number(rate: &str) -> f64 {
    let (a, b) = rate.split_once('/').unwrap_or((rate, "1"));
    a.parse::<f64>().unwrap_or(30.0) / b.parse::<f64>().unwrap_or(1.0)
}

/// Cỡ ra, cạnh ngắn = short, chẵn
fn size(w: u32, h: u32, short: u32) -> (u32, u32) {
    let k = short as f64 / w.min(h) as f64;
    let even = |v: u32| (v as f64 * k / 2.0).round() as u32 * 2;
    (even(w), even(h))
}

pub fn run(ff: &Path, src: &Path, dst: &Path, short: u32, preview: bool, cancel: &AtomicBool, step: &mut dyn FnMut(&str, f32)) -> Result<()> {
    if !VIDEO.ready() {
        download(&VIDEO, cancel, &mut |p| step("Tải model", p))?;
    }
    step("Đang nâng", 0.0);
    let still = image::load_from_memory(&frame(ff, src, 0.0, None)?)?.to_rgb8();
    let (tw, th) = size(still.width(), still.height(), short);
    let r16 = |v: u32| ((v + 8) / 16 * 16).max(16);
    let (bw, bh) = (r16(tw), r16(th));
    let bytes = (bw * bh * 3) as usize;

    let mut c = Command::new(ff);
    let info = hide(c.args(["-hide_banner", "-i"]).arg(src)).output()?;
    let fps = rate(&String::from_utf8_lossy(&info.stderr));
    let total = if preview { 1 } else { ((duration(ff, src) * number(&fps)).round() as usize).max(1) };

    let mut c = Command::new(ff);
    c.args(["-v", "error", "-i"]).arg(src);
    let filter = format!("scale={bw}:{bh}:flags=bicubic");
    if preview {
        c.args(["-frames:v", "1", "-vf", &filter]);
    } else {
        c.args(["-vf", &format!("fps={fps},{filter}")]);
    }
    c.args(["-pix_fmt", "rgb24", "-f", "rawvideo", "-"]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    let mut input = Ff(hide(&mut c).spawn()?);
    let mut reader = input.0.stdout.take().unwrap();

    let mut output = if preview {
        None
    } else {
        let mut c = Command::new(ff);
        c.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{bw}x{bh}"), "-r", &fps, "-i", "-", "-i"]).arg(src);
        c.args(["-map", "0:v", "-map", "1:a?", "-vf", &format!("scale={tw}:{th}:flags=lanczos:out_color_matrix=bt601:out_range=tv"), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]);
        c.args(["-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=6:video_full_range_flag=0", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", "-f", "mp4"]).arg(dst);
        c.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null());
        Some(Ff(hide(&mut c).spawn()?))
    };

    let (batch, over) = batches(short, preview);
    let mut read = || -> Result<Option<Vec<u8>>> {
        let mut v = vec![0; bytes];
        match reader.read_exact(&mut v) {
            Ok(()) => Ok(Some(v)),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e.into()),
        }
    };
    let (mut buf, mut tail): (Vec<Vec<u8>>, Vec<Vec<u8>>) = (vec![], vec![]);
    let (mut end, mut done) = (false, 0usize);
    let t0 = Instant::now();
    let model = |f: &str| VIDEO.local(f);
    while !end {
        let need = batch + (CHUNK - 1) * (batch - over);
        while !end && buf.len() < need {
            match read()? {
                Some(f) => buf.push(f),
                None => end = true,
            }
        }
        if buf.len() <= tail.len() {
            break;
        }
        let starts: Vec<usize> = (0..CHUNK).map(|i| i * (batch - over)).take_while(|&s| s == 0 || s + over < buf.len()).collect();
        let clips: Vec<Vec<f32>> = starts.iter().map(|&s| to_input(&buf, s, batch, bw as usize, bh as usize)).collect();
        let base = done as f32 / total as f32;
        let share = (starts.len() * (batch - over)).min(total - done.min(total)) as f32 / total as f32;
        let mut units = 0;
        let mut tick = |step: &mut dyn FnMut(&str, f32)| {
            units += 1;
            let p = (base + share * units as f32 / (starts.len() * 3) as f32).min(0.99);
            let eta = (p > 0.02).then(|| t0.elapsed().as_secs_f64() * (1.0 - p as f64) / p as f64);
            step(&eta.map_or("Đang nâng".into(), |s| format!("Đang nâng · {}", left(s))), p);
        };
        let (w, h) = (bw as usize / 8, bh as usize / 8);
        let t = (batch - 1) / 4 + 1;

        let mut latents = vec![];
        {
            let mut enc = None;
            let mut tile = 512;
            for x in &clips {
                let mom = shrink(tile, 128, |s| {
                    tile = s;
                    if enc.is_none() {
                        enc = Some(session(&model("vae_enc_video.onnx"))?);
                    }
                    let enc = enc.as_mut().unwrap();
                    tiled(x, 3 * batch, bh as usize, bw as usize, s, s / 8, 16, 0.125, 32 * t, cancel, &mut |_| {}, &mut |v, th, tw| Ok(infer(enc, vec![("x", vec![1, 3, batch, th, tw], v)])?.1))
                })?;
                latents.push(sample(&mom, t, h, w));
                tick(step);
            }
        }

        {
            let mut dit = session(&model("dit_video.onnx"))?;
            for l in &mut latents {
                if cancel.load(Relaxed) {
                    bail!(CANCELLED);
                }
                let mut feeds: Vec<(String, Vec<usize>, Vec<f32>)> = vec![("vid".into(), vec![t, h, w, 33], std::mem::take(&mut l.0))];
                feeds.extend(window_inputs(t, h / 2, w / 2, false, 0));
                feeds.extend(window_inputs(t, h / 2, w / 2, true, 1));
                let v = infer(&mut dit, feeds.iter().map(|(a, b, c)| (a.as_str(), b.clone(), c.clone())).collect())
                    .map_err(|e| if is_oom(&e) { anyhow!("Không đủ VRAM, chọn độ phân giải nhỏ hơn") } else { e })?
                    .1;
                l.1 = latent(&l.1, &v, t, h * w);
                tick(step);
            }
        }

        let mut dec = None;
        let mut tile = 32;
        for (i, ((_, z), x)) in latents.iter().zip(&clips).enumerate() {
            let y = shrink(tile, 8, |s| {
                tile = s;
                if dec.is_none() {
                    dec = Some(session(&model("vae_dec_video.onnx"))?);
                }
                let dec = dec.as_mut().unwrap();
                tiled(z, 16 * t, h, w, s, s / 4, 2, 8.0, 3 * batch, cancel, &mut |_| {}, &mut |v, th, tw| Ok(infer(dec, vec![("z", vec![1, 16, t, th, tw], v)])?.1))
            })?;
            let real = (buf.len() - starts[i]).min(batch);
            let mut out = frames(y, x, batch, real, bw as usize, bh as usize);
            for (j, prev) in tail.iter().enumerate().take(out.len()) {
                blend(&mut out[j], prev, (j + 1) as f32 / (tail.len() + 1) as f32);
            }
            let last = end && i + 1 == starts.len();
            tail = if last { vec![] } else { out.split_off(out.len().saturating_sub(over)) };
            for f in out {
                done += 1;
                match &mut output {
                    Some(o) => o.0.stdin.as_mut().unwrap().write_all(&f)?,
                    None => {
                        let after = RgbImage::from_raw(bw, bh, f).ok_or_else(|| anyhow!("Khung hình lỗi"))?;
                        pair(&still, &after, tw, th).save_with_format(dst, ImageFormat::Png)?;
                    }
                }
            }
            tick(step);
        }
        let used = starts.len() * (batch - over);
        buf.drain(..used.min(buf.len()));
    }
    for f in tail.drain(..) {
        done += 1;
        if let Some(o) = &mut output {
            o.0.stdin.as_mut().unwrap().write_all(&f)?;
        }
    }
    if done == 0 {
        bail!("Không đọc được khung hình nào");
    }
    if let Some(mut o) = output {
        drop(o.0.stdin.take());
        if !o.0.wait()?.success() {
            bail!("ffmpeg ghi video lỗi");
        }
    }
    Ok(())
}

/// Khung RGB → [3][F][H][W] trong -1..1, thiếu thì lặp khung cuối
fn to_input(buf: &[Vec<u8>], start: usize, batch: usize, w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut x = vec![0f32; 3 * batch * n];
    for f in 0..batch {
        let src = &buf[(start + f).min(buf.len() - 1)];
        for c in 0..3 {
            for (p, v) in x[(c * batch + f) * n..][..n].iter_mut().enumerate() {
                *v = src[p * 3 + c] as f32 / 127.5 - 1.0;
            }
        }
    }
    x
}

/// moments [32·T][h][w] → (vid [T,h,w,33], noise [T,h,w,16])
fn sample(mom: &[f32], t: usize, h: usize, w: usize) -> (Vec<f32>, Vec<f32>) {
    let n = h * w;
    let mut rng = Rng(666);
    let mut vid = vec![0f32; t * n * 33];
    let mut noise = vec![0f32; t * n * 16];
    for f in 0..t {
        for p in 0..n {
            let at = f * n + p;
            for c in 0..16 {
                let lv = mom[((16 + c) * t + f) * n + p].clamp(-30.0, 20.0);
                vid[at * 33 + 16 + c] = (mom[(c * t + f) * n + p] + (0.5 * lv).exp() * rng.normal()) * SCALE;
                noise[at * 16 + c] = rng.normal();
                vid[at * 33 + c] = noise[at * 16 + c];
            }
            vid[at * 33 + 32] = 1.0;
        }
    }
    (vid, noise)
}

/// (noise − v) / SCALE → z [16·T][h][w]
fn latent(noise: &[f32], v: &[f32], t: usize, n: usize) -> Vec<f32> {
    let mut z = vec![0f32; 16 * t * n];
    for f in 0..t {
        for p in 0..n {
            let at = (f * n + p) * 16;
            for c in 0..16 {
                z[(c * t + f) * n + p] = (noise[at + c] - v[at + c]) / SCALE;
            }
        }
    }
    z
}

/// Chỉnh màu theo khung gốc, trả khung RGB
fn frames(mut y: Vec<f32>, x: &[f32], batch: usize, real: usize, w: usize, h: usize) -> Vec<Vec<u8>> {
    let n = w * h;
    (0..real)
        .map(|f| {
            let mut out = vec![0u8; 3 * n];
            for c in 0..3 {
                let at = (c * batch + f) * n;
                let (lo_y, lo_x) = (blur5(&y[at..][..n], h, w), blur5(&x[at..][..n], h, w));
                for i in 0..n {
                    y[at + i] += lo_x[i] - lo_y[i];
                    out[i * 3 + c] = ((y[at + i].clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
                }
            }
            out
        })
        .collect()
}

fn blend(cur: &mut [u8], prev: &[u8], k: f32) {
    for (c, p) in cur.iter_mut().zip(prev) {
        *c = (*p as f32 + (*c as f32 - *p as f32) * k).round() as u8;
    }
}

/// Ảnh ghép: trái gốc phóng thường, phải SeedVR2
fn pair(before: &RgbImage, after: &RgbImage, w: u32, h: u32) -> RgbImage {
    let f = imageops::FilterType::Lanczos3;
    let mut out = RgbImage::new(w * 2, h);
    imageops::replace(&mut out, &imageops::resize(before, w, h, f), 0, 0);
    imageops::replace(&mut out, &imageops::resize(after, w, h, f), w as i64, 0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_and_info() {
        assert_eq!(size(854, 480, 1080), (1922, 1080));
        assert_eq!(rate("Stream #0:0: Video: h264, 854x480, 24 fps, 24 tbr"), "24");
        assert_eq!(rate("yuv420p, 29.97 fps,"), "30000/1001");
        assert_eq!(number("30000/1001"), 30000.0 / 1001.0);
        for (s, p) in [(1080, false), (2160, false), (1080, true)] {
            let (b, o) = batches(s, p);
            assert!(b % 4 == 1 && o < b);
        }
    }

    #[test]
    fn latent_layout() {
        let (t, h, w) = (2, 2, 3);
        let n = h * w;
        let mom: Vec<f32> = (0..32 * t * n).map(|i| if i < 16 * t * n { i as f32 } else { -30.0 }).collect();
        let (vid, noise) = sample(&mom, t, h, w);
        // kênh 3, khung 1, điểm 4
        assert!((vid[(n + 4) * 33 + 16 + 3] - ((3 * t + 1) * n + 4) as f32 * SCALE).abs() < 0.01);
        let z = latent(&noise, &vec![0.0; t * n * 16], t, n);
        assert!((z[(3 * t + 1) * n + 4] - noise[(n + 4) * 16 + 3] / SCALE).abs() < 1e-6);
    }
}
