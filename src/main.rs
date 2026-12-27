#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod colab;
mod engine;
mod mcp;
mod theme;
mod ui;
mod update;
mod video;

use eframe::egui::*;
use egui_phosphor::regular as icon;
use engine::{MAX_EDGE, MIN_EDGE, MODELS, Msg, PRESETS, Res, Status};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, mpsc};
use theme::*;
use ui::Kind;

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Prefs {
    out_dir: String,
    to_source: bool,
    model: usize,
    res: usize,
    custom: u32,
    format: usize,
    update_seen: String,
    tab: usize,
    gpu: usize,
    vres: usize,
    vmodel: usize,
    /// 0 máy này, 1 Colab
    place: usize,
    /// đã đăng nhập Google Colab
    colab: bool,
}

impl Default for Prefs {
    fn default() -> Self {
        Prefs { out_dir: String::new(), to_source: true, model: 0, res: 4, custom: 3000, format: 0, update_seen: String::new(), tab: 0, gpu: 0, vres: 0, vmodel: 0, place: 0, colab: false }
    }
}

struct Item {
    path: PathBuf,
    size: Option<(u32, u32)>,
    bytes: u64,
    status: Status,
}

const TABS: [&str; 2] = ["Ảnh", "Video"];
const NOUN: [&str; 2] = ["ảnh", "video"];

#[derive(Default)]
struct Queue {
    items: Vec<Item>,
    /// lượt đang chạy là xem thử
    preview: bool,
    rx: Option<mpsc::Receiver<Msg>>,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct Login {
    rx: Option<mpsc::Receiver<colab::LoginMsg>>,
    stdin: Option<std::process::ChildStdin>,
    url: String,
    code: String,
    err: Option<String>,
}

struct Preview {
    /// gốc, đã nâng
    tex: [TextureHandle; 2],
    /// tâm vùng đang xem, theo UV
    at: Pos2,
    /// 0 toàn khung, 1 phóng 100%
    zoom: usize,
    /// ảnh ghép 2 khung đủ cỡ
    path: PathBuf,
}

/// Ảnh ghép của worker → 2 texture
fn load_pair(ctx: &Context, path: &Path) -> Option<Preview> {
    let img = image::open(path).ok()?.to_rgba8();
    let (w, h) = (img.width() / 2, img.height());
    let half = |x: u32, name: &str| {
        let part = image::imageops::crop_imm(&img, x, 0, w, h).to_image();
        ctx.load_texture(name, ColorImage::from_rgba_unmultiplied([w as usize, h as usize], part.as_raw()), TextureOptions::LINEAR)
    };
    Some(Preview { tex: [half(0, "before"), half(w, "after")], at: pos2(0.5, 0.5), zoom: 0, path: path.into() })
}

enum Shot {
    Ready(PathBuf, f64),
    Frame(ColorImage),
    Err(String),
}

/// Chọn khung xem thử
struct Scrub {
    path: PathBuf,
    open: bool,
    /// vị trí 0..1
    at: f32,
    want: mpsc::Sender<f32>,
    got: mpsc::Receiver<Shot>,
    ff: PathBuf,
    dur: f64,
    tex: Option<TextureHandle>,
    err: String,
}

impl Scrub {
    fn new(ctx: &Context, path: PathBuf) -> Self {
        let (want, asked) = mpsc::channel::<f32>();
        let (send, got) = mpsc::channel();
        want.send(0.5).ok();
        let (ctx, p) = (ctx.clone(), path.clone());
        std::thread::spawn(move || {
            let put = |s: Shot| {
                send.send(s).ok();
                ctx.request_repaint();
            };
            let ff = match colab::ffmpeg() {
                Ok(f) => f,
                Err(e) => return put(Shot::Err(e.to_string())),
            };
            let dur = colab::duration(&ff, &p);
            put(Shot::Ready(ff.clone(), dur));
            while let Ok(mut at) = asked.recv() {
                while let Ok(v) = asked.try_recv() {
                    at = v;
                }
                let img = colab::frame(&ff, &p, seek(at, dur), Some(960)).and_then(|b| Ok(image::load_from_memory(&b)?.to_rgba8()));
                put(match img {
                    Ok(i) => Shot::Frame(ColorImage::from_rgba_unmultiplied([i.width() as usize, i.height() as usize], i.as_raw())),
                    Err(e) => Shot::Err(e.to_string()),
                });
            }
        });
        Self { path, open: true, at: 0.5, want, got, ff: PathBuf::new(), dur: 0.0, tex: None, err: String::new() }
    }

    fn poll(&mut self, ctx: &Context) {
        while let Ok(s) = self.got.try_recv() {
            match s {
                Shot::Ready(ff, dur) => (self.ff, self.dur) = (ff, dur),
                Shot::Frame(i) => {
                    self.tex = Some(ctx.load_texture("scrub", i, TextureOptions::LINEAR));
                    self.err.clear();
                }
                Shot::Err(e) => self.err = e,
            }
        }
    }

    /// Khung gốc đủ cỡ ra file tạm
    fn still(&self) -> anyhow::Result<PathBuf> {
        let dst = std::env::temp_dir().join("kickscale-frame.png");
        std::fs::write(&dst, colab::frame(&self.ff, &self.path, seek(self.at, self.dur), None)?)?;
        Ok(dst)
    }
}

fn seek(at: f32, dur: f64) -> f64 {
    (at as f64 * dur).min(dur - 0.1).max(0.0)
}

fn clock(s: f64) -> String {
    format!("{:02}:{:02}", s as u64 / 60, s as u64 % 60)
}

struct App {
    prefs: Prefs,
    scrub: Option<Scrub>,
    preview: Option<Preview>,
    out_dir: String,
    to_source: bool,
    /// hàng đợi ảnh, video
    q: [Queue; 2],
    login: Option<Login>,
    settings: bool,
    upd: update::Updater,
    /// tab, file đã xong, lỗi của lượt vừa chạy
    result: Vec<(usize, Vec<PathBuf>, Vec<String>)>,
}

fn gb(b: u64) -> String {
    if b >= 1 << 30 { format!("{:.1} GB", b as f64 / (1u64 << 30) as f64) } else { format!("{} MB", b >> 20) }
}

/// Mở file bằng app mặc định
fn open(p: &Path) {
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(p).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(p).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(p).spawn();
}

/// Mở bằng app mặc định
fn view(p: &Path) {
    let app = if cfg!(windows) { "explorer" } else if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    let _ = std::process::Command::new(app).arg(p).spawn();
}

fn reveal(p: &Path) {
    #[cfg(windows)]
    let _ = std::process::Command::new("explorer").arg(if p.is_file() { format!("/select,{}", p.display()) } else { p.display().to_string() }).spawn();
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").args(if p.is_file() { vec!["-R".into(), p.to_path_buf()] } else { vec![p.to_path_buf()] }).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(if p.is_file() { p.parent().unwrap_or(p) } else { p }).spawn();
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Self {
        install(&cc.egui_ctx);
        let mut prefs: Prefs = cc.storage.and_then(|s| eframe::get_value(s, eframe::APP_KEY)).unwrap_or_default();
        prefs.model = prefs.model.min(MODELS.len() - 1);
        prefs.res = prefs.res.min(PRESETS.len());
        prefs.custom = prefs.custom.clamp(MIN_EDGE, MAX_EDGE);
        prefs.tab = prefs.tab.min(1);
        prefs.gpu = prefs.gpu.min(colab::GPUS.len() - 1);
        prefs.vres = prefs.vres.min(colab::SIZES.len() - 1);
        prefs.vmodel = prefs.vmodel.min(colab::MODELS.len() - 1);
        prefs.place = prefs.place.min(1);
        let mut app = App { scrub: None, preview: None, out_dir: prefs.out_dir.clone(), to_source: prefs.to_source, prefs, q: Default::default(), login: None, settings: std::env::var_os("KICKSCALE_SETTINGS").is_some(), upd: update::Updater::new(), result: vec![] };
        app.upd.check(&cc.egui_ctx, true);
        app.add(std::env::args().skip(1).map(PathBuf::from));
        app
    }

    fn res(&self) -> Res {
        PRESETS.get(self.prefs.res).map_or(Res::Edge(self.prefs.custom), |p| p.1)
    }

    fn local(&self) -> bool {
        self.prefs.place == 0
    }

    /// T4 không đủ sức cho 7B
    fn video_model(&self) -> usize {
        if self.local() || self.prefs.gpu > 0 { self.prefs.vmodel } else { 0 }
    }

    fn running(&self) -> bool {
        self.q[self.prefs.tab].rx.is_some()
    }

    /// Ảnh vào tab Ảnh, video vào tab Video; tab đang mở không nhận gì thì chuyển sang tab kia
    fn add(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        let paths: Vec<PathBuf> = paths.into_iter().collect();
        let found = [engine::collect(paths.clone(), &engine::EXTS), engine::collect(paths, &colab::EXTS)];
        let t = self.prefs.tab;
        if found[t].is_empty() && !found[1 - t].is_empty() {
            self.prefs.tab = 1 - t;
        }
        for (q, files) in self.q.iter_mut().zip(found) {
            for p in files {
                if !q.items.iter().any(|i| i.path == p) {
                    q.items.push(Item { size: image::image_dimensions(&p).ok(), bytes: std::fs::metadata(&p).map_or(0, |m| m.len()), path: p, status: Status::Wait });
                }
            }
        }
    }

    fn sign_in(&mut self, ctx: &Context) {
        let c = ctx.clone();
        self.login = Some(Login { rx: Some(colab::login(move || c.request_repaint())), ..Default::default() });
    }

    /// still: chỉ nâng 1 khung để xem thử
    fn start(&mut self, ctx: &Context, still: Option<PathBuf>) {
        let preview = still.is_some();
        if !preview && !self.to_source && self.out_dir.is_empty() {
            self.pick_out();
            if self.out_dir.is_empty() {
                return;
            }
        }
        let tab = self.prefs.tab;
        let res = self.res();
        let (local, model) = (self.local(), self.video_model());
        let q = &mut self.q[tab];
        let all_done = q.items.iter().all(|i| matches!(i.status, Status::Done(_)));
        let mut items: Vec<(usize, PathBuf)> = q.items.iter().enumerate().filter(|(_, i)| all_done || !matches!(i.status, Status::Done(_))).map(|(k, i)| (k, i.path.clone())).collect();
        if let Some(s) = still {
            items.truncate(1);
            if let Some(i) = items.first_mut() {
                i.1 = s;
            }
        }
        q.preview = preview;
        if items.is_empty() {
            return;
        }
        for (k, _) in &items {
            q.items[*k].status = Status::Wait;
        }
        let (tx, rx) = mpsc::channel();
        q.rx = Some(rx);
        q.cancel = Arc::default();
        let out = (!self.to_source).then(|| PathBuf::from(&self.out_dir));
        let ctx = ctx.clone();
        let wake = move || ctx.request_repaint();
        if tab == 0 {
            engine::spawn(engine::Job { items, model: self.prefs.model, res, format: self.prefs.format, out }, tx, q.cancel.clone(), wake);
        } else {
            colab::spawn(colab::Job { items, local, model, gpu: self.prefs.gpu, size: self.prefs.vres, out, preview }, tx, q.cancel.clone(), wake);
        }
    }

    fn poll(&mut self, ctx: &Context) {
        for (t, q) in self.q.iter_mut().enumerate() {
            let Some(rx) = &q.rx else { continue };
            let mut finished = false;
            while let Ok(m) = rx.try_recv() {
                match m {
                    Msg::Item(i, s) => q.items[i].status = s,
                    Msg::Finished => finished = true,
                }
            }
            if !finished {
                continue;
            }
            q.rx = None;
            if q.preview {
                for i in &mut q.items {
                    if let Status::Done(d) = &i.status
                        && d.extension().is_some_and(|e| e == "png")
                    {
                        self.preview = load_pair(ctx, d);
                        i.status = Status::Wait;
                    }
                }
            }
            let done: Vec<PathBuf> = q.items.iter().filter_map(|i| if let Status::Done(d) = &i.status { Some(d.clone()) } else { None }).collect();
            let errs: Vec<String> = q.items.iter().filter_map(|i| if let Status::Err(e) = &i.status { Some(e.clone()) } else { None }).filter(|e| e != engine::CANCELLED).collect();
            if errs.iter().any(|e| e == colab::NEED_LOGIN) {
                self.prefs.colab = false;
            }
            if !done.is_empty() || !errs.is_empty() {
                q.items.retain(|i| !matches!(i.status, Status::Done(_)));
                self.result.push((t, done, errs));
            }
        }
    }

    fn pick_out(&mut self) {
        if let Some(d) = rfd::FileDialog::new().pick_folder() {
            self.out_dir = d.display().to_string();
        }
    }

    fn header(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(if self.settings { "Cài đặt" } else { "KICK Scale" }).font(semibold(20.0)));
            if !self.settings {
                ui.add_space(12.0);
                ui.allocate_ui(vec2(180.0, 40.0), |ui| ui::pills(ui, &TABS, &mut self.prefs.tab));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui::icon_button(ui, if self.settings { icon::X } else { icon::GEAR_SIX }, 34.0).clicked() {
                    self.settings = !self.settings;
                }
            });
        });
        ui.add_space(12.0);
    }

    fn drop_zone(&mut self, ui: &mut Ui, h: f32) {
        let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click());
        let hot = resp.hovered() || ui.input(|i| !i.raw.hovered_files.is_empty());
        let p = ui.painter();
        p.rect(r, 12, if hot { pal().accent_bg } else { pal().surface }, Stroke::new(1.0, if hot { pal().accent } else { pal().outline }), StrokeKind::Inside);
        let big = h > 100.0;
        let video = self.prefs.tab == 1;
        let noun = NOUN[self.prefs.tab];
        let c = r.center();
        if big {
            p.text(c - vec2(0.0, 22.0), Align2::CENTER_CENTER, if video { icon::FILM_STRIP } else { icon::IMAGES }, regular(36.0), if hot { pal().accent_soft } else { pal().text_soft });
            p.text(c + vec2(0.0, 20.0), Align2::CENTER_CENTER, format!("Thả {noun} hoặc thư mục vào đây"), medium(15.0), pal().text);
            p.text(c + vec2(0.0, 42.0), Align2::CENTER_CENTER, "hoặc bấm để chọn", regular(13.0), pal().muted);
        } else {
            p.text(c, Align2::CENTER_CENTER, format!("{}  Thêm {noun}", icon::PLUS), medium(14.0), if hot { pal().accent_soft } else { pal().text_soft });
        }
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        let exts: &[&str] = if video { &colab::EXTS } else { &engine::EXTS };
        if resp.clicked()
            && let Some(f) = rfd::FileDialog::new().add_filter(TABS[self.prefs.tab], exts).pick_files()
        {
            self.add(f);
        }
    }

    fn list(&mut self, ui: &mut Ui) {
        let running = self.running();
        let mut remove = None;
        let res = self.res();
        let video = self.prefs.tab == 1;
        let vres = colab::SIZES[self.prefs.vres].0;
        let items = &self.q[self.prefs.tab].items;
        ScrollArea::vertical().max_height(ui.available_height() - 60.0).auto_shrink([false, true]).show(ui, |ui| {
            for (k, it) in items.iter().enumerate() {
                let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 52.0), Sense::click());
                let p = ui.painter();
                let done = if let Status::Done(d) = &it.status { Some(d.clone()) } else { None };
                p.rect_filled(r, 8, if resp.hovered() { pal().hover } else { pal().surface });
                if let Status::Download(f) | Status::Work(f) | Status::Step(_, f) = it.status {
                    p.rect_filled(Rect::from_min_size(r.min, vec2(r.width() * f.clamp(0.0, 1.0), r.height())), 8, pal().accent_bg);
                }
                let name = it.path.file_name().unwrap_or_default().to_string_lossy();
                let f = medium(14.0);
                p.text(pos2(r.left() + 14.0, r.top() + 17.0), Align2::LEFT_CENTER, fit(p, &name, &f, r.width() - 200.0), f, pal().text);
                let dims = it.size.map(|(w, h)| {
                    let (tw, th) = engine::target(w, h, res);
                    format!("{w}×{h} → {tw}×{th}")
                });
                let dims = if video { Some(format!("{} → {vres}", gb(it.bytes))) } else { dims };
                p.text(pos2(r.left() + 14.0, r.top() + 36.0), Align2::LEFT_CENTER, dims.unwrap_or_default(), regular(13.0), pal().muted);
                let (txt, col) = match &it.status {
                    Status::Wait => ("Chờ".to_string(), pal().muted),
                    Status::Download(f) => (format!("Tải model {:.0}%", f * 100.0), pal().accent_soft),
                    Status::Work(f) => (format!("{:.0}%", f * 100.0), pal().accent_soft),
                    Status::Step(s, f) if *f > 0.0 => (format!("{s} · {:.0}%", f * 100.0), pal().accent_soft),
                    Status::Step(s, _) => (format!("{s}…"), pal().accent_soft),
                    Status::Done(_) => (format!("{}  Xong", icon::CHECK_CIRCLE), pal().ok),
                    Status::Err(_) => (format!("{}  Lỗi", icon::WARNING_CIRCLE), pal().danger),
                };
                let right = if running { r.right() - 14.0 } else { r.right() - 46.0 };
                p.text(pos2(right, r.center().y), Align2::RIGHT_CENTER, txt, medium(13.5), col);
                if !running {
                    let xr = Rect::from_center_size(pos2(r.right() - 24.0, r.center().y), vec2(30.0, 30.0));
                    let x = ui.interact(xr, ui.scope_id().with(("rm", k)), Sense::click());
                    if x.hovered() {
                        p.rect_filled(xr, 6, pal().field);
                    }
                    p.text(xr.center(), Align2::CENTER_CENTER, icon::X, regular(15.0), if x.hovered() { pal().text } else { pal().muted });
                    if x.clicked() {
                        remove = Some(k);
                    }
                }
                if let Status::Err(e) = &it.status {
                    resp.clone().on_hover_text(e);
                }
                if let Some(d) = done {
                    resp.clone().on_hover_text("Bấm để mở thư mục");
                    if resp.clicked() {
                        reveal(&d);
                    }
                    if resp.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                    }
                }
                ui.add_space(6.0);
            }
        });
        if let Some(k) = remove {
            self.q[self.prefs.tab].items.remove(k);
        }
        ui.add_space(4.0);
        self.drop_zone(ui, 44.0);
    }

    fn video_options(&mut self, ui: &mut Ui) {
        let w = (ui.available_width() - ui.spacing().item_spacing.x) / 2.0;
        let half = |ui: &mut Ui, f: &mut dyn FnMut(&mut Ui)| {
            ui.allocate_ui(vec2(w, 80.0), |ui| ui.vertical(|ui| f(ui)));
        };
        ui.horizontal(|ui| {
            half(ui, &mut |ui| {
                ui::label(ui, "Chạy trên");
                ui::pills(ui, &["Máy này", "Google Colab"], &mut self.prefs.place);
            });
            half(ui, &mut |ui| {
                ui::label(ui, "Model");
                let local = self.local();
                let n = if local || self.prefs.gpu > 0 { colab::MODELS.len() } else { 1 };
                let names: Vec<String> = colab::MODELS[..n].iter().enumerate().map(|(i, m)| if !local || colab::ready(i) { m.0.to_string() } else { format!("{}  ·  tải {}", m.0, gb(if colab::onnx(local, i) { engine::VIDEO.missing() } else { m.3 })) }).collect();
                if let Some(i) = ui::select(ui, Id::unique("vmodel"), &names, Some(self.video_model()), "Chọn model") {
                    self.prefs.vmodel = i;
                }
            });
        });
        ui.horizontal(|ui| {
            if !self.local() {
                half(ui, &mut |ui| {
                    ui::label(ui, "Máy Colab");
                    let names: Vec<String> = colab::GPUS.iter().map(|g| g.0.to_string()).collect();
                    if let Some(i) = ui::select(ui, Id::unique("gpu"), &names, Some(self.prefs.gpu), "Chọn máy") {
                        self.prefs.gpu = i;
                    }
                });
            }
            half(ui, &mut |ui| {
                ui::label(ui, "Độ phân giải");
                ui::pills(ui, &colab::SIZES.map(|s| s.0), &mut self.prefs.vres);
            });
        });
    }

    fn image_options(&mut self, ui: &mut Ui) {
        ui::label(ui, "Chất lượng");
        let names: Vec<String> = MODELS.iter().map(|m| if m.ready() { m.name.to_string() } else { format!("{}  ·  chưa tải, {}", m.name, gb(m.size())) }).collect();
        if let Some(i) = ui::select(ui, Id::unique("model"), &names, Some(self.prefs.model), "Chọn chất lượng") {
            self.prefs.model = i;
        }
        let w = ui.available_width();
        ui.horizontal(|ui| {
            ui.allocate_ui(vec2(w * 0.6, 80.0), |ui| {
                ui.vertical(|ui| {
                    ui::label(ui, "Độ phân giải");
                    let names: Vec<String> = PRESETS.iter().map(|p| p.0.to_string()).chain(["Tuỳ chỉnh".to_string()]).collect();
                    let custom = self.prefs.res == PRESETS.len();
                    let cw = ui.available_width();
                    ui.horizontal(|ui| {
                        ui.allocate_ui(vec2(if custom { cw * 0.52 } else { cw }, 40.0), |ui| {
                            if let Some(i) = ui::select(ui, Id::unique("res"), &names, Some(self.prefs.res), "Chọn") {
                                self.prefs.res = i;
                            }
                        });
                        if custom {
                            ui::number(ui, Id::unique("custom"), &mut self.prefs.custom, MIN_EDGE, MAX_EDGE, "px");
                        }
                    });
                })
            });
            ui.allocate_ui(vec2(ui.available_width(), 80.0), |ui| {
                ui.vertical(|ui| {
                    ui::label(ui, "Định dạng");
                    ui::pills(ui, &["PNG", "JPG"], &mut self.prefs.format);
                })
            });
        });
    }

    fn controls(&mut self, ui: &mut Ui) {
        let tab = self.prefs.tab;
        if tab == 0 { self.image_options(ui) } else { self.video_options(ui) }
        ui::label(ui, "Thư mục xuất");
        if ui::path_row(ui, &self.out_dir, "Chưa chọn thư mục", !self.to_source) {
            self.pick_out();
        }
        ui.add_space(6.0);
        ui::check(ui, &mut self.to_source, "Xuất ra thư mục nguồn");
        ui.add_space(14.0);
        ui.horizontal(|ui| {
            let running = self.running();
            let items = &self.q[tab].items;
            let empty = items.is_empty();
            let done = items.iter().filter(|i| matches!(i.status, Status::Done(_))).count();
            if !empty {
                ui.label(RichText::new(format!("{done}/{} {}", items.len(), NOUN[tab])).font(regular(13.5)).color(pal().text_soft));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if running {
                    if ui::button_w(ui, "Dừng", Kind::Danger, 140.0).clicked() {
                        self.q[tab].cancel.store(true, Relaxed);
                    }
                } else if tab == 1 && !self.local() && !self.prefs.colab {
                    if ui::button_w(ui, "Đăng nhập Google", Kind::Primary, 140.0).clicked() {
                        self.sign_in(ui.ctx());
                    }
                } else if !empty {
                    if ui::button_w(ui, "Bắt đầu", Kind::Primary, 140.0).clicked() {
                        self.start(ui.ctx(), None);
                    }
                    if tab == 1 && ui::button(ui, "Xem thử", Kind::Ghost).clicked() {
                        let items = &self.q[1].items;
                        let pick = items.iter().find(|i| !matches!(i.status, Status::Done(_))).or(items.first());
                        self.scrub = pick.map(|i| Scrub::new(ui.ctx(), i.path.clone()));
                    }
                    if ui::button(ui, "Xoá danh sách", Kind::Ghost).clicked() {
                        self.q[tab].items.clear();
                    }
                }
            });
        });
    }

    fn download_modal(&mut self, ctx: &Context) {
        let loading = self.q.iter().enumerate().filter(|(_, q)| q.rx.is_some()).find_map(|(t, q)| {
            q.items.iter().find_map(|i| match &i.status {
                Status::Download(f) => Some((t, *f, false)),
                Status::Step(s, f) if s.starts_with("Tải ") => Some((t, *f, s == "Tải VAE")),
                _ => None,
            })
        });
        let Some((t, f, vae)) = loading else { return };
        // (tên, dung lượng, % nếu đang tải, đã xong)
        let mut files = vec![];
        if t == 0 {
            let m = &MODELS[self.prefs.model];
            files.push((m.name, m.size(), Some(f), false));
        } else {
            let m = colab::MODELS[self.video_model()];
            let onnx = colab::onnx(self.local(), self.video_model());
            files.push((m.0, if onnx { engine::VIDEO.size() } else { m.3 }, (!vae).then_some(f), vae));
            if vae || !(onnx || self.local() && colab::vae_ready()) {
                files.push(("VAE", colab::VAE.1, vae.then_some(f), false));
            }
        }
        let place = if t == 1 && !self.local() { "Tải trên máy Colab" } else { "Chỉ tải lần đầu" };
        let frame = Frame::new().fill(pal().surface).stroke(Stroke::new(1.0, pal().outline)).corner_radius(12).inner_margin(Margin::same(24));
        Modal::new(Id::unique("download")).backdrop_color(Color32::from_black_alpha(150)).frame(frame).show(ctx, |ui| {
            ui.set_width(380.0);
            let title = if files.len() > 1 { format!("Đang tải {} file", files.len()) } else { "Đang tải model".into() };
            ui.label(RichText::new(title).font(semibold(20.0)).color(pal().text));
            ui.add_space(6.0);
            ui.label(RichText::new(place).font(regular(14.0)).color(pal().muted));
            for &(name, size, at, done) in &files {
                ui.add_space(16.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{name} · {}", gb(size))).font(medium(14.0)).color(pal().text));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (text, color) = match at {
                            Some(f) if f < 1.0 => (format!("{:.0}%", (f * 100.0).floor()), pal().text),
                            Some(_) => ("Đang kiểm tra file…".into(), pal().text),
                            None if done => (format!("{}  Xong", icon::CHECK_CIRCLE), pal().ok),
                            None => ("Chờ".into(), pal().muted),
                        };
                        ui.label(RichText::new(text).font(medium(14.0)).color(color));
                    });
                });
                ui.add_space(4.0);
                let (r, _) = ui.allocate_exact_size(vec2(380.0, 8.0), Sense::hover());
                let part = if done { 1.0 } else { at.unwrap_or(0.0).clamp(0.0, 1.0) };
                ui.painter().rect_filled(r, 4, pal().field);
                ui.painter().rect_filled(Rect::from_min_size(r.min, vec2(r.width() * part, r.height())), 4, if done { pal().ok } else { pal().accent });
            }
            ui.add_space(16.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui::button(ui, "Huỷ", Kind::Ghost).clicked() {
                    self.q[t].cancel.store(true, Relaxed);
                }
            });
        });
    }

    fn result_modal(&mut self, ctx: &Context) {
        let Some((t, done, errs)) = self.result.last() else { return };
        let noun = NOUN[*t];
        let mut close = false;
        let frame = Frame::new().fill(pal().surface).stroke(Stroke::new(1.0, pal().outline)).corner_radius(12).inner_margin(Margin::same(24));
        let r = Modal::new(Id::unique("result")).backdrop_color(Color32::from_black_alpha(150)).frame(frame).show(ctx, |ui| {
            ui.set_width(380.0);
            let title = match done.len() {
                0 => "Không phóng to được".to_string(),
                1 => "Xong".to_string(),
                n => format!("Xong {n} {noun}"),
            };
            ui.horizontal(|ui| {
                ui.label(RichText::new(title).font(semibold(20.0)).color(pal().text));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui::icon_button(ui, icon::X, 30.0).clicked() {
                        close = true;
                    }
                });
            });
            if let [f] = done.as_slice() {
                ui.add(Label::new(RichText::new(f.file_name().unwrap_or_default().to_string_lossy()).font(regular(14.0)).color(pal().muted)).truncate());
            }
            if let Some(e) = errs.first() {
                ui.add_space(6.0);
                ui.add(Label::new(RichText::new(format!("{} {noun} lỗi: {e}", errs.len())).font(regular(13.5)).color(pal().danger)).wrap());
            }
            if let Some(f) = done.first() {
                ui.add_space(20.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let one = done.len() == 1;
                    if one && ui::button_w(ui, "Mở file", Kind::Primary, 120.0).clicked() {
                        open(f);
                        close = true;
                    }
                    if ui::button(ui, "Mở thư mục", if one { Kind::Ghost } else { Kind::Primary }).clicked() {
                        reveal(f);
                        close = true;
                    }
                });
            }
        });
        if close || r.should_close() {
            self.result.pop();
        }
    }

    fn scrub_modal(&mut self, ctx: &Context) {
        let Some(s) = &mut self.scrub else { return };
        if !s.open {
            return;
        }
        s.poll(ctx);
        let (mut close, mut run) = (false, false);
        let frame = Frame::new().fill(pal().surface).stroke(Stroke::new(1.0, pal().outline)).corner_radius(12).inner_margin(Margin::same(20));
        let r = Modal::new(Id::unique("scrub")).backdrop_color(Color32::from_black_alpha(150)).frame(frame).show(ctx, |ui| {
            ui.set_width(480.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Chọn đoạn xem thử").font(semibold(20.0)).color(pal().text));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| close = ui::icon_button(ui, icon::X, 30.0).clicked());
            });
            ui.add_space(10.0);
            let (rect, _) = ui.allocate_exact_size(vec2(480.0, 320.0), Sense::hover());
            ui.painter().rect_filled(rect, 8, Color32::BLACK);
            if let Some(t) = &s.tex {
                let size = t.size_vec2();
                let fit = Rect::from_center_size(rect.center(), size * (rect.width() / size.x).min(rect.height() / size.y));
                ui.painter().image(t.id(), fit, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
            }
            if s.tex.is_none() || !s.err.is_empty() {
                let text = if s.err.is_empty() { "Đang chuẩn bị…" } else { &s.err };
                ui.painter().text(rect.center(), Align2::CENTER_CENTER, text, medium(14.0), Color32::WHITE);
            }
            ui.add_space(10.0);
            if ui::slider(ui, &mut s.at) {
                s.want.send(s.at).ok();
            }
            ui.label(RichText::new(format!("{} / {}", clock(seek(s.at, s.dur)), clock(s.dur))).font(regular(13.0)).color(pal().muted));
            ui.add_space(10.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                run = ui::button_w(ui, "Nâng thử khung này", Kind::Primary, 180.0).clicked() && s.tex.is_some();
                close |= ui::button(ui, "Đóng", Kind::Ghost).clicked();
            });
        });
        if run {
            match s.still() {
                Ok(f) => {
                    s.open = false;
                    self.prefs.tab = 1;
                    self.start(ctx, Some(f));
                }
                Err(e) => s.err = e.to_string(),
            }
        } else if close || r.should_close() {
            self.scrub = None;
            colab::release();
        }
    }

    fn preview_modal(&mut self, ctx: &Context) {
        let Some(v) = &mut self.preview else { return };
        let (mut close, mut run, mut other) = (false, false, false);
        let frame = Frame::new().fill(pal().surface).stroke(Stroke::new(1.0, pal().outline)).corner_radius(12).inner_margin(Margin::same(20));
        let r = Modal::new(Id::unique("preview")).backdrop_color(Color32::from_black_alpha(150)).frame(frame).show(ctx, |ui| {
            let screen = ui.ctx().content_rect().size();
            let (w, h) = ((screen.x - 80.0).min(1200.0), screen.y - 200.0);
            ui.set_width(w);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Xem thử").font(semibold(20.0)).color(pal().text));
                ui.add_space(12.0);
                ui.allocate_ui(vec2(200.0, 40.0), |ui| ui::pills(ui, &["Toàn khung", "100%"], &mut v.zoom));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| close = ui::icon_button(ui, icon::X, 30.0).clicked());
            });
            ui.add_space(10.0);
            let full = v.tex[1].size_vec2();
            let box_size = if v.zoom == 0 { full * (w / full.x).min(h / full.y) } else { vec2(w, h) };
            let (rect, resp) = ui.vertical_centered(|ui| ui.allocate_exact_size(box_size, Sense::drag())).inner;
            // 100% = điểm ảnh 1:1
            let ppp = if v.zoom == 0 { full.x / rect.width() } else { ui.ctx().pixels_per_point() };
            let size = vec2((rect.width() * ppp / full.x).min(1.0), (rect.height() * ppp / full.y).min(1.0));
            v.at -= resp.drag_delta() * ppp / full;
            v.at = v.at.clamp((size / 2.0).to_pos2(), (vec2(1.0, 1.0) - size / 2.0).to_pos2());
            let uv = Rect::from_center_size(v.at, size);
            let x = resp.hover_pos().map_or(rect.center().x, |p| p.x);
            let (mut a, mut b) = (rect, rect);
            (a.max.x, b.min.x) = (x, x);
            for (tex, clip) in v.tex.iter().zip([a, b]) {
                ui.painter().with_clip_rect(clip).image(tex.id(), rect, uv, Color32::WHITE);
            }
            ui.painter().vline(x, rect.y_range(), Stroke::new(2.0, pal().accent));
            for (text, at, align) in [("Gốc", rect.left_top() + vec2(8.0, 8.0), Align2::LEFT_TOP), ("Đã nâng", rect.right_top() + vec2(-8.0, 8.0), Align2::RIGHT_TOP)] {
                let g = ui.painter().layout_no_wrap(text.into(), medium(13.0), Color32::WHITE);
                let box_ = align.anchor_size(at, g.size() + vec2(12.0, 6.0));
                ui.painter().rect_filled(box_, 6, Color32::from_black_alpha(160));
                ui.painter().galley(box_.min + vec2(6.0, 3.0), g, Color32::WHITE);
            }
            ui.add_space(14.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                run = ui::button_w(ui, "Chạy cả video", Kind::Primary, 140.0).clicked();
                other = ui::button(ui, "Khung khác", Kind::Ghost).clicked();
                if ui::button(ui, "Mở ảnh", Kind::Ghost).clicked() {
                    view(&v.path);
                }
                close |= ui::button(ui, "Đóng", Kind::Ghost).clicked();
            });
        });
        if run {
            (self.preview, self.scrub) = (None, None);
            self.prefs.tab = 1;
            self.start(ctx, None);
        } else if other {
            self.preview = None;
            if let Some(s) = &mut self.scrub {
                s.open = true;
            }
        } else if close || r.should_close() {
            (self.preview, self.scrub) = (None, None);
            colab::release();
        }
    }

    fn login_modal(&mut self, ctx: &Context) {
        let Some(l) = &mut self.login else { return };
        while let Some(m) = l.rx.as_ref().and_then(|r| r.try_recv().ok()) {
            match m {
                colab::LoginMsg::Url(u, i) => {
                    ctx.open_url(OpenUrl::new_tab(&u));
                    (l.url, l.stdin) = (u, Some(i));
                }
                colab::LoginMsg::Done => {
                    self.prefs.colab = true;
                    self.login = None;
                    return;
                }
                colab::LoginMsg::Fail(e) => (l.err, l.rx) = (Some(e), None),
            }
        }
        let (mut close, mut retry, mut send) = (false, false, false);
        let frame = Frame::new().fill(pal().surface).stroke(Stroke::new(1.0, pal().outline)).corner_radius(12).inner_margin(Margin::same(24));
        let r = Modal::new(Id::unique("login")).backdrop_color(Color32::from_black_alpha(150)).frame(frame).show(ctx, |ui| {
            ui.set_width(400.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Đăng nhập Google").font(semibold(20.0)).color(pal().text));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| close = ui::icon_button(ui, icon::X, 30.0).clicked());
            });
            ui.add_space(12.0);
            if let Some(e) = &l.err {
                ui.add(Label::new(RichText::new(e).font(regular(13.5)).color(pal().danger)).wrap());
                ui.add_space(20.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| retry = ui::button_w(ui, "Thử lại", Kind::Primary, 120.0).clicked());
                return;
            }
            if l.stdin.is_none() {
                let t = if l.url.is_empty() { "Đang chuẩn bị…" } else { "Đang nối Colab…" };
                ui.label(RichText::new(t).font(regular(14.0)).color(pal().muted));
                return;
            }
            send = ui::text(ui, &mut l.code, "Dán mã Google đưa vào đây");
            ui.add_space(20.0);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                send |= ui::button_w(ui, "Xác nhận", Kind::Primary, 120.0).clicked();
                if ui::button(ui, "Mở lại trang Google", Kind::Ghost).clicked() {
                    ctx.open_url(OpenUrl::new_tab(&l.url));
                }
            });
        });
        if send && !l.code.trim().is_empty()
            && let Some(mut i) = l.stdin.take()
        {
            use std::io::Write;
            writeln!(i, "{}", l.code.trim()).ok();
        }
        if retry {
            self.sign_in(ctx);
        } else if close || r.should_close() {
            self.login = None;
        }
    }

    fn settings_page(&mut self, ui: &mut Ui) {
        ui::label(ui, "Thư mục xuất mặc định");
        if ui::path_row(ui, &self.prefs.out_dir, "Chưa chọn thư mục", true)
            && let Some(d) = rfd::FileDialog::new().pick_folder()
        {
            self.prefs.out_dir = d.display().to_string();
            self.out_dir = self.prefs.out_dir.clone();
        }
        ui.add_space(6.0);
        if ui::check(ui, &mut self.prefs.to_source, "Mặc định xuất ra thư mục nguồn").clicked() {
            self.to_source = self.prefs.to_source;
        }
        ui::label(ui, "Model");
        for m in MODELS {
            ui.horizontal(|ui| {
                ui.label(RichText::new(m.name).font(medium(14.0)));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let (t, c) = if m.ready() { ("Đã tải", pal().ok) } else { ("Chưa tải", pal().muted) };
                    ui.label(RichText::new(format!("{}  ·  {t}", gb(m.size()))).font(regular(13.5)).color(c));
                });
            });
            ui.add_space(4.0);
        }
        ui.add_space(8.0);
        if ui::button(ui, &format!("{}  Mở thư mục model", icon::FOLDER_OPEN), Kind::Ghost).clicked() {
            let d = engine::models_dir();
            std::fs::create_dir_all(&d).ok();
            reveal(&d);
        }
        ui::label(ui, "Google Colab");
        ui.horizontal(|ui| {
            let (t, c) = if self.prefs.colab { ("Đã đăng nhập", pal().ok) } else { ("Chưa đăng nhập", pal().muted) };
            ui.label(RichText::new(t).font(regular(13.5)).color(c));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !self.prefs.colab {
                    if ui::button(ui, "Đăng nhập Google", Kind::Ghost).clicked() {
                        self.sign_in(ui.ctx());
                    }
                } else if self.q[1].rx.is_none() && ui::button(ui, "Đăng xuất", Kind::Ghost).clicked() {
                    colab::logout();
                    self.prefs.colab = false;
                }
            });
        });
        ui::label(ui, "MCP cho Claude, Cursor…");
        let exe = std::env::current_exe().unwrap_or_default().display().to_string();
        let cfg = serde_json::to_string_pretty(&serde_json::json!({ "mcpServers": { "kickscale": { "command": exe, "args": ["--mcp"] } } })).unwrap_or_default();
        Frame::new().fill(pal().field).stroke(Stroke::new(1.0, pal().field_border)).corner_radius(8).inner_margin(Margin::same(12)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(&cfg).font(FontId::monospace(13.0)).color(pal().text_soft));
        });
        ui.add_space(8.0);
        if ui::button(ui, &format!("{}  Sao chép cấu hình", icon::COPY), Kind::Ghost).clicked() {
            ui.ctx().copy_text(cfg);
        }
        ui.add_space(20.0);
        self.upd.row(ui);
        ui.add_space(4.0);
        ui.label(RichText::new("Model UltraSharpV2 © Kim2091").font(regular(13.0)).color(pal().muted));
    }
}

impl eframe::App for App {
    fn ui(&mut self, root: &mut Ui, _: &mut eframe::Frame) {
        let ctx = root.ctx().clone();
        self.poll(&ctx);
        self.upd.poll(&self.prefs.update_seen);
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if !dropped.is_empty() {
            self.settings = false;
            self.add(dropped);
        }
        Frame::new().fill(pal().app_bg).inner_margin(Margin::same(20)).show(root, |ui| {
            ui.set_min_size(ui.available_size());
            self.header(ui);
            if self.settings {
                ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.settings_page(ui));
                return;
            }
            let controls_h = 330.0;
            let mut top = ui.new_child(UiBuilder::new().max_rect(Rect::from_min_size(ui.cursor().min, vec2(ui.available_width(), ui.available_height() - controls_h))));
            if self.q[self.prefs.tab].items.is_empty() {
                let h = top.available_height();
                self.drop_zone(&mut top, h);
            } else {
                self.list(&mut top);
            }
            let mut bottom = ui.new_child(UiBuilder::new().max_rect(Rect::from_min_max(pos2(ui.min_rect().left(), ui.max_rect().bottom() - controls_h), ui.max_rect().right_bottom())));
            self.controls(&mut bottom);
        });
        self.result_modal(&ctx);
        self.scrub_modal(&ctx);
        self.preview_modal(&ctx);
        self.download_modal(&ctx);
        self.login_modal(&ctx);
        self.upd.modal(&ctx, &mut self.prefs.update_seen);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.prefs);
    }

    fn on_exit(&mut self) {
        colab::close_detached();
    }
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|a| a == "--mcp") {
        mcp::serve();
        return Ok(());
    }
    let vp = ViewportBuilder::default().with_title("KICK Scale").with_icon(eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap_or_default()).with_inner_size([620.0, 760.0]).with_min_inner_size([520.0, 640.0]).with_drag_and_drop(true);
    eframe::run_native("kickscale", eframe::NativeOptions { viewport: vp, ..Default::default() }, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
