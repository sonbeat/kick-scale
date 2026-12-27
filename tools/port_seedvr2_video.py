# SeedVR2-3B ONNX nhiều khung: sửa đồ thị DiT ảnh (giữ nguyên dit.onnx.data), export VAE 3D. Chạy trên Colab T4.
# python port_seedvr2_video.py get | dit | vae | check-vae | check-dit
import os, subprocess, sys
import numpy as np

ROOT = os.environ.get("KS_PORT", "/content/port")
NUMZ = os.path.join(ROOT, "numz")
OUT = os.path.join(ROOT, "out")
IMG = os.path.join(ROOT, "img")
CK = os.path.join(ROOT, "ckpt")
COMMIT = "f7362118d67db1045f4374428a0f5c814c7d0b7a"
TXT, HD = 58, 128
SCALE = 0.9152
DIT_IN = ["vid", "idx0", "mask0", "inv0", "cos0", "sin0", "idx1", "mask1", "inv1", "cos1", "sin1"]


def get():
    from huggingface_hub import hf_hub_download
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime-gpu", "einops", "omegaconf", "diffusers", "rotary_embedding_torch"])
    for f in ("dit.onnx", "dit.onnx.data"):
        hf_hub_download("kickvn/SeedVR2-3B-ONNX", f, local_dir=IMG)
    for f in ("seedvr2_ema_3b.pth", "ema_vae.pth", "pos_emb.pt"):
        hf_hub_download("ByteDance-Seed/SeedVR2-3B", f, local_dir=CK)  # gốc, numz lệch 1%
    if not os.path.isdir(NUMZ):
        os.makedirs(ROOT, exist_ok=True)
        z = os.path.join(ROOT, "numz.tar.gz")
        subprocess.check_call(["wget", "-qO", z, f"https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/archive/{COMMIT}.tar.gz"])
        os.makedirs(NUMZ)
        subprocess.check_call(["tar", "-xzf", z, "-C", NUMZ, "--strip-components", "1"])


def dit():
    """Coi chiều batch của vid là số khung"""
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(os.path.join(IMG, "dit.onnx"), load_external_data=False)
    g = m.graph
    by = {o: n for n in g.node for o in n.output}
    D = 2560

    def const(name, v):
        g.initializer.append(numpy_helper.from_array(np.array(v, np.int64), name))
        return name

    head = [helper.make_node("Transpose", ["/patch/Conv_output_0"], ["ks_thwd"], perm=[0, 2, 3, 1]),
            helper.make_node("Reshape", ["ks_thwd", const("ks_nd", [-1, D])], ["/Transpose_1_output_0"])]
    dead = {by[o].output[0] for o in ("/Shape_2_output_0", "/Slice_output_0", "/Concat_output_0", "/Reshape_output_0", "/Gather_2_output_0", "/Transpose_1_output_0")}
    by["/Concat_1_output_0"].input.insert(0, const("ks_t", [-1]))
    by["/Concat_2_output_0"].input[0] = const("ks_t2", [-1])
    perm = next(a for a in by["/Transpose_2_output_0"].attribute if a.name == "perm")
    assert list(perm.ints) == [0, 2, 1, 3, 4], perm.ints
    del perm.ints[:]
    perm.ints.extend([0, 1, 3, 2, 4, 5])
    nodes = []
    for n in g.node:
        if n.output[0] == "/Reshape_output_0":
            nodes += head
        if n.output[0] not in dead:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    del g.value_info[:]
    g.input[0].type.tensor_type.shape.dim[0].dim_param = "T"
    for i, name in enumerate(("T", "H", "W")):
        g.output[0].type.tensor_type.shape.dim[i].dim_param = name
    os.makedirs(OUT, exist_ok=True)
    onnx.save(m, os.path.join(OUT, "dit_video.onnx"))
    print("dit_video.onnx", os.path.getsize(os.path.join(OUT, "dit_video.onnx")))


def numz():
    sys.path.insert(0, NUMZ)
    os.chdir(NUMZ)
    from omegaconf import OmegaConf
    from src.common.config import create_object, load_config
    return load_config(os.path.join(NUMZ, "configs_3b", "main.yaml")), create_object, OmegaConf


def build_vae():
    import torch
    cfg, create_object, OmegaConf = numz()
    model = OmegaConf.merge(cfg.vae.model, OmegaConf.load(os.path.join(NUMZ, "src/models/video_vae_v3/s8_c16_t4_inflation_sd3.yaml")))
    vae = create_object(model)
    vae.load_state_dict(torch.load(os.path.join(CK, "ema_vae.pth"), map_location="cpu", weights_only=True))
    vae.set_memory_limit(float("inf"), float("inf"))
    return vae.float().eval().requires_grad_(False)


def clip(t, h, w):
    """Hình thử có chuyển động"""
    import torch
    y, x = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    f = [torch.stack([torch.sin(40 * (x + i * 0.01)), torch.cos(30 * (y - i * 0.01)), ((x - 0.5 - i * 0.02) ** 2 + (y - 0.5) ** 2 < 0.05).float() * 2 - 1]) for i in range(t)]
    return torch.stack(f, 1)[None].clamp(-1, 1)


def wrappers(vae):
    import torch.nn as nn
    from src.models.video_vae_v3.modules.types import MemoryState

    class Enc(nn.Module):
        def forward(self, x):
            return vae._encode(x, memory_state=MemoryState.DISABLED)

    class Dec(nn.Module):
        def forward(self, z):
            return vae._decode(z, memory_state=MemoryState.DISABLED)

    return Enc(), Dec()


def vae():
    import torch
    v = build_vae()
    enc, dec = wrappers(v)
    os.makedirs(OUT, exist_ok=True)
    x = clip(5, 128, 160)
    with torch.no_grad():
        h = enc(x)
        for model, arg, name, i, o in ((enc, x, "vae_enc_video", "x", "moments"), (dec, h[:, :16], "vae_dec_video", "z", "y")):
            torch.onnx.export(model, (arg,), os.path.join(OUT, name + ".onnx"), input_names=[i], output_names=[o],
                              dynamic_axes={i: {2: "t", 3: "h", 4: "w"}, o: {2: "T", 3: "H", 4: "W"}}, opset_version=17, do_constant_folding=True, dynamo=False)
            print(name, os.path.getsize(os.path.join(OUT, name + ".onnx")))


def session(path):
    import onnxruntime as rt
    if hasattr(rt, "preload_dlls"):
        rt.preload_dlls()
    s = rt.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert s.get_providers()[0] == "CUDAExecutionProvider", s.get_providers()
    return s


def psnr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(10 * np.log10(4 / max(((a.clip(-1, 1) - b.clip(-1, 1)) ** 2).mean(), 1e-20)))


def check_vae():
    import torch
    v = build_vae().cuda()
    enc, dec = wrappers(v)
    for t, h, w in ((1, 256, 256), (5, 256, 384), (9, 384, 256)):
        x = clip(t, h, w)
        with torch.no_grad():
            m = enc(x.cuda())
            y = dec(m[:, :16]).cpu().numpy()
        m = m.cpu().numpy()
        torch.cuda.empty_cache()
        m2 = session(os.path.join(OUT, "vae_enc_video.onnx")).run(None, {"x": x.numpy()})[0]
        y2 = session(os.path.join(OUT, "vae_dec_video.onnx")).run(None, {"z": m[:, :16]})[0]
        print("vae", (t, h, w), "latent", m2.shape, "out", y2.shape, "enc_err", float(np.abs(m2 - m).max()), "dec_psnr", round(psnr(y2, y), 1), flush=True)
        assert y2.shape == y.shape


def win_inputs(t, h, w):
    """Như window_inputs trong engine.rs, dựng từ hàm cửa sổ gốc"""
    from src.models.dit_3b.window import make_720Pwindows_bysize, make_shifted_720Pwindows_bysize
    f, out = 1.0 / 10000 ** (np.arange(0, 42, 2) / 42), []
    for fn in (make_720Pwindows_bysize, make_shifted_720Pwindows_bysize):
        wins = fn((t, h, w), (4, 3, 3))
        S = max((a.stop - a.start) * (b.stop - b.start) * (c.stop - c.start) for a, b, c in wins)
        nw = len(wins)
        idx, mask, inv = np.zeros((nw, S)), np.zeros((nw, S + TXT)), np.zeros(t * h * w)
        cos, sin = np.ones((nw, S, 63)), np.zeros((nw, S, 63))
        for k, (st, sh, sw) in enumerate(wins):
            tt, hh, ww = np.meshgrid(np.arange(st.start, st.stop), np.arange(sh.start, sh.stop), np.arange(sw.start, sw.stop), indexing="ij")
            tok = (tt * h * w + hh * w + ww).ravel()
            n = tok.size
            idx[k, :n], mask[k, :n], mask[k, S:] = tok, 1, 1
            inv[tok] = k * S + np.arange(n)
            pos = np.stack([(tt - st.start + TXT).ravel(), (hh - sh.start).ravel(), (ww - sw.start).ravel()], 1)
            ang = (pos[:, :, None] * f).reshape(n, 63)
            cos[k, :n], sin[k, :n] = np.cos(ang), np.sin(ang)
        out += [a.astype(np.float32) for a in (idx, mask, inv, cos, sin)]
    return out


def check_dit():
    import torch, gc, shutil
    cfg, create_object, _ = numz()
    txt = torch.load(os.path.join(CK, "pos_emb.pt"), map_location="cpu", weights_only=True).float()
    rng = np.random.default_rng(0)
    cases = [(1, 32, 48), (3, 48, 32), (5, 32, 48)]
    enc = session(os.path.join(OUT, "vae_enc_video.onnx"))
    vids = []
    for t, h, w in cases:
        lat = enc.run(None, {"x": clip(4 * t - 3, 8 * h, 8 * w).numpy()})[0][0, :16].transpose(1, 2, 3, 0) * SCALE
        vids.append(np.concatenate([rng.standard_normal(lat.shape), lat, np.ones((t, h, w, 1))], -1).astype(np.float32))
    del enc
    gc.collect()
    with torch.device("meta"):
        ref = create_object(cfg.dit.model)
    sd = torch.load(os.path.join(CK, "seedvr2_ema_3b.pth"), map_location="cpu", mmap=True, weights_only=True)
    ref.load_state_dict({k: v.to("cuda", torch.float16) for k, v in sd.items()}, assign=True)
    for name, b in list(ref.named_buffers()):
        if b.is_meta:
            mod, _, leaf = name.rpartition(".")
            ref.get_submodule(mod)._buffers[leaf] = torch.zeros(b.shape, dtype=b.dtype, device="cuda")
    for m in ref.modules():
        if hasattr(m, "cache_if_possible"):
            m.cache_if_possible = False  # cache meta toàn 0
    ref.eval().requires_grad_(False)
    want = []
    for (t, h, w), vid in zip(cases, vids):
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            o = ref(vid=torch.from_numpy(vid).reshape(-1, 33).cuda(), txt=txt.cuda(), vid_shape=torch.tensor([[t, h, w]], device="cuda"),
                    txt_shape=torch.tensor([[txt.shape[0]]], device="cuda"), timestep=torch.tensor([1000.0], device="cuda"))
        want.append(o.vid_sample.reshape(t, h, w, -1).float().cpu().numpy())
    del ref
    gc.collect()
    torch.cuda.empty_cache()
    link = os.path.join(OUT, "dit.onnx.data")
    if not os.path.exists(link):
        shutil.move(os.path.join(IMG, "dit.onnx.data"), link)
    shutil.copy(os.path.join(IMG, "dit.onnx"), os.path.join(OUT, "dit_img.onnx"))
    feeds = [dict(zip(DIT_IN, [vid] + win_inputs(t, h // 2, w // 2))) for (t, h, w), vid in zip(cases, vids)]
    one = session(os.path.join(OUT, "dit_img.onnx")).run(None, feeds[0])[0]
    gc.collect()
    s = session(os.path.join(OUT, "dit_video.onnx"))
    got = [s.run(None, f)[0] for f in feeds]
    del s
    gc.collect()
    print("dit video vs image graph, 1 frame:", float(np.abs(got[0] - one).max()))
    dec = session(os.path.join(OUT, "vae_dec_video.onnx"))

    def image(vid, v):
        z = ((vid[..., :16] - v) / SCALE).transpose(3, 0, 1, 2)[None].astype(np.float32)
        return dec.run(None, {"z": z})[0]

    for case, vid, v, ref_v in zip(cases, vids, got, want):
        rel = float(np.abs(v - ref_v).mean() / np.abs(ref_v).mean())
        print("dit", case, v.shape, "rel_err", round(rel, 4), "img_psnr", round(psnr(image(vid, v), image(vid, ref_v)), 1), flush=True)


if __name__ == "__main__":
    {"get": get, "dit": dit, "vae": vae, "check-vae": check_vae, "check-dit": check_dit}[sys.argv[1]]()
