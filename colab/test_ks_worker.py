import ks_worker as w

assert w.rate(29.97, 29.97) == "30000/1001"
assert w.rate(90000, 29.97) == "30000/1001"
assert w.rate(30, 24) == "24"
line = "  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), 640x360 [SAR 1:1 DAR 16:9], 734 kb/s, {}, 15360 tbn (default)\n"
assert w.parse(line.format("23.98 fps, 23.98 tbr")) == (640, 360, "24000/1001")
assert w.parse(line.format("25 fps, 90k tbr")) == (640, 360, "25")
try:
    w.parse("  Stream #0:0: Audio: mp3, 44100 Hz, stereo")
    assert False
except RuntimeError:
    pass

for kind in ("3b", "7b"):
    for vram, ram, short in [(6, 8, 1080), (7.5, 12, 1080), (11, 40, 1080), (14.6, 11, 2160), (22, 50, 2160), (31, 90, 2160), (40, 80, 1080)]:
        name, blocks, swap, batch, chunk = w.plan(kind, vram, ram, 1280, 720, short)
        assert kind in name and 0 <= swap <= blocks and 5 <= batch <= 33 and batch % 4 == 1 and chunk >= batch, (kind, vram, short, swap, batch, chunk)
assert w.plan("3b", 14.6, 11, 1280, 720, 1080)[2] == 0
assert w.plan("7b", 31, 90, 1280, 720, 1080)[:3] == (w.FP16["7b"][2], 36, 0)
assert "fp8" in w.plan("7b", 11, 10, 1280, 720, 1080)[0]

assert w.plan("3b", 16 * 0.7, 9, 1280, 720, 1080, True)[1:3] == (0, 0)
assert w.plan("7b", 32 * 0.7, 25, 1280, 720, 1080, True)[0] == w.FP16["7b"][2]
try:
    w.plan("7b", 16 * 0.7, 9, 1280, 720, 1080, True)
    assert False
except RuntimeError as e:
    assert "3B" in str(e)

st = {"chunk": 1, "chunks": 1, "inner": 0.0}
last = 0.0
for line in ["Chunk 1/2: 30 new + 0 context frames", "Encoding batch 1/2", "Upscaling batch 2/2", "Decoding batch 2/2", "Chunk 2/2: 9 new", "Encoding batch 1/1", "Post-processing batch 1/1"]:
    f = w.progress(line, st)
    assert last <= f < 1, line
    last = f
print("ok")
