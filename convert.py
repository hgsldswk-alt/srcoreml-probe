
import os, time, torch, torch.nn as nn, coremltools as ct, numpy as np, urllib.request
from PIL import Image

class SRVGGNetCompact(nn.Module):
    # architecture from xinntao/Real-ESRGAN (BSD-3-Clause), realesr-general-x4v3
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList([nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)])
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1)); self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)
    def forward(self, x):
        out = x
        for m in self.body: out = m(out)
        out = self.upsampler(out)
        base = nn.functional.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base

urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", "w.pth")
net = SRVGGNetCompact()
sd = torch.load("w.pth", map_location="cpu")
net.load_state_dict(sd.get("params", sd)); net.eval()
T = 256
ex = torch.rand(1, 3, T, T)
traced = torch.jit.trace(net, ex)
for prec, name in ((ct.precision.FLOAT16, "SR_fp16"),):
    m = ct.convert(traced, inputs=[ct.TensorType(name="input", shape=ex.shape)], outputs=[ct.TensorType(name="output")],
                   compute_precision=prec, minimum_deployment_target=ct.target.iOS17, convert_to="mlprogram")
    m.save(f"out/{name}.mlpackage")
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(f"out/{name}.mlpackage") for f in fs)
    print(f"#SIZE {name} {size/1e6:.1f} MB")
    try:
        import coremltools.optimize.coreml as cto
        q = cto.linear_quantize_weights(m, config=cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric")))
        q.save(f"out/{name}_int8.mlpackage")
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(f"out/{name}_int8.mlpackage") for f in fs)
        print(f"#SIZE {name}_int8 {size/1e6:.1f} MB")
    except Exception as e:
        print("#INT8 fail", e)
    x = np.random.rand(1, 3, T, T).astype(np.float32)
    m.predict({"input": x})
    t = time.time()
    for _ in range(3): y = m.predict({"input": x})
    print(f"#SPEED {name} tile{T} {(time.time()-t)/3*1000:.0f} ms on Mac runner")
# full image, 256 tiles with 16 px overlap, stitched 4x; control = bicubic 4x of same image
src = Image.open("in.jpg").convert("RGB")
W, H = src.size
a = np.asarray(src, dtype=np.float32).transpose(2, 0, 1) / 255
O, S = 16, T - 16
def starts(n):
    xs = list(range(0, max(n - T, 0) + 1, S))
    if xs[-1] + T < n: xs.append(n - T)
    return xs
out = np.zeros((3, H * 4, W * 4), dtype=np.float32)
t0 = time.time(); tiles = 0
for y0 in starts(H):
    for x0 in starts(W):
        y = m.predict({"input": a[None, :, y0:y0 + T, x0:x0 + T]})["output"][0]
        tiles += 1
        cy0 = 0 if y0 == 0 else O // 2; cx0 = 0 if x0 == 0 else O // 2
        cy1 = T if y0 + T >= H else T - O // 2; cx1 = T if x0 + T >= W else T - O // 2
        out[:, (y0 + cy0) * 4:(y0 + cy1) * 4, (x0 + cx0) * 4:(x0 + cx1) * 4] = y[:, cy0 * 4:cy1 * 4, cx0 * 4:cx1 * 4]
dt = time.time() - t0
print(f"#TILES {tiles} tiles of {T}px overlap {O} for {W}x{H} -> {W*4}x{H*4}, total {dt:.1f} s ({dt/tiles*1000:.0f} ms/tile)")
sr = Image.fromarray((np.clip(out.transpose(1, 2, 0), 0, 1) * 255 + 0.5).astype("uint8"))
bi = src.resize((W * 4, H * 4), Image.BICUBIC)
sr.save("out/sr_full_x4.jpg", quality=92); bi.save("out/bicubic_full_x4.jpg", quality=92)
fx, fy = 196 * 4, 310 * 4  # face region of Lemmens in 1925 (eyes/nose), 128 px source = 512 px output
crop = Image.new("RGB", (1024 + 8, 512), "white")
crop.paste(bi.crop((fx, fy, fx + 512, fy + 512)), (0, 0)); crop.paste(sr.crop((fx, fy, fx + 512, fy + 512)), (520, 0))
crop.save("out/sr_face_crop.jpg", quality=95)
print("#DONE")
