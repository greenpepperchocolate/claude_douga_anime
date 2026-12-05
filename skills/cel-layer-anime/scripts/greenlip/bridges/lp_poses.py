#!/usr/bin/env python3
"""
lp_poses.py — LivePortrait で、写真1枚から表情のコマ(静止画)をまとめて作る。動画は作らない。

avatar.py から LivePortrait 用の仮想環境の Python で呼ばれる(依存がぶつからないよう別環境にしている)。
  python lp_poses.py --lp-dir ~/tools/LivePortrait --image src.png --grid grid.json --out poses/

grid.json は [{"name": "a00_j0_n", "lip_open": 0, "grin": 0, "purse": 0, "smile": 0, "eye": null, "brow": 0,
               "yaw": 0, "pitch": 0, "roll": 0}, ...]
  lip_open: LivePortrait の「lip close <-> open」(-90〜120)
  grin    : 横に引く(0〜15)   purse: すぼめる(-20〜15)   smile: 笑う(-0.3〜1.3)
  eye     : 目の開き(0=閉じ。null なら元のまま)   brow: 眉(-30〜30)   yaw/pitch/roll: 首の向き(度)
出力は元の写真と同じ大きさに貼り戻した PNG(BGR)。
"""
import argparse, json, os, sys, types


def stub_gradio():
    """LivePortrait の GradioPipeline は gradio を import するだけで画面は使わないので、空のモジュールで代用する"""
    if "gradio" in sys.modules:
        return
    gr = types.ModuleType("gradio")

    class Error(Exception):
        def __init__(self, msg="", *a, **k):
            super().__init__(msg)
    gr.Error = Error
    gr.Info = lambda *a, **k: None
    gr.Warning = lambda *a, **k: None
    gr.update = lambda *a, **k: None
    sys.modules["gradio"] = gr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lp-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=2.5, help="顔の切り出しの広さ(大きいほど顔が小さく写る)")
    ap.add_argument("--gpu", action="store_true", help="CUDA を使う(既定は CPU)")
    a = ap.parse_args()

    import numpy as np
    import cv2
    lp = os.path.abspath(a.lp_dir)
    sys.path.insert(0, lp)
    os.chdir(lp)                                             # 設定ファイルの相対パスのため
    stub_gradio()
    from src.config.argument_config import ArgumentConfig
    from src.config.inference_config import InferenceConfig
    from src.config.crop_config import CropConfig
    from src.gradio_pipeline import GradioPipeline

    args = ArgumentConfig()
    args.flag_force_cpu = not a.gpu
    if not a.gpu:
        args.flag_use_half_precision = False             # CPU で float16 の autocast を使うと極端に遅くなる
    pick = lambda cls: cls(**{k: v for k, v in args.__dict__.items() if hasattr(cls, k)})
    gp = GradioPipeline(inference_cfg=pick(InferenceConfig), crop_cfg=pick(CropConfig), args=args)

    # LivePortrait は cv2.imread でパスを開く(日本語のパスは開けない)ので、英数字だけの一時フォルダへ写して渡す
    import tempfile
    img0 = cv2.imdecode(np.fromfile(a.image, np.uint8), cv2.IMREAD_COLOR)
    if img0 is None:
        sys.exit(f"画像を開けません: {a.image}")
    H, W = img0.shape[:2]
    tmpdir = tempfile.mkdtemp(prefix="lp_")
    if not tmpdir.isascii():
        sys.exit(f"英数字だけの一時フォルダがありません: {tmpdir}")
    img = os.path.join(tmpdir, "source.png")
    cv2.imwrite(img, img0)
    eye0, lip0 = gp.init_retargeting_image(a.scale, 0.0, 0.0, input_image=img)
    print(f"LivePortrait: 元の目の開き {eye0} / 口の開き {lip0}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    grid = json.load(open(a.grid, encoding="utf-8"))
    for k, g in enumerate(grid):
        eye = eye0 if g.get("eye") is None else float(g["eye"])
        _, blend = gp.execute_image_retargeting(
            eye, lip0, float(g.get("pitch", 0)), float(g.get("yaw", 0)), float(g.get("roll", 0)),
            0.0, 0.0, 1.0,                                   # mov_x, mov_y, mov_z
            0.0, float(g.get("purse", 0)), float(g.get("grin", 0)), float(g.get("lip_open", 0)),
            float(g.get("smile", 0)), 0.0, float(g.get("brow", 0)), 0.0, 0.0,
            img, a.scale, True, True)
        bgr = cv2.cvtColor(np.asarray(blend, np.uint8), cv2.COLOR_RGB2BGR)
        if bgr.shape[:2] != (H, W):
            bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", bgr)
        buf.tofile(os.path.join(a.out, g["name"] + ".png"))
        print(f"  {k + 1}/{len(grid)} {g['name']}", flush=True)
    print("LivePortrait: 完了", flush=True)


if __name__ == "__main__":
    main()
