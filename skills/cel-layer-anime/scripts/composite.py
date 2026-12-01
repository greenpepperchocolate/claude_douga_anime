"""撮影(合成): 背景の層 + 透過の人物層 + 音声 → MP4。
cel-layer-anime スキルの「4. 撮影」に合わせる。
  - 人物は足元の中央を --pos に置き、--height × 画面の高さに拡大する(変形は1つの行列にまとめる)
  - 色合わせ: 人物の LAB の平均と幅を背景に 20% 寄せる(明るさは半分だけ)
  - 接地影: アルファをぼかして少し下にずらし、背景を暗くする(--shadow)
  - 背景が動画なら、カメラの動きを測って人物も動かせる(--track scene / shake)
  - 書き出し: libx264 veryfast crf 18 yuv420p、音声は apad + shortest

使い方:
  python composite.py --person 層/seriha_person.mov --audio 音声.wav --bg 背景素材/1.png --out 完成/out.mp4
    縦長: --size 480x864 --bg-x 0.8      横長: --size 1280x720 --pos 0.36,1.0
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "greenlip"))
import greenlip as g  # noqa: E402  (クロマキー以外の撮影の部品を使い回す)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,codec_name", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    codec, w, h, rate = out[0], int(out[1]), int(out[2]), out[3]
    num, den = rate.split("/")
    return codec, w, h, float(num) / float(den)


def read_rgba(path):
    """透過の動画(ProRes 4444 / VP9 / PNG 連番の動画)を RGBA のコマで1枚ずつ返す"""
    codec, w, h, fps = probe(path)
    dec = ["-c:v", "libvpx-vp9"] if codec == "vp9" else []        # VP9 の透明度は libvpx でないと読めない
    proc = subprocess.Popen(["ffmpeg", "-v", "error", *dec, "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgra", "-"],
                            stdout=subprocess.PIPE)
    size = w * h * 4

    def frames():
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 4)
        proc.wait()
    return frames(), (w, h), fps


def cover(img, W, H, fx):
    """縦横比を保って画面いっぱいに拡大し、はみ出した分を切る(fx=切り取る横の位置 0〜1)"""
    sc = max(W / img.shape[1], H / img.shape[0])
    nw, nh = max(W, round(img.shape[1] * sc)), max(H, round(img.shape[0] * sc))
    big = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    x, y = round((nw - W) * fx), (nh - H) // 2
    return big[y:y + H, x:x + W]


class Background:
    def __init__(self, path, size, fx):
        self.fx = fx
        self.img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)   # 日本語のパスでも読める
        self.cap = None
        if self.img is None:
            self.cap = cv2.VideoCapture(str(path))
            ok, first = self.cap.read()
            if not ok:
                sys.exit(f"背景を開けません: {path}")
        else:
            first = self.img
        self.size = size or (first.shape[1], first.shape[0])
        self.first = cover(first, *self.size, fx)
        self.pending = self.first if self.cap is not None else None

    def next(self):
        if self.cap is None:
            return self.first.copy()
        if self.pending is not None:
            f, self.pending = self.pending, None
            return f.copy()
        ok, f = self.cap.read()
        if not ok:                                   # 短い背景動画はループ
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        return cover(f, *self.size, self.fx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="透過の人物層(.mov / .webm)")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--bg", required=True, help="背景(画像 or 動画)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", help="出力サイズ WxH(省略時は背景と同じ)")
    ap.add_argument("--bg-x", type=float, default=0.5, help="背景を切り取る横の位置 0=左端 1=右端")
    ap.add_argument("--pos", default="0.5,1.0", help="人物の足元中央の位置(画面に対する割合 x,y)")
    ap.add_argument("--height", type=float, default=1.0, help="人物層の高さ(画面の高さに対する割合)")
    ap.add_argument("--flip", action="store_true", help="人物を左右反転")
    ap.add_argument("--color-match", type=float, default=0.2, help="人物の色味を背景に寄せる強さ 0〜1")
    ap.add_argument("--shadow", type=float, default=0.0, help="足元の影の濃さ 0〜1(全身が写る時に使う)")
    ap.add_argument("--track", default="none", choices=["none", "scene", "shake"],
                    help="背景動画のカメラの動きに合わせる。scene=景色に貼り付く / shake=手ブレだけ追う")
    ap.add_argument("--edge-feather", type=int, default=14,
                    help="人物層の左右の端が画面の内側に来る時、そこをぼかす幅(人物層のpx)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    out = Path(args.out)
    if out.exists():
        sys.exit(f"出力先が既にあります。別の名前にしてください: {out}")
    frames, (cw, ch), fps = read_rgba(args.person)
    size = tuple(int(v) for v in args.size.split("x")) if args.size else None
    bg = Background(args.bg, size, args.bg_x)
    W, H = bg.size

    s = args.height * H / ch
    px, py = (float(v) for v in args.pos.split(","))
    px, py = px * W, py * H
    base = np.array([[s, 0, px - s * cw / 2], [0, s, py - s * ch], [0, 0, 1]])    # 足元中央を pos に置く
    if args.flip:
        base = base @ np.array([[-1, 0, cw], [0, 1, 0], [0, 0, 1]])
    left, right = base[0, 2], base[0, 2] + s * cw * (1 if not args.flip else -1)
    inside = min(left, right) > 1 or max(left, right) < W - 1
    ramp = None
    if inside and args.edge_feather > 0:            # 人物層の切れ目が画面の中に見える時だけ、端をぼかす
        x = np.arange(cw)
        ramp = np.clip(np.minimum(x, cw - 1 - x) / args.edge_feather, 0, 1).astype(np.float32)[None, :]
    tracker = g.CameraTracker(bg.first) if (args.track != "none" and bg.cap is not None) else None
    smooth = None

    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-", "-i", args.audio, "-map", "0:v", "-map", "1:a", "-af", "apad", "-shortest",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    for k, cel in enumerate(frames):
        frame = bg.next()
        C = np.eye(3)
        if tracker:
            C = tracker.update(frame) if k > 0 else tracker.C
            if args.track == "shake":                 # ゆっくりしたパンは打ち消し、細かい揺れだけ乗せる
                smooth = C.copy() if smooth is None else smooth * 0.92 + C * 0.08
                C = np.eye(3) + (C - smooth)
        cel = cel.copy()
        if ramp is not None:
            cel[..., 3] = (cel[..., 3] * ramp).astype(np.uint8)
        cel = g.color_match(cel, bg.first, args.color_match)
        pm = cel.astype(np.float32)                    # アルファを掛けてから変形する(縁に黒・緑がにじまない)
        pm[..., :3] *= pm[..., 3:4] / 255
        warped = cv2.warpAffine(pm, (C @ base)[:2], (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        a = warped[..., 3:4] / 255
        f = frame.astype(np.float32)
        if args.shadow > 0:                            # 接地影
            sh = cv2.GaussianBlur(a[..., 0], (0, 0), 6 + 10 * s)
            dy = int(8 * s + 4)
            sh = np.vstack([np.zeros((dy, W), np.float32), sh[:-dy]])[..., None] * args.shadow
            f *= 1 - sh
        proc.stdin.write(np.clip(warped[..., :3] + f * (1 - a), 0, 255).astype(np.uint8).tobytes())
        n += 1
    proc.stdin.close()
    if proc.wait() or n == 0:
        sys.exit("書き出しに失敗しました")
    print(f"書き出し: {out}  {W}x{H} {fps:g}fps {n / fps:.2f}s")


if __name__ == "__main__":
    main()
