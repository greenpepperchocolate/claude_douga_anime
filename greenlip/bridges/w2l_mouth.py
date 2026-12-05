#!/usr/bin/env python3
"""
w2l_mouth.py — Wav2Lip に、写真1枚と声から口を描かせた動画(音なし)を書き出す。

avatar.py は この動画の絵は使わず、コマごとの「唇のすき間」と「口の幅」だけを測って口の動きに使う。
Wav2Lip 用の仮想環境の Python で呼ばれる。
  python w2l_mouth.py --w2l-dir ~/tools/Wav2Lip --ckpt ~/tools/Wav2Lip/checkpoints/wav2lip.pth \
      --face source.png --audio voice.wav --fps 30 --out mouth.mp4

元の inference.py との違い: 日本語のパス対応、今の librosa / torch で動くように、temp フォルダを使わない、
重みは weights_only で読む(pickle の任意コードを実行しない)。
"""
import argparse, os, subprocess, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w2l-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--face", required=True, help="顔の写真(PNG/JPG)")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pads", default="0,10,0,0", help="顔枠の余白 上,下,左,右(あごまで入れるため下を広げる)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--color", choices=["rgb", "bgr"], default="bgr",
                    help="モデルに渡す色の並び。元の inference.py と同じ BGR が既定(口の開きの測定にはほぼ影響しない)")
    a = ap.parse_args()

    import numpy as np
    import cv2
    import torch
    import librosa
    import librosa.filters
    w2l = os.path.abspath(a.w2l_dir)
    sys.path.insert(0, w2l)
    # Wav2Lip の audio.py は古い librosa の書き方(位置引数)なので、今の版でも通るように包む
    _mel = librosa.filters.mel
    librosa.filters.mel = lambda *p, **k: _mel(sr=p[0], n_fft=p[1], **k) if len(p) >= 2 else _mel(*p, **k)
    import audio as A
    from hparams import hparams as hp
    from models import Wav2Lip
    import face_detection

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    face = cv2.imdecode(np.fromfile(a.face, np.uint8), cv2.IMREAD_COLOR)
    if face is None:
        sys.exit(f"顔の画像を開けません: {a.face}")

    # 声 → メルスペクトログラム(16kHz)
    y, _ = librosa.load(a.audio, sr=hp.sample_rate, mono=True)
    y = y + np.random.default_rng(0).normal(0, 1e-5, len(y)).astype(y.dtype)   # 無音の TTS で NaN になるのを防ぐ
    mel = A.melspectrogram(y)
    step, mult = 16, 80.0 / a.fps
    chunks, i = [], 0
    while True:
        s = int(i * mult)
        if s + step > mel.shape[1]:
            chunks.append(mel[:, mel.shape[1] - step:])
            break
        chunks.append(mel[:, s:s + step]); i += 1
    print(f"Wav2Lip: {len(chunks)} コマ ({a.fps}fps) / {dev}", flush=True)

    # 顔の位置(写真なので1回だけ)
    det = face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, device=dev)
    rect = det.get_detections_for_batch(np.array([face]))[0]
    del det
    if rect is None:
        sys.exit("Wav2Lip の顔検出で顔が見つかりませんでした(アニメ顔は不可)")
    p1, p2, p3, p4 = [int(v) for v in a.pads.split(",")]
    y1, y2 = max(0, rect[1] - p1), min(face.shape[0], rect[3] + p2)
    x1, x2 = max(0, rect[0] - p3), min(face.shape[1], rect[2] + p4)
    import zipfile
    jit = zipfile.is_zipfile(a.ckpt) and any("/code/" in n for n in zipfile.ZipFile(a.ckpt).namelist())
    rgb = a.color == "rgb"
    crop = cv2.resize(face[y1:y2, x1:x2], (hp.img_size, hp.img_size))
    if rgb:
        crop = crop[..., ::-1]
    masked = crop.copy(); masked[hp.img_size // 2:] = 0
    face_in = np.concatenate([masked, crop], axis=2) / 255.0

    # モデル
    if jit:
        model = torch.jit.load(a.ckpt, map_location=dev).eval()          # 公式の配布(Wav2Lip-SD-*.pt)は TorchScript
    else:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)   # 古い配布(wav2lip.pth)は state_dict
        sd = {k.replace("module.", ""): v for k, v in ck["state_dict"].items()}
        model = Wav2Lip(); model.load_state_dict(sd); model = model.to(dev).eval()

    H, W = face.shape[:2]
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(a.fps),
                            "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", a.out],
                           stdin=subprocess.PIPE)
    with torch.no_grad():
        for b in range(0, len(chunks), a.batch):
            mb = np.asarray(chunks[b:b + a.batch])[..., None]
            ib = np.repeat(face_in[None], len(mb), 0)
            pred = model(torch.FloatTensor(mb.transpose(0, 3, 1, 2)).to(dev), torch.FloatTensor(ib.transpose(0, 3, 1, 2)).to(dev))
            pred = (pred.cpu().numpy().transpose(0, 2, 3, 1) * 255).clip(0, 255).astype(np.uint8)
            if rgb:
                pred = np.ascontiguousarray(pred[..., ::-1])
            for p in pred:
                f = face.copy()
                f[y1:y2, x1:x2] = cv2.resize(p, (x2 - x1, y2 - y1))
                enc.stdin.write(f.tobytes())
            print(f"  {min(b + a.batch, len(chunks))}/{len(chunks)}", flush=True)
    enc.stdin.close(); enc.wait()
    print("Wav2Lip: 完了", flush=True)


if __name__ == "__main__":
    main()
