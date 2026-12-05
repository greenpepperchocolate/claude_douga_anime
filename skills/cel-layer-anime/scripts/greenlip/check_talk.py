"""話す動画(avatar.py の preview.mp4)のリップシンクを数字と画像で確かめる。

使い方(専用環境 ~/.venvs/lipsync の python):
  python check_talk.py --work ../work_turtleneck_v3
出るもの(作業フォルダ内):
  eval/report.md   … 数字のまとめ
  eval/sheet.png   … 口まわりの連続コマ(0.5秒ぶん×3か所)と、元の写真の口
  eval/curve.png   … 声の大きさと口の開き(MediaPipe で測ったもの)
測るもの:
  1. 同期   … 声の大きさ(包絡)と口の開きの相関と、いちばん合うずれ(コマ)。人の口は声より 0〜2 コマ先に開く
  2. 閉じ   … 声が無いコマで口が閉じている割合 / 声があるコマで口が開いている割合
  3. ぱたぱた … 口まわりのコマ間の差が平均の3倍を超えるコマの数
  4. くっきり … 目・鼻のまわりの鮮明さ(ラプラシアンの分散)の、元の写真との比
  5. 二重線 … 上唇のすぐ上の帯の暗さ(元の写真との差)。二重の唇・ひげのような影が出ると大きくなる
"""
import argparse
import json
import os
import subprocess
import sys
import wave

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "face_landmarker.task")


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, img):
    cv2.imencode(os.path.splitext(p)[1], img)[1].tofile(p)


def read_frames(path):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); F = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        F.append(f)
    return F, fps


def audio_env(path, fps, n):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True).stdout
    y = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    hop = 16000 / fps
    e = np.array([np.sqrt(np.mean(y[int(k * hop):int((k + 1) * hop)] ** 2) + 1e-12) for k in range(n)])
    e = np.nan_to_num(e)
    return e / (np.percentile(e, 98) + 1e-9)


def landmarks(frames, fps):
    # コマごとに独立して測る(動画モードは前のコマを引きずり、1〜2 コマの閉じを測り損なう)
    opt = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_buffer=open(MODEL, "rb").read()),
                                       running_mode=vision.RunningMode.IMAGE, num_faces=1)
    P = []
    with vision.FaceLandmarker.create_from_options(opt) as det:
        for i, f in enumerate(frames):
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            if not r.face_landmarks:
                P.append(None); continue
            h, w = f.shape[:2]
            P.append(np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]], np.float32))
    return P


def still_landmarks(img):
    opt = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_buffer=open(MODEL, "rb").read()), num_faces=1)
    with vision.FaceLandmarker.create_from_options(opt) as det:
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    h, w = img.shape[:2]
    return np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]], np.float32)


def sharp(img, P, ids):
    pts = P[ids]; x0, y0 = pts.min(0).astype(int); x1, y1 = pts.max(0).astype(int)
    g = cv2.cvtColor(img[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var()) if g.size else 0.0


def upper_band(img, P):
    """上唇の輪郭(点 0)のすぐ上〜輪郭の帯の、暗い画素の割合(二重線・影の目安)"""
    eye = np.linalg.norm(P[33] - P[263])
    xs = P[[61, 291], 0]; top_lip = P[0, 1]
    y0, y1 = int(top_lip - eye * .07), int(top_lip + eye * .01)   # 上唇の輪郭をまたぐ帯(影・二重の輪郭が出る所)
    x0, x1 = int(xs.min() + eye * .05), int(xs.max() - eye * .05)
    g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if g.size == 0:
        return 0.0
    skin = np.percentile(cv2.cvtColor(img[int(P[2, 1]) - 5:int(P[2, 1]) + 5, x0:x1], cv2.COLOR_BGR2GRAY), 60)
    return float((g < skin * .78).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--video", help="省略時は work/preview.mp4")
    ap.add_argument("--ref-labels", help="母音を考えた同期に使う固定の割り当て(JSON の labels)。省略時は work の drive.json")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    work = os.path.abspath(a.work); ev = os.path.join(work, "eval"); os.makedirs(ev, exist_ok=True)
    video = a.video or os.path.join(work, "preview.mp4")
    F, fps = read_frames(video); n = len(F)
    src = imread(os.path.join(work, "source.png"))
    P = landmarks(F, fps); P0 = still_landmarks(src)
    ok = [p is not None for p in P]
    eyed = lambda p: np.linalg.norm(p[33] - p[263])
    gap = np.array([np.linalg.norm(p[13] - p[14]) / eyed(p) if p is not None else np.nan for p in P])
    gap0 = np.linalg.norm(P0[13] - P0[14]) / eyed(P0)
    env = audio_env(video, fps, n)
    env_s = np.convolve(env, np.ones(3) / 3, "same")
    g = np.nan_to_num(gap, nan=np.nanmedian(gap))
    # 同期: 口を k コマずらしたときの相関(k>0 = 口が声より先)
    best = max(((np.corrcoef(g[max(0, -k):n - max(0, k)], env_s[max(0, k):n - max(0, -k)])[0, 1], k) for k in range(-4, 5)))
    corr0 = float(np.corrcoef(g, env_s)[0, 1])
    talk = env_s > 0.25; quiet = env_s < 0.06
    closed_thr = gap0 + 0.02; open_thr = gap0 + 0.06
    closed_in_quiet = float((g[quiet] <= closed_thr).mean()) if quiet.any() else float("nan")
    open_in_talk = float((g[talk] >= open_thr).mean()) if talk.any() else float("nan")
    # ぱたぱた: 口まわりのコマ間の差
    mc = [((p[61] + p[291]) / 2, eyed(p)) if p is not None else None for p in P]
    diffs = []
    for k in range(1, n):
        if mc[k] is None:
            diffs.append(0.0); continue
        c, e = mc[k]; y0, y1, x0, x1 = int(c[1] - e * .35), int(c[1] + e * .45), int(c[0] - e * .45), int(c[0] + e * .45)
        diffs.append(float(np.abs(F[k][y0:y1, x0:x1].astype(np.float32) - F[k - 1][y0:y1, x0:x1]).mean()))
    diffs = np.array(diffs); jumps = int((diffs > 3 * diffs.mean()).sum())
    # ループ6: 話している最中に口の絵が止まる(口まわりのコマ間の差 <1.0 が続く)長さ。6 コマ(0.2 秒)以上を数える
    still = np.concatenate([[False], diffs < 1.0]) & talk
    runs, r = [], 0
    for v in list(still) + [False]:
        if v:
            r += 1
        else:
            if r: runs.append(r)
            r = 0
    frozen_max = max(runs) if runs else 0; frozen6 = sum(1 for x in runs if x >= 6)
    # 鮮明さ・二重線
    EYES = [33, 133, 159, 145, 362, 263, 386, 374, 70, 300]; NOSE = [168, 6, 197, 195, 5, 4, 98, 327]
    s0 = sharp(src, P0, EYES + NOSE)
    sh = np.array([sharp(F[k], P[k], EYES + NOSE) for k in range(0, n, 5) if P[k] is not None])
    ub0 = upper_band(src, P0)
    ub = np.array([upper_band(F[k], P[k]) for k in range(n) if P[k] is not None])
    # 画像: 口まわりの連続コマ 3か所(声の大きい所を中心に)
    rows = []
    for centre in [int(n * .2), int(n * .5), int(n * .8)]:
        tiles = []
        for k in range(centre - 6, centre + 6):
            if not (0 <= k < n) or P[k] is None:
                continue
            c, e = mc[k]; y0, y1, x0, x1 = int(c[1] - e * .55), int(c[1] + e * .6), int(c[0] - e * .6), int(c[0] + e * .6)
            t = cv2.resize(F[k][y0:y1, x0:x1], (200, int(200 * (y1 - y0) / (x1 - x0))))
            cv2.putText(t, f"{k}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
            tiles.append(t)
        h = min(t.shape[0] for t in tiles); rows.append(np.hstack([t[:h] for t in tiles]))
    W = max(r.shape[1] for r in rows)
    c, e = (P0[61] + P0[291]) / 2, eyed(P0)
    ref = cv2.resize(src[int(c[1] - e * .55):int(c[1] + e * .6), int(c[0] - e * .6):int(c[0] + e * .6)], (200, rows[0].shape[0]))
    cv2.putText(ref, "source", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
    sheet = np.vstack([np.hstack([r, np.zeros((r.shape[0], W - r.shape[1], 3), np.uint8)]) for r in rows]
                      + [np.hstack([ref, np.zeros((ref.shape[0], W - 200, 3), np.uint8)])])
    imwrite(os.path.join(ev, "sheet.png"), sheet)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = np.arange(n) / fps
    fig, ax = plt.subplots(figsize=(13, 3))
    ax.plot(t, env_s, label="voice level", color="#888"); ax.plot(t, (g - gap0) / (np.nanmax(g - gap0) + 1e-9), label="mouth gap (measured)", color="#d6452d")
    ax.legend(loc="upper right"); ax.set_xlabel("seconds"); fig.tight_layout(); fig.savefig(os.path.join(ev, "curve.png"), dpi=80); plt.close(fig)
    res = dict(frames=n, fps=fps, face_found=float(np.mean(ok)),
               sync_corr_lag0=round(corr0, 3), sync_corr_best=round(float(best[0]), 3), sync_best_lag_frames=int(best[1]),
               closed_when_quiet=round(closed_in_quiet, 3), open_when_talking=round(open_in_talk, 3),
               talk_frozen_max=int(frozen_max), talk_frozen_runs6=int(frozen6),
               mouth_jumps=jumps, mouth_jumps_abs8=int((diffs > 8.0).sum()), mouth_diff_mean=round(float(diffs.mean()), 2),
               sharp_ratio_eyes_nose=round(float(np.median(sh) / (s0 + 1e-9)), 3),
               upper_band_dark=round(float(np.median(ub)), 3), upper_band_dark_p90=round(float(np.percentile(ub, 90)), 3),
               upper_band_dark_source=round(ub0, 3))
    # ポーズの選び方(avatar.py が picks.json を残したとき): 跳び・段飛ばし・大きく開いた口の割合・閉じ
    extra = ""
    pk_path = os.path.join(work, "picks.json"); dr_path = os.path.join(work, "drive.json")
    if os.path.exists(pk_path):
        pk = json.load(open(pk_path, encoding="utf-8"))
        pj = np.array([x["pose_jaw"] for x in pk]); lv_ = lambda x: int(x["pose"][1]) if x["pose"][:1] == "m" and x["pose"][1:2].isdigit() else 0
        lvl = np.array([lv_(x) for x in pk])
        res["pose_jumps_over_0.25"] = int((np.abs(np.diff(pj)) > 0.25).sum())
        # 話し中に同じ口のポーズが続く長さ(頭の揺れで画素は少し変わるので、画素差ではなく選んだポーズで数える)
        pid = [x["pose"] for x in pk][:n]; runs, r = [], 0
        for k in range(len(pid)):
            if talk[k] and k > 0 and pid[k] == pid[k - 1] and talk[k - 1]:
                r += 1
            else:
                if r: runs.append(r + 1)
                r = 0
        if r: runs.append(r + 1)
        res["talk_frozen_max"] = int(max(runs) if runs else 0); res["talk_frozen_runs6"] = int(sum(1 for x in runs if x >= 6))
        res["pose_level_skips"] = int((np.abs(np.diff(lvl)) > 1).sum())
        res["pose_m5_rate"] = round(float(np.mean([x["pose"].startswith("m5") for x in pk])), 3)
        cl = np.array([bool(x["close"]) for x in pk])[:n]
        res["closed_on_mbp"] = round(float((g[:len(cl)][cl] <= closed_thr).mean()), 3) if cl.any() else None
        extra += f"| ポーズの跳び(開きの差 >0.25 / 段飛ばし) | {res['pose_jumps_over_0.25']} / {res['pose_level_skips']} | 0 / 0 |\n"
        extra += f"| いちばん大きく開いた口(m5)の割合 | {res['pose_m5_rate']} | 普通の話し声なら 0.05 以下 |\n"
        extra += f"| ま・ば・ぱ で唇が閉じている割合 | {res['closed_on_mbp']} | 0.9 以上 |\n"
    if os.path.exists(dr_path):
        dr = json.load(open(dr_path, encoding="utf-8")); lab = dr["labels"][1:] + ["SIL"]   # 台本は 1 コマ先行
        lab = np.array(lab[:n])
        per = {v: round(float(np.median(g[:len(lab)][lab == v] - gap0)), 3) for v in "aiueo" if (lab == v).sum() >= 3}
        res["vowel_gap_median"] = per
        extra += "| 母音ごとの口の開き(中央値、元写真との差) | " + " ".join(f"{k}={v}" for k, v in per.items()) + " | あ>お≒え>い≒う |\n"
        # 母音を考えた同期: 声の大きさだけの相関は「い・う」の多い台詞で上限が低い(声は大きいが口は小さいのが正しい)。
        # 期待の開き = 母音ごとの自然な開き × 声の大きさ。母音は声への割り当て(ずらす前)、声の大きさは動画の音から測る。
        # 割り当てが間違っていればこの指標も甘くなる点に注意(同期の相関 lag0 と必ず並べて見る)
        CENTER = {"a": .68, "i": .25, "u": .21, "e": .45, "o": .52, "N": .06}
        # 版ごとの割り当てを使うと「自分の割り当てとの一致」を測ってしまうので、比べるときは組ごとに固定した割り当てを使う
        ref = json.load(open(a.ref_labels, encoding="utf-8"))["labels"] if a.ref_labels else dr["labels"]
        if a.ref_labels:   # 固定の割り当ては声に無音を足す前の時間軸。足した分(head_pad)だけ後ろへずらす
            ref = ["SIL"] * int(round(dr.get("head_pad", 0.0) * fps)) + list(ref)
        La = ref[:n] + ["SIL"] * max(0, n - len(ref))
        expv = np.array([CENTER.get(l, 0.0) for l in La]) * np.clip(env_s / 0.5, 0, 1)
        expv = np.convolve(expv, np.ones(3) / 3, "same")
        res["sync_corr_vowel"] = round(float(np.corrcoef(g, expv)[0, 1]), 3)
        bv = max(((np.corrcoef(g[max(0, -k):n - max(0, k)], expv[max(0, k):n - max(0, -k)])[0, 1], k) for k in range(-4, 5)))
        res["sync_corr_vowel_best_lag"] = int(bv[1])
        extra += f"| 同期(母音を考えた相関 / 最良のずれ) | {res['sync_corr_vowel']} / {res['sync_corr_vowel_best_lag']} コマ | 0.6 以上 / 0〜2 |\n"
    # 2026-12-05: 母音ごとの口の形(縦の開き・口幅。閉じ口の口幅で割る、母音の区間の中央 50%)。お・う が あ より狭いか
    if a.ref_labels and os.path.exists(a.ref_labels):
        rl = json.load(open(a.ref_labels, encoding="utf-8")); rl = rl.get("labels", rl) if isinstance(rl, dict) else rl
        hp = int(round(float(json.load(open(dr_path, encoding="utf-8")).get("head_pad", 0) or 0) * fps)) if os.path.exists(dr_path) else 0
        lab_ = (["SIL"] * hp + list(rl))[:n]; lab_ += ["SIL"] * (n - len(lab_))
        w0 = float(np.nanmedian([np.linalg.norm(p[61] - p[291]) for p in P[:8] if p is not None]))
        hh = np.array([np.linalg.norm(p[13] - p[14]) / w0 if p is not None else np.nan for p in P])
        ww = np.array([np.linalg.norm(p[61] - p[291]) / w0 if p is not None else np.nan for p in P])
        shp = {}
        t = 0
        while t < n:
            v = lab_[t]; j = t
            while j + 1 < n and lab_[j + 1] == v:
                j += 1
            if v in "aiueo" and j - t + 1 >= 3:
                a_, b_ = t + (j - t + 1) // 4, j - (j - t + 1) // 4  # 中央 50%
                shp.setdefault(v, []).append((float(np.nanmedian(hh[a_:b_ + 1])), float(np.nanmedian(ww[a_:b_ + 1]))))
            t = j + 1
        res["vowel_shape"] = {v: [round(float(np.median([x[0] for x in shp[v]])), 3), round(float(np.median([x[1] for x in shp[v]])), 3)] for v in shp}
        if "a" in shp:
            wa = np.median([x[1] for x in shp["a"]])
            res["round_ou"] = "/".join(f"{np.median([x[1] for x in shp[v]]) / wa:.2f}" if v in shp else "-" for v in "ou")
    # 2026-12-05: 拍ごとに口が動いているか。話し中の描いた開きの谷(前後より .015 以上低い)の数 ÷ 台詞の動く拍の数
    try:
        import pyopenjtalk
        from scipy.signal import find_peaks
        txt = json.load(open(dr_path, encoding="utf-8")).get("text", "") if os.path.exists(dr_path) else ""
        kana = pyopenjtalk.g2p(txt, kana=True) if txt else ""
        mora = sum(1 for ch in kana if "ァ" <= ch <= "ヶ" and ch not in "ャュョァィゥェォッ")
        talk_ext = np.convolve(talk.astype(float), np.ones(5), "same") > 0
        vals, _ = find_peaks(-g, prominence=0.015)
        nmin = int(sum(1 for k in vals if talk_ext[k]))
        if mora:
            res["mora_moves"] = f"{nmin}/{mora}"; res["mora_move_ratio"] = round(nmin / mora, 2)
    except Exception as ex:
        res["mora_moves"] = f"err {ex}"
    # 2026-12-05 ユーザー「かくかく動くつなぎ方は絶対しない」: 頭(鼻筋の点)の動きの加速度が、話の途中で急に跳ねるコマの数
    #  (目の幅で割った加速度が .02 を超える、または中央値の 4 倍を超えて .01 以上)
    try:
        e_med = float(np.median([eyed(p) for p in P if p is not None]))   # まばたきで目尻の点がずれるので中央値で割る
        Hh = np.array([p[168] / e_med if p is not None else [np.nan, np.nan] for p in P])
        Hh = np.nan_to_num(Hh, nan=float(np.nanmedian(Hh)))
        acc = np.linalg.norm(np.diff(Hh, 2, axis=0), axis=1)
        med = float(np.median(acc)) + 1e-9
        res["head_jerk"] = int((acc > 0.15).sum())             # 見本(MiniMax)の頭の加速度の最大 .15 を超えるコマ
        # 唇の開き(目の幅の中央値で割る)の 1 コマの変化・加速度。見本 MiniMax は P95 .016・P99 .023、加速度 P95 .014
        gm = np.array([np.linalg.norm(p[13] - p[14]) / e_med if p is not None else np.nan for p in P]); gm = np.nan_to_num(gm, nan=float(np.nanmedian(gm)))
        res["lip_speed_p95"] = round(float(np.percentile(np.abs(np.diff(gm)), 95)), 4)
        res["lip_acc_p95"] = round(float(np.percentile(np.abs(np.diff(gm, 2)), 95)), 4)
        res["head_acc_p95"] = round(float(np.percentile(acc, 95)), 4)
    except Exception:
        pass
    # 2026-12-05: 口の形の系列が替わった回数 と 母音が替わった回数(固定の割り当て)
    try:
        if os.path.exists(pk_path) and a.ref_labels and os.path.exists(a.ref_labels):
            pk_ = json.load(open(pk_path, encoding="utf-8"))
            fm = [x["pose"].split("_")[1][:1] if x["pose"][:1] == "m" and "_" in x["pose"] else "-" for x in pk_]
            fm2 = [f for f in fm if f != "-"]
            nsw = sum(1 for i in range(1, len(fm2)) if fm2[i] != fm2[i - 1])
            rl2 = json.load(open(a.ref_labels, encoding="utf-8")); rl2 = rl2.get("labels", rl2) if isinstance(rl2, dict) else rl2
            vv = [l for l in rl2 if l in "aiueo"]
            nvc = sum(1 for i in range(1, len(vv)) if vv[i] != vv[i - 1])
            res["shape_switches"] = f"{nsw}/{nvc}"
    except Exception as ex:
        res["shape_switches"] = f"err {ex}"
    # ループ10 指摘1: 描画後の唇で止まりを測る(同じポーズでも補間で唇は動く)。内唇の開きと口幅(目の幅で割る)の
    # コマ間の変化が、両方とも測定のぶれ(無音コマの変化の 2σ、下限 .003)より小さいコマが、話し中に続く長さ
    wid = np.array([np.linalg.norm(p[61] - p[291]) / eyed(p) if p is not None else np.nan for p in P])
    wd = np.nan_to_num(wid, nan=np.nanmedian(wid))
    dg, dw = np.abs(np.diff(g)), np.abs(np.diff(wd))
    qq = quiet[1:] & quiet[:-1]
    tg = max(0.003, 2 * float(np.std(dg[qq]))) if qq.sum() > 5 else 0.003
    tw = max(0.003, 2 * float(np.std(dw[qq]))) if qq.sum() > 5 else 0.003
    st_ = np.concatenate([[False], (dg < tg) & (dw < tw)]) & talk
    runs, r = [], 0
    for v in list(st_) + [False]:
        if v:
            r += 1
        else:
            if r: runs.append(r + 1)
            r = 0
    res["render_still_max"] = int(max(runs) if runs else 0); res["render_still_runs6"] = int(sum(1 for x in runs if x >= 6))
    # 目標の口が動く(5 コマのレンジ >=.06)のに、描画の唇の開きがほぼ動かない(レンジ <.01)話し中の窓の数。
    # 声を伸ばして目標も一定の所は止まって正しいので、こちらを「止まる不具合」として見る
    if os.path.exists(dr_path):
        jt_ = np.array(json.load(open(dr_path, encoding="utf-8"))["jaw_t"][:n], float)
        res["render_stuck5"] = int(sum(1 for t in range(min(n, len(jt_)) - 5)
                                       if talk[t:t + 5].all() and np.ptp(jt_[t:t + 5]) >= 0.06 and np.ptp(g[t:t + 5]) < 0.01))
    # 同期の主指標(ループ2): 母音の始まり(台本=声への割り当て。ずらす前) と 口の開き始め の時刻の差
    if os.path.exists(dr_path):
        L0 = np.array(dr["labels"][:n]); V = set("aiueo")
        errs = []; nskip = 0
        for t0 in range(1, len(L0)):
            if L0[t0] in V and L0[t0 - 1] not in V:
                a0 = max(0, t0 - 6); seg_end = t0
                while seg_end + 1 < len(L0) and L0[seg_end + 1] in V and seg_end - t0 < 10:
                    seg_end += 1
                # ループ13: 山は母音の最初の 4 コマ(〜130ms)で取る。区間の後半の強い母音を山にすると、
                # 「ん→い」のような小さな開きの始まりが遅れて判定された(B で +133ms)。変化が .02 未満は測定不能として別に数える
                lo_i = a0 + int(np.argmin(g[a0:t0 + 1])); peak = float(g[t0:min(seg_end, t0 + 3) + 1].max()); val = float(g[lo_i])
                if peak - val < 0.02:
                    nskip += 1
                    continue
                thr = val + 0.2 * (peak - val)
                st_ = next((k for k in range(lo_i, min(n - 1, seg_end + 1)) if g[k] > thr and g[k + 1] > thr), None)
                if st_ is not None:
                    errs.append((st_ - t0) * 1000 / fps)
        if errs:
            e = np.array(errs)
            res["onset_err_list"] = [round(float(x), 1) for x in e]
            res["onset_err_ms"] = dict(count=len(e), unmeasurable=nskip, median=round(float(np.median(e)), 1), abs_median=round(float(np.median(np.abs(e))), 1),
                                       abs_p90=round(float(np.percentile(np.abs(e), 90)), 1),
                                       p10=round(float(np.percentile(e, 10)), 1), p90=round(float(np.percentile(e, 90)), 1))
            extra += (f"| 母音の始まりと口の開き始めの差(ms、-は口が先) | 中央値 {res['onset_err_ms']['median']} / 絶対値の中央値 "
                      f"{res['onset_err_ms']['abs_median']} / 90% {res['onset_err_ms']['abs_p90']}({len(e)} か所) | 絶対値 70ms 以内 |\n")
        # 母音の中央 50% での開き(元写真との差)と、採用ポーズの開き − 目標
        labS = np.array((dr["labels"][1:] + ["SIL"])[:n]); rows_ = []
        pkj = {x["k"]: x for x in pk} if os.path.exists(pk_path) else {}
        for v in "aiueo":
            cen = np.zeros(n, bool); k = 0
            while k < len(labS):
                if labS[k] != v:
                    k += 1; continue
                j = k
                while j + 1 < len(labS) and labS[j + 1] == v:
                    j += 1
                Lr = j - k + 1; cen[k + Lr // 4:j - Lr // 4 + 1] = True; k = j + 1
            if cen.sum() >= 3:
                gg = g[cen] - gap0
                dj = [pkj[k]["pose_jaw"] - pkj[k]["jaw_t"] for k in np.nonzero(cen)[0] if k in pkj]
                rows_.append(f"{v}: p10 {np.percentile(gg, 10):.3f} 中央 {np.median(gg):.3f}" + (f" 採用−目標 {np.median(dj):+.2f}" if dj else ""))
        extra += "| 母音の中央50%の開き | " + " / ".join(rows_) + " | 採用−目標 ≒ 0 |\n"
    json.dump(res, open(os.path.join(ev, "metrics.json"), "w", encoding="utf-8"), indent=1)
    md = f"""# リップシンクの確認: {os.path.basename(work)}

| 項目 | 値 | 目安 |
|---|---|---|
| 同期(ずれ0の相関) | {res['sync_corr_lag0']} | 0.6 以上 |
| 同期(最良の相関 / ずれ) | {res['sync_corr_best']} / {res['sync_best_lag_frames']} コマ(+は口が先) | ずれ 0〜2 |
| 声が無いとき口が閉じている割合 | {res['closed_when_quiet']} | 0.8 以上 |
| 声があるとき口が開いている割合 | {res['open_when_talking']} | 0.7 以上 |
| 口のぱたぱた(平均の3倍超 / 差8超) | {res['mouth_jumps']} / {res['mouth_jumps_abs8']} コマ / 平均差 {res['mouth_diff_mean']} | 少ないほど良い |
| 目・鼻の鮮明さ(元の写真比) | {res['sharp_ratio_eyes_nose']} | 0.8 以上 |
| 上唇の上の暗い帯(中央値 / 90%) | {res['upper_band_dark']} / {res['upper_band_dark_p90']}(元 {res['upper_band_dark_source']}) | 元の写真に近いほど良い |
| 顔が見つかったコマ | {res['face_found']} | 1.0 |
{extra}
画像: `eval/sheet.png`(口まわりの連続12コマ×3か所＋元の写真)、`eval/curve.png`(声と口の開き)
"""
    open(os.path.join(ev, "report.md"), "w", encoding="utf-8").write(md)
    print(md)


if __name__ == "__main__":
    main()
