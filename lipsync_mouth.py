"""人物層づくり: 元の動画はそのまま流し、唇まわりだけを母音の口に差し替えて、
グリーンを抜いた「透過の人物層」(ProRes 4444 の .mov と、Web 用の .webm)を書き出す。
背景・音声との合成は composite.py で行う(層を分けたまま持つ。cel-layer-anime スキルの考え方)。

前提:
  1. 元動画は最初に口を閉じ、「あ・い・う・え・お」を順に伸ばして言っている
  2. 先に greenlip.py で、元動画と同じ fps のタイムシートを作る
       python greenlip/greenlip.py analyze --mode vowel --video 元.mp4 --work work
       python greenlip/greenlip.py sync --audio 音声.wav --text "台詞" --fps 24 --work work
使い方 (mediapipe が動く専用環境 ~/.venvs/lipsync の python で実行する):
  python lipsync_mouth.py --video 元.mp4 --out 層/seriha_person.mov

黙っている土台の動画がある場合(おすすめ。cel-layer-anime スキルの 10):
  python lipsync_mouth.py --video あいうえお.mp4 --base 黙っている.mp4 --out 層/seriha_person_v3.mov
  土台の体・頭・まばたきはそのまま流し、口の素材の動画から「唇とあご」を貼る。
  あごは声に合わせてだけ動く。閉じの口は土台の口をそのまま使う(--closed-from mouth で素材の閉じ口)。
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
MODEL = HERE / "greenlip" / "models" / "face_landmarker.task"

# 位置合わせに使う、口を動かしても動きにくい点(目・鼻筋・鼻先・顔の横)
STABLE = [33, 133, 362, 263, 168, 6, 197, 195, 4, 1, 127, 356]
# 唇の外周。この内側とすぐ周りだけを差し替える(あご・首・髪は元の映像のまま)
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
# 土台モードで貼る「唇とあご」: あごの線(えらの少し内側〜あご先〜反対側)と、頬の下・鼻の下
JAW = [58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288]
LOWER_FACE = JAW + [427, 327, 2, 98, 207]


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        sys.exit(f"動画を読めません: {path}")
    return frames, fps


def landmarks(frames, fps):
    # モデルはバイト列で渡す(日本語パスでも読めるように)
    opt = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    out = []
    with vision.FaceLandmarker.create_from_options(opt) as det:
        for i, f in enumerate(frames):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            r = det.detect_for_video(img, int(i * 1000 / fps))
            if not r.face_landmarks:
                sys.exit(f"{i} コマ目で顔が見つかりません")
            h, w = f.shape[:2]
            out.append(np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]], np.float32))
    return np.array(out)


def pick_donors(P):
    """母音ごとに、口の形が一番それらしいコマを自動で選ぶ"""
    dist = lambda a, b: np.linalg.norm(P[:, a] - P[:, b], axis=1)
    op = dist(13, 14) / dist(61, 291)          # 開き(内側の唇の間 ÷ 口の幅)
    wd = dist(61, 291) / dist(33, 263)         # 幅(口の幅 ÷ 目尻の間)
    wide = wd > np.percentile(wd, 55)
    narrow = wd < np.percentile(wd, 20)
    closed = int(np.argmin(op + 0.3 * np.abs(wd - np.median(wd))))

    def near(mask, target):
        idx = np.nonzero(mask)[0]
        return int(idx[np.argmin(np.abs(op[idx] - target))])

    a = near(wide, np.percentile(op[wide], 97))
    o = near(narrow, np.percentile(op[narrow], 90))
    u = near(narrow, np.percentile(op[narrow], 20))
    i = near(wide, 0.37 * op[a])
    e = near(wide, 0.80 * op[a])
    half = near(~narrow & (wd > wd[closed]), 0.40 * op[a])
    donors = dict(closed=closed, half=half, a=a, i=i, u=u, e=e, o=o)
    for k, j in donors.items():
        print(f"  {k:6s}: {j:3d} コマ目 (開き {op[j]:.2f} / 幅 {wd[j]:.2f})")
    return donors


def skill_donors(P, cels_path, video, fps):
    """cel-layer-anime スキルの決まりで口のコマを選ぶ。
    - あ・い・う・え・お: greenlip.py analyze が選んだコマ(声が伸びた区間の真ん中60%から、声の響きで照合済み)
    - 閉じ: 声が出ていないコマのうち、唇の間が一番狭いコマ
    - 半開き: 閉じと「あ」の中間の開きのコマ
    候補(同じ口の形の別のコマ)も、母音は同じ母音の区間の真ん中60%、閉じは声が出ていないコマに限る"""
    sys.path.insert(0, str(HERE / "greenlip"))
    import greenlip as g
    cels = json.loads(Path(cels_path).read_text(encoding="utf-8"))["cels"]
    dist = lambda a, b: np.linalg.norm(P[:, a] - P[:, b], axis=1)
    op = dist(13, 14) / dist(61, 291)
    wd = dist(61, 291) / dist(33, 263)
    n = len(P)
    y, sr = g.load_audio(video)
    lv = g.speech_level(y, sr, fps, lead=0)
    lv = np.concatenate([lv, np.zeros(max(0, n - len(lv)))])[:n]
    t = np.arange(n) / fps
    segs = g.find_sustained(lv, t, 0.35)
    order = "aiueo"
    segs = segs[:len(segs) // len(order) * len(order)]
    mid = {v: np.zeros(n, bool) for v in order}
    for k, (a, b) in enumerate(segs):
        L = b - a + 1
        mid[order[k % len(order)]][a + L // 5:b - L // 5 + 1] = True
    quiet = lv < 0.03

    donors = {v: int(cels[v]["src_frame"]) for v in order}
    q = np.nonzero(quiet)[0]
    donors["closed"] = int(q[np.argmin(op[q] + 0.3 * np.abs(wd[q] - np.median(wd)))])
    mid_any = np.nonzero(~quiet & (wd >= np.percentile(wd, 30)))[0]
    target = (op[donors["closed"]] + op[donors["a"]]) / 2
    donors["half"] = int(mid_any[np.argmin(np.abs(op[mid_any] - target))])

    cands = {}
    for name, j in donors.items():
        shape = (np.abs(op - op[j]) <= (0.012 if name == "closed" else 0.05)) & (np.abs(wd - wd[j]) <= 0.03)
        where = mid[name] if name in mid else (quiet if name == "closed" else np.ones(n, bool))
        c = np.nonzero(shape & where)[0]
        cands[name] = np.union1d(c, [j]).astype(int)
        src = "声の区間の真ん中60%" if name in mid else ("声が出ていないコマ" if name == "closed" else "閉じと「あ」の中間")
        print(f"  {name:6s}: {j:3d} コマ目 (開き {op[j]:.2f} / 幅 {wd[j]:.2f}) 候補 {len(cands[name])} コマ [{src}]")
    return donors, cands


def pose_error(pd, pt):
    """顔の点 pd を pt に重ねた時の、ずれの大きさ(小さいほど向きが近い)。別の動画どうしでも使える"""
    M, _ = cv2.estimateAffinePartial2D(pd[STABLE], pt[STABLE], method=cv2.LMEDS)
    if M is None:
        return 1e9
    return float(np.linalg.norm(cv2.transform(pd[None, STABLE], M)[0] - pt[STABLE], axis=1).mean())


def donor_candidates(P, donors):
    """代表コマと口の形がほぼ同じコマを、母音ごとの候補にする(目を閉じたコマも口だけ使うので可)"""
    dist = lambda a, b: np.linalg.norm(P[:, a] - P[:, b], axis=1)
    op = dist(13, 14) / dist(61, 291)
    wd = dist(61, 291) / dist(33, 263)
    out = {}
    for name, j in donors.items():
        tol = 0.012 if name == "closed" else 0.03
        out[name] = np.nonzero((np.abs(op - op[j]) <= tol) & (np.abs(wd - wd[j]) <= 0.02))[0]
        print(f"  {name:6s}: 候補 {len(out[name])} コマ")
    return out


def plan(P, seq, base_ids, cands, PB=None):
    """同じ口が続く区間ごとに、顔の向きが一番近い候補を1つ選ぶ(区間内で変えるとチラつくため)。
    PB は土台の動画の顔の点(省略時は口の素材と同じ動画を土台にする)"""
    PB = P if PB is None else PB
    picks, k = [], 0
    while k < len(seq):
        j = k
        while j + 1 < len(seq) and seq[j + 1] == seq[k]:
            j += 1
        err = [np.mean([pose_error(P[d], PB[t]) for t in base_ids[k:j + 1]]) for d in cands[seq[k]]]
        picks += [int(cands[seq[k]][int(np.argmin(err))])] * (j - k + 1)
        k = j + 1
    return picks


def swap_mouth(base, pb, donor, pd):
    """donor の口〜あごを、base の顔の位置・大きさ・傾きに合わせて貼る"""
    M, _ = cv2.estimateAffinePartial2D(pd[STABLE], pb[STABLE], method=cv2.LMEDS)
    if M is None:
        return base
    h, w = base.shape[:2]
    warped = cv2.warpAffine(donor, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    moved = cv2.transform(pd[None, LIPS], M)[0]
    # 元の口と貼る口の両方を覆う
    hull = cv2.convexHull(np.vstack([pb[LIPS], moved]).astype(np.int32))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    face_w = float(np.linalg.norm(pb[33] - pb[263]))
    k = int(face_w * 0.11) | 1
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), face_w * 0.035)[..., None]
    # 境目の周りの色の差をならす
    ring = (cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0) & (cv2.erode(mask, np.ones((15, 15), np.uint8)) == 0)
    skin = ring & (base.mean(2) > 120) & (warped.mean(2) > 120)      # 髪などの暗い画素は色合わせに使わない
    if skin.sum() < 50:
        skin = ring
    diff = np.median(base[skin].astype(np.float32) - warped[skin].astype(np.float32), axis=0)
    patch = np.clip(warped.astype(np.float32) + diff, 0, 255)
    return (patch * soft + base.astype(np.float32) * (1 - soft)).astype(np.uint8)


def swap_lower_face(base, pb, donor, pd):
    """土台モード: donor の唇とあご(鼻の下〜あご先)を、base の顔に合わせて貼る。
    位置・大きさ・傾きは目と鼻の点で合わせ、色の差は境目の肌でならす"""
    M, _ = cv2.estimateAffinePartial2D(pd[STABLE], pb[STABLE], method=cv2.LMEDS)
    if M is None:
        return base
    h, w = base.shape[:2]
    warped = cv2.warpAffine(donor, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    moved = cv2.transform(pd[None, LOWER_FACE], M)[0]
    # 土台のあごと、貼るあご(口を開けると下がる)の両方を覆う
    hull = cv2.convexHull(np.vstack([pb[LOWER_FACE], moved]).astype(np.int32))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    face_w = float(np.linalg.norm(pb[33] - pb[263]))
    k = int(face_w * 0.06) | 1
    mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), face_w * 0.045)[..., None]
    r = int(face_w * 0.08) | 1
    ring = (cv2.dilate(mask, np.ones((r, r), np.uint8)) > 0) & (cv2.erode(mask, np.ones((r, r), np.uint8)) == 0)
    skin = ring & (base.mean(2) > 120) & (warped.mean(2) > 120) & (base[..., 1] < base[..., 2] + 40)  # 髪・緑は除く
    if skin.sum() < 50:
        skin = ring
    diff = np.median(base[skin].astype(np.float32) - warped[skin].astype(np.float32), axis=0)
    patch = np.clip(warped.astype(np.float32) + diff, 0, 255)
    return (patch * soft + base.astype(np.float32) * (1 - soft)).astype(np.uint8)


def pingpong(n, T):
    """土台のコマを 0,1,…,n-1,n-2,…,1,0,1,… の順に並べる(黙っている動画なので、あごに合わせて選ぶ必要がない)"""
    if n == 1:
        return [0] * T
    cyc = list(range(n)) + list(range(n - 2, 0, -1))
    return [cyc[k % len(cyc)] for k in range(T)]


def choose_base(P, seq, donors, jaw_weight):
    """出力の各コマに使う元動画のコマを選ぶ。
    基本は1コマずつ進め(端では折り返す)、あごの開きが出したい口に近いコマを通るよう、
    進む速さ(止まる/1コマ/2コマ)と向きを動的計画法で決める"""
    n, T = len(P), len(seq)
    dist = lambda a, b: np.linalg.norm(P[:, a] - P[:, b], axis=1)
    jaw = dist(13, 14) / dist(33, 263)                       # 唇の間の開き(顔の大きさで割る)
    want = np.array([jaw[donors[s]] for s in seq])
    # 状態 = (コマ番号, 向き)。向き 0=順再生 1=逆再生
    INF = 1e18
    D = np.full((n, 2), INF)
    D[:, 0] = jaw_weight * np.abs(jaw - want[0]) + np.arange(n) * 0.02   # 最初は頭の方から始めやすく
    back = np.zeros((T, n, 2, 2), np.int32)
    step_cost = {1: 0.0, 0: 0.35, 2: 0.25}
    for k in range(1, T):
        E = jaw_weight * np.abs(jaw - want[k])
        nd = np.full((n, 2), INF)
        for b in range(n):
            for dr in (0, 1):
                c0 = D[b, dr]
                if c0 >= INF:
                    continue
                sgn = 1 if dr == 0 else -1
                for s, sc in step_cost.items():
                    nb = b + sgn * s
                    if 0 <= nb < n and c0 + sc + E[nb] < nd[nb, dr]:
                        nd[nb, dr] = c0 + sc + E[nb]; back[k, nb, dr] = (b, dr)
                nb = b - sgn                                 # 折り返す(動きが逆向きになる)
                if 0 <= nb < n and c0 + 0.8 + E[nb] < nd[nb, 1 - dr]:
                    nd[nb, 1 - dr] = c0 + 0.8 + E[nb]; back[k, nb, 1 - dr] = (b, dr)
        D = nd
    b, dr = np.unravel_index(int(np.argmin(D)), D.shape)
    path = [0] * T
    for k in range(T - 1, -1, -1):
        path[k] = int(b)
        if k:
            b, dr = back[k, b, dr]
    before = np.mean(np.abs(jaw[np.arange(T) % n] - want))
    after = np.mean(np.abs(jaw[path] - want))
    holds = sum(path[k] == path[k - 1] for k in range(1, T))
    print(f"  あごの開きのずれ(平均): 順番どおり {before:.3f} → 選び直し {after:.3f} / 止めたコマ {holds}")
    return path


# タイムシートの絵の名前 → 口の形。まばたきは元動画の目をそのまま使うので口は閉じ、
# cel 方式の「開き」は「あ」で代用する
LABEL = {"blink": "closed", "open": "a"}


def person_layer(frame, key, g, choke):
    """グリーンを抜いて、縁の緑を除いた RGBA にする(抜き方は greenlip.py と同じ)"""
    a = g.chroma_alpha(frame, key, 26, 50)
    if choke > 0:                                   # 縁の緑が混じった画素を削る
        k = 2 * choke + 1
        a = cv2.GaussianBlur(cv2.erode(a, np.ones((k, k), np.uint8)), (3, 3), 0)
    rgb = g.despill(frame, a)
    return np.dstack([cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), (a * 255).astype(np.uint8)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="口の素材の動画(あいうえお を伸ばして言う、声入り)")
    ap.add_argument("--base", help="黙っている土台の動画。付けると体・頭はこの動画のまま、唇とあごを貼る")
    ap.add_argument("--closed-from", choices=["base", "mouth"], default="base",
                    help="土台モードの閉じの口: base=土台の口のまま(既定) / mouth=口の素材の閉じ口を貼る")
    ap.add_argument("--timesheet", default="work/timesheet.json")
    ap.add_argument("--cels", help="greenlip.py analyze の cels.json(省略時はタイムシートと同じフォルダ)")
    ap.add_argument("--out", required=True, help="人物層の .mov(同じ名前の .webm と .json も作る)")
    ap.add_argument("--jaw-weight", type=float, default=6.0,
                    help="元動画のコマを選ぶ時に、あごの開きを合わせる強さ")
    ap.add_argument("--choke", type=int, default=2, help="キャラの縁を内側に削る幅(px)。緑の縁が残る時は上げる")
    ap.add_argument("--no-webm", action="store_true", help="Web 用の .webm を作らない")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    out = Path(args.out).with_suffix(".mov")
    webm, info = out.with_suffix(".webm"), out.with_suffix(".json")
    for f in (out, info) + (() if args.no_webm else (webm,)):
        if f.exists():
            sys.exit(f"出力先が既にあります。別の名前にしてください: {f}")
    ts = json.loads(Path(args.timesheet).read_text(encoding="utf-8"))
    frames, fps = read_video(args.video)
    if abs(ts["fps"] - fps) > 0.01:
        sys.exit(f"タイムシートの fps ({ts['fps']}) を元動画 ({fps}) に合わせてください")
    P = landmarks(frames, fps)
    cels = Path(args.cels) if args.cels else Path(args.timesheet).with_name("cels.json")
    if cels.exists():
        print(f"口のコマ: スキルの選び方({cels})")
        donors, cands = skill_donors(P, cels, args.video, fps)
    else:
        print("※ cels.json が無いので、口の形だけで選びます(声の区間で照合されません)")
        donors = pick_donors(P)
        cands = None
    seq =[LABEL.get(Path(c).stem, Path(c).stem) for c in ts["seq"]]
    unknown = sorted(set(seq) - set(donors))
    if unknown:
        sys.exit(f"タイムシートに知らない口の名前があります: {unknown}")
    cands = cands if cands is not None else donor_candidates(P, donors)
    if args.base:
        bframes, bfps = read_video(args.base)
        if abs(bfps - fps) > 0.01:
            sys.exit(f"土台の動画の fps ({bfps}) を口の素材 ({fps}) に合わせてください")
        if bframes[0].shape != frames[0].shape:
            print(f"  ※ 土台 {bframes[0].shape[1]}x{bframes[0].shape[0]} と口の素材 "
                  f"{frames[0].shape[1]}x{frames[0].shape[0]} の大きさが違います(顔の点で合わせます)")
        PB = landmarks(bframes, fps)
        base_ids = pingpong(len(bframes), len(seq))
        print(f"  土台: {args.base} ({len(bframes)} コマを往復して {len(seq)} コマに)")
        picks = plan(P, seq, base_ids, cands, PB)
        keep = [args.closed_from == "base" and s == "closed" for s in seq]
    else:
        base_ids = choose_base(P, seq, donors, args.jaw_weight)
        picks = plan(P, seq, base_ids, cands)
        bframes, PB, keep = frames, P, [False] * len(seq)

    sys.path.insert(0, str(HERE / "greenlip"))
    import greenlip as g
    key = g.estimate_key(bframes[0])
    h, w = bframes[0].shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-n", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16",
           "-vendor", "apl0", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t, d, kp in zip(base_ids, picks, keep):
        if kp:
            f = bframes[t]
        elif args.base:
            f = swap_lower_face(bframes[t], PB[t], frames[d], P[d])
        else:
            f = swap_mouth(frames[t], P[t], frames[d], P[d])
        proc.stdin.write(person_layer(f, key, g, args.choke).tobytes())
    proc.stdin.close()
    if proc.wait():
        sys.exit("人物層(.mov)の書き出しに失敗しました")
    if not args.no_webm:
        r = subprocess.run(["ffmpeg", "-n", "-v", "error", "-i", str(out), "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
                            "-b:v", "0", "-crf", "24", "-auto-alt-ref", "0", "-row-mt", "1", str(webm)])
        if r.returncode:
            sys.exit("人物層(.webm)の書き出しに失敗しました")
    info.write_text(json.dumps(dict(fps=fps, size=[w, h], frames=len(seq), source=str(args.video),
                                    base=str(args.base) if args.base else None,
                                    mouth=seq, base_frame=base_ids,
                                    mouth_frame=[None if kp else d for d, kp in zip(picks, keep)]),
                               ensure_ascii=False),
                    encoding="utf-8")
    print(f"人物層: {out}" + ("" if args.no_webm else f" / {webm}") + f"  {w}x{h} {fps}fps {len(seq) / fps:.2f}s")


if __name__ == "__main__":
    main()
