#!/usr/bin/env python3
"""
greenlip.py — グリーンバックで話しているキャラ動画から口パク用のコマを自動で選び、
TTS 音声に合わせて背景と合成し、口パク付きの動画を書き出す。

  analyze : 動画 → フレーム → クロマキー切り抜き → 口・目・頭の位置を数値化 → 使うコマを選ぶ
  sync    : TTS 音声 → コマごとの口の開き → タイムシート(どのコマにどの絵を出すか)
  render  : 背景(画像/動画) + 選んだコマ + タイムシート + 音声 → MP4
  all     : 上の3つを続けて実行

例:
  python3 greenlip.py all --video talk_gb.mp4 --audio tts.wav --bg street.mp4 --out out.mp4 --track
"""
import argparse, json, math, os, random, subprocess, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
ANALYSIS_W = 640                      # 解析は幅640pxに縮小して行う(書き出しは原寸)


# =====================================================================================
#  1. クロマキー
# =====================================================================================
def estimate_key(frame):
    """画面の上端・左右端からグリーンの色(YCrCbのCr,Cb)を推定"""
    h, w = frame.shape[:2]
    b = max(4, min(h, w) // 30)
    strips = np.concatenate([frame[:b].reshape(-1, 3), frame[:, :b].reshape(-1, 3), frame[:, -b:].reshape(-1, 3)])
    ycc = cv2.cvtColor(strips.reshape(-1, 1, 3), cv2.COLOR_BGR2YCrCb).reshape(-1, 3).astype(np.float32)
    return np.median(ycc[:, 1:], axis=0)


def chroma_alpha(frame, key, t1=22.0, t2=42.0):
    """グリーンからの色差で柔らかいアルファを作り、小さなゴミを消す"""
    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    d = np.hypot(ycc[..., 1] - key[0], ycc[..., 2] - key[1])
    a = np.clip((d - t1) / (t2 - t1), 0, 1)
    m = (a > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = np.zeros(n, np.uint8)
        keep[1:] = areas >= max(64, areas.max() * 0.02)
        km = keep[lab]
        km = cv2.dilate(km, np.ones((5, 5), np.uint8))
        # 人物の内側の穴(グリーンに近い色の服など)を埋める
        filled = km.copy()
        ff = np.zeros((km.shape[0] + 2, km.shape[1] + 2), np.uint8)
        cv2.floodFill(filled, ff, (0, 0), 1)
        holes = (filled == 0)
        a = a * km
        a[holes & (km == 0)] = 0
    return cv2.GaussianBlur(a, (3, 3), 0)


def despill(frame, a, strength=1.0):
    """縁に乗ったグリーンの色かぶりを抑える(Gを max(R,B) までに制限)"""
    f = frame.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    lim = np.maximum(r, b)
    if os.environ.get("GREENLIP_EDGEAVG", "1") != "0":
        # 縁の帯では G を (R+B)/2 までに抑える(max(R,B) までだと髪の束がオリーブ色に残った)
        K = int(os.environ.get("GREENLIP_EDGEBAND", "41"))           # 縁から 20px(髪の束が縁の内側まで緑を含む)
        band = cv2.dilate((a < 0.98).astype(np.uint8), np.ones((K, K), np.uint8)) > 0
        lim = np.where(band, np.minimum(lim, (r + b) / 2 + 6), lim)
    spill = np.maximum(0, g - lim)
    # 2026-12-05 47.png: 細い髪の束は a=1 でも緑の照り返しが残る(0.6 では最大 +61)。縁から 8px の帯は全力で抑える
    edge = cv2.dilate((a < 0.98).astype(np.uint8), np.ones((int(os.environ.get("GREENLIP_EDGEBAND", "41")),) * 2, np.uint8)) > 0
    w = strength * np.where(edge, 1.0, 0.6)
    f[..., 1] = g - spill * w
    return np.clip(f, 0, 255).astype(np.uint8)


def cutout(frame, key, args):
    a = chroma_alpha(frame, key, args.key_t1, args.key_t2)
    if os.environ.get("GREENLIP_GEXCESS", "1") != "0":
        # 2026-12-05 47.png: 暗い緑・くすんだ緑(例 BGR 36,215,52)は CrCb の距離ではキーから遠く、不透明度 .88 で残った。
        # 緑が max(R,B) をどれだけ上回るかでも透明にする(髪の照り返し程度 +20 までは残す)
        f = frame.astype(np.float32)
        ex = f[..., 1] - np.maximum(f[..., 0], f[..., 2])
        a = np.minimum(a, np.clip(1 - (ex - 20) / 60, 0, 1)).astype(np.float32)
    rgb = despill(frame, a, args.despill)
    return np.dstack([rgb, (a * 255).astype(np.uint8)])


# =====================================================================================
#  2. 顔の計測(ランドマーク / ROI の2方式)
# =====================================================================================
class Landmarker:
    """実写の人向け: Haar で顔検出 → LBF で68点"""
    def __init__(self):
        haar = os.path.join(MODELS, "haar_face.xml")
        lbf = os.path.join(MODELS, "lbfmodel.yaml")
        if not (os.path.exists(haar) and os.path.exists(lbf)):
            raise FileNotFoundError("models/ に haar_face.xml と lbfmodel.yaml がありません")
        # OpenCV は日本語を含むパスを開けないことがあるので、英数字だけのフォルダへ写して読む
        if not (haar + lbf).isascii():
            import shutil, tempfile
            tmp = os.path.join(tempfile.gettempdir(), "greenlip_models")
            os.makedirs(tmp, exist_ok=True)
            for src in (haar, lbf):
                dst = os.path.join(tmp, os.path.basename(src))
                if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
                    shutil.copyfile(src, dst)
            haar, lbf = os.path.join(tmp, "haar_face.xml"), os.path.join(tmp, "lbfmodel.yaml")
            if not (haar + lbf).isascii():
                raise RuntimeError(f"英数字だけの一時フォルダがありません: {tmp}")
        self.det = cv2.CascadeClassifier(haar)
        if self.det.empty():
            raise RuntimeError(f"顔検出モデルを読めません: {haar}")
        self.fm = cv2.face.createFacemarkLBF()
        self.fm.loadModel(lbf)
        self.last = None

    def __call__(self, gray):
        h, w = gray.shape
        faces = self.det.detectMultiScale(gray, 1.1, 5, minSize=(w // 12, w // 12))
        if len(faces) == 0:
            if self.last is None:
                return None
            faces = np.array([self.last])           # 一瞬見失ったら直前の顔枠で当てる
        f = max(faces, key=lambda r: r[2] * r[3])
        self.last = f
        ok, lms = self.fm.fit(gray, np.array([f], dtype=np.int32))
        return np.asarray(lms[0], np.float32).reshape(-1, 2) if ok else None


def lm_metrics(p):
    """68点から 口の開き / 目の開き / 頭の位置・大きさ・傾き"""
    d = lambda i, j: float(np.linalg.norm(p[i] - p[j]))
    mouth_w = d(48, 54) + 1e-6
    mouth = (d(61, 67) + d(62, 66) + d(63, 65)) / 3 / mouth_w
    ear = lambda a: (d(a + 1, a + 5) + d(a + 2, a + 4)) / (2 * d(a, a + 3) + 1e-6)
    eye = (ear(36) + ear(42)) / 2
    le, re = p[36:42].mean(0), p[42:48].mean(0)
    scale = float(np.linalg.norm(re - le))
    roll = math.degrees(math.atan2(re[1] - le[1], re[0] - le[0]))
    nose = p[27:36].mean(0)
    return dict(mouth=mouth, eye=eye, hx=float(nose[0]), hy=float(nose[1]), scale=scale, roll=roll)


STABLE_PTS = [17, 21, 22, 26, 27, 28, 29, 30, 31, 35, 36, 39, 42, 45]   # 口・あご以外(位置合わせ用)


def dark_ratio(gray, rect, ref_level):
    x, y, w, h = rect
    patch = gray[max(0, y):y + h, max(0, x):x + w]
    if patch.size == 0:
        return 0.0
    return float((patch < ref_level).mean())


def head_shift(alpha_small, ref_head):
    """頭まわりのシルエットで位相相関 → 基準コマからのずれ(dx,dy)"""
    (x, y, w, h), ref_patch, win = ref_head
    patch = alpha_small[y:y + h, x:x + w].astype(np.float32)
    if patch.shape != ref_patch.shape:
        return 0.0, 0.0
    (dx, dy), _ = cv2.phaseCorrelate(ref_patch * win, patch * win)
    return float(dx), float(dy)


def parse_rect(s, sc):
    if not s:
        return None
    x, y, w, h = [float(v) for v in s.split(",")]
    return tuple(int(round(v * sc)) for v in (x, y, w, h))



def roi_score(stack, rect, thr, weight=None):
    """ROI の中で 暗い画素(口の中・瞳)が占める割合。weight があれば重み付き"""
    x, y, w, h = rect
    p = stack[:, max(0, y):y + h, max(0, x):x + w] < thr
    if weight is None:
        return p.reshape(len(stack), -1).mean(1)
    wt = weight[:p.shape[1], :p.shape[2]]
    return (p * wt).reshape(len(stack), -1).sum(1) / (wt.sum() + 1e-9)


def _blob_box(m, seed=None, top=1):
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    if seed is not None:
        ids = [lab[seed]] if lab[seed] else []
    else:
        ids = list(np.argsort(-st[1:, cv2.CC_STAT_AREA])[:top] + 1)
    if not ids:
        return None
    xs = [st[k, 0] for k in ids]; ys = [st[k, 1] for k in ids]
    xe = [st[k, 0] + st[k, 2] for k in ids]; ye = [st[k, 1] + st[k, 3] for k in ids]
    return min(xs), min(ys), max(xe) - min(xs), max(ye) - min(ys)


def _pad(box, f, shape):
    x, y, w, h = box; px, py = int(w * f) + 2, int(h * f) + 2
    x0, y0 = max(0, x - px), max(0, y - py); x1, y1 = min(shape[1], x + w + px), min(shape[0], y + h + py)
    return x0, y0, x1 - x0, y1 - y0


def auto_roi(stack, alpha, level):
    """口 = 声が大きいほど暗くなる場所 / 目 = 口より上で、ときどき大きく変わる場所"""
    D = 255.0 - stack.astype(np.float32)
    z = (level - level.mean()) / (level.std() + 1e-6)
    Dm, Ds = D.mean(0), D.std(0) + 1e-3
    corr = np.tensordot(z, D - Dm, axes=(0, 0)) / len(z) / Ds
    inside = cv2.erode((alpha > 0.9).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    corr = cv2.GaussianBlur(corr * inside * (Ds > 4), (0, 0), 1.5)
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = float(corr[py, px])
    if peak < 0.2:
        return None
    mb = _blob_box(corr > 0.4 * peak, seed=(py, px))
    mouth = _pad(mb, 0.35, corr.shape)
    x, y, w, h = mouth
    mw = np.clip(corr[y:y + h, x:x + w], 0, None) + 0.05 * peak

    # 目: 口の上側だけを見る。声と連動する画素は除く
    sd = Ds * inside
    sd[max(0, y - max(4, h // 3)):, :] = 0
    sd[np.abs(corr) > 0.3 * peak] = 0
    sd = cv2.GaussianBlur(sd, (0, 0), 1.2)
    eye = ew = None
    if sd.max() > 6:
        eb = _blob_box(sd > 0.5 * sd.max(), top=2)
        if eb:
            eye = _pad(eb, 0.25, sd.shape)
            ex, ey, eww, ehh = eye                     # 縦は広めに(まばたきで形が大きく変わるため)
            eye = _pad((ex, ey, eww, ehh), 0.0, sd.shape)
            eye = (ex, max(0, ey - ehh // 3), eww, min(sd.shape[0] - max(0, ey - ehh // 3), ehh + 2 * (ehh // 3)))
            ex, ey, eww, ehh = eye
            ew = sd[ey:ey + ehh, ex:ex + eww] / sd.max() + 0.05
    return mouth, mw, eye, ew


# =====================================================================================
#  3. analyze: 計測 → コマ選択 → 位置合わせ → 書き出し
# =====================================================================================
def analyze(args):
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"動画を開けません: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = ANALYSIS_W / W0
    sz = (ANALYSIS_W, int(round(H0 * sc)))
    os.makedirs(args.work, exist_ok=True)

    lmk = None
    if args.face in ("auto", "landmark") and not args.mouth:
        try:
            lmk = Landmarker()
        except Exception as e:
            print("ランドマーク方式を使えません:", e)
    sh = sc * 0.5                                         # ROI 計測は解析サイズの半分で行う
    hsz = (sz[0] // 2, sz[1] // 2)

    rows, grays, key, ref_head, ref_alpha = [], [], None, None, None
    i = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        i += 1
        if i % args.step:
            continue
        if key is None:
            key = estimate_key(fr)
        small = cv2.resize(fr, sz, interpolation=cv2.INTER_AREA)
        a = chroma_alpha(small, key, args.key_t1, args.key_t2)
        if a.mean() < 0.005:
            continue
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        row = dict(i=i, t=i / fps, sharp=float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        # 頭のシルエット(上側45%)を基準にした位置ずれ
        if ref_head is None:
            ys, xs = np.nonzero(a > 0.5)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            rect = (int(x0), int(y0), int(x1 - x0 + 1), max(16, int((y1 - y0) * 0.45)))
            ref_patch = a[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]].astype(np.float32)
            ref_head = (rect, ref_patch, cv2.createHanningWindow((rect[2], rect[3]), cv2.CV_32F))
            ref_alpha = cv2.resize(a, hsz, interpolation=cv2.INTER_AREA)
        dx, dy = head_shift(a, ref_head)
        row.update(dx=dx, dy=dy)
        if lmk is not None:
            pts = lmk(gray)
            if pts is not None:
                row["pts"] = pts.tolist(); row["lm"] = lm_metrics(pts)
        # 頭のずれを打ち消して基準コマに重ねた半分サイズのグレー(ROI 計測用)
        g2 = cv2.resize(gray, hsz, interpolation=cv2.INTER_AREA)
        grays.append(cv2.warpAffine(g2, np.float32([[1, 0, -dx / 2], [0, 1, -dy / 2]]), hsz, borderMode=cv2.BORDER_REPLICATE))
        rows.append(row)
    cap.release()
    if len(rows) < 8:
        sys.exit("キャラが写っているコマが少なすぎます(グリーンバックの抜けを --key-t1/--key-t2 で調整してください)")

    # 元動画に入っている声(口の動きの答え合わせに使う)
    level = None; src_audio = None
    try:
        y, sr = load_audio(args.video)
        if len(y) > sr * 0.5 and np.abs(y).max() > 1e-3:
            lv = speech_level(y, sr, fps, lead=0)
            level = np.array([lv[min(len(lv) - 1, r["i"])] for r in rows])
            src_audio = (y, sr)
    except Exception:
        pass

    method = "roi"
    lm_ok = [k for k, r in enumerate(rows) if "lm" in r]
    if lmk is not None and len(lm_ok) >= 0.6 * len(rows):
        if level is not None:
            c = float(np.corrcoef([rows[k]["lm"]["mouth"] for k in lm_ok], level[lm_ok])[0, 1])
            print(f"顔ランドマーク: {len(lm_ok)}コマで検出 / 口の開きと元の声の相関 {c:.2f}")
            if c >= args.min_corr or args.face == "landmark":
                method = "lm"
            else:
                print("→ 口の動きと声が合わないので、ランドマークは使わず ROI 方式に切り替えます(アニメ顔などで起きます)")
        else:
            print("※ 元動画に音声が無いのでランドマークの答え合わせができません。そのまま使います")
            method = "lm"

    if method == "lm":
        rows = [rows[k] for k in lm_ok]
        for r in rows:
            r.update(r.pop("lm")); r["src"] = "lm"
    else:
        stack = np.stack(grays)
        mouth_roi, eye_roi = parse_rect(args.mouth, sh), parse_rect(args.eyes, sh)
        mw = ew = None
        if mouth_roi is None:
            if level is None:
                snap_grid(args)
                sys.exit("顔ランドマークも元の声も使えないため、口の位置を自動で探せません。"
                         "--mouth x,y,w,h --eyes x,y,w,h を指定してください"
                         f"({args.work}/ref_grid.png に座標の目盛り付きのコマを書き出しました)")
            found = auto_roi(stack, ref_alpha, level)
            if found is None:
                snap_grid(args)
                sys.exit("声と連動して動く場所(口)が見つかりませんでした。--mouth / --eyes で指定してください")
            mouth_roi, mw, eye_found, ew = found
            if eye_roi is None:
                eye_roi = eye_found
            else:
                ew = None
            tofull = lambda r_: ",".join(str(int(round(v / sh))) for v in r_) if r_ else "なし"
            print(f"自動で見つけた範囲(原寸) 口={tofull(mouth_roi)}  目={tofull(eye_roi)}")
        rr = ref_head[0]
        rx, ry, rw, rh = [int(v / 2) for v in rr]
        face = stack[0][ry:ry + rh, rx:rx + rw][ref_alpha[ry:ry + rh, rx:rx + rw] > 0.9]
        thr = float(np.percentile(face, 60)) * args.dark          # 肌(顔の明るい側)より十分暗い画素
        M = roi_score(stack, mouth_roi, thr, mw)
        E = roi_score(stack, eye_roi, thr, ew) if eye_roi else np.ones(len(rows))
        if level is not None:
            print(f"ROI方式: 口の開きと元の声の相関 {float(np.corrcoef(M, level)[0, 1]):.2f}")
        for k, r in enumerate(rows):
            r.update(mouth=float(M[k]), eye=float(E[k]), hx=r["dx"], hy=r["dy"], scale=1.0, roll=0.0, src="roi")
            r.pop("lm", None); r.pop("pts", None)
    del grays
    print(f"計測: {len(rows)} コマ (全 {i+1} フレーム, {fps:.2f}fps, 方式={rows[0]['src']})")

    # ---- 正規化 ----
    M = np.array([r["mouth"] for r in rows]); E = np.array([r["eye"] for r in rows])
    S = np.array([r["sharp"] for r in rows])
    norm = lambda v, lo, hi: np.clip((v - lo) / (hi - lo + 1e-9), 0, 1)
    mn = norm(M, np.percentile(M, 3), np.percentile(M, 97))
    en = np.clip(E / (np.percentile(E, 60) + 1e-9), 0, 1)       # ふだんの目の開きに対する比(まばたきは数%しか無いので比で見る)
    sn = norm(S, np.percentile(S, 5), np.percentile(S, 95))
    HX = np.array([r["hx"] for r in rows]); HY = np.array([r["hy"] for r in rows])
    SC = np.array([r["scale"] for r in rows]); RO = np.array([r["roll"] for r in rows])
    unit = np.median(SC) if rows[0]["src"] == "lm" else max(4.0, sz[0] * 0.02)

    def pose_dist(j, k):
        return (math.hypot(HX[j] - HX[k], HY[j] - HY[k]) / unit
                + abs(SC[j] / SC[k] - 1) * 3 + abs(RO[j] - RO[k]) / 8)

    med = int(np.argmin([math.hypot(HX[j] - np.median(HX), HY[j] - np.median(HY)) / unit
                         + abs(SC[j] / np.median(SC) - 1) * 3 + abs(RO[j] - np.median(RO)) / 8 for j in range(len(rows))]))
    pe = np.array([pose_dist(j, med) for j in range(len(rows))])
    stable = pe <= max(np.percentile(pe, args.stable_pct), 0.05)
    good = stable & (sn >= np.percentile(sn, 20))
    eyes_open = en > 0.8
    blink = en < 0.45
    print(f"頭の位置が安定したコマ: {int(stable.sum())} / 使える候補: {int(good.sum())}")

    # ---- 選択 ----
    def pick(mask, score):
        idx = np.nonzero(mask)[0]
        if len(idx) == 0:
            idx = np.nonzero(stable)[0]
        return int(idx[np.argmin(score[idx])])

    sel = {}
    quiet = (level < 0.03) if level is not None else np.ones(len(rows), bool)
    if not (good & eyes_open & quiet).any():
        quiet = np.ones(len(rows), bool)
    # 口とじ = 基準コマ。声が出ていないコマから選ぶ(「い」の横に引いた口を閉じ口と取り違えないため)
    anchor = pick(good & eyes_open & quiet, mn + 0.4 * pe - 0.15 * sn)
    pa = np.array([pose_dist(j, anchor) for j in range(len(rows))])
    near = pa <= max(np.percentile(pa, args.stable_pct), 0.05)
    cand = near & (sn >= np.percentile(sn, 20))
    sel["closed"] = anchor
    sel["open"] = pick(cand & eyes_open, -mn + 0.5 * pa - 0.1 * sn)
    target_half = (mn[sel["open"]] + mn[anchor]) / 2
    sel["half"] = pick(cand & eyes_open, np.abs(mn - target_half) + 0.5 * pa - 0.1 * sn)
    bm = near & blink                                  # まばたき中は輪郭が減ってシャープさが下がるので条件から外す
    if bm.any():
        sel["blink"] = pick(bm, en + mn + 0.5 * pa)
    else:
        print("※ まばたきしているコマが見つかりません。まばたき無しで続けます。")

    if args.mode == "vowel":
        sel.update(select_vowels(args, rows, level, src_audio, fps, mn, pa, sn, near, cand, eyes_open))

    pool, pool_blink = [], []
    if args.mode == "pool":
        idx = np.nonzero(cand & eyes_open)[0]
        bins = np.minimum((mn[idx] * 8).astype(int), 7)
        per = max(1, args.pool // 8)
        for b in range(8):
            ib = idx[bins == b]
            ib = ib[np.argsort(pa[ib] - 0.3 * sn[ib])][:per]
            pool += [int(j) for j in ib]
        pool_blink = [int(j) for j in sorted(np.nonzero(near & blink)[0], key=lambda j: mn[j] + pa[j])[:6]]

    # ---- 原寸で読み直して 切り抜き + 位置合わせ ----
    need = sorted(set(list(sel.values()) + pool + pool_blink))
    want = {rows[j]["i"]: j for j in need}
    cap = cv2.VideoCapture(args.video)
    full_key = None
    cels = {}
    fi = -1
    while want:
        ok, fr = cap.read()
        if not ok:
            break
        fi += 1
        if full_key is None:
            full_key = estimate_key(fr)
        if fi in want:
            j = want.pop(fi)
            cels[j] = align(cutout(fr, full_key, args), rows[j], rows[anchor], sc)
    cap.release()

    # 全コマ共通の切り抜き枠(位置合わせが崩れないよう全部同じ枠で切る)
    acc = np.zeros(cels[anchor].shape[:2], np.uint8)
    for c in cels.values():
        acc = np.maximum(acc, c[..., 3])
    ys, xs = np.nonzero(acc > 8)
    pad = 8
    y0, y1 = max(0, ys.min() - pad), min(acc.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(acc.shape[1], xs.max() + pad + 1)
    crop = lambda c: c[y0:y1, x0:x1]

    cdir = os.path.join(args.work, "cels"); os.makedirs(cdir, exist_ok=True)
    for f in os.listdir(cdir):
        os.remove(os.path.join(cdir, f))
    meta = dict(mode=args.mode, fps_src=fps, size=[int(x1 - x0), int(y1 - y0)], cels={}, pool=[], pool_blink=[])
    for name, j in sel.items():
        fn = f"{name}.png"; cv2.imwrite(os.path.join(cdir, fn), crop(cels[j]))
        meta["cels"][name] = dict(file=fn, src_frame=rows[j]["i"], t=round(rows[j]["t"], 3), mouth=round(float(mn[j]), 3))
    for k, j in enumerate(pool):
        fn = f"p{k:03d}.png"; cv2.imwrite(os.path.join(cdir, fn), crop(cels[j]))
        meta["pool"].append(dict(file=fn, src_frame=rows[j]["i"], mouth=round(float(mn[j]), 3)))
    for k, j in enumerate(pool_blink):
        fn = f"b{k:03d}.png"; cv2.imwrite(os.path.join(cdir, fn), crop(cels[j]))
        meta["pool_blink"].append(dict(file=fn, src_frame=rows[j]["i"], mouth=round(float(mn[j]), 3)))
    if args.mode == "pool" and len(meta["pool"]) < 3:
        print("※ 候補が少ないので cel 方式に切り替えます"); meta["mode"] = "cel"
    with open(os.path.join(args.work, "cels.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.work, "scores.json"), "w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "pts"} for r in rows], f)
    report(args, rows, mn, en, stable, sel, pool, cdir, meta)
    print("選んだコマ:", {k: v["src_frame"] for k, v in meta["cels"].items()}, "/ pool:", len(meta["pool"]))
    return meta


def align(rgba, r, ref, sc):
    """選んだコマを基準コマ(口とじ)に重ねる。ランドマーク方式は相似変換、ROI方式は平行移動"""
    h, w = rgba.shape[:2]
    if r.get("src") == "lm" and "pts" in r and "pts" in ref:
        p = np.float32(r["pts"])[STABLE_PTS] / sc
        q = np.float32(ref["pts"])[STABLE_PTS] / sc
        Mx, _ = cv2.estimateAffinePartial2D(p, q, method=cv2.LMEDS)
        if Mx is None:
            return rgba
    else:
        Mx = np.float32([[1, 0, (ref["dx"] - r["dx"]) / sc], [0, 1, (ref["dy"] - r["dy"]) / sc]])
    return cv2.warpAffine(rgba, Mx, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def report(args, rows, mn, en, stable, sel, pool, cdir, meta):
    """確認用: スコアの推移グラフ + 選んだコマの一覧"""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([r["t"] for r in rows])
    fig = plt.figure(figsize=(12, 7.5), dpi=100)
    ax = fig.add_axes([0.06, 0.58, 0.9, 0.36])
    ax.fill_between(t, 0, 1, where=~stable, color="#f3d6d0", step="mid", label="head moved (not used)")
    ax.plot(t, mn, color="#d6452d", lw=1.4, label="mouth open")
    ax.plot(t, en, color="#2c5ea8", lw=1.0, alpha=.8, label="eye open")
    for j in pool:
        ax.plot(t[j], mn[j], "o", ms=3, color="#888")
    for k, j in sel.items():
        ax.plot(t[j], mn[j], "o", ms=8, color="#f0b429", mec="k"); ax.annotate(k, (t[j], mn[j]), xytext=(4, 6), textcoords="offset points", fontsize=10)
    ax.set_xlabel("source time (s)"); ax.set_ylim(-.05, 1.12); ax.legend(loc="upper right", fontsize=8, ncol=4); ax.set_title("frame scores & selection")
    names = list(meta["cels"])
    for n, name in enumerate(names):
        im = cv2.imread(os.path.join(cdir, meta["cels"][name]["file"]), cv2.IMREAD_UNCHANGED)
        bg = np.full(im.shape[:2] + (3,), 200, np.uint8); bg[(np.indices(im.shape[:2]).sum(0) // 24) % 2 == 0] = 235
        a = im[..., 3:4] / 255.0; comp = (im[..., :3] * a + bg * (1 - a)).astype(np.uint8)
        wd = min(0.22, 0.94 / len(names) - 0.01)
        axi = fig.add_axes([0.03 + n * (wd + 0.01), 0.03, wd, 0.46]); axi.imshow(comp[..., ::-1]); axi.axis("off")
        axi.set_title(f"{name} ({meta['cels'][name]['src_frame']})", fontsize=9)
    out = os.path.join(args.work, "report.png"); fig.savefig(out); plt.close(fig)

    snap_grid(args, rows[sel["closed"]]["i"])


def snap_grid(args, frame_no=0):
    """座標指定用の目盛り付きコマ(原寸座標)"""
    cap = cv2.VideoCapture(args.video); cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no); ok, fr = cap.read(); cap.release()
    if ok:
        g = fr.copy(); h, w = g.shape[:2]; stepg = max(50, (w // 20) // 50 * 50)
        for x in range(0, w, stepg):
            cv2.line(g, (x, 0), (x, h), (255, 255, 255) if x % (stepg * 2) else (0, 255, 255), 1)
            cv2.putText(g, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 2); cv2.putText(g, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
        for y in range(0, h, stepg):
            cv2.line(g, (0, y), (w, y), (255, 255, 255) if y % (stepg * 2) else (0, 255, 255), 1)
            cv2.putText(g, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 2); cv2.putText(g, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
        cv2.imwrite(os.path.join(args.work, "ref_grid.png"), g)


# =====================================================================================
#  4. sync: TTS 音声 → タイムシート
# =====================================================================================
def load_audio(path, sr=16000):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32), sr


def speech_level(y, sr, fps, lead=1):
    """コマごとの声の大きさ(0..1)。声の帯域だけ見て、口が音より少し先に動くよう lead コマ前倒し"""
    from scipy.signal import butter, sosfiltfilt
    y = sosfiltfilt(butter(4, [250, 3800], btype="band", fs=sr, output="sos"), y)
    hop = sr / fps
    n = int(math.ceil(len(y) / hop))
    amp = np.empty(n)
    for k in range(n):
        c = int((k + .5) * hop); s = y[max(0, c - int(hop)):c + int(hop)]
        amp[k] = math.sqrt(float((s ** 2).mean())) if len(s) else 0.0
    peak = np.percentile(amp, 98) + 1e-9
    gate = max(np.percentile(amp, 10) * 2.0, peak * 0.04)      # 無音・息のノイズは口を開けない
    lv = np.clip((amp - gate) / (peak - gate), 0, 1) ** 0.8
    out = np.empty_like(lv); prev = 0.0
    for k, v in enumerate(lv):                        # 開くのは速く 閉じるのは少しゆっくり
        prev = v if v > prev else prev * 0.55 + v * 0.45
        out[k] = prev
    if lead > 0:
        out = np.concatenate([out[lead:], np.zeros(lead)])
    return out


def sync(args, meta=None):
    meta = meta or json.load(open(os.path.join(args.work, "cels.json"), encoding="utf-8"))
    y, sr = load_audio(args.audio)
    fps = args.fps
    lv = speech_level(y, sr, fps, args.lead)
    n = int(math.ceil((len(y) / sr + args.tail) * fps))
    lv = np.concatenate([lv, np.zeros(max(0, n - len(lv)))])[:n]
    rng = random.Random(args.seed)
    hold = max(1, args.hold)

    seq = []
    if meta["mode"] == "vowel":
        seq = vowel_sequence(args, meta, y, sr, lv, n)
    elif meta["mode"] == "cel":
        voiced = lv[lv > 0.05]
        if args.th_open <= 0:                         # 自動: 声が出ているコマの半分くらいが「開き」になるように
            args.th_open = float(np.clip(np.percentile(voiced, 50), 0.3, 0.75)) if len(voiced) else 0.55
        print(f"口のしきい値: 半開き {args.th_half:.2f} / 開き {args.th_open:.2f}")
        order = ["closed", "half", "open"]
        state, held, hy = 0, hold, 0.03
        for v in lv:
            # ヒステリシス: 上げるときは しきい値+0.03、下げるときは −0.03 を越えたら切り替え
            up = [args.th_half + hy, args.th_open + hy]; dn = [args.th_half - hy, args.th_open - hy]
            want = state
            if state < 2 and v >= up[state]:
                want = 2 if v >= up[1] else state + 1
            elif state > 0 and v < dn[state - 1]:
                want = 0 if v < dn[0] else state - 1
            if want != state and held >= hold:
                state, held = want, 0
            held += 1
            seq.append(meta["cels"][order[state]]["file"])
    else:
        P = meta["pool"]; pm = np.array([p["mouth"] for p in P])
        lo, hi = pm.min(), pm.max()
        cur, held = None, hold
        for v in lv:
            target = lo + v * (hi - lo)
            cost = np.abs(pm - target)
            if cur is not None:
                cost[cur] -= 0.06                      # 同じ絵に留まりやすく(チラつき防止)
            best = int(np.argmin(cost))
            if cur is None or (best != cur and held >= hold):
                cur, held = best, 0
            held += 1
            seq.append(P[cur]["file"])

    # まばたき: 2.5〜5.5秒おき、口が閉じているところに入れる
    bl = meta["cels"].get("blink", {}).get("file") if meta["mode"] in ("cel", "vowel") else None
    bpool = meta.get("pool_blink") or []
    closed_set = {meta["cels"]["closed"]["file"]} if meta["mode"] in ("cel", "vowel") else \
        {p["file"] for p in meta["pool"] if p["mouth"] < 0.25}
    blen = max(2, round(0.1 * fps))
    if bl or bpool:
        k = int(rng.uniform(1.0, 2.5) * fps)
        while k < n - blen:
            for d in range(0, int(fps)):               # 1秒以内で口が閉じている場所を探す
                s = k + d
                if s + blen < n and all(seq[s + q] in closed_set for q in range(blen)):
                    for q in range(blen):
                        seq[s + q] = bl or bpool[0]["file"]
                    break
            k += int(rng.uniform(2.5, 5.5) * fps)

    ts = dict(fps=fps, frames=len(seq), duration=len(seq) / fps, seq=seq, level=[round(float(v), 3) for v in lv])
    with open(os.path.join(args.work, "timesheet.json"), "w", encoding="utf-8") as f:
        json.dump(ts, f)
    from collections import Counter
    print(f"タイムシート: {len(seq)} コマ ({fps}fps, {len(seq)/fps:.2f}s)", dict(Counter(seq)))
    return ts



# =====================================================================================
#  母音(あいうえお)
# =====================================================================================
VOWELS = "aiueo"
# 日本語の母音の (F1, F2) の目安(成人女性, Hz)。話者ごとの声道の長さの差は全体の倍率1つで合わせる
VREF = {"a": (850, 1350), "i": (320, 2750), "u": (360, 1550), "e": (500, 2350), "o": (500, 900), "N": (280, 1250)}
CLOSED_LABELS = ("SIL", "CL", "N", "M")


def lpc_formants(y, sr, fps):
    """コマごとの第1・第2フォルマント(Hz)。声の響きで母音を見分けるのに使う"""
    from scipy.linalg import solve_toeplitz
    hop = sr / fps; n = int(math.ceil(len(y) / hop)); win = int(0.03 * sr); order = 14
    ye = np.append(y[0], y[1:] - 0.97 * y[:-1]).astype(np.float64)
    w = np.hamming(win)
    F = np.full((n, 2), np.nan)
    for k in range(n):
        c = int((k + .5) * hop); s = ye[c - win // 2:c - win // 2 + win]
        if len(s) < win or c - win // 2 < 0:
            continue
        s = s * w
        r = np.correlate(s, s, "full")[win - 1:win + order]
        if r[0] < 1e-9:
            continue
        try:
            a = solve_toeplitz(r[:order], -r[1:order + 1])
        except Exception:
            continue
        rt = np.roots(np.concatenate([[1.0], a])); rt = rt[np.imag(rt) > 0.01]
        fr = np.angle(rt) * sr / (2 * math.pi); bw = -sr / math.pi * np.log(np.abs(rt) + 1e-12)
        fr = np.sort(fr[(fr > 200) & (fr < 4000) & (bw < 500)])
        if len(fr) >= 2:
            F[k] = fr[:2]
    return F


def vowel_costs(F, lv, th=0.12):
    """各コマが あ/い/う/え/お にどれだけ近いか(小さいほど近い)。
    台詞の母音の偏りに左右されないよう、話者の声の響き全体の倍率だけを推定して目安と比べる"""
    ok = (lv > th) & ~np.isnan(F[:, 0])
    if ok.sum() < 5:
        return {v: np.full(len(lv), 1.5) for v in VREF}
    L = np.log(F)
    R = {v: np.log(np.array(f, float)) for v, f in VREF.items()}
    W = np.array([0.25, 0.2])
    def dist(sh, Lx):
        return {v: np.hypot((Lx[:, 0] - R[v][0] - sh) / W[0], (Lx[:, 1] - R[v][1] - sh) / W[1]) for v in VREF}
    best, best_sh = 1e18, 0.0
    for sh in np.linspace(-0.35, 0.2, 45):                # 男性・子どもの声まで
        d = dist(sh, L[ok])
        tot = float(np.minimum(np.min(np.stack([d[v] for v in VOWELS]), 0), 3.0).sum())
        if tot < best:
            best, best_sh = tot, sh
    d = dist(best_sh, L)
    return {v: np.where(np.isnan(x), 1.5, x) for v, x in d.items()}


def find_sustained(level, t, min_len, th=0.25):
    """声が長く伸びている区間(伸ばした母音)を探す。短い途切れはつなぐ"""
    v = level > th
    runs, k, n = [], 0, len(v)
    while k < n:
        if v[k]:
            j = k
            while j + 1 < n and (v[j + 1] or (j + 3 < n and v[j + 2:j + 4].any() and not v[j + 1] and (t[j + 2] - t[j]) < 0.12)):
                j += 1
            if t[j] - t[k] >= min_len:
                runs.append((k, j))
            k = j + 1
        else:
            k += 1
    return runs


def select_vowels(args, rows, level, src_audio, fps, mn, pa, sn, near, cand, eyes_open):
    if level is None:
        sys.exit("vowel 方式には音声付きの元動画が必要です(あー・いー・うー・えー・おー と伸ばして言った声で母音の区間を見分けます)")
    t = np.array([r["t"] for r in rows])
    segs = find_sustained(level, t, args.vowel_min)
    order = args.vowel_order
    if len(segs) < len(order):
        sys.exit(f"伸ばした母音の区間が {len(segs)} 個しか見つかりません({len(order)} 個必要)。"
                 "1音ずつ1秒くらい伸ばし、間を少し空けて言ってください(--vowel-min で最短の長さを変えられます)")
    reps = len(segs) // len(order)
    segs = segs[:reps * len(order)]
    labels = [order[k % len(order)] for k in range(len(segs))]

    # 答え合わせ: 区間ごとの声の響きが 言ったはずの母音に一番近いか
    if src_audio is not None:
        y, sr = src_audio
        F = lpc_formants(y, sr, fps)
        lvf = speech_level(y, sr, fps, lead=0)
        C = vowel_costs(F, lvf[:len(F)])
        hits = []
        for (a, b), lab in zip(segs, labels):
            fi = [rows[k]["i"] for k in range(a, b + 1)]
            mid = fi[len(fi) // 5: len(fi) - len(fi) // 5] or fi
            guess = min(VOWELS, key=lambda v: float(np.mean(C[v][[min(len(F) - 1, x) for x in mid]])))
            hits.append(guess == lab)
        print(f"伸ばした母音の区間: {len(segs)} 個 ({reps} 回分)  声の響きとの一致: {sum(hits)}/{len(hits)}  "
              + " ".join(f"{lab}{'' if h else '?'}" for lab, h in zip(labels, hits)))
        if sum(hits) < len(hits) * 0.6:
            print("※ 声の響きが順番と合いません。--vowel-order を確認してください(例: aiueo)")

    sel = {}
    for v in dict.fromkeys(labels):
        ks = []
        for (a, b), lab in zip(segs, labels):
            if lab == v:
                L = b - a + 1
                ks += list(range(a + L // 5, b - L // 5 + 1))      # 区間の真ん中60%だけ(言い始め・言い終わりを避ける)
        ks = np.array(ks)
        m = np.zeros(len(rows), bool); m[ks] = True
        pool = m & cand & eyes_open
        if not pool.any():
            pool = m & near
        if not pool.any():
            pool = m
        med = float(np.median(mn[ks]))
        idx = np.nonzero(pool)[0]
        sel[v] = int(idx[np.argmin(np.abs(mn[idx] - med) + 0.5 * pa[idx] - 0.1 * sn[idx])])
    return sel


def text_states(text):
    """台詞 → 口の状態の並び。母音はそのまま、ま・ば・ぱ行の頭と「ん」「っ」は口を閉じる。読点・句点は休み(任意)"""
    import pyopenjtalk
    ph = pyopenjtalk.g2p(text).split()
    st = [("SIL", True)]
    for p in ph:
        if p == "pau":
            if st[-1][0] != "SIL":
                st.append(("SIL", True))
        elif p.lower() in VOWELS:
            st.append((p.lower(), False, p.isupper()))           # 大文字 = 無声化(「です」の う など)
        elif p == "N":
            st.append(("N", False))
        elif p == "cl":
            st.append(("CL", False))
        elif p in ("m", "my", "b", "by", "p", "py"):
            st.append(("M", True))
    if st[-1][0] != "SIL":
        st.append(("SIL", True))
    return [(s[0], s[1], s[2] if len(s) > 2 else False) for s in st]


def _viterbi_dur(E, states, optional, lv):
    """続いている長さ r を覚えた Viterbi(音ごとの長さの目安)。
    子音は状態を持たないので、母音は「前の子音を含むモーラ」の長さとして扱う。範囲は話す速さ(声のあるコマ ÷ モーラ数)で伸縮"""
    T, S = E.shape
    labs = [st[0] for st in states]; dev = [bool(st[2]) for st in states]
    mora = sum(1 for l in labs if l in VOWELS or l in ("N", "CL"))
    f = float(np.clip((lv >= 0.05).sum() / max(mora, 1), 2.5, 9.0))       # 1 モーラのコマ数(30fps で 4 ≒ 133ms が普通)
    lo = np.ones(S); hi = np.full(S, np.inf)
    for j, l in enumerate(labs):
        if l in VOWELS:
            lo[j], hi[j] = (1, max(2, 1.0 * f)) if dev[j] else (max(1, 0.4 * f), max(3, 2.2 * f))
        elif l == "N":
            lo[j], hi[j] = max(1, 0.25 * f), max(2, 1.3 * f)
        elif l == "CL":
            lo[j], hi[j] = max(1, 0.5 * f), max(2, 1.8 * f)
        elif l == "M":
            lo[j], hi[j] = 1, max(2, 0.9 * f)
        elif l == "SILW":
            lo[j] = 3                                                       # 息継ぎは 0.1 秒以上(子音の短い弱まりは拾わない)
    R = int(np.nanmax(np.where(np.isfinite(hi), hi, 0)) * 1.5) + 2
    rr = np.arange(R + 1, dtype=float)                                     # 添字 r = 1..R(R は「R 以上」)
    ko = float(os.environ.get("GREENLIP_DUR_OVER", "0.3")); ku = float(os.environ.get("GREENLIP_DUR_UNDER", "1.0"))
    over = ko * np.maximum(0, rr[None, :] - hi[:, None])                   # 長すぎると 1 コマごとに増える
    under = ku * np.maximum(0, lo[:, None] - rr[None, :])                  # 短すぎるまま次へ移るとき
    under[:, 0] = np.inf
    skipc = np.array([1.0 if l == "M" else 0.0 for l in labs])             # 閉じ口を飛ばすのは少し高く
    INF = 1e18
    D = np.full((S, R + 1), INF)
    D[0, 1] = E[0, 0]
    if optional[0]:
        D[1, 1] = E[0, 1]
    bpR = np.zeros((T, S), np.int8); b1s = np.zeros((T, S), np.int32); b1r = np.zeros((T, S), np.int32)
    for t in range(1, T):
        N_ = np.full((S, R + 1), INF)
        N_[:, 2:R + 1] = D[:, 1:R] + over[:, 2:R + 1]
        selfR = D[:, R] + over[:, R]
        bpR[t] = selfR < N_[:, R]
        N_[:, R] = np.minimum(N_[:, R], selfR)
        endc = D + under
        er = np.argmin(endc, 1); ev = endc[np.arange(S), er]
        adv = np.concatenate([[INF], ev[:-1]])
        skp = np.concatenate([[INF, INF], ev[:-2] + skipc[1:-1]])
        skp = np.where(np.concatenate([[False], optional[:-1]]), skp, INF)
        use_skip = skp < adv
        N_[:, 1] = np.where(use_skip, skp, adv)
        b1s[t] = np.where(use_skip, np.arange(S) - 2, np.arange(S) - 1)
        b1r[t] = np.where(use_skip, np.concatenate([[0, 0], er[:-2]]), np.concatenate([[0], er[:-1]]))
        D = N_ + E[t][:, None]
    endc = D + under
    j = S - 1
    if S > 1 and optional[-1] and endc[S - 2].min() < endc[S - 1].min():
        j = S - 2
    r = int(np.argmin(endc[j]))
    path = np.empty(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = j
        if t == 0:
            break
        if r == 1:
            j, r = int(b1s[t, j]), int(b1r[t, j])
        elif r == R and bpR[t, j]:
            r = R
        else:
            r -= 1
    return path


def viterbi_align(states, lv, C, return_path=False, prior=0.0):
    """台詞の並びを 音声のコマに割り当てる(左から右へ、各状態に1コマ以上。休みと閉じ口の頭は飛ばしてよい)
    prior>0: 時間の目安。声の出ている時間の進み具合から「いま台詞の何番目の音か」を見積もり、
    大きく外れる割り当てを高くする(1 つの母音が 1.5 秒も伸びる崩れを防ぐ)。無声の母音も声が大きい所では高くする"""
    T, S = len(lv), len(states)
    E = np.zeros((T, S))
    quiet = lv < 0.05
    for j, (lab, opt, dev) in enumerate(states):
        if lab in VOWELS:
            if dev and prior > 0:
                E[:, j] = 1.0 + 1.5 * np.clip(lv, 0, 1)          # 無声の母音は短く小さい音
            elif prior > 0:
                E[:, j] = np.minimum(C[lab] * 0.8, float(os.environ.get("GREENLIP_VCAP", "1.4"))) + quiet * 2.5   # 合わない母音でも際限なく高くしない(安い子音に逃げない)
            else:
                E[:, j] = (1.0 if dev else C[lab] * 0.8 + quiet * 2.5)
        elif lab == "SIL":
            E[:, j] = 3.0 * lv
            # ループ5: 休みは長さの上限が無く 3.0×声 だけなので、声 .3〜.5 の所を母音(上限 2.0+長さの超過)より安く吸っていた
            # (A では声のあるコマの 1/3 が休み)。声がはっきりある所の休みは高くする
            sv = float(os.environ.get("GREENLIP_SILVOICE", "2"))
            if prior > 0 and sv > 0:
                E[:, j] += sv * np.clip((lv - 0.12) / 0.2, 0, 1)
        elif lab == "SILW":
            # 2026-12-05 単語の間の息継ぎ(台詞に読点が無い所)。音がはっきり消えたコマだけ安く、声のあるコマは高い
            E[:, j] = 3.0 * lv + 6.0 * (lv >= float(os.environ.get("GREENLIP_SILW_LV", "0.12")))
        elif lab == "CL":
            E[:, j] = 3.0 * lv + 0.3
        elif lab == "N":
            # 上限 1.6 は母音(上限 2.0)より安く、母音の推定が外れた所を「ん」が長く吸っていた
            E[:, j] = np.minimum(C["N"] * 0.8 + 0.2, 2.0 if prior > 0 else 1.6) + quiet * 0.5
        elif prior > 0:                                        # M: 唇を閉じている間は音が小さい
            E[:, j] = 1.0 + 1.5 * np.clip(lv, 0, 1)
        else:                                                  # M
            E[:, j] = 1.3 + np.maximum(0, lv - 0.5)
    if prior > 0 and S > 2:
        voiced = (lv >= 0.05).astype(float)
        cum = np.cumsum(voiced) / max(voiced.sum(), 1.0)
        vi = np.cumsum([0.0] + [0.0 if st[0] in ("SIL", "SILW") else 1.0 for st in states[:-1]])   # 休みを除いた何番目の音か
        nv = max(vi[-1], 1.0); sig = max(3.0, 0.12 * nv)
        dev_ = np.abs(vi[None, :] - cum[:, None] * nv)
        E = E + prior * (np.maximum(0, dev_ - 1.0) / sig) ** 2
    optional = np.array([s[1] for s in states])
    if prior > 0 and S > 2 and os.environ.get("GREENLIP_DUR", "1") != "0":
        path = _viterbi_dur(E, states, optional, lv)
        labels = [states[j][0] for j in path]
        return (labels, path) if return_path else labels
    INF = 1e18
    D = np.full((T, S), INF); B = np.zeros((T, S), np.int16)
    D[0, 0] = E[0, 0]
    if S > 1 and optional[0]:
        D[0, 1] = E[0, 1]
    for t in range(1, T):
        prev = D[t - 1]
        stay = prev
        adv = np.concatenate([[INF], prev[:-1]])
        skip = np.concatenate([[INF, INF], prev[:-2]])
        skip = np.where(np.concatenate([[False], optional[:-1]]), skip, INF)
        cands = np.stack([stay, adv, skip])
        k = np.argmin(cands, 0)
        D[t] = cands[k, np.arange(S)] + E[t]
        B[t] = k
    end = S - 1
    if S > 1 and optional[-1] and D[-1, S - 2] < D[-1, S - 1]:
        end = S - 2
    path = np.empty(T, int); j = end
    for t in range(T - 1, -1, -1):
        path[t] = j
        j -= int(B[t, j])
    labels = [states[j][0] for j in path]
    return (labels, path) if return_path else labels


def vowel_sequence(args, meta, y, sr, lv, n):
    fps = args.fps
    F = lpc_formants(y, sr, fps)
    F = np.vstack([F, np.full((max(0, n - len(F)), 2), np.nan)])[:n]
    if args.lead > 0:
        F = np.vstack([F[args.lead:], np.full((args.lead, 2), np.nan)])
    C = vowel_costs(F, lv)
    text = args.text or (open(args.text_file, encoding="utf-8").read() if args.text_file else None)
    if text:
        labels = viterbi_align(text_states(text), lv, C)
        print("台詞に合わせて母音を割り当てました")
    else:
        print("※ 台詞(--text)が無いので、声の響きだけで母音を推定します(精度は下がります)")
        labels = []
        for k in range(n):
            labels.append(min(VOWELS, key=lambda v: C[v][k]) if lv[k] > 0.1 else "SIL")
        # 1コマだけの揺れを消す
        labels = [labels[k] if 0 < k < n - 1 and (labels[k] == labels[k - 1] or labels[k] == labels[k + 1]) or k in (0, n - 1)
                  else labels[k - 1] for k in range(n)]
    out = labels[:]
    runs = []                                          # [開始, 長さ, ラベル]
    for k, l in enumerate(out):
        if runs and runs[-1][2] == l:
            runs[-1][1] += 1
        else:
            runs.append([k, 1, l])
    if text:
        # 台詞の音は消さない。1コマしかない口は 長い隣から1コマ借りて2コマにする(チラつき防止)
        for r_i, r in enumerate(runs):
            if r[1] == 1 and r[2] not in ("M", "SIL"):
                nx = runs[r_i + 1] if r_i + 1 < len(runs) else None
                pv = runs[r_i - 1] if r_i > 0 else None
                if nx and nx[1] >= 3:
                    out[r[0] + 1] = r[2]; nx[0] += 1; nx[1] -= 1; r[1] += 1
                elif pv and pv[1] >= 3:
                    out[r[0] - 1] = r[2]; pv[1] -= 1; r[0] -= 1; r[1] += 1
    else:
        hold = max(1, args.hold)                        # 推定だけのときは短い揺れを前の口にまとめる
        for st, ln, l in runs:
            if ln < hold and st > 0 and l != "M":
                for q in range(st, st + ln):
                    out[q] = out[st - 1]
    cel = meta["cels"]
    seq = []
    for k, lab in enumerate(out):
        if lab in VOWELS and lab in cel:
            # 声がごく小さいときの「あ・え・お」は半開きにする(言いかけ・言い終わり)
            if lab in "aeo" and lv[k] < args.th_half and "half" in cel:
                seq.append(cel["half"]["file"])
            else:
                seq.append(cel[lab]["file"])
        else:
            seq.append(cel["closed"]["file"])
    with open(os.path.join(args.work, "vowels.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    return seq


# =====================================================================================
#  5. render: 背景 + セル + 音声 → MP4
# =====================================================================================
def cover(img, size):
    """縦横比を保って画面いっぱいに拡大し、はみ出した分を中央で切る(引き伸ばさない)"""
    W, H = size
    sc = max(W / img.shape[1], H / img.shape[0])
    nw, nh = max(W, round(img.shape[1] * sc)), max(H, round(img.shape[0] * sc))
    big = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    x, y = (nw - W) // 2, (nh - H) // 2
    return big[y:y + H, x:x + W]


class Background:
    def __init__(self, path, size=None):
        self.img = None; self.cap = None
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)             if os.path.splitext(path)[1].lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp") else None   # 日本語のパス対応
        if im is not None:
            self.img = im
        else:
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                sys.exit(f"背景を開けません: {path}")
        first = self.img if self.img is not None else self._read_raw()
        self.size = size or (first.shape[1], first.shape[0])
        self.first = cover(first, self.size)
        self.pending = self.first if self.cap is not None else None

    def _read_raw(self):
        ok, f = self.cap.read()
        if not ok:                                     # 短い背景動画はループ
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, f = self.cap.read()
        return f

    def next(self):
        if self.img is not None:
            return self.first.copy()
        if self.pending is not None:
            f, self.pending = self.pending, None
            return f.copy()
        return cover(self._read_raw(), self.size)


class CameraTracker:
    """背景動画のカメラの動き(平行移動・回転・拡大)を1コマずつ測って積み上げる"""
    def __init__(self, first):
        self.prev = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
        self.C = np.eye(3)

    def update(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p0 = cv2.goodFeaturesToTrack(self.prev, 400, 0.01, 12)
        if p0 is not None and len(p0) >= 10:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(21, 21), maxLevel=3)
            m = st.ravel() == 1
            if m.sum() >= 8:
                M, _ = cv2.estimateAffinePartial2D(p0[m], p1[m], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if M is not None:
                    self.C = np.vstack([M, [0, 0, 1]]) @ self.C
        self.prev = g
        return self.C


def color_match(cel, bg, strength):
    """キャラの明るさ・色味を背景に少し寄せて浮きにくくする(LAB の平均と幅)"""
    if strength <= 0:
        return cel
    a = cel[..., 3] > 200
    if a.sum() < 100:
        return cel
    lab = cv2.cvtColor(cel[..., :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    blab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    cm, cs = lab[a].mean(0), lab[a].std(0) + 1e-3
    bm, bs = blab.mean(0), blab.std(0) + 1e-3
    tm = cm + (bm - cm) * strength * np.array([0.5, 1, 1])
    ts = cs * (1 + (bs / cs - 1) * strength * 0.3)
    lab = (lab - cm) / cs * ts + tm
    out = cel.copy(); out[..., :3] = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return out


def render(args, meta=None, ts=None):
    meta = meta or json.load(open(os.path.join(args.work, "cels.json"), encoding="utf-8"))
    ts = ts or json.load(open(os.path.join(args.work, "timesheet.json"), encoding="utf-8"))
    fps = ts["fps"]
    size = tuple(int(v) for v in args.size.split("x")) if args.size else None
    bg = Background(args.bg, size)
    W, H = bg.size
    cdir = os.path.join(args.work, "cels")
    cache = {}
    def cel(fn):
        if fn not in cache:
            c = cv2.imread(os.path.join(cdir, fn), cv2.IMREAD_UNCHANGED)
            cache[fn] = color_match(c, bg.first, args.color_match)
        return cache[fn]

    cw, ch = meta["size"]
    s = args.height * H / ch                           # キャラの高さ = 画面高さ × height
    px, py = args.pos.split(","); px, py = float(px) * W, float(py) * H
    base = np.array([[s, 0, px - s * cw / 2], [0, s, py - s * ch], [0, 0, 1]])   # 足元中央を pos に置く
    if args.flip:
        base = base @ np.array([[-1, 0, cw], [0, 1, 0], [0, 0, 1]])
    tracker = CameraTracker(bg.first) if (args.track != "none" and bg.cap is not None) else None
    smooth = None

    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-i", args.audio, "-map", "0:v", "-map", "1:a", "-af", "apad", "-shortest",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", args.out]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k, fn in enumerate(ts["seq"]):
        frame = bg.next()
        C = tracker.update(frame) if (tracker and k > 0) else (tracker.C if tracker else np.eye(3))
        if tracker and args.track == "shake":
            # 手ブレだけ追う: ゆっくりしたパンは打ち消し、細かい揺れだけキャラに乗せる
            smooth = C.copy() if smooth is None else smooth * 0.92 + C * 0.08
            C = np.eye(3) + (C - smooth)
        M = (C @ base)[:2]
        c = cel(fn)
        warped = cv2.warpAffine(c, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = warped[..., 3:4].astype(np.float32) / 255.0
        if args.shadow > 0:                            # 足元の接地影(ぼかした影を少し下にずらす)
            sh = cv2.GaussianBlur(a[..., 0], (0, 0), 6 + 10 * s)
            sh = np.roll(sh, int(8 * s + 4), axis=0)[..., None] * args.shadow
            frame = (frame * (1 - sh)).astype(np.uint8)
        out = (warped[..., :3].astype(np.float32) * a + frame.astype(np.float32) * (1 - a)).astype(np.uint8)
        pr.stdin.write(out.tobytes())
    pr.stdin.close(); pr.wait()
    if pr.returncode:
        sys.exit("ffmpeg の書き出しに失敗しました")
    print("書き出し:", args.out, f"{W}x{H} {fps}fps {len(ts['seq'])/fps:.2f}s")


# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["analyze", "sync", "render", "all"])
    ap.add_argument("--video", help="グリーンバックで話しているキャラの動画")
    ap.add_argument("--audio", help="TTS 音声(wav/mp3)")
    ap.add_argument("--bg", help="背景(画像 or 動画)")
    ap.add_argument("--out", default="out.mp4")
    ap.add_argument("--work", default="work", help="中間ファイルの置き場")
    # analyze
    ap.add_argument("--mode", choices=["cel", "pool", "vowel"], default="cel",
                    help="cel=口とじ/半開き/開き/まばたきの4枚(アニメ的) / pool=口の開き別に多めに選ぶ / "
                         "vowel=あいうえお別の口を使う(元動画で あー いー うー えー おー と伸ばして言う)")
    ap.add_argument("--vowel-order", default="aiueo", help="元動画で伸ばして言った母音の順番(繰り返しは自動)")
    ap.add_argument("--vowel-min", type=float, default=0.35, help="伸ばした母音とみなす最短の長さ(秒)")
    ap.add_argument("--text", help="vowel 方式: TTS に読ませた台詞(漢字かな混じりでよい)。--text-file でも可")
    ap.add_argument("--text-file", help="台詞のテキストファイル")
    ap.add_argument("--pool", type=int, default=32, help="pool 方式で残すコマ数")
    ap.add_argument("--face", choices=["auto", "landmark", "roi"], default="auto",
                    help="auto=顔ランドマーク(実写向け)→ダメなら ROI / roi=口・目の範囲を指定して暗さで測る(アニメ向け)")
    ap.add_argument("--mouth", help="口の範囲 x,y,w,h(原寸ピクセル)")
    ap.add_argument("--eyes", help="目の範囲 x,y,w,h(原寸ピクセル)")
    ap.add_argument("--dark", type=float, default=0.55, help="ROI方式: 肌の明るさ×この値より暗い画素を口の中/瞳とみなす")
    ap.add_argument("--min-corr", type=float, default=0.3, help="ランドマークの口の動きと元の声の相関がこれ未満なら ROI 方式に切り替え")
    ap.add_argument("--step", type=int, default=1, help="何フレームおきに解析するか")
    ap.add_argument("--stable-pct", type=float, default=40, help="頭の位置が基準に近い上位何%%のコマを候補にするか")
    ap.add_argument("--key-t1", type=float, default=22); ap.add_argument("--key-t2", type=float, default=42)
    ap.add_argument("--despill", type=float, default=1.0)
    # sync
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--th-half", type=float, default=0.12); ap.add_argument("--th-open", type=float, default=0, help="開きのしきい値(0=声の大きさから自動)")
    ap.add_argument("--hold", type=int, default=2, help="同じ口の絵を最低何コマ出すか")
    ap.add_argument("--lead", type=int, default=1, help="口を音より何コマ先に動かすか")
    ap.add_argument("--tail", type=float, default=0.4, help="音声の後ろに足す秒数")
    ap.add_argument("--seed", type=int, default=7)
    # render
    ap.add_argument("--size", help="出力サイズ WxH(省略時は背景と同じ)")
    ap.add_argument("--pos", default="0.72,1.0", help="キャラの足元中央の位置(画面に対する割合 x,y)")
    ap.add_argument("--height", type=float, default=0.8, help="キャラの高さ(画面の高さに対する割合)")
    ap.add_argument("--flip", action="store_true", help="キャラを左右反転")
    ap.add_argument("--track", nargs="?", const="scene", default="none", choices=["none", "scene", "shake"],
                    help="背景動画のカメラの動きに合わせる。scene=景色に貼り付く / shake=画面内の位置は保ち手ブレだけ追う")
    ap.add_argument("--color-match", type=float, default=0.2, help="キャラの色味を背景に寄せる強さ 0〜1")
    ap.add_argument("--shadow", type=float, default=0.0, help="足元の影の濃さ 0〜1")
    args = ap.parse_args()

    meta = ts = None
    if args.cmd in ("analyze", "all"):
        if not args.video: ap.error("--video が必要です")
        meta = analyze(args)
    if args.cmd in ("sync", "all"):
        if not args.audio: ap.error("--audio が必要です")
        ts = sync(args, meta)
    if args.cmd in ("render", "all"):
        if not (args.audio and args.bg): ap.error("--audio と --bg が必要です")
        render(args, meta, ts)


if __name__ == "__main__":
    main()
