"""ループ7 指摘3(b): 口だけを位置合わせして補間する。

ポーズ集(LivePortrait)は開きが段になっているので、1枚ずつ選ぶと口が階段状に動き、母音の中で止まる。
選ばれたポーズと同じ形の系列から、目標の開きをはさむ上下2枚を取り、唇・あごの点を開きの割合で混ぜた形に
両方を区分アフィンで変形してから混ぜる(位置を合わせずに混ぜると唇が二重になる。3枚混ぜは不採用済み)。
avatar.py の render から AVATAR_INTERP=1 のときだけ使う。
"""
import os

import cv2
import numpy as np

# 唇の外側・内側、あご、鼻の下、頬(MediaPipe FaceMesh の番号)
LIP_OUT = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIP_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
JAW = [152, 148, 176, 149, 150, 136, 172, 58, 377, 400, 378, 379, 365, 397, 288, 200, 199, 175, 18, 83, 313, 201, 421]
UPPER = [2, 98, 327, 94, 164, 167, 393, 165, 391, 186, 410, 92, 322, 57, 287, 205, 425, 187, 411, 216, 436, 212, 432]
IDX = LIP_OUT + LIP_IN + JAW + UPPER
I13, I14 = IDX.index(13), IDX.index(14)          # 唇の内側の上下の中央(開きを測る点)
INNER = [IDX.index(i) for i in LIP_IN]


def _detect(img_bgr, det):
    import mediapipe as mp
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        return None
    h, w = img_bgr.shape[:2]
    return np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]], np.float32)


def _landmarks(img_bgr, det, crop=None):
    """crop=(y0, y1, x0, x1) のときは、その範囲を 512px に拡大して探し、元の座標に戻す
    (2026-12-05 47.png: 全身の画像は顔が幅 100px しかなく、どのポーズでも点が見つからず補間が働かなかった)"""
    if crop is not None:
        y0, y1, x0, x1 = crop
        sub = img_bgr[y0:y1, x0:x1]
        s = 512.0 / max(sub.shape[:2])
        if s > 1.05:
            big = cv2.resize(sub, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            P, spread = _landmarks(big, det)
            if P is None:
                return None, None
            return P / s + np.float32([x0, y0]), spread / s
    return _landmarks_full(img_bgr, det)


def _landmarks_full(img_bgr, det):
    """ループ8 指摘4: 原寸と上下左右 2px ずらした 5 回の検出の中央値(1 回だと内唇の点が数 px ぶれる)。
    戻り値は (点, 13-14 の距離のぶれ px)"""
    h, w = img_bgr.shape[:2]
    got = []
    for dx, dy in [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]:
        im = img_bgr if (dx, dy) == (0, 0) else cv2.warpAffine(img_bgr, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                                                                borderMode=cv2.BORDER_REPLICATE)
        P = _detect(im, det)
        if P is not None:
            got.append(P - np.float32([dx, dy]))
    if len(got) < 3:
        return None, None
    G = np.stack(got)
    gaps = np.linalg.norm(G[:, 13] - G[:, 14], axis=1)
    return np.median(G, 0), float(gaps.max() - gaps.min())


def _family(src):
    """ポーズ名 → 形の系列(n/i/u/s/o)。元の写真は全部の系列の「閉じ」として使う"""
    if src.startswith("m") and "_" in src:
        return src.split("_")[1][:1]
    return None


class MouthInterp:
    def __init__(self, lib, base_pose="000_base"):
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.lib = lib
        model = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task")
        opt = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_buffer=open(model, "rb").read()),
                                           running_mode=vision.RunningMode.IMAGE, num_faces=1)
        m = lib.mmask[..., 0]
        ys, xs = np.nonzero(m > 0.01)
        self.roi = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
        y0, y1, x0, x1 = self.roi
        self.base_idx = next(i for i, it in enumerate(lib.items) if it["src"].startswith(base_pose))
        self.pts = {}; self.unstable = 0
        # 顔のまわり(口の範囲の中心から、口の範囲の 5 倍四方)を切り出して探す。大きい顔は原寸のまま(512 未満に縮めない)
        H_, W_ = lib.base.shape[:2]; cy, cx = (y0 + y1) / 2, (x0 + x1) / 2; half = 2.5 * max(y1 - y0, x1 - x0)
        crop = (int(max(0, cy - half * 1.2)), int(min(H_, cy + half * 0.8)), int(max(0, cx - half)), int(min(W_, cx + half)))
        with vision.FaceLandmarker.create_from_options(opt) as det:
            for i in lib.open:
                src = lib.items[i]["src"]
                if i != self.base_idx and _family(src) is None:
                    continue
                img = lib.base[..., :3] if i == self.base_idx else lib.fixed[i][..., :3]
                P, spread = _landmarks(np.ascontiguousarray(img), det, crop)
                if P is None:
                    continue
                mw = float(np.linalg.norm(P[61] - P[291]))
                if i != self.base_idx and spread > max(1.0, 0.02 * mw):     # 開きの点がぶれるポーズは補間の端に使わない
                    self.unstable += 1
                    continue
                self.pts[i] = P[IDX] - np.float32([x0, y0])
        # 系列ごとに 開き順 の一覧(元の写真を「閉じ」として先頭に)
        self.fam = {}
        for i in self.pts:
            f = _family(lib.items[i]["src"])
            if f is not None:
                self.fam.setdefault(f, []).append(i)
        for f in self.fam:
            lst = sorted(self.fam[f], key=lambda i: lib.items[i]["jaw"])
            if self.base_idx in self.pts:
                lst = [self.base_idx] + lst
            self.fam[f] = lst
        h, w = y1 - y0, x1 - x0
        b = [[0, 0], [w / 2, 0], [w - 1, 0], [w - 1, h / 2], [w - 1, h - 1], [w / 2, h - 1], [0, h - 1], [0, h / 2]]
        self.border = np.float32(b)
        self.maxgap = float(os.environ.get("AVATAR_INTERP_GAP", "0.20"))
        self.prev = None          # 前のコマで実際に描いた開き
        self.pair, self.side = None, 0
        self.used = 0

    def _patch(self, i):
        y0, y1, x0, x1 = self.roi
        img = self.lib.base if i == self.base_idx else self.lib.fixed[i]
        return np.ascontiguousarray(img[y0:y1, x0:x1, :3]).astype(np.float32)

    def _warp(self, img, src, dst):
        """src の点を dst の点に動かす区分アフィン(三角形ごと)"""
        from scipy.spatial import Delaunay
        S = np.vstack([src, self.border]); Dd = np.vstack([dst, self.border])
        tri = Delaunay(Dd).simplices
        out = np.zeros_like(img)
        h, w = img.shape[:2]
        for t in tri:
            s3 = S[t]; d3 = Dd[t]
            x, y, bw, bh = cv2.boundingRect(np.round(d3).astype(np.int32))
            if bw <= 0 or bh <= 0:
                continue
            M = cv2.getAffineTransform(s3.astype(np.float32), (d3 - np.float32([x, y])).astype(np.float32))
            piece = cv2.warpAffine(img, M, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = np.zeros((bh, bw), np.float32)
            cv2.fillConvexPoly(mask, np.round(d3 - np.float32([x, y])).astype(np.int32), 1.0, cv2.LINE_AA)
            xa, ya = max(0, x), max(0, y); xb, yb = min(w, x + bw), min(h, y + bh)
            if xb <= xa or yb <= ya:
                continue
            pm = mask[ya - y:yb - y, xa - x:xb - x, None]; pp = piece[ya - y:yb - y, xa - x:xb - x]
            out[ya:yb, xa:xb] = out[ya:yb, xa:xb] * (1 - pm) + pp * pm
        return out

    def geometry(self):
        """ループ9: ポーズごとの外唇の輪郭(口の中心を原点、口幅で割る)と口角の上がり(上が正、口幅で割る)"""
        out = {}
        o = [IDX.index(i) for i in LIP_OUT]; c61, c291, c0, c17 = IDX.index(61), IDX.index(291), IDX.index(0), IDX.index(17)
        for i, P in self.pts.items():
            mw = float(np.linalg.norm(P[c61] - P[c291])) + 1e-6
            ctr = (P[c61] + P[c291]) / 2
            out[i] = dict(contour=(P[o] - ctr) / mw,
                          # 上唇・下唇の中央の中点より口角がどれだけ上か(開きにつられない)
                          smile=float(((P[c0][1] + P[c17][1]) / 2 - (P[c61][1] + P[c291][1]) / 2) / mw))
        return out

    def _J(self, i):
        return 0.0 if i == self.base_idx else float(self.lib.items[i]["jaw"])

    def target(self, idx, jt, close):
        """このコマで描く (lo, hi, alpha, 描く開き)。そのポーズを貼るときは (idx, None, 0, J)"""
        lib = self.lib
        f = _family(lib.items[idx]["src"])
        jsel = self._J(idx)
        if close or f is None or f not in self.fam or idx not in self.pts:
            return idx, None, 0.0, jsel
        lst = self.fam[f]; J = [self._J(i) for i in lst]
        # ループ8 指摘2: 選んだポーズのまわり(±.12)・前のコマからの変化(±.25)・系列の範囲 の共通部分に目標を入れる
        lo_b, hi_b = jsel - 0.12, jsel + 0.12
        if self.prev is not None:
            fj = float(os.environ.get("AVATAR_FASTJ", "0.25"))
            lo_b, hi_b = max(lo_b, self.prev - fj), min(hi_b, self.prev + fj)
        lo_b, hi_b = max(lo_b, J[0]), min(hi_b, J[-1])
        if lo_b <= hi_b:
            x = float(np.clip(jt, lo_b, hi_b))
        else:                                 # 共通部分が無い: 選んだポーズの範囲で前のコマに一番近い値
            x = float(np.clip(self.prev if self.prev is not None else jt, max(jsel - 0.12, J[0]), min(jsel + 0.12, J[-1])))
        if x <= J[0] or x >= J[-1]:
            return idx, None, 0.0, jsel
        k = int(np.searchsorted(J, x)) - 1
        lo, hi = lst[k], lst[k + 1]
        if J[k + 1] - J[k] > self.maxgap or J[k + 1] - J[k] < 0.01 or lo not in self.pts or hi not in self.pts:
            return idx, None, 0.0, jsel
        # ループ8 指摘1: 点を線形に混ぜた後の唇のすき間は alpha に比例しない。すき間が目標になる alpha を二分探索
        u = (x - J[k]) / (J[k + 1] - J[k])
        d_lo = self.pts[lo][I13] - self.pts[lo][I14]; d_hi = self.pts[hi][I13] - self.pts[hi][I14]
        g_lo, g_hi = float(np.linalg.norm(d_lo)), float(np.linalg.norm(d_hi))
        want = g_lo + u * (g_hi - g_lo)
        gap = lambda a: float(np.linalg.norm((1 - a) * d_lo + a * d_hi))
        a = u
        if g_hi > g_lo + 0.5:
            lo_a, hi_a = 0.0, 1.0
            for _ in range(10):
                mid = (lo_a + hi_a) / 2
                if gap(mid) < want:
                    lo_a = mid
                else:
                    hi_a = mid
            a = (lo_a + hi_a) / 2
        return lo, hi, float(np.clip(a, 0, 1)), x

    def compose(self, idx, jt, close, blink):
        lib = self.lib
        lo, hi, a, x = self.target(idx, jt, close)
        if hi is None or a < 0.04 or a > 0.96:
            use = lo if hi is None or a < 0.5 else hi
            self.prev = self._J(use); self.pair = None       # 実際に描いた開きを次のコマへ
            return lib.compose_lp(use, blink)
        y0, y1, x0, x1 = self.roi
        P = (1 - a) * self.pts[lo] + a * self.pts[hi]
        A = self._warp(self._patch(lo), self.pts[lo], P)
        B = self._warp(self._patch(hi), self.pts[hi], P)
        mix = (1 - a) * A + a * B
        # ループ8 指摘5: 口の中(歯・舌)は混ぜると歯の縁が透ける。内唇の内側は片側から取る(.65/.35 で行き来を抑える)
        if self.pair != (lo, hi):
            self.pair, self.side = (lo, hi), (0 if a < 0.5 else 1)
        elif self.side == 0 and a > 0.65:
            self.side = 1
        elif self.side == 1 and a < 0.35:
            self.side = 0
        h, w = mix.shape[:2]
        im = np.zeros((h, w), np.float32)
        cv2.fillPoly(im, [np.round(P[INNER]).astype(np.int32)], 1.0, cv2.LINE_AA)
        im = cv2.GaussianBlur(im, (0, 0), 1.2)[..., None]
        mix = mix * (1 - im) + (B if self.side else A) * im
        img, used = lib.compose_lp(lo, blink)
        img = img.astype(np.float32)
        m = lib.mmask[y0:y1, x0:x1]
        base = lib.base[y0:y1, x0:x1, :3].astype(np.float32)
        # 目のまばたきは compose_lp で済んでいる。口の範囲だけ置き換える
        img[y0:y1, x0:x1, :3] = base * (1 - m) + mix * m
        self.used += 1
        self.prev = x
        return np.clip(img + .5, 0, 255).astype(np.uint8), used
