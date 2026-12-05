#!/usr/bin/env python3
"""
avatar.py — 写真1枚 / 動画 / 表情画像セット から「話すキャラ」を作り、HyperFrames で仕上げる。

  prepare  : 入力を読み、人物を切り抜き、顔の目印(口・目・眉)を取る。人物を消した背景(プレート)も作る
             --image 写真1枚 → 口・目・眉は変形で作る(モデル不要)
             --video 動画     → フレームを画像化し、口の開き・形・目を測ってポーズ集にする(グリーンバックでも普通の背景でも)
             --poses フォルダ → 画像AIなどで作った表情差分を測ってポーズ集にする
  drive    : 音声(+台詞)から、コマごとの 口の開き・口の形・まばたき・眉・うなずき・首振り・息 を決める
  render   : 透過のキャラ動画(char.webm)と確認用MP4を書き出し、口の開きを書き出したコマで測って答え合わせ
  hf       : HyperFrames のプロジェクトを作り(背景 → 人物の後ろの文字 → キャラ → テロップ・字幕)、レンダリング
  external : Veed / MiniMax / LTX-2.3 などで口パク済みの動画を取り込み、切り抜きと HyperFrames の仕上げだけ行う
  all      : prepare → drive → render → hf

例:
  python3 avatar.py all --image me.jpg --audio voice.wav --text "こんにちは、今日は…" --out work_me
  python3 avatar.py all --video talk.mp4 --audio tts.wav --text-file script.txt --bg studio.jpg --out work_v
"""
import argparse, glob, json, math, os, random, shutil, subprocess, sys
from types import SimpleNamespace
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import greenlip as G                                     # 音声処理・母音の割り当て・クロマキー・顔の目印を流用

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def imread(path, flags=cv2.IMREAD_COLOR):
    """日本語を含むパスでも読める cv2.imread"""
    try:
        buf = np.fromfile(path, np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, flags) if buf.size else None


def imwrite(path, img):
    """日本語を含むパスにも書ける cv2.imwrite"""
    ok, buf = cv2.imencode(os.path.splitext(path)[1] or ".png", img)
    if ok:
        buf.tofile(path)
    return ok


def npx():
    """Windows では npx は npx.cmd なので、実体のパスを探して使う"""
    return shutil.which("npx") or "npx"


def log(*a):
    print(*a, flush=True)


# =====================================================================================
#  切り抜き
# =====================================================================================
_SESS = {}


def is_greenscreen(img):
    h, w = img.shape[:2]; b = max(4, min(h, w) // 30)
    px = np.concatenate([img[:b].reshape(-1, 3), img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)]).astype(int)
    bb, gg, rr = np.median(px, 0)
    return gg > rr + 40 and gg > bb + 25


def cutout(img, method="auto", key=None):
    """BGR → BGRA。auto: グリーンバックならクロマキー、それ以外は人物用の切り抜きモデル"""
    if img.shape[2] == 4 and img[..., 3].min() < 250:
        return img
    if method == "auto":
        method = "chroma" if is_greenscreen(img) else "u2net"
    if method == "chroma":
        key = key if key is not None else G.estimate_key(img)
        return G.cutout(img, key, SimpleNamespace(key_t1=22, key_t2=42, despill=1.0))
    from rembg import new_session, remove
    name = {"u2net": "u2net_human_seg", "birefnet": "birefnet-portrait", "isnet": "isnet-general-use"}[method]
    if name not in _SESS:
        _SESS[name] = new_session(name)
    rgba = remove(cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGBA), session=_SESS[name])
    rgba = np.asarray(rgba)
    out = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    out[..., :3] = img[..., :3]
    return out


def make_plate(img, alpha):
    """人物を消した背景(体が揺れても後ろが空かないように)。グリーンバックなら無地の暗い背景"""
    if is_greenscreen(img):
        h, w = alpha.shape
        g = np.linspace(0, 1, h)[:, None, None]
        return (np.float32([34, 30, 27]) * (1 - g) + np.float32([20, 17, 15]) * g).repeat(w, 1).astype(np.uint8)
    m = (alpha > 20).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    h, w = m.shape; s = 512 / max(h, w)
    small = cv2.resize(img[..., :3], (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    fill = cv2.inpaint(small, ms, 9, cv2.INPAINT_TELEA)
    fill = cv2.GaussianBlur(cv2.resize(fill, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 3)
    a = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 4)[..., None]
    return (img[..., :3] * (1 - a) + fill * a).astype(np.uint8)


# =====================================================================================
#  顔の目印 → 骨組み(リグ)
# =====================================================================================
def parse_box(s):
    return [float(v) for v in s.split(",")] if s else None


def rig_from_landmarks(p):
    p = np.asarray(p, np.float32)
    return dict(src="lm", pts=p.tolist(),
                mouth_l=p[48], mouth_r=p[54], inner_u=p[62], inner_l=p[66], lip_u=p[51], lip_l=p[57],
                eyes=[p[36:42], p[42:48]], brows=[p[17:22], p[22:27]], nose=p[30], chin=p[8],
                face_l=p[0], face_r=p[16])


def rig_from_boxes(mouth, eyes):
    """アニメ顔など顔の目印が取れないとき: 口と目の範囲(x,y,w,h)から骨組みを作る"""
    mx, my, mw, mh = mouth; ex, ey, ew, eh = eyes
    cy = my + mh / 2
    ml, mr = np.float32([mx + mw * .12, cy]), np.float32([mx + mw * .88, cy])
    eyes_pts = []
    for k in range(2):
        x0 = ex + k * ew / 2 + ew * .08; x1 = ex + (k + 1) * ew / 2 - ew * .08; yc = ey + eh / 2; hh = eh * .32
        eyes_pts.append(np.float32([[x0, yc], [x0 + (x1 - x0) / 3, yc - hh], [x0 + 2 * (x1 - x0) / 3, yc - hh], [x1, yc],
                                    [x0 + 2 * (x1 - x0) / 3, yc + hh], [x0 + (x1 - x0) / 3, yc + hh]]))
    brows = [np.float32([[e[0, 0] + (e[3, 0] - e[0, 0]) * t, e[1, 1] - eh * .55 - eh * .15 * math.sin(math.pi * t)] for t in np.linspace(0, 1, 5)])
             for e in eyes_pts]
    fw = ew * 1.55
    return dict(src="box", pts=None, mouth_l=ml, mouth_r=mr, inner_u=np.float32([mx + mw / 2, cy - 1]), inner_l=np.float32([mx + mw / 2, cy + 1]),
                lip_u=np.float32([mx + mw / 2, my + mh * .2]), lip_l=np.float32([mx + mw / 2, my + mh * .8]),
                eyes=eyes_pts, brows=brows, nose=np.float32([ex + ew / 2, (ey + eh + my) / 2]),
                chin=np.float32([mx + mw / 2, my + mh + mw * .8]), face_l=np.float32([ex + ew / 2 - fw / 2, ey + eh]),
                face_r=np.float32([ex + ew / 2 + fw / 2, ey + eh]))


def rig_json(r):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else [x.tolist() for x in v] if isinstance(v, list) and v and isinstance(v[0], np.ndarray) else v)
            for k, v in r.items()}


def rig_load(d):
    r = dict(d)
    for k in ("mouth_l", "mouth_r", "inner_u", "inner_l", "lip_u", "lip_l", "nose", "chin", "face_l", "face_r"):
        r[k] = np.float32(d[k])
    r["eyes"] = [np.float32(e) for e in d["eyes"]]; r["brows"] = [np.float32(b) for b in d["brows"]]
    return r


def find_rig(img, args):
    if args.mouth and args.eyes:
        return rig_from_boxes(parse_box(args.mouth), parse_box(args.eyes))
    L = G.Landmarker(); L.last = None
    p = L(cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY))
    if p is None:
        sys.exit("顔の目印が取れませんでした(アニメ顔など)。--mouth x,y,w,h と --eyes x,y,w,h で口と両目の範囲を指定してください")
    return rig_from_landmarks(p)


def dark_height(gray, c, mw):
    """口の中心のまわりで、暗い画素が多い行の数 ÷ 口の幅(= 口の開き)"""
    x0, x1 = int(c[0] - mw * .3), int(c[0] + mw * .3); y0, y1 = int(c[1] - mw * .35), int(c[1] + mw * .75)
    g = gray[max(0, y0):y1, max(0, x0):x1]
    if g.size == 0:
        return 0.0
    ref = np.percentile(g, 80)
    rows = (g < ref * .45).mean(1) > 0.3
    return float(rows.sum()) / mw


def eye_dark(gray, e):
    """目の範囲の暗い画素の割合(まばたきで減る)"""
    ew = float(np.ptp(e[:, 0])) + 1
    x0, x1 = int(e[:, 0].min()), int(e[:, 0].max()) + 1; yc = e[:, 1].mean()
    g = gray[max(0, int(yc - ew * .3)):int(yc + ew * .3), max(0, x0):x1]
    if g.size == 0:
        return 0.0
    ref = np.percentile(gray[max(0, int(yc + ew * .45)):int(yc + ew * .9), max(0, x0):x1], 70) if yc + ew * .9 < gray.shape[0] else 180
    return float((g < ref * .5).mean())


def measure_face(img_rgba, rig_base, L=None):
    """1枚の画像の 口の開き(唇のすき間÷口の幅)・口の幅÷目の間隔・目の開き を測る"""
    gray = cv2.cvtColor(img_rgba[..., :3], cv2.COLOR_BGR2GRAY)
    if rig_base["src"] == "lm" and L is not None:
        p = L(gray)
        if p is None:
            return None
        m = G.lm_metrics(p)
        mw = float(np.linalg.norm(p[54] - p[48])); ed = float(np.linalg.norm(p[36:42].mean(0) - p[42:48].mean(0)))
        return dict(gap=m["mouth"], width=mw / ed, eye=m["eye"], pts=p)
    # 範囲指定: 口の範囲の中の暗い塊の 高さ・幅
    ml, mr = rig_base["mouth_l"], rig_base["mouth_r"]; mw = float(np.linalg.norm(mr - ml))
    cx, cy = (ml + mr) / 2
    x0, x1 = int(cx - mw * .75), int(cx + mw * .75); y0, y1 = int(cy - mw * .45), int(cy + mw * .6)
    patch = gray[max(0, y0):y1, max(0, x0):x1]
    skin = np.percentile(gray[int(cy - mw):int(cy - mw * .5), int(cx - mw * .5):int(cx + mw * .5)], 60) if cy - mw > 0 else 180
    dark = (patch < skin * .55).astype(np.uint8)
    ys, xs = np.nonzero(dark)
    gap = (ys.max() - ys.min() + 1) / mw if len(ys) > 4 else 0.0
    wid = (xs.max() - xs.min() + 1) / mw if len(xs) > 4 else 1.0
    eyes = 0.0
    for e in rig_base["eyes"]:
        ex0, ey0 = e.min(0) - 3; ex1, ey1 = e.max(0) + 3
        pe = gray[int(ey0):int(ey1), int(ex0):int(ex1)]
        eyes += float((pe < skin * .55).mean()) if pe.size else 0
    return dict(gap=float(gap), width=float(wid), eye=eyes / 2, pts=None)


# =====================================================================================
#  顔の変形(写真1枚から 口・目・眉を作る)
# =====================================================================================
def _smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


class FaceRig:
    def __init__(self, rgba, rig):
        self.base = rgba; self.r = rig
        H, W = rgba.shape[:2]
        ml, mr = rig["mouth_l"], rig["mouth_r"]
        self.mw = float(np.linalg.norm(mr - ml)); self.fw = float(np.linalg.norm(rig["face_r"] - rig["face_l"]))
        self.mc = (ml + mr) / 2 + np.float32([0, (rig["inner_l"][1] + rig["inner_u"][1]) / 2 - (ml[1] + mr[1]) / 2])
        self.ang = math.atan2(mr[1] - ml[1], mr[0] - ml[0])
        chin_d = float(np.dot(rig["chin"] - self.mc, [-math.sin(self.ang), math.cos(self.ang)]))
        self.chin_v = max(self.mw * .6, chin_d)
        # 顔のまわりだけ処理する(速さのため)
        allp = np.vstack([rig["eyes"][0], rig["eyes"][1], rig["brows"][0], rig["brows"][1], [rig["chin"], ml, mr]])
        x0, y0 = allp.min(0) - self.fw * .35; x1, y1 = allp.max(0) + self.fw * .35
        self.box = (max(0, int(x0)), max(0, int(y0 - self.fw * .1)), min(W, int(x1)), min(H, int(y1 + self.fw * .25)))
        bx0, by0, bx1, by1 = self.box
        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
        self.xx, self.yy = xx, yy
        c, s = math.cos(self.ang), math.sin(self.ang)
        self.u = (xx - self.mc[0]) * c + (yy - self.mc[1]) * s
        self.v = -(xx - self.mc[0]) * s + (yy - self.mc[1]) * c
        crop = rgba[by0:by1, bx0:bx1]
        # 唇・口の中・歯の色
        lipmask = np.zeros(crop.shape[:2], np.uint8)
        if rig["src"] == "lm":
            poly = (np.float32(rig["pts"])[48:60] - [bx0, by0]).astype(np.int32)
            cv2.fillPoly(lipmask, [poly], 1)
        else:
            cv2.ellipse(lipmask, (int(self.mc[0] - bx0), int(self.mc[1] - by0)), (int(self.mw / 2), int(self.mw * .12)), math.degrees(self.ang), 0, 360, 1, -1)
        lips = crop[..., :3][lipmask > 0]
        self.lip = np.median(lips, 0) if len(lips) else np.float32([90, 90, 160])
        face_light = float(np.percentile(cv2.cvtColor(crop[..., :3], cv2.COLOR_BGR2GRAY)[crop[..., 3] > 200], 70)) / 255
        self.cav = np.float32([24, 20, 46]) * (0.6 + 0.6 * face_light)
        self.teeth = np.float32([236, 240, 244]) * (0.82 + 0.2 * face_light)
        self.tongue = self.lip * .78 + np.float32([60, 60, 150]) * .22
        # 閉じた目のまぶた(目の部分を周りの肌で塗りつぶした絵)
        self.lid = []
        for e in rig["eyes"]:
            m = np.zeros(crop.shape[:2], np.uint8)
            pts = (e - [bx0, by0]).astype(np.int32)
            cv2.fillPoly(m, [cv2.convexHull(pts)], 255)
            eh = max(3, int(np.ptp(e[:, 1]) * 0.6) + 2)
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (eh * 2 + 1, eh * 2 + 1)))
            skin = cv2.inpaint(np.ascontiguousarray(crop[..., :3]), m, 7, cv2.INPAINT_TELEA)
            skin = cv2.GaussianBlur(skin, (0, 0), 1.2)
            self.lid.append(skin)

    # ---- 口 ----
    def _mouth_field(self, jaw, shape):
        u, v, mw = self.u, self.v, self.mw
        o = max(jaw, 0.0) * mw * 0.42
        rnd = max(0.0, -shape); spr = max(0.0, shape)
        Wm = mw * (1.0 + 0.10 * spr - 0.30 * rnd)                 # 口の横幅(広げる/すぼめる)
        if rnd > 0:
            o *= 1 + 0.25 * rnd
        lens = np.clip(1 - (2 * u / Wm) ** 2, 0, 1) ** 0.6
        broad = np.exp(-(u / (0.95 * mw)) ** 2)
        t = np.clip(v / (0.6 * mw), 0, 1)
        Lu = (1 - t) * lens + t * broad
        ramp = np.where(v > 0, np.where(v < self.chin_v, 1.0, np.exp(-((v - self.chin_v) / (0.45 * mw)) ** 2)), 0.0)
        dv = o * Lu * ramp                                          # 下唇とあごが下がる
        dv += np.where(v <= 0, -0.18 * o * lens * np.exp(-(np.minimum(v, 0) / (0.3 * mw)) ** 2), 0)   # 上唇が少し上がる
        # 唇を閉じて押しつける(ま・ば・ぱ)
        if jaw < 0:
            pr = min(1.0, -jaw / 0.15) * 0.05 * mw
            g = lens * np.exp(-(v / (0.22 * mw)) ** 2)
            dv += np.where(v > 0, -pr * g, pr * g)
        # 横方向: 口角が外へ(い・え)/内へ(う・お)
        k = 0.10 * spr - 0.17 * rnd
        du = k * mw * np.clip(u / (mw / 2), -1.4, 1.4) * np.exp(-(v / (0.4 * mw)) ** 2) * np.exp(-np.maximum(np.abs(u) - mw * .6, 0) ** 2 / (0.35 * mw) ** 2)
        gap_top = -0.18 * o * lens; gap_bot = o * lens
        return du, dv, gap_top, gap_bot, Wm, o

    def _brow_field(self, brow):
        dv = np.zeros_like(self.u)
        if abs(brow) < 1e-3:
            return dv
        for b, e in zip(self.r["brows"], self.r["eyes"]):
            cx, cy = b.mean(0); bw = float(np.ptp(b[:, 0])) + 1; eye_top = e[:, 1].min()
            g = np.exp(-((self.xx - cx) / (bw * .75)) ** 2) * np.exp(-((self.yy - cy) / (self.fw * .09)) ** 2)
            g *= np.clip((eye_top - self.yy) / (self.fw * .04), 0, 1)       # 目そのものは動かさない
            dv += -brow * self.fw * 0.035 * g
        return dv

    def render(self, jaw=0.0, shape=0.0, blink=0.0, brow=0.0, base=None, mouth=True):
        base = self.base if base is None else base
        out = base.copy()
        bx0, by0, bx1, by1 = self.box
        crop = base[by0:by1, bx0:bx1]
        c, s = math.cos(self.ang), math.sin(self.ang)
        dxx = np.zeros_like(self.u); dyy = np.zeros_like(self.u)
        if mouth:
            du, dv, gtop, gbot, Wm, o = self._mouth_field(jaw, shape)
            dxx += du * c - dv * s; dyy += du * s + dv * c
        bdv = self._brow_field(brow); dyy += bdv
        warped = cv2.remap(crop, self.xx - dxx - bx0, self.yy - dyy - by0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if mouth and o > 0.6:
            warped = self._paint_mouth(warped, gtop, gbot, Wm, o, jaw)
        if blink > 0.02:
            warped = self._paint_blink(warped, blink, bdv)
        out[by0:by1, bx0:bx1] = warped
        return out

    def _paint_mouth(self, img, gtop, gbot, Wm, o, jaw):
        u, v = self.u, self.v
        inside = (v > gtop) & (v < gbot) & (np.abs(u) < Wm / 2)
        m = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.1)
        if m.max() < 0.05:
            return img
        h = np.maximum(gbot - gtop, 1e-3)
        f = np.clip((v - gtop) / h, 0, 1)                           # 0=上唇の内側, 1=下唇の内側
        ur = np.clip(np.abs(u) / (Wm / 2), 0, 1)                   # 0=中央, 1=口角
        # 口の中: 奥ほど暗い赤
        col = np.empty(img.shape[:2] + (3,), np.float32)
        col[:] = self.cav
        col *= (0.7 + 0.5 * (1 - ur ** 2))[..., None] * (0.85 + 0.25 * np.sin(np.pi * f))[..., None]
        gap = gbot - gtop
        # 上の歯: 上唇のすぐ下に、角の丸い帯
        th = np.minimum(gap * 0.32, self.mw * 0.10)
        tv = (v - gtop) / np.maximum(th, 1e-3)
        tmask = np.clip(1 - tv, 0, 1) ** 0.35 * (tv >= 0) * np.clip(1 - (u / (Wm * .40)) ** 2, 0, 1) ** 0.5
        tcol = self.teeth * (0.80 + 0.2 * (1 - np.clip(tv, 0, 1)))[..., None] * (0.85 + 0.15 * (1 - ur))[..., None]
        col = col * (1 - tmask[..., None]) + tcol * tmask[..., None]
        # 下の歯(大きく開けたときだけ、うっすら)
        if jaw > 0.7:
            bv = (gbot - v) / np.maximum(gap * 0.12, 1e-3)
            bm = np.clip(1 - bv, 0, 1) ** 0.5 * (bv >= 0) * np.clip(1 - (u / (Wm * .30)) ** 2, 0, 1) * 0.55
            col = col * (1 - bm[..., None]) + tcol * bm[..., None]
        # 舌: 下側に丸く
        if jaw > 0.45:
            k = min(1.0, (jaw - 0.45) / 0.4)
            tg = ((u / (Wm * .28)) ** 2 + ((v - gbot) / np.maximum(gap * .38, 1e-3)) ** 2) < 1
            tgm = cv2.GaussianBlur(tg.astype(np.float32), (0, 0), 1.5) * k * 0.85
            col = col * (1 - tgm[..., None]) + self.tongue * (0.75 + 0.25 * (1 - ur))[..., None] * tgm[..., None]
        # 唇の内側の影
        edge = np.exp(-(np.minimum(np.abs(v - gtop), np.abs(v - gbot)) / 1.6) ** 2)
        col *= (1 - 0.3 * edge)[..., None]
        a = m[..., None]
        img = img.copy()
        img[..., :3] = (img[..., :3] * (1 - a) + col * a).clip(0, 255).astype(np.uint8)
        return img

    def _paint_blink(self, img, blink, bdv):
        bx0, by0 = self.box[:2]
        img = img.copy()
        for e, lid in zip(self.r["eyes"], self.lid):
            p = e - [bx0, by0]
            ew = p[3, 0] - p[0, 0]
            x0, x1 = p[0, 0] - ew * .2, p[3, 0] + ew * .2
            ex = np.arange(int(x0) - 2, int(x1) + 3)
            t = np.clip((ex - p[0, 0]) / max(ew, 1), 0, 1)
            top = np.interp(t, [0, 1 / 3, 2 / 3, 1], [p[0, 1], p[1, 1], p[2, 1], p[3, 1]])
            bot = np.interp(t, [0, 1 / 3, 2 / 3, 1], [p[0, 1], p[5, 1], p[4, 1], p[3, 1]])
            hh = np.maximum(bot - top, ew * .08)
            top = top - hh * 0.55 - ew * .05                        # まつげ・二重の線まで覆う
            closed = bot + hh * 0.15                                # 下まぶたの少し下まで閉じる
            edge = top + blink * (closed - top)
            y0, y1 = int(top.min()) - 3, int(bot.max()) + 4
            y0 = max(0, y0); y1 = min(img.shape[0], y1)
            for i, x in enumerate(ex):
                if x < 0 or x >= img.shape[1]:
                    continue
                ys = np.arange(y0, y1)
                inside = (ys >= top[i] - 1) & (ys <= edge[i])
                a = np.clip(edge[i] - ys + 0.5, 0, 1) * inside * np.clip(min(x - x0, x1 - x) / (ew * .07 + 1), 0, 1)
                col = lid[ys, x].astype(np.float32)
                img[ys, x, :3] = (img[ys, x, :3] * (1 - a[:, None]) + col * a[:, None]).astype(np.uint8)
                # まつげの線
                ly = int(round(edge[i]))
                if blink > 0.25 and 0 <= ly < img.shape[0] and p[0, 0] - 2 <= x <= p[3, 0] + 2:
                    k = blink * np.clip(min(x - p[0, 0], p[3, 0] - x) / 4 + .3, 0.3, 1)
                    for dy, w in ((0, 0.75), (1, 0.45)):
                        if ly + dy < img.shape[0]:
                            img[ly + dy, x, :3] = (img[ly + dy, x, :3] * (1 - w * k) + np.float32([30, 25, 25]) * w * k).astype(np.uint8)
        return img


# =====================================================================================
#  体の変形(首振り・うなずき・傾き・息・髪のゆれ)
# =====================================================================================
class BodyRig:
    def __init__(self, alpha, rig):
        H, W = alpha.shape
        self.H, self.W = H, W
        fw = float(np.linalg.norm(rig["face_r"] - rig["face_l"])); self.fw = fw
        eyes_c = (rig["eyes"][0].mean(0) + rig["eyes"][1].mean(0)) / 2
        fc = (eyes_c + rig["chin"]) / 2; self.fc = fc
        chin = rig["chin"]
        self.neck = np.float32([fc[0], chin[1] + fw * .12])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xx, self.yy = xx, yy
        self.w_head = 1 - _smooth((yy - (chin[1] - fw * .05)) / (fw * .35))
        self.w_fc = np.exp(-(((xx - fc[0]) / (fw * .42)) ** 2 + ((yy - fc[1]) / (fw * .55)) ** 2))
        sh_y = chin[1] + fw * .55
        bottom = float(np.nonzero(alpha.max(1) > 20)[0].max()) if (alpha > 20).any() else H
        self.w_breath = np.clip((bottom - yy) / max(bottom - sh_y, 1), 0, 1)
        face = np.zeros((H, W), np.uint8)
        cv2.ellipse(face, (int(fc[0]), int(fc[1])), (int(fw * .62), int(fw * .8)), 0, 0, 360, 1, -1)
        hair = (alpha > 30) & (face == 0) & (yy < sh_y) & (np.abs(xx - fc[0]) < fw * 1.4)
        self.w_hair = cv2.GaussianBlur(hair.astype(np.float32), (0, 0), fw * .06) * (1 - _smooth((yy - chin[1]) / (fw * .6))) ** 0
        self.w_hair *= np.clip(np.abs(xx - fc[0]) / (fw * .5), 0, 1)      # 顔から離れた毛先ほど遅れる

    def warp(self, img, yaw=0.0, nod=0.0, roll=0.0, breath=0.0, hair=(0.0, 0.0)):
        fw = self.fw
        yaw_px, nod_px = yaw * fw * .012, nod * fw * .012
        dx = self.w_head * yaw_px * (0.35 + 0.65 * self.w_fc)            # 鼻のほうが耳より大きく動く
        dy = self.w_head * nod_px * (0.4 + 0.6 * self.w_fc)
        r = math.radians(roll)
        dx += self.w_head * (-r * (self.yy - self.neck[1]))
        dy += self.w_head * (r * (self.xx - self.neck[0]))
        dy -= breath * fw * .03 * self.w_breath
        dx += self.w_hair * hair[0]; dy += self.w_hair * hair[1]
        return cv2.remap(img, self.xx - dx, self.yy - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


# =====================================================================================
#  prepare
# =====================================================================================
def prepare(args):
    out = args.out; os.makedirs(out, exist_ok=True)
    meta = dict(mode=None)
    if args.image:
        img = imread(args.image, cv2.IMREAD_UNCHANGED)
        if img is None:
            sys.exit(f"画像を開けません: {args.image}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = fit_size(img, args.max_size)
        if args.lp:
            args.poses = liveportrait_poses(args, img[..., :3])
    if args.image and not args.lp:
        rgba = cutout(img, args.matte)
        rig = find_rig(rgba, args)
        meta.update(mode="image")
        save_base(out, img, rgba, rig, meta)
        log(f"写真: {img.shape[1]}x{img.shape[0]} 顔の目印={rig['src']}")
    elif args.video or args.poses:
        frames = list(read_source_frames(args))
        if not frames:
            sys.exit("フレームが読めませんでした")
        log(f"候補のコマ: {len(frames)} 枚")
        L = G.Landmarker() if not (args.mouth and args.eyes) else None
        # 1) 全コマを測る(縮小して)
        rows = []
        for k, (name, img) in enumerate(frames):
            rgba = cutout(img, args.matte)
            r = None
            if L is not None:
                L.last = None
                p = L(cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2GRAY))
                if p is not None:
                    r = rig_from_landmarks(p)
            if r is None and args.mouth and args.eyes:
                r = rig_from_boxes(parse_box(args.mouth), parse_box(args.eyes))
            if r is None:
                continue
            if r["src"] == "lm":
                p = np.float32(r["pts"]); mw = float(np.linalg.norm(p[54] - p[48])); ed = float(np.linalg.norm(p[36:42].mean(0) - p[42:48].mean(0)))
                mm = G.lm_metrics(p)
                gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2GRAY)
                # 位置は目印、開きは「口の中の暗い部分の高さ」で測る(目印は唇の内側に弱いため)
                m = dict(gap=dark_height(gray, (p[48] + p[54]) / 2, mw), width=mw / ed,
                         eye=sum(eye_dark(gray, p[a:a + 6]) for a in (36, 42)) / 2)
                head = (mm["hx"], mm["hy"], mm["scale"], mm["roll"])
            else:
                m = measure_face(rgba, r)
                head = (0, 0, 1, 0)
            rows.append(dict(name=name, img=img, rgba=rgba, rig=r, head=head, sharp=float(cv2.Laplacian(cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), **m))
        if len(rows) < 3:
            sys.exit("顔を測れたコマが少なすぎます(アニメ顔なら --mouth/--eyes を指定)")
        rows = build_library(args, rows, out)
        meta.update(mode="library")
        base = rows[0]
        save_base(out, base["img"], base["rgba"], base["rig"], meta)
    else:
        sys.exit("--image / --video / --poses のどれかを指定してください")
    with open(os.path.join(out, "prep.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


def fit_size(img, max_side):
    h, w = img.shape[:2]; s = min(1.0, max_side / max(h, w))
    return cv2.resize(img, (int(w * s) // 2 * 2, int(h * s) // 2 * 2), interpolation=cv2.INTER_AREA) if s < 1 else img[: h // 2 * 2, : w // 2 * 2]


def read_source_frames(args):
    if args.poses:
        for f in sorted(glob.glob(os.path.join(args.poses, "*"))):
            if f.lower().endswith(IMG_EXT):
                im = imread(f, cv2.IMREAD_UNCHANGED)
                if im is not None:
                    if im.ndim == 2:
                        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                    yield os.path.basename(f), fit_size(im, args.max_size)
        return
    cap = cv2.VideoCapture(args.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, n // args.samples)
    k = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        k += 1
        if k % step == 0:
            yield f"frame{k:05d}", fit_size(fr, args.max_size)
    cap.release()


def build_library(args, rows, out):
    """動画のコマ・表情差分から、口の開き×形×目 の違うコマを選び、基準コマ(口とじ・目開き)にそろえる"""
    gap = np.array([r["gap"] for r in rows]); wid = np.array([r["width"] for r in rows]); eye = np.array([r["eye"] for r in rows])
    hd = np.array([r["head"] for r in rows], float)
    e_ratio = eye / (np.percentile(eye, 60) + 1e-9)
    # 頭の位置が中央値に近いものだけ(大きく動いたコマは使わない)
    med = np.median(hd, 0); unit = max(1e-6, med[2] * 0.15) if rows[0]["rig"]["src"] == "lm" else 1
    pe = np.hypot(hd[:, 0] - med[0], hd[:, 1] - med[1]) / unit + np.abs(hd[:, 2] / max(med[2], 1e-6) - 1) * 4 + np.abs(hd[:, 3] - med[3]) / 6
    ok = pe <= max(np.percentile(pe, args.stable_pct), 0.3)
    g_lo, g_hi = np.percentile(gap[ok], 3), np.percentile(gap[ok], 98)
    jaw = np.clip((gap - g_lo) / max(g_hi - g_lo, 1e-6), 0, 1.3)
    w0 = np.median(wid[ok & (jaw < 0.25)]) if (ok & (jaw < 0.25)).any() else np.median(wid)
    shape = np.clip((wid / w0 - 1) / 0.12, -1, 1)
    blink = e_ratio < 0.65
    sn = np.array([r["sharp"] for r in rows]); sn = (sn - sn.min()) / (np.ptp(sn) + 1e-9)
    # 基準 = 口とじ・目開き・頭が中央・くっきり
    cand = np.nonzero(ok & ~blink)[0]
    bi = int(cand[np.argmin(jaw[cand] + 0.3 * pe[cand] - 0.2 * sn[cand])])
    fixed = [i for i, r in enumerate(rows) if r["name"].startswith(BASE_POSE)]
    if fixed:                                             # LivePortrait で作った無表情のコマ(元の写真そのもの)を基準にする
        bi = fixed[0]; ok[bi] = True; blink[bi] = False
    base = rows[bi]
    # 口の開き6段 × 形3段 × (目開き/まばたき) のマスごとに一番よいコマ
    pick = {}
    ok_blink = pe <= max(np.percentile(pe, 92), 0.3)       # 目を閉じると目印が少しずれるので、まばたきは条件をゆるめる
    for k in np.nonzero(ok | (blink & ok_blink))[0]:
        cell = (min(5, int(jaw[k] / 0.22)), int(np.digitize(shape[k], [-0.35, 0.35])), bool(blink[k]))
        score = pe[k] - 0.2 * sn[k]
        if cell not in pick or score < pick[cell][0]:
            pick[cell] = (score, k)
    keep = sorted({bi} | {k for _, k in pick.values()})
    with open(os.path.join(out, "scores.json"), "w", encoding="utf-8") as f:
        json.dump([dict(src=r["name"], jaw=round(float(jaw[i]), 3), shape=round(float(shape[i]), 3), eye=round(float(e_ratio[i]), 3),
                        stable=bool(ok[i]), pose_err=round(float(pe[i]), 3)) for i, r in enumerate(rows)], f, indent=0)
    ldir = os.path.join(out, "library"); shutil.rmtree(ldir, ignore_errors=True); os.makedirs(ldir)
    lib = []
    for k in keep:
        al = align_to(rows[k], base)
        fn = f"p{len(lib):03d}.png"; imwrite(os.path.join(ldir, fn), al)
        lib.append(dict(file=fn, src=rows[k]["name"], jaw=round(float(jaw[k]), 3), shape=round(float(shape[k]), 3), blink=bool(blink[k])))
    with open(os.path.join(ldir, "library.json"), "w", encoding="utf-8") as f:
        json.dump(lib, f, ensure_ascii=False, indent=1)
    log(f"ポーズ集: {len(lib)} 枚(口の開き {jaw[keep].min():.2f}〜{jaw[keep].max():.2f}, まばたき {int(blink[keep].sum())} 枚) 基準={base['name']}")
    return [base] + [rows[k] for k in keep if k != bi]


def align_to(row, base):
    rgba = row["rgba"]; H, W = base["rgba"].shape[:2]
    if row["rig"]["src"] == "lm" and base["rig"]["src"] == "lm":
        p = np.float32(row["rig"]["pts"])[G.STABLE_PTS]; q = np.float32(base["rig"]["pts"])[G.STABLE_PTS]
        M, _ = cv2.estimateAffinePartial2D(p, q, method=cv2.LMEDS)
    else:
        a0 = cv2.resize(base["rgba"][..., 3], (W // 4, H // 4)).astype(np.float32); a1 = cv2.resize(rgba[..., 3], (W // 4, H // 4)).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(a0, a1)
        M = np.float32([[1, 0, -dx * 4], [0, 1, -dy * 4]])
    if M is None:
        M = np.float32([[1, 0, 0], [0, 1, 0]])
    return cv2.warpAffine(rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def save_base(out, img, rgba, rig, meta):
    imwrite(os.path.join(out, "source.png"), img[..., :3])
    imwrite(os.path.join(out, "base.png"), rgba)
    imwrite(os.path.join(out, "plate.png"), make_plate(img[..., :3], rgba[..., 3]))
    meta["size"] = [rgba.shape[1], rgba.shape[0]]
    meta["rig"] = rig_json(rig)
    # 確認用: 顔の目印
    v = img[..., :3].copy()
    for k in ("mouth_l", "mouth_r", "inner_u", "inner_l", "chin", "nose"):
        cv2.circle(v, tuple(int(x) for x in rig[k]), 3, (0, 255, 255), -1)
    for e in rig["eyes"] + rig["brows"]:
        cv2.polylines(v, [e.astype(np.int32)], False, (0, 255, 0), 1)
    imwrite(os.path.join(out, "rig_check.png"), v)


# =====================================================================================
#  drive: 音声(+台詞) → コマごとの動き
# =====================================================================================
VISEME = {"a": (1.0, 0.0), "i": (0.28, 0.9), "u": (0.24, -0.9), "e": (0.58, 0.55), "o": (0.66, -0.75),
          "N": (0.08, 0.0), "M": (-0.15, 0.0), "CL": (0.0, 0.0), "SIL": (0.0, 0.0)}
PUNCT = set("、。！？!?,.・…「」『』（）()　 ")


def text_states_words(text):
    """台詞 → (口の状態, 省略可, 無声化, 単語番号) の並びと単語の一覧"""
    import pyopenjtalk
    njd = pyopenjtalk.run_frontend(text)
    words, st = [], [("SIL", True, False, -1)]
    for w in njd:
        s = w["string"]
        if all(ch in PUNCT for ch in s):
            if st[-1][0] != "SIL":
                st.append(("SIL", True, False, -1))
            continue
        wi = len(words); words.append(s)
        ph = pyopenjtalk.g2p(s).split()
        for p in ph:
            if p.lower() in G.VOWELS:
                st.append((p.lower(), False, p.isupper(), wi))
            elif p == "N":
                st.append(("N", False, False, wi))
            elif p == "cl":
                st.append(("CL", False, False, wi))
            elif p in ("m", "my", "b", "by", "p", "py"):
                st.append(("M", True, False, wi))
            elif p == "pau" and st[-1][0] != "SIL":
                st.append(("SIL", True, False, -1))
    if st[-1][0] != "SIL":
        st.append(("SIL", True, False, -1))
    return st, words


def pitch_track(y, sr, fps, lv):
    from scipy.signal import butter, sosfiltfilt
    yb = sosfiltfilt(butter(4, [70, 900], btype="band", fs=sr, output="sos"), y)
    hop = sr / fps; n = len(lv); f0 = np.full(n, np.nan); win = int(0.04 * sr)
    lo, hi = int(sr / 400), int(sr / 70)
    for k in range(n):
        if lv[k] < 0.12:
            continue
        c = int((k + .5) * hop); s = yb[max(0, c - win // 2):c + win // 2]
        if len(s) < win:
            continue
        s = s - s.mean(); r = np.correlate(s, s, "full")[win - 1:]
        if r[0] <= 0:
            continue
        r = r / r[0]; seg = r[lo:hi]
        j = int(np.argmax(seg))
        if seg[j] > 0.45:
            f0[k] = sr / (lo + j)
    return f0


def ema(x, a):
    y = np.empty_like(x); p = x[0]
    for i, v in enumerate(x):
        p = p + a * (v - p); y[i] = p
    return y


def spring(target, fps, freq, zeta=1.0):
    """目標値に バネで追いつく(口の形が音から音へなめらかに移る)"""
    w = 2 * math.pi * freq; dt = 1 / fps
    x, v = float(target[0]), 0.0; out = np.empty(len(target))
    for i, t in enumerate(target):
        for _ in range(4):
            a = w * w * (t - x) - 2 * zeta * w * v
            v += a * dt / 4; x += v * dt / 4
        out[i] = x
    return out



# =====================================================================================
#  外部のモデル(LivePortrait / Wav2Lip)を別の仮想環境で動かす
# =====================================================================================
BASE_POSE = "000_base"
BRIDGES = os.path.join(HERE, "bridges")


def tools_python(args):
    py = args.tools_python or os.environ.get("TALKHEAD_PYTHON") or os.path.expanduser(
        "~/.venvs/talkhead/Scripts/python.exe" if os.name == "nt" else "~/.venvs/talkhead/bin/python")
    if not os.path.exists(py):
        sys.exit(f"LivePortrait / Wav2Lip 用の Python が見つかりません: {py}(--tools-python か TALKHEAD_PYTHON で指定)")
    return py


def tool_dir(arg, env, default):
    d = arg or os.environ.get(env) or os.path.expanduser(default)
    if not os.path.isdir(d):
        sys.exit(f"{env} のフォルダが見つかりません: {d}")
    return d


def run_bridge(args, script, argv):
    cmd = [tools_python(args), os.path.join(BRIDGES, script)] + [str(v) for v in argv]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run(cmd, env=env)
    if r.returncode:
        sys.exit(f"{script} が失敗しました(終了コード {r.returncode})")


def lp_grid(full=False):
    """LivePortrait で作る表情コマの一覧。口の開き × 形(普通・横に引く・すぼめる・笑う)+ まばたき。
    full なら眉・目線・首の向きも作る(ポーズ集は口と目だけを使うので、それ以外は確認用)"""
    g = [dict(name=BASE_POSE)]
    opens = [0, 20, 40, 60, 85, 110]
    shapes = {"n": {}, "i": dict(grin=8), "u": dict(purse=12), "s": dict(smile=0.7)}
    for k, o in enumerate(opens):
        for sk, sp in shapes.items():
            if k == 0 and sk == "n":
                continue
            g.append(dict(name=f"m{k}_{sk}", lip_open=o, **sp))
    for k, o in enumerate(opens[:4]):
        g.append(dict(name=f"b{k}_n", lip_open=o, eye=0.0))           # まばたき(口の開き別)
    g.append(dict(name="mbp", lip_open=-45))                          # ま・ば・ぱ の唇を押しつけた口
    if full:
        for b in (-15, 15):
            g.append(dict(name=f"x_brow{b:+d}", brow=b))
        for yaw in (-12, -6, 6, 12):
            g.append(dict(name=f"x_yaw{yaw:+d}", yaw=yaw))
        for pitch in (-6, 6):
            g.append(dict(name=f"x_pitch{pitch:+d}", pitch=pitch))
    return g


def liveportrait_poses(args, img):
    """写真1枚 → LivePortrait で表情コマを作り、そのフォルダを返す(prepare --poses と同じ扱いになる)"""
    out = os.path.join(args.out, "lp_poses"); os.makedirs(out, exist_ok=True)
    src = os.path.join(args.out, "lp_source.png"); imwrite(src, img)
    grid = lp_grid(args.lp_full)
    gfile = os.path.join(args.out, "lp_grid.json")
    with open(gfile, "w", encoding="utf-8") as f:
        json.dump(grid, f, ensure_ascii=False, indent=0)
    log(f"LivePortrait で表情コマを {len(grid)} 枚作ります(CPU では1枚数秒)")
    run_bridge(args, "lp_poses.py", ["--lp-dir", tool_dir(args.lp_dir, "LIVEPORTRAIT_DIR", "~/tools/LivePortrait"),
                                     "--image", src, "--grid", gfile, "--out", out, "--scale", args.lp_scale])
    if args.lp_full:                                       # 確認用のコマはポーズ集に入れない
        xd = os.path.join(args.out, "lp_extra"); os.makedirs(xd, exist_ok=True)
        for g in grid:
            if g["name"].startswith("x_"):
                shutil.move(os.path.join(out, g["name"] + ".png"), os.path.join(xd, g["name"] + ".png"))
    return out


def soft_dark(gray, c, mw):
    """口の中心のまわりで、肌より暗い分の深さを列ごとに足して平均したもの ÷ 口の幅(ぼやけた口でも開きに比例する)"""
    x0, x1 = int(c[0] - mw * .3), int(c[0] + mw * .3); y0, y1 = int(c[1] - mw * .25), int(c[1] + mw * .35)
    roi = gray[max(0, y0):y1, max(0, x0):x1].astype(np.float32)
    sk = gray[max(0, int(c[1] - mw * .9)):max(1, int(c[1] - mw * .5)), max(0, x0):x1]
    if roi.size == 0 or sk.size == 0:
        return np.nan
    skin = float(np.percentile(sk, 60)) + 1e-6
    return float(np.clip((skin - roi) / skin, 0, None).sum(0).mean() / mw)


def wav2lip_mouth(args, n, fps):
    """Wav2Lip に口を描かせ、その絵は使わずに 唇のすき間 と 口の幅 だけを測って、口の開き・形(コマごと)にする"""
    out = args.out
    face = os.path.join(out, "source.png")
    if not os.path.exists(face):
        sys.exit("先に prepare を実行してください(source.png がありません)")
    w2l = tool_dir(args.w2l_dir, "WAV2LIP_DIR", "~/tools/Wav2Lip")
    ck = args.w2l_ckpt or next((os.path.join(w2l, "checkpoints", c) for c in ("Wav2Lip-SD-NOGAN.pt", "checkpoints/Wav2Lip-SD-NOGAN.pt", "wav2lip.pth", "Wav2Lip-SD-GAN.pt", "checkpoints/Wav2Lip-SD-GAN.pt", "wav2lip_gan.pth")
                                if os.path.exists(os.path.join(w2l, "checkpoints", c))), None)
    if not ck:
        sys.exit(f"Wav2Lip の重みがありません: {w2l}/checkpoints/Wav2Lip-SD-NOGAN.pt(--w2l-ckpt で指定)")
    vid = os.path.join(out, "wav2lip_mouth.mp4")
    log(f"Wav2Lip で口を描かせて測ります({os.path.basename(ck)})")
    run_bridge(args, "w2l_mouth.py", ["--w2l-dir", w2l, "--ckpt", ck, "--face", face, "--audio", args.audio, "--fps", fps, "--out", vid])
    L = G.Landmarker()
    cap = cv2.VideoCapture(vid)
    gap, wid = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        p = L(gray)
        if p is None:
            gap.append(np.nan); wid.append(np.nan); continue
        mw = float(np.linalg.norm(p[54] - p[48])); ed = float(np.linalg.norm(p[36:42].mean(0) - p[42:48].mean(0)))
        gap.append((G.lm_metrics(p)["mouth"], soft_dark(gray, (p[48] + p[54]) / 2, mw))); wid.append(mw / ed)
    cap.release()
    gap = np.array([g if isinstance(g, tuple) else (np.nan, np.nan) for g in gap], float).reshape(-1, 2)
    wid = np.array(wid, float)
    if len(gap):
        # Wav2Lip の口は 96px でぼやけているので、暗い行を数える方法では測れない。
        # 唇の目印のすき間 と 口のまわりの暗さの深さ をそろえて足し、3コマでならす(声・台詞との相関が最も高かった組み合わせ)
        zs = lambda v: (v - np.nanmedian(v)) / (np.nanpercentile(v, 90) - np.nanpercentile(v, 10) + 1e-9)
        gap = zs(gap[:, 0]) + zs(gap[:, 1])
    if len(gap) == 0 or np.isnan(gap).mean() > 0.5:
        log("※ Wav2Lip の口を測れませんでした。台詞からの口の動きに戻します"); return None, None
    idx = np.arange(len(gap)); good = ~np.isnan(gap)
    gap = np.interp(idx, idx[good], gap[good]); wid = np.interp(idx, idx[good], wid[good])
    gap = np.convolve(np.pad(gap, 1, mode="edge"), np.ones(3) / 3, "valid")
    gap = np.concatenate([gap, np.zeros(max(0, n - len(gap)))])[:n]; wid = np.concatenate([wid, np.full(max(0, n - len(wid)), np.median(wid))])[:n]
    lo, hi = np.percentile(gap, 5), np.percentile(gap, 98)
    jaw = np.clip((gap - lo) / max(hi - lo, 1e-6), 0, 1.1)
    w0 = np.median(wid[jaw < 0.25]) if (jaw < 0.25).any() else np.median(wid)
    shape = np.clip((wid / w0 - 1) / 0.08, -1, 1)
    with open(os.path.join(out, "wav2lip_measure.json"), "w", encoding="utf-8") as f:
        json.dump(dict(gap=gap.round(4).tolist(), width=wid.round(4).tolist(), jaw=jaw.round(3).tolist(), shape=shape.round(3).tolist()), f)
    log(f"Wav2Lip の口: {len(idx)} コマを測定(測れなかったコマ {int((~good).sum())})")
    return jaw, shape


def drive(args):
    out = args.out; fps = args.fps
    y, sr = G.load_audio(args.audio)
    lv0 = G.speech_level(y, sr, fps, lead=0)
    n = int(math.ceil((len(y) / sr + args.tail) * fps))
    lv = np.concatenate([lv0, np.zeros(max(0, n - len(lv0)))])[:n]
    F = G.lpc_formants(y, sr, fps); F = np.vstack([F, np.full((max(0, n - len(F)), 2), np.nan)])[:n]
    C = G.vowel_costs(F, lv)
    text = args.text or (open(args.text_file, encoding="utf-8").read().strip() if args.text_file else None)
    words, word_of = [], np.full(n, -1)
    if text:
        st, words = text_states_words(text)
        labels, path = G.viterbi_align([(a, b, c) for a, b, c, _ in st], lv, C, return_path=True)
        word_of = np.array([st[j][3] for j in path])
        log(f"台詞に合わせて割り当て: {len(words)} 語")
    else:
        log("※ 台詞が無いので、声の響きだけで母音を推定します")
        labels = [min(G.VOWELS, key=lambda v: C[v][k]) if lv[k] > 0.1 else "SIL" for k in range(n)]
    # 口: 開き・形の目標 → 声の大きさで開きを調整 → 1コマ先行 → バネでなめらかに
    jt = np.array([VISEME.get(l, (0, 0))[0] for l in labels]); stt = np.array([VISEME.get(l, (0, 0))[1] for l in labels])
    vow = np.array([l in G.VOWELS for l in labels])
    jt = np.where(vow, jt * (0.55 + 0.45 * np.clip(lv / 0.5, 0, 1)), jt)
    L = args.lead
    jt = np.concatenate([jt[L:], np.zeros(L)]); stt = np.concatenate([stt[L:], np.zeros(L)])
    mm = np.concatenate([np.array([l == "M" for l in labels])[L:], np.zeros(L, bool)])
    if args.mouth_driver == "wav2lip":
        wj, ws = wav2lip_mouth(args, n, fps)
        if wj is not None:
            # 開きと形は Wav2Lip の口を測った値。台詞の「ま・ば・ぱ」の閉じ口と、声の無い所の閉じ口だけ台詞側を残す
            wj = np.concatenate([wj[L:], np.zeros(L)]); ws = np.concatenate([ws[L:], np.zeros(L)])
            quiet = np.concatenate([(lv < 0.04)[L:], np.ones(L, bool)])
            jt = np.where(quiet, 0.0, wj); stt = np.where(quiet, 0.0, ws)
    jaw = spring(jt, fps, 9.0, 0.9); shape = spring(stt, fps, 6.0, 1.0)
    jaw = np.where(mm, np.minimum(jaw, -0.12), jaw)
    speaking = ema((lv > 0.08).astype(float), 0.15)
    # 眉: 声が高いところで上がる
    f0 = pitch_track(y, sr, fps, lv)
    med = np.nanmedian(f0) if np.isfinite(f0).any() else 150
    st_ = 12 * np.log2(np.where(np.isfinite(f0), f0, med) / med)
    brow = ema(np.clip(st_ / 4, -0.5, 1.0) * speaking, 0.18)
    # うなずき: 強く言い始めたところで小さく下へ
    rng = np.random.default_rng(args.seed)
    nod = np.zeros(n); last = -999
    dlv = np.diff(lv, prepend=0)
    for k in range(2, n - 2):
        if dlv[k] > 0.12 and lv[k:k + 4].max() > 0.55 and k - last > 0.6 * fps:
            amp = 1.2 + 1.6 * lv[k:k + 4].max()
            for j in range(14):
                if k + j < n:
                    nod[k + j] += amp * (math.sin(math.pi * j / 5) if j < 5 else -0.25 * math.sin(math.pi * (j - 5) / 9))
            last = k
    nod = ema(nod, 0.5)
    # 首振り・傾き: ゆっくりした揺れ(話している間は少し大きく)
    t = np.arange(n) / fps
    def wander(amp, seed):
        r = np.random.default_rng(seed)
        return sum(amp / (i + 1) * np.sin(2 * math.pi * f * t + r.uniform(0, 6.3)) for i, f in enumerate([0.13, 0.29, 0.53]))
    yaw = wander(2.4, args.seed) * (0.5 + 0.5 * speaking)
    roll = wander(1.2, args.seed + 1) * (0.5 + 0.5 * speaking)
    nod += wander(0.8, args.seed + 2)
    # 息: 区切り(0.25秒以上の休み)で吸い、話しながら吐く
    sil = np.array([l in ("SIL",) for l in labels]) | (lv < 0.05)
    lungs = np.zeros(n); level = 0.6
    k = 0
    while k < n:
        j = k
        while j + 1 < n and sil[j + 1] == sil[k]:
            j += 1
        L_ = j - k + 1
        for q in range(L_):
            if sil[k]:
                if L_ >= 0.25 * fps:
                    level = level + (1.0 - level) * min(1, 1 / (0.35 * fps))
            else:
                level = max(0.3, level - 0.55 / max(L_, 1))
            lungs[k + q] = level
        k = j + 1
    lungs = ema(lungs, 0.25) + 0.04 * np.sin(2 * math.pi * 0.22 * t) * (1 - speaking)
    # まばたき: 2.5〜5.5秒おき、区切りの直後に寄せる
    blink = np.zeros(n); prof = [0.45, 1.0, 1.0, 0.65, 0.25]
    k = int(rng.uniform(0.8, 2.0) * fps)
    starts = [i for i in range(1, n) if sil[i - 1] and not sil[i]]
    while k < n - 5:
        near = [s_ for s_ in starts if 0 <= s_ - k < 0.6 * fps]
        s0 = near[0] if near else k
        for q, v in enumerate(prof):
            if s0 + q < n:
                blink[s0 + q] = max(blink[s0 + q], v)
        k = s0 + int(rng.uniform(2.5, 5.5) * fps)
    # 字幕: 単語の時間 → 句読点で区切った行
    word_t = {}
    for k_, w in enumerate(word_of):
        if w >= 0:
            a, b = word_t.get(int(w), (k_, k_)); word_t[int(w)] = (min(a, k_), max(b, k_))
    wlist = [dict(text=words[i], start=round(word_t[i][0] / fps, 3), end=round((word_t[i][1] + 1) / fps, 3)) for i in sorted(word_t)]
    lines = split_lines(text, wlist) if text else []
    d = dict(fps=fps, n=n, duration=n / fps, audio=os.path.abspath(args.audio), text=text, labels=labels,
             jaw=jaw.round(3).tolist(), shape=shape.round(3).tolist(), blink=blink.round(3).tolist(), brow=brow.round(3).tolist(),
             yaw=yaw.round(3).tolist(), nod=nod.round(3).tolist(), roll=roll.round(3).tolist(), breath=lungs.round(3).tolist(),
             level=lv.round(3).tolist(), words=wlist, lines=lines)
    with open(os.path.join(out, "drive.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False)
    drive_chart(d, os.path.join(out, "drive.png"))
    log(f"動きの台本: {n} コマ ({n / fps:.2f}s) / 字幕 {len(lines)} 行")
    return d


def split_lines(text, wlist, max_chars=22):
    """台詞を句読点と長さで行に分け、各行の表示時間を単語の時間から決める"""
    lines, cur, cur_txt = [], [], ""
    import re
    seps = [m.end() for m in re.finditer(r"[。！？!?、]", text)]
    pos = 0; wi = 0; out = []
    # 単語を順に本文と照合して、区切り記号の位置で行を切る
    for w in wlist:
        idx = text.find(w["text"], pos)
        if idx < 0:
            idx = pos
        end = idx + len(w["text"])
        cur.append(w); pos = end
        nxt = text[end:end + 1]
        cur_txt = "".join(x["text"] for x in cur)
        if nxt in "。！？!?" or (nxt == "、" and len(cur_txt) >= 8) or len(cur_txt) >= max_chars:
            raw = text[text.find(cur[0]["text"], 0 if not out else out[-1]["_end"]):end + (1 if nxt in "。！？!?、" else 0)]
            out.append(dict(text=raw.strip("、"), start=cur[0]["start"], end=cur[-1]["end"], _end=end))
            cur = []
    if cur:
        out.append(dict(text="".join(x["text"] for x in cur), start=cur[0]["start"], end=cur[-1]["end"], _end=pos))
    for o in out:
        o.pop("_end", None)
    return out


def drive_chart(d, path):
    import logging, matplotlib; matplotlib.use("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # 無いフォントの警告を出さない
    import matplotlib.pyplot as plt
    t = np.arange(d["n"]) / d["fps"]
    fig, ax = plt.subplots(6, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(t, d["jaw"], color="#2c5ea8"); ax[0].set_ylabel("jaw"); ax[0].axhline(0, color="#999", lw=.5)
    ax[1].plot(t, d["shape"], color="#d6452d"); ax[1].set_ylabel("spread/round")
    ax[2].plot(t, d["brow"], color="#2a9d6a"); ax[2].set_ylabel("brows")
    ax[3].plot(t, d["nod"], color="#2a9d6a"); ax[3].plot(t, d["yaw"], color="#999"); ax[3].set_ylabel("nod/yaw")
    ax[4].plot(t, d["breath"], color="#2a9d6a"); ax[4].set_ylabel("breath")
    ax[5].plot(t, d["blink"], color="#555"); ax[5].set_ylabel("blink"); ax[5].set_xlabel("seconds")
    for w in d["words"][:80]:
        ax[0].text(w["start"], 1.15, w["text"], fontsize=7, fontfamily=["Noto Sans CJK JP", "Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "sans-serif"])
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


# =====================================================================================
#  render
# =====================================================================================
class Library:
    def __init__(self, out):
        ldir = os.path.join(out, "library")
        self.items = json.load(open(os.path.join(ldir, "library.json"), encoding="utf-8"))
        self.imgs = [imread(os.path.join(ldir, it["file"]), cv2.IMREAD_UNCHANGED) for it in self.items]
        self.open = [i for i, it in enumerate(self.items) if not it["blink"]]
        self.blinks = [i for i, it in enumerate(self.items) if it["blink"]]

    def pick(self, jaw, shape, blink):
        """一番近い2枚を距離に応じて混ぜる(近いもの同士だけをつなぐので、無いものは作らない)"""
        pool = self.blinks if (blink > 0.5 and self.blinks) else self.open
        d = np.array([math.hypot((self.items[i]["jaw"] - max(jaw, 0)) / 0.15, (self.items[i]["shape"] - shape) / 0.5) for i in pool])
        o = np.argsort(d)[:2]
        if len(o) == 1 or d[o[0]] < 1e-3:
            return self.imgs[pool[o[0]]], pool[o[0]]
        w0, w1 = 1 / (d[o[0]] + 1e-3), 1 / (d[o[1]] + 1e-3)
        a = w1 / (w0 + w1)
        if a < 0.12:
            return self.imgs[pool[o[0]]], pool[o[0]]
        img = cv2.addWeighted(self.imgs[pool[o[0]]], 1 - a, self.imgs[pool[o[1]]], a, 0)
        return img, pool[o[0]]


def render(args):
    out = args.out
    meta = json.load(open(os.path.join(out, "prep.json"), encoding="utf-8")); d = json.load(open(os.path.join(out, "drive.json"), encoding="utf-8"))
    base = imread(os.path.join(out, "base.png"), cv2.IMREAD_UNCHANGED)
    rig = rig_load(meta["rig"])
    face = FaceRig(base, rig); body = BodyRig(base[..., 3], rig)
    lib = Library(out) if meta["mode"] == "library" else None
    H, W = base.shape[:2]
    # キャラの層は 人物のまわりだけ(動く分の余白つき)
    ys, xs = np.nonzero(base[..., 3] > 10)
    pad = int(face.fw * .25)
    x0, x1 = max(0, xs.min() - pad) // 2 * 2, min(W, xs.max() + pad) // 2 * 2
    y0, y1 = max(0, ys.min() - pad) // 2 * 2, min(H, ys.max() + pad) // 2 * 2
    cw, ch = x1 - x0, y1 - y0
    fps = d["fps"]; n = d["n"]
    webm = os.path.join(out, "char.webm"); mp4 = os.path.join(out, "preview.mp4")
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{cw}x{ch}", "-r", str(fps), "-i", "-",
                            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "28", "-row-mt", "1", "-deadline", "realtime",
                            "-cpu-used", "8", "-auto-alt-ref", "0", webm], stdin=subprocess.PIPE)
    plate = imread(os.path.join(out, "plate.png"))
    bg = cv2.resize(imread(args.bg), (W, H)) if args.bg and args.bg.lower().endswith(IMG_EXT) else plate
    prev = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                             "-i", d["audio"], "-map", "0:v", "-map", "1:a", "-af", "apad", "-shortest", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", mp4], stdin=subprocess.PIPE)
    # 髪のバネ: 頭の動きに少し遅れてついていく
    hx = hy = vx = vy = 0.0; w = 2 * math.pi * 1.7; z = 0.32; dt = 1 / fps
    meas = []
    for k in range(n):
        jaw, shp, bl, br = d["jaw"][k], d["shape"][k], d["blink"][k], d["brow"][k]
        if lib is None:
            img = face.render(jaw, shp, bl, br)
        else:
            img, used = lib.pick(jaw, shp, bl)
            procedural_blink = bl if not lib.blinks else 0.0
            img = face.render(0, 0, procedural_blink, br, base=img, mouth=False)
        yaw, nod = d["yaw"][k], d["nod"][k]
        tx, ty = yaw * face.fw * .012, nod * face.fw * .012
        for _ in range(4):
            ax_ = w * w * (tx - hx) - 2 * z * w * vx; ay_ = w * w * (ty - hy) - 2 * z * w * vy
            vx += ax_ * dt / 4; vy += ay_ * dt / 4; hx += vx * dt / 4; hy += vy * dt / 4
        img = body.warp(img, yaw, nod, d["roll"][k], d["breath"][k], (hx - tx, hy - ty))
        enc.stdin.write(np.ascontiguousarray(img[y0:y1, x0:x1]).tobytes())
        a = img[..., 3:4].astype(np.float32) / 255
        comp = (img[..., :3] * a + bg * (1 - a)).astype(np.uint8)
        prev.stdin.write(comp.tobytes())
        meas.append(mouth_opening(img, face, rig) if k % 2 == 0 else None)
    enc.stdin.close(); enc.wait(); prev.stdin.close(); prev.wait()
    layer = dict(x=int(x0), y=int(y0), w=int(cw), h=int(ch), canvas=[W, H])
    json.dump(layer, open(os.path.join(out, "layer.json"), "w", encoding="utf-8"))
    # 答え合わせ: 頼んだ口の開き と 書き出したコマで測った口の開き
    ks = [k for k in range(n) if meas[k] is not None]
    req = np.array([max(d["jaw"][k], 0) for k in ks]); got = np.array([meas[k] for k in ks])
    corr = float(np.corrcoef(req, got)[0, 1]) if got.std() > 1e-6 and req.std() > 1e-6 else float("nan")
    check_chart(np.array(ks) / fps, req, got, corr, os.path.join(out, "check.png"))
    log(f"書き出し: char.webm ({cw}x{ch}, 透過) / preview.mp4 ({W}x{H}) / 口の開きの答え合わせ 相関 {corr:.2f}")
    return layer


def mouth_opening(img, face, rig):
    """書き出したコマの 口の暗い部分の高さ ÷ 口の幅"""
    c = face.mc; mw = face.mw
    x0, x1 = int(c[0] - mw * .35), int(c[0] + mw * .35); y0, y1 = int(c[1] - mw * .25), int(c[1] + mw * .7)
    g = cv2.cvtColor(np.ascontiguousarray(img[max(0, y0):y1, max(0, x0):x1, :3]), cv2.COLOR_BGR2GRAY)
    if g.size == 0:
        return 0.0
    ref = np.percentile(g, 75)
    dark = (g < ref * .45).mean(1) > 0.25
    return float(dark.sum()) / mw


def check_chart(t, req, got, corr, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t, req / (req.max() + 1e-9), label="requested jaw", color="#2c5ea8")
    ax.plot(t, got / (got.max() + 1e-9), label="measured on rendered frames", color="#d6452d", alpha=.8)
    ax.set_title(f"mouth opening check (corr {corr:.2f})"); ax.legend(loc="upper right"); ax.set_xlabel("seconds")
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


# =====================================================================================
#  HyperFrames
# =====================================================================================
HF_TEMPLATE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=__W__, height=__H__" />
<script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
<style>
  /* レイアウト: 背景 → 人物の後ろの大見出し → 話すキャラ → 名前の帯・字幕 */
  :root { --ink: #ffffff; --accent: __ACCENT__; --shade: rgba(10, 14, 20, .72);
          --font: "Noto Sans JP", sans-serif; }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  html, body { width: __W__px; height: __H__px; overflow: hidden; background: #000; font-family: var(--font); }
  #root { position: relative; width: 100%; height: 100%; overflow: hidden; }
  .clip { position: absolute; inset: 0; width: 100%; height: 100%; }
  #stage { transform-origin: __OX__% __OY__%; }
  #bg { object-fit: cover; }
  #char { position: absolute; inset: auto; left: __CX__px; top: __CY__px; width: __CW__px; height: __CH__px; }
  #behind { display: flex; align-items: flex-start; justify-content: center; padding-top: __BT__px; }
  #behind h1 { color: var(--ink); font-size: __BF__px; font-weight: 900; letter-spacing: .02em; opacity: .92;
               text-shadow: 0 6px 30px rgba(0,0,0,.35); white-space: nowrap; }
  #plate { inset: auto auto __NB__px __NL__px; width: auto; height: auto; }
  #plate .bar { display: inline-block; background: var(--accent); width: 10px; height: 74px; vertical-align: top; margin-right: 18px; }
  #plate .txt { display: inline-block; vertical-align: top; color: var(--ink); background: var(--shade); padding: 8px 22px 10px; }
  #plate .name { font-size: 40px; font-weight: 800; line-height: 1.15; }
  #plate .role { font-size: 22px; opacity: .8; }
  .cap { display: flex; align-items: flex-end; justify-content: center; padding-bottom: __CB__px; }
  .cap span { color: var(--ink); background: var(--shade); font-size: __CF__px; font-weight: 700; padding: .18em .7em .24em; border-radius: 10px; }
  #grain { opacity: .05; background-image: url(assets/grain.png); background-size: 256px 256px; mix-blend-mode: overlay; }
</style>
</head>
<body>
<div id="root" data-composition-id="main" data-start="0" data-duration="__DUR__" data-width="__W__" data-height="__H__">
  <div id="stage" class="clip">
    __BG__
    <div id="behind" class="clip"><h1 id="behindText">__BEHIND__</h1></div>
    <video id="char" src="assets/char.webm" muted playsinline data-start="0" data-duration="__DUR__" data-track-index="2"></video>
  </div>
  <audio id="voice" src="assets/voice.wav" data-start="0" data-duration="__DUR__" data-track-index="3"></audio>
  <div id="plate" class="clip" data-start="__PS__" data-duration="__PD__" data-track-index="4">
    <span class="bar"></span><span class="txt"><div class="name">__NAME__</div><div class="role">__ROLE__</div></span>
  </div>
__CAPS__
  <div id="grain" class="clip" data-start="0" data-duration="__DUR__" data-track-index="6"></div>
</div>
<script>
  window.__timelines = window.__timelines || {};
  const tl = gsap.timeline({ paused: true });
  // ゆっくり寄るカメラ
  tl.fromTo("#stage", { scale: 1.0 }, { scale: 1.06, duration: __DUR__, ease: "none" }, 0);
  // 人物の後ろの大見出し
  tl.fromTo("#behindText", { y: 60, opacity: 0 }, { y: 0, opacity: .92, duration: .7, ease: "power3.out" }, .2);
  // 名前の帯
  tl.fromTo("#plate", { x: -60, opacity: 0 }, { x: 0, opacity: 1, duration: .45, ease: "power3.out" }, __PS__);
  tl.to("#plate", { x: -40, opacity: 0, duration: .3, ease: "power2.in" }, __PE__);
  // 字幕(台詞の時間どおり)
__CAPTL__
  // 粒子感(決まった順で動かすので毎回同じ絵になる)
  tl.to("#grain", { backgroundPosition: "256px 128px", duration: __DUR__, ease: "steps(" + Math.round(__DUR__ * 12) + ")" }, 0);
  window.__timelines["main"] = tl;
</script>
</body>
</html>
"""


def hf(args):
    out = args.out
    meta = json.load(open(os.path.join(out, "prep.json"), encoding="utf-8")) if os.path.exists(os.path.join(out, "prep.json")) else {}
    d = json.load(open(os.path.join(out, "drive.json"), encoding="utf-8"))
    layer = json.load(open(os.path.join(out, "layer.json"), encoding="utf-8"))
    proj = os.path.join(out, "hf")
    if not os.path.exists(os.path.join(proj, "hyperframes.json")):
        env = dict(os.environ, PUPPETEER_SKIP_DOWNLOAD="1", HYPERFRAMES_SKIP_SKILLS="1")
        subprocess.run([npx(), "-y", "hyperframes", "init", proj, "--example", "blank", "--non-interactive", "--skip-skills"],
                       check=True, env=env, capture_output=True)
    ad = os.path.join(proj, "assets"); os.makedirs(ad, exist_ok=True)
    shutil.copy(os.path.join(out, "char.webm"), os.path.join(ad, "char.webm"))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", d["audio"], "-ar", "48000", "-ac", "2", os.path.join(ad, "voice.wav")], check=True)
    # 背景
    W, H = (int(v) for v in args.canvas.split("x"))
    cW, cH = layer["canvas"]
    s = max(W / cW, H / cH)                                  # 元の画面をそのまま覆うように拡大
    ox, oy = (W - cW * s) / 2, (H - cH * s) / 2
    if args.bg:
        ext = os.path.splitext(args.bg)[1].lower(); bgname = "bg" + ext
        shutil.copy(args.bg, os.path.join(ad, bgname))
    else:
        bgname = "bg.png"; shutil.copy(os.path.join(out, "plate.png"), os.path.join(ad, bgname))
    if bgname.endswith(IMG_EXT):
        bg_html = f'<img id="bg" class="clip" src="assets/{bgname}" data-start="0" data-duration="{d["duration"]:.3f}" data-track-index="1" />'
    else:
        bg_html = f'<video id="bg" class="clip" src="assets/{bgname}" muted playsinline data-start="0" data-duration="{d["duration"]:.3f}" data-track-index="1"></video>'
    # 粒子のテクスチャ(固定の乱数で作る)
    g = np.random.default_rng(3).normal(128, 40, (256, 256)).clip(0, 255).astype(np.uint8)
    imwrite(os.path.join(ad, "grain.png"), g)
    caps, captl = [], []
    for i, ln in enumerate(d["lines"]):
        st_, en = ln["start"], min(d["duration"], ln["end"] + 0.25)
        caps.append(f'  <div id="cap{i}" class="clip cap" data-start="{st_:.3f}" data-duration="{max(0.3, en - st_):.3f}" data-track-index="5"><span>{esc(ln["text"])}</span></div>')
        captl.append(f'  tl.fromTo("#cap{i} span", {{ y: 18, opacity: 0 }}, {{ y: 0, opacity: 1, duration: .18, ease: "power2.out" }}, {st_:.3f});')
    fc = np.float32(meta["rig"]["chin"]) if meta.get("rig") else np.float32([cW / 2, cH / 2])
    rep = {"__W__": str(W), "__H__": str(H), "__DUR__": f'{d["duration"]:.3f}', "__ACCENT__": args.accent,
           "__CX__": f'{ox + layer["x"] * s:.1f}', "__CY__": f'{oy + layer["y"] * s:.1f}', "__CW__": f'{layer["w"] * s:.1f}', "__CH__": f'{layer["h"] * s:.1f}',
           "__OX__": f'{(ox + fc[0] * s) / W * 100:.1f}', "__OY__": f'{(oy + fc[1] * s) / H * 100 * 0.8:.1f}',
           "__BT__": str(int(H * .07)), "__BF__": str(int(H * .14)), "__BEHIND__": esc(args.behind or ""),
           "__NL__": str(int(W * .05)), "__NB__": str(int(H * .2)), "__NAME__": esc(args.name or ""), "__ROLE__": esc(args.role or ""),
           "__PS__": "0.6", "__PD__": f'{min(5.0, d["duration"] - 0.6):.3f}', "__PE__": f'{min(5.0, d["duration"] - 0.6) + 0.3:.3f}',
           "__CB__": str(int(H * .06)), "__CF__": str(int(H * .045)), "__BG__": bg_html,
           "__CAPS__": "\n".join(caps), "__CAPTL__": "\n".join(captl)}
    html = HF_TEMPLATE
    for k, v in rep.items():
        html = html.replace(k, v)
    if not args.name:
        html = html.replace('tl.fromTo("#plate"', '// tl.fromTo("#plate"').replace('tl.to("#plate"', '// tl.to("#plate"')
        html = html.replace('<div id="plate"', '<div id="plate" style="display:none"')
    open(os.path.join(proj, "index.html"), "w", encoding="utf-8").write(html)
    env = dict(os.environ, PUPPETEER_SKIP_DOWNLOAD="1")
    lint = subprocess.run([npx(), "hyperframes", "lint"], cwd=proj, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    errs = [l.strip() for l in (lint.stdout + lint.stderr).splitlines() if "✗" in l]
    log("HyperFrames lint:", "問題なし" if not errs else "\n  " + "\n  ".join(errs[:8]))
    if args.no_render:
        return
    r = subprocess.run([npx(), "hyperframes", "render", "-o", os.path.abspath(os.path.join(out, "final.mp4"))], cwd=proj, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        log(r.stdout[-1500:], r.stderr[-1500:]); sys.exit("HyperFrames のレンダリングに失敗しました")
    log("完成:", os.path.join(out, "final.mp4"), f"(HyperFrames プロジェクト: {proj})")


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# =====================================================================================
#  external: 外部サービスで口パク済みの動画を取り込む
# =====================================================================================
def external(args):
    """Veed / MiniMax / LTX-2.3 などで作った口パク動画 → 切り抜き(グリーンバックか切り抜きモデル)→ HyperFrames へ"""
    out = args.out; os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(args.talking_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ok, fr = cap.read()
    if not ok:
        sys.exit("動画を開けません")
    fr = fit_size(fr, args.max_size); H, W = fr.shape[:2]
    green = is_greenscreen(fr); key = G.estimate_key(fr) if green else None
    method = "chroma" if green else args.matte
    if not green and not args.cut:
        log("※ グリーンバックではないので、人物を切り抜かず動画全体を背景の層として使います(--cut で切り抜き。CPUでは1コマ約1秒)")
    webm = os.path.join(out, "char.webm")
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "28", "-row-mt", "1", "-deadline", "realtime",
                            "-cpu-used", "8", "-auto-alt-ref", "0", webm], stdin=subprocess.PIPE)
    first = None
    while ok:
        fr = fit_size(fr, args.max_size)
        rgba = cutout(fr, method, key) if (green or args.cut) else cv2.cvtColor(fr, cv2.COLOR_BGR2BGRA)
        if first is None:
            first = rgba
        enc.stdin.write(np.ascontiguousarray(rgba).tobytes())
        ok, fr = cap.read()
    enc.stdin.close(); enc.wait()
    imwrite(os.path.join(out, "plate.png"), make_plate(first[..., :3], first[..., 3]) if (green or args.cut) else first[..., :3])
    json.dump(dict(x=0, y=0, w=W, h=H, canvas=[W, H]), open(os.path.join(out, "layer.json"), "w", encoding="utf-8"))
    # 音声と字幕の時間(台詞があれば単語ごと)
    audio = args.audio or os.path.join(out, "voice_from_video.wav")
    if not args.audio:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.talking_video, "-vn", "-ac", "1", audio], check=True)
    a2 = SimpleNamespace(**vars(args)); a2.audio = audio; a2.fps = fps
    drive(a2)
    json.dump(dict(mode="external", size=[W, H]), open(os.path.join(out, "prep.json"), "w", encoding="utf-8"))


# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "drive", "render", "hf", "external", "all"])
    ap.add_argument("--out", default="work_avatar", help="作業フォルダ")
    # 入力
    ap.add_argument("--image", help="写真1枚(正面・口を閉じた顔がよい)")
    ap.add_argument("--video", help="話している/表情を変えている動画(グリーンバックでも普通の背景でも)")
    ap.add_argument("--poses", help="表情差分の画像フォルダ(画像AIで「口だけ変えて」と作ったものなど)")
    ap.add_argument("--talking-video", help="external: 外部サービスで口パク済みの動画")
    ap.add_argument("--samples", type=int, default=90, help="動画から画像化するコマ数の目安")
    ap.add_argument("--max-size", type=int, default=1280, help="長い辺をこのピクセル以下に縮める")
    ap.add_argument("--matte", choices=["auto", "chroma", "u2net", "birefnet", "isnet"], default="auto",
                    help="切り抜き: auto=グリーンバックならクロマキー、それ以外は u2net(軽い)。birefnet は髪がきれいだがメモリを多く使う")
    ap.add_argument("--cut", action="store_true", help="external: 普通の背景の動画も1コマずつ切り抜く")
    ap.add_argument("--mouth", help="顔の目印が取れないとき(アニメ顔など)の口の範囲 x,y,w,h")
    ap.add_argument("--eyes", help="同じく両目の範囲 x,y,w,h")
    ap.add_argument("--stable-pct", type=float, default=60, help="動画: 頭の位置が近い上位何%%のコマを使うか")
    ap.add_argument("--lp", action="store_true", help="写真1枚から LivePortrait で表情コマ(口の開き×形・まばたき)を作り、ポーズ集として使う")
    ap.add_argument("--lp-full", action="store_true", help="LivePortrait で眉・首の向きのコマも作る(lp_extra/ に置く確認用)")
    ap.add_argument("--lp-scale", type=float, default=2.5, help="LivePortrait の顔の切り出しの広さ")
    ap.add_argument("--lp-dir", help="LivePortrait のフォルダ(既定: 環境変数 LIVEPORTRAIT_DIR か ~/tools/LivePortrait)")
    ap.add_argument("--w2l-dir", help="Wav2Lip のフォルダ(既定: 環境変数 WAV2LIP_DIR か ~/tools/Wav2Lip)")
    ap.add_argument("--w2l-ckpt", help="Wav2Lip の重み(既定: checkpoints/Wav2Lip-SD-NOGAN.pt。口の精度が高い版)")
    ap.add_argument("--tools-python", help="LivePortrait / Wav2Lip を入れた仮想環境の Python(既定: TALKHEAD_PYTHON か ~/.venvs/talkhead)")
    # 音声
    ap.add_argument("--audio", help="声(TTS・録音)")
    ap.add_argument("--mouth-driver", choices=["rules", "wav2lip"], default="rules",
                    help="口の動きの決め方: rules=台詞の読みと声の響き / wav2lip=Wav2Lip に口を描かせて開きと幅を測る")
    ap.add_argument("--text", help="台詞(あると口の動きが正確になり、字幕も作れる)")
    ap.add_argument("--text-file")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--lead", type=int, default=1, help="口を音より何コマ先に動かすか")
    ap.add_argument("--tail", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=7)
    # 仕上げ
    ap.add_argument("--bg", help="背景(画像/動画)。省略すると元写真から人物を消した背景")
    ap.add_argument("--canvas", default="1920x1080", help="HyperFrames の画面サイズ")
    ap.add_argument("--behind", help="人物の後ろに置く大見出し")
    ap.add_argument("--name", help="名前の帯の名前"); ap.add_argument("--role", help="名前の帯の肩書き")
    ap.add_argument("--accent", default="#2ee6a6", help="名前の帯の色")
    ap.add_argument("--no-render", action="store_true", help="HyperFrames のプロジェクトだけ作る")
    args = ap.parse_args()
    # LivePortrait / Wav2Lip のつなぎは別のフォルダで動くので、パスは絶対パスにしておく
    for k in ("out", "image", "video", "poses", "talking_video", "audio", "text_file", "bg"):
        v = getattr(args, k, None)
        if v and not (k == "bg" and "://" in v):
            setattr(args, k, os.path.abspath(v))
    if args.cmd in ("drive", "all", "external") and not (args.audio or args.talking_video):
        ap.error("--audio が必要です")
    if args.cmd == "external":
        if not args.talking_video:
            ap.error("--talking-video が必要です")
        external(args); hf(args); return
    if args.cmd in ("prepare", "all"):
        prepare(args)
    if args.cmd in ("drive", "all"):
        drive(args)
    if args.cmd in ("render", "all"):
        render(args)
    if args.cmd in ("hf", "all"):
        hf(args)


if __name__ == "__main__":
    main()
