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
        warped = cv2.remap(crop, self.xx - dxx - bx0, self.yy - dyy - by0, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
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
        if os.environ.get("AVATAR_RIGIDHEAD", "1") != "0":
            # 2026-12-05 ユーザー指摘「髪が変に動く」: 鼻を耳・髪の 3 倍動かすと、顔が髪の中で滑って見えた → 頭は一体で動かす
            dx = self.w_head * yaw_px; dy = self.w_head * nod_px
        else:
            dx = self.w_head * yaw_px * (0.35 + 0.65 * self.w_fc)            # 鼻のほうが耳より大きく動く
            dy = self.w_head * nod_px * (0.4 + 0.6 * self.w_fc)
        r = math.radians(roll)
        dx += self.w_head * (-r * (self.yy - self.neck[1]))
        dy += self.w_head * (r * (self.xx - self.neck[0]))
        dy -= breath * fw * .03 * self.w_breath
        hs = float(os.environ.get("AVATAR_HAIRLAG", "0.3"))           # 髪の遅れ(1 で以前と同じ)
        dx += hs * self.w_hair * hair[0]; dy += hs * self.w_hair * hair[1]
        return cv2.remap(img, self.xx - dx, self.yy - dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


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
    if fixed:                                             # LivePortrait のコマ: 狙って作ったものなので全部使い、測り直す
        keep = list(range(len(rows)))
        jaw, shape, blink = lp_labels(rows, jaw, shape, blink)
    with open(os.path.join(out, "scores.json"), "w", encoding="utf-8") as f:
        json.dump([dict(src=r["name"], jaw=round(float(jaw[i]), 3), shape=round(float(shape[i]), 3), eye=round(float(e_ratio[i]), 3),
                        stable=bool(ok[i]), pose_err=round(float(pe[i]), 3)) for i, r in enumerate(rows)], f, indent=0)
    ldir = os.path.join(out, "library"); shutil.rmtree(ldir, ignore_errors=True); os.makedirs(ldir)
    lib = []
    for k in keep:
        al = align_to(rows[k], base)
        fn = f"p{len(lib):03d}.png"; imwrite(os.path.join(ldir, fn), al)
        lib.append(dict(file=fn, src=rows[k]["name"], jaw=round(float(jaw[k]), 3), shape=round(float(shape[k]), 3), blink=bool(blink[k]),
                        eye=round(float(e_ratio[k]), 3)))
    with open(os.path.join(ldir, "library.json"), "w", encoding="utf-8") as f:
        json.dump(lib, f, ensure_ascii=False, indent=1)
    log(f"ポーズ集: {len(lib)} 枚(口の開き {jaw[keep].min():.2f}〜{jaw[keep].max():.2f}, まばたき {int(blink[keep].sum())} 枚) 基準={base['name']}")
    return [base] + [rows[k] for k in keep if k != bi]


LP_SHAPE = {"n": 0.0, "i": 0.6, "s": 0.3, "u": -0.7, "o": -0.35}


def mp_lip_gap(img):
    """MediaPipe の唇の内側の点(13, 14)のすき間 ÷ 目尻の間。測れないときは None"""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
    except Exception:
        return None
    model = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task")
    if not os.path.exists(model):
        return None
    if not hasattr(mp_lip_gap, "det"):
        opt = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_buffer=open(model, "rb").read()), num_faces=1)
        mp_lip_gap.det = vision.FaceLandmarker.create_from_options(opt)
    rgb = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_BGR2RGB)
    r = mp_lip_gap.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not r.face_landmarks:
        return None
    P = np.array([[q.x * rgb.shape[1], q.y * rgb.shape[0]] for q in r.face_landmarks[0]])
    return float(np.linalg.norm(P[13] - P[14]) / np.linalg.norm(P[33] - P[263]))


def lp_labels(rows, jaw, shape, blink):
    """LivePortrait のコマの 開き・形・まばたき を付け直す。
    形は作ったときの種類(普通・横に引く・すぼめる・笑う)。開きは唇の内側のすき間を MediaPipe で測る
    (68点の測り方では、歯が見えると開き 0、口を開けると幅が狭まって全部「すぼめる」になっていた)"""
    jaw, shape, blink = jaw.copy(), shape.copy(), blink.copy()
    gaps = [mp_lip_gap(r["rgba"]) for r in rows]
    names = [r["name"] for r in rows]
    if all(g is not None for g in gaps):
        g = np.array(gaps); g0 = g[next(k for k, n in enumerate(names) if n.startswith(BASE_POSE))]
        m5 = [g[k] for k, n in enumerate(names) if n.startswith("m5")]
        top = max(m5) if m5 else g.max()
        jaw = np.clip((g - g0) / max(top - g0, 1e-6), 0, 1.2)
    else:
        log("※ MediaPipe が使えないので、開きは作ったときの段階から決めます")
        jaw = np.array([(int(n[1]) + (0.5 if n[2:3] == "h" else 0)) / 5 if n[:1] in "mb" and n[1:2].isdigit() else 0.0 for n in names])
    for k, n in enumerate(names):
        if n.startswith(BASE_POSE):
            jaw[k], shape[k], blink[k] = 0.0, 0.0, False
        elif n.startswith("mbp"):
            jaw[k], shape[k], blink[k] = -0.3, 0.0, False
        elif n[:1] == "m" and "_" in n:
            shape[k], blink[k] = LP_SHAPE.get(n.split("_")[1][:1], 0.0), False
        elif n[:1] == "b":
            shape[k], blink[k] = 0.0, True
    return jaw, shape, blink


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
    return cv2.warpAffine(rgba, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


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
    cons = [None]          # ループ6: 各状態の直前の子音(ま・ば・ぱ以外。M は自分が状態になる)。母音の間の口の閉じに使う
    pend = None
    for w in njd:
        s = w["string"]
        if all(ch in PUNCT for ch in s):
            if st[-1][0] != "SIL":
                st.append(("SIL", True, False, -1)); cons.append(None)
            continue
        wi = len(words); words.append(s)
        # 2026-12-05 ユーザー「8 秒くらいの どうぞ あたりがおかしい」: 台詞に読点がなくても、声では単語の間で息継ぎ(無音)が
        # 入ることがある(どうぞ|0.2秒|よろしく)。区切りが無いと よろし の母音が どうぞ と無音に押し込まれ、約 4 拍ずれていた。
        # 単語の間に「省略できる無音」を置き、無音があればそこに割り当てる
        if os.environ.get("AVATAR_WORDPAUSE", "1") != "0" and wi > 0 and st[-1][0] != "SIL":
            st.append(("SILW", True, False, -1)); cons.append(None)
        ph = pyopenjtalk.g2p(s).split()
        for p in ph:
            n0 = len(st)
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
            elif p not in ("pau", "sil"):
                pend = p; continue
            if len(st) > n0:
                cons.append(pend if st[-1][0] in G.VOWELS else None)
            pend = None
    if st[-1][0] != "SIL":
        st.append(("SIL", True, False, -1)); cons.append(None)
    text_states_words.cons = cons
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
    fine = os.environ.get("AVATAR_LP_FINE", "1") != "0"
    if fine:
        shapes["o"] = dict(purse=6)            # ループ6: 「う」(目標 -.2)・「お」の近くの形。普通(0)とすぼめる(-.7)しか無かった
    for k, o in enumerate(opens):
        for sk, sp in shapes.items():
            if not (k == 0 and sk == "n"):            # m0_n は元の写真(000_base)と同じ
                g.append(dict(name=f"m{k}_{sk}", lip_open=o, **sp))
            if fine and k + 1 < len(opens):    # ループ6: 段の間(実測 .12〜.23 空いていた)に中間の開き
                g.append(dict(name=f"m{k}h_{sk}", lip_open=(o + opens[k + 1]) / 2, **sp))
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
    # 同じ写真・同じコマの一覧・同じ切り出しなら、前に作ったコマを使い回す(CPU で数分かかるため)
    import hashlib
    key = hashlib.sha1(cv2.imencode(".png", img)[1].tobytes() + json.dumps(grid, sort_keys=True).encode()
                       + str(args.lp_scale).encode()).hexdigest()[:16]
    cache = os.path.join(os.path.expanduser("~"), ".cache", "avatar_lp", key)
    names = [g["name"] + ".png" for g in grid]
    if all(os.path.exists(os.path.join(cache, n)) for n in names):
        for n in names:
            shutil.copy2(os.path.join(cache, n), os.path.join(out, n))
        log(f"LivePortrait: 前に作った表情コマ {len(grid)} 枚を使います({cache})")
    else:
        log(f"LivePortrait で表情コマを {len(grid)} 枚作ります(CPU では1枚数秒)")
        run_bridge(args, "lp_poses.py", ["--lp-dir", tool_dir(args.lp_dir, "LIVEPORTRAIT_DIR", "~/tools/LivePortrait"),
                                         "--image", src, "--grid", gfile, "--out", out, "--scale", args.lp_scale])
        os.makedirs(cache, exist_ok=True)
        for n in names:
            if os.path.exists(os.path.join(out, n)):
                shutil.copy2(os.path.join(out, n), os.path.join(cache, n))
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


# ポーズ集(LivePortrait)を選ぶための目標。開きはポーズ集と同じ目盛り(閉じ 0 〜 いちばん大きく開いた口 1)
POSE_CENTER = {"a": .68, "i": .25, "u": .21, "e": .45, "o": .52, "N": .06, "M": 0.0, "CL": 0.0, "SIL": 0.0}
# 形(+ 横に引く / - すぼめる)。日本語の「う」は唇の突き出しが弱いので -0.20、「お」は丸めて -0.55
SHAPE_CENTER = {"a": 0.0, "i": 0.6, "u": -0.20, "e": 0.45, "o": -0.55}
# 2026-12-05 ユーザー指摘「母音が合っていない」: う の目標 -0.20 は普通の口(0)に近く、う の 17 コマ中 16 コマが普通の口だった。
# う はすぼめた系列(-0.7)、お は丸い系列(-0.35)を目標にする
if os.environ.get("AVATAR_VSHAPE2", "1") != "0":
    SHAPE_CENTER.update(u=-0.70, o=-0.35)


# ループ6: 母音と母音の間の子音で口が少し閉じる(閉じの目標の開き, 形。None は形を変えない)。
# さ・た・な行は歯が近づくので強く、か・は行は弱く、わ・ふ はすぼめる。ま・ば・ぱ は別に M として必ず閉じる
CONS_DIP = {"k": (.38, None), "g": (.38, None), "h": (.36, None), "f": (.22, -.5), "s": (.14, .3), "z": (.16, .3),
            "j": (.16, .2), "c": (.15, .2), "t": (.18, None), "d": (.18, None), "n": (.2, None), "r": (.28, None),
            "y": (.26, .2), "w": (.18, -.55), "v": (.22, -.3)}


# 拍ごとのすぼめ(モード3): 前後の母音の小さいほうの開きに対する、子音の 1 コマの開きの割合
MORA_DIP = {"s": .45, "z": .45, "t": .45, "d": .45, "n": .45, "c": .45, "j": .45, "k": .65, "g": .65, "h": .65,
            "r": .6, "y": .6, "w": .5, "f": .5, "v": .5}


# 2026-12-05 ユーザー「母音に対して唇の動きの頻度が合っていない、早すぎて回数が多い」: 口の形の系列は母音で 1 つに決め、
# 母音が変わる所でだけ替える(以前は い・え が i⇔s、あ が n⇔o などコマごとに入れ替わり、313 コマで 73 回替わっていた)
VOWEL_FAMILY = {"a": "n", "i": "i", "e": "i", "u": "u", "o": "o", "N": "n", "SIL": "n"}


def vowel_families(labels, L):
    lab = list(labels[L:]) + ["SIL"] * L
    out, prev = [], "n"
    for l in lab:
        f = VOWEL_FAMILY.get(l)
        if f is None:                      # CL・M などは前の母音の形のまま
            f = prev
        if l in "aiueo":
            prev = f
        out.append(f)
    # 2026-12-05 ユーザー「5 秒以降は早すぎて合っていない」: 早口の 2 コマ以下の母音(さつ の つ、ます の す など無声化しやすい音)で
    # 形を毎回替えると 0.5 秒に 5 回替わっていた。短い い・う は形を替えず、前の母音の形のまま(開きの変化だけで見せる)。あ・え・お は短くても形を出す
    mn = int(os.environ.get("AVATAR_FAMMIN", "3"))
    if mn > 1:
        n = len(lab); t = 0; prevf = None
        while t < n:
            j = t
            while j + 1 < n and lab[j + 1] == lab[t]:
                j += 1
            if lab[t] in "aiueo":
                if j - t + 1 < mn and prevf is not None and lab[t] in "iu":     # 弱くなるのは い・う だけ
                    for k in range(t, j + 1):
                        out[k] = prevf
                    # 後ろの CL・M など(前の母音の形を引き継ぐ所)も合わせる
                    k = j + 1
                    while k < n and lab[k] not in "aiueo" and VOWEL_FAMILY.get(lab[k]) is None:
                        out[k] = prevf; k += 1
                else:
                    prevf = out[t]
            t = j + 1
    return out


def pose_targets(labels, L, lv, wj, ws, onset=None):
    """母音ごとの基準の開き + Wav2Lip で測った「同じ母音の中での強弱」(±0.12)。上限 0.80。
    (以前は Wav2Lip の開きを台詞の中で 0〜1.1 に引き伸ばしていたので、普通の声でも最大の口になっていた)
    閉じ: ま・ば・ぱ(M) は必ず閉じ口。無音は 3 コマ以上続く SIL だけ閉じ、短い SIL は前後をつなぐ"""
    n = len(labels)
    lab = np.array(list(labels[L:]) + ["SIL"] * L)
    jt = np.array([POSE_CENTER.get(l, 0.0) for l in lab], float)
    st = np.array([SHAPE_CENTER.get(l, 0.0) for l in lab], float)
    vow = np.isin(lab, list("aiueo"))
    if wj is not None and vow.sum() >= 5:
        wj = np.asarray(wj, float)[:n]; ws = np.asarray(ws, float)[:n]
        scale = max(np.percentile(wj[vow], 90) - np.percentile(wj[vow], 10), 1e-6)
        for v in "aiueo":
            m = lab == v
            if m.sum() >= 5:
                delta = np.clip((wj[m] - np.median(wj[m])) / scale, -1, 1)
                jt[m] = np.clip(POSE_CENTER[v] + 0.12 * delta, 0, 0.80)
        # ループ7 指摘2: 母音の中で口が止まる(目標がほぼ一定)。母音のひと続きの区間ごとの中央値からの差を、
        # 母音の中の差どうしの幅(p90-p10、下限は今の幅の .30)で割って、区間の中でも開きが動くようにする
        vgain = float(os.environ.get("AVATAR_VGAIN", "0"))
        if vgain > 0:
            segs, k = [], 0
            while k < n:
                if not vow[k]:
                    k += 1; continue
                j = k
                while j + 1 < n and lab[j + 1] == lab[k]:
                    j += 1
                if j - k + 1 >= 3:
                    segs.append((k, j + 1))
                k = j + 1
            if segs:
                dd = np.concatenate([wj[a:b] - np.median(wj[a:b]) for a, b in segs])
                sc2 = max(np.percentile(dd, 90) - np.percentile(dd, 10), 0.30 * scale, 1e-6)
                for a, b in segs:
                    v = lab[a]
                    x = np.clip((wj[a:b] - np.median(wj[a:b])) / sc2, -1, 1)
                    jt[a:b] = np.clip(POSE_CENTER[v] + vgain * x, 0, 0.80)
        # 幅の補正は「同じ母音のひと続きの区間の中央値からの差」だけ(全体の幅の癖を形に持ち込まない)
        k = 0
        while k < n:
            if not vow[k]:
                k += 1; continue
            j = k
            while j + 1 < n and lab[j + 1] == lab[k]:
                j += 1
            seg = slice(k, j + 1)
            st[seg] = np.clip(st[seg] + 0.08 * np.clip(ws[seg] - np.median(ws[seg]), -1, 1), -0.7, 0.6)
            k = j + 1
    # 短い SIL(3コマ未満)は前後の値を線でつなぐ(弱い所で一瞬閉じて開き直さない)
    k = 0
    while k < n:
        if lab[k] != "SIL":
            k += 1; continue
        j = k
        while j + 1 < n and lab[j + 1] == "SIL":
            j += 1
        if j - k + 1 < 3 and k > 0 and j < n - 1:
            for q in range(k, j + 1):
                f = (q - k + 1) / (j - k + 2)
                jt[q] = jt[k - 1] * (1 - f) + jt[j + 1] * f; st[q] = st[k - 1] * (1 - f) + st[j + 1] * f
        k = j + 1
    close = lab == "M"
    # 先回り: 人の口は声が出る少し前から開き始め、声が終わってもすぐには閉じない。
    # 開くときは 1 コマ先の目標の半分を先取りし(lead の 1 コマと合わせて声の約 2 コマ前から。2 コマ先まで取ると 100ms 早すぎた)、
    # 閉じるときは 1 コマ前の値を半分残す(ま・ば・ぱの閉じは除く)
    ahead = np.maximum(jt, np.concatenate([jt[1:], [0]]) * float(os.environ.get("AVATAR_AHEAD", "0.5")))
    after = np.maximum(ahead, np.concatenate([[0], jt[:-1]]) * 0.5)
    jt = np.where(close, jt, after)
    # ループ7 指摘1: 長い無音(声 <.06 かつ SIL が 3 コマ以上)では、先回り・残りと平滑で開きを持ち込まない
    longsil = np.zeros(n, bool)
    if os.environ.get("AVATAR_SILCLOSE", "1") != "0":
        lvs = np.concatenate([np.asarray(lv, float)[L:n], np.zeros(L)])[:n]
        q = (lab == "SIL") & (lvs < 0.06)
        k = 0
        while k < n:
            if not q[k]:
                k += 1; continue
            j = k
            while j + 1 < n and q[j + 1]:
                j += 1
            if j - k + 1 >= 3:
                longsil[k:j + 1] = True
            k = j + 1
        jt[longsil] = 0.0; st[longsil] = 0.0
    # 共調音: 口は 1 コマで全開・全閉を往復できない。開きと形の目標を前後 1 コマと 1:2:1 でならす
    # (1 コマの「あ」で .31→.68→.31 と上下していた)。ま・ば・ぱの閉じはならさない
    def smooth(x):
        y = x.copy(); y[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
        return y
    jt = np.where(close, jt, smooth(jt)); st = smooth(st)
    if longsil.any():                      # 平滑の後も、話しに接する端の 1 コマを除いて閉じを戻す
        inner = longsil & np.concatenate([[False], longsil[:-1]]) & np.concatenate([longsil[1:], [False]])
        inner[0] = longsil[0] and (n > 1 and longsil[1]); inner[-1] = longsil[-1] and longsil[-2]
        jt[inner] = 0.0; st[inner] = 0.0
    # ループ5 指摘2: 声が強いコマの母音は少し大きく開く(i・u は声があっても開きが閾値ぎりぎりだった)。
    # 声の大きさは出力コマの時刻のもの(lv は lead=0)を 3 コマでならして使う
    boost = float(os.environ.get("AVATAR_LOUDBOOST", "0"))
    if boost > 0:
        env = np.convolve(np.asarray(lv, float)[:n], np.ones(3) / 3, "same")
        env = np.concatenate([env, np.zeros(max(0, n - len(env)))])
        jt = np.where(vow & ~close, np.minimum(jt + boost * np.clip((env - 0.20) / 0.25, 0, 1), 0.80), jt)
    # 子音のくぼみ: 同じ母音が続く「から」「たら」でも、間の子音で口が少し閉じる(目標が母音ごとの平らな段になり、
    # 口の絵が 1 秒近く止まっていた)。子音の 1 コマ(新しい母音の 1 コマ前)を閉じの目標まで、母音の 1 コマ目を半分まで
    dipmode = os.environ.get("AVATAR_CONSDIP", "3")
    if onset is not None and dipmode != "0":
        on = list(onset[L:]) + [None] * L
        for t in range(1, n):
            c = on[t]
            if not c or not vow[t] or not (vow[t - 1] or lab[t - 1] == "N"):
                continue
            jc, sc = CONS_DIP.get(c[:1], (None, None))
            if jc is None or jt[t - 1] <= jc:
                continue
            if dipmode == "3":
                # 2026-12-05 ユーザー指摘「1文字に対して一回口を動かす」: 子音で始まる拍は、母音が変わっても必ず一度すぼめる。
                # 深さは子音の種類で、前後の母音の小さいほうの開きに対する割合
                r = MORA_DIP.get(c[:1], 0.55)
                base_ = min(jt[t - 1], jt[t])
                jc = max(0.04, r * base_)
                if jt[t - 1] <= jc + 0.03:
                    continue
                jt[t - 1] = jc
                if sc is not None:
                    st[t - 1] = sc
                continue
            if dipmode == "2":
                # 弱め: 同じ母音が続く所(目標が平らになる所)だけ、閉じの目標との中間まで
                if lab[t - 1] != lab[t]:
                    continue
                jc = 0.5 * (jc + jt[t - 1])
            jt[t - 1] = jc; jt[t] = min(jt[t], 0.5 * (jc + jt[t]))
            if sc is not None:
                st[t - 1] = sc
    # 「っ」は口をほぼ閉じたまま溜め、「ん」は前の母音の 3 割ほど開けて形は前後の中間(先回りで後ろの母音の開きを持ち込まない)
    prev_v = None
    for k in range(n):
        if lab[k] in "aiueo":
            prev_v = lab[k]
        elif lab[k] == "CL":
            jt[k] = min(jt[k], 0.08)
        elif lab[k] == "N":
            jt[k] = min(0.16, max(0.06, 0.35 * POSE_CENTER.get(prev_v, 0.0)))
            nxt = next((st[q] for q in range(k + 1, n) if lab[q] != "N"), 0.0)
            prv = next((st[q] for q in range(k - 1, -1, -1) if lab[q] != "N"), 0.0)
            st[k] = 0.5 * prv + 0.5 * nxt
    # ループ12 指摘1: 無音から話し始める所は、波形の立ち上がり(出力コマの時刻 t0)より 2 コマ以上前は開けない。
    # 1 コマ先へのずらしと 1:2:1 のならしが重なって、話し始めだけ 2 コマ(67ms)先に開いていた。1 コマ前は半分まで
    if os.environ.get("AVATAR_ONSETGATE", "1") != "0":
        lva = np.concatenate([np.asarray(lv, float)[:n], np.zeros(max(0, n - len(lv)))])
        for t0 in range(3, n):
            if lva[t0] < 0.10 or lva[t0 - 3:t0].max() >= 0.06:
                continue
            pk = float(jt[t0:t0 + 6].max())
            for k, g in ((t0 - 3, 0.0), (t0 - 2, 0.0), (t0 - 1, 0.5)):
                if k >= 0 and not close[k]:
                    jt[k] = min(jt[k], g * pk)
    return jt, st, close


def drive(args):
    out = args.out; fps = args.fps
    # ループ6: 声が 0 秒から始まると 1 コマ目から口が開いた動画になる。話し始めまでの無音が head 秒に足りなければ、
    # 頭に無音を足した声を作業フォルダに作り、以後(Wav2Lip・書き出し・HyperFrames)はそれを使う
    head_pad = 0.0
    if getattr(args, "head", 0) > 0:
        y0, sr0 = G.load_audio(args.audio)
        a0 = np.abs(np.asarray(y0, float)); thr = 0.05 * (np.percentile(a0, 99.5) + 1e-9)
        lead_s = (int(np.argmax(a0 > thr)) / sr0) if (a0 > thr).any() else 0.0
        pad = args.head - lead_s
        if pad > 0.02:
            padded = os.path.join(out, "voice_head.wav"); os.makedirs(out, exist_ok=True)
            ms = int(round(round(pad * fps) / fps * 1000))   # コマの区切りに合わせる(端数だとコマと音の対応が全部ずれる)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.audio, "-af", f"adelay={ms}:all=1", padded], check=True)
            log(f"声の頭に無音 {ms}ms を足しました(話し始め {lead_s * 1000:.0f}ms → {args.head * 1000:.0f}ms)")
            args.audio = padded; head_pad = ms / 1000
    y, sr = G.load_audio(args.audio)
    lv0 = G.speech_level(y, sr, fps, lead=0)
    n = int(math.ceil((len(y) / sr + args.tail) * fps))
    lv = np.concatenate([lv0, np.zeros(max(0, n - len(lv0)))])[:n]
    F = G.lpc_formants(y, sr, fps); F = np.vstack([F, np.full((max(0, n - len(F)), 2), np.nan)])[:n]
    C = G.vowel_costs(F, lv)
    text = args.text or (open(args.text_file, encoding="utf-8").read().strip() if args.text_file else None)
    words, word_of = [], np.full(n, -1)
    onset = None
    if text:
        st, words = text_states_words(text)
        labels, path = G.viterbi_align([(a, b, c) for a, b, c, _ in st], lv, C, return_path=True,
                                       prior=float(os.environ.get("AVATAR_ALIGN_PRIOR", "0.4")))
        labels = ["SIL" if l == "SILW" else l for l in labels]
        word_of = np.array([st[j][3] for j in path])
        cons = getattr(text_states_words, "cons", None)
        if cons is not None and len(cons) == len(st):
            # 子音から母音に入るコマ(割り当ての状態が替わり、新しい状態の前に子音がある所)
            onset = [cons[path[t]] if t > 0 and path[t] != path[t - 1] else None for t in range(len(path))]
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
    wj = ws = None
    if args.mouth_driver == "wav2lip":
        wj, ws = wav2lip_mouth(args, n, fps)
        if wj is not None:
            # 開きと形は Wav2Lip の口を測った値。台詞の「ま・ば・ぱ」の閉じ口と、声の無い所の閉じ口だけ台詞側を残す
            wj = np.concatenate([wj[L:], np.zeros(L)]); ws = np.concatenate([ws[L:], np.zeros(L)])
            quiet = np.concatenate([(lv < 0.04)[L:], np.ones(L, bool)])
            jt = np.where(quiet, 0.0, wj); stt = np.where(quiet, 0.0, ws)
    jaw = spring(jt, fps, 9.0, 0.9); shape = spring(stt, fps, 6.0, 1.0)
    jaw = np.where(mm, np.minimum(jaw, -0.12), jaw)
    jaw_t, shape_t, close_t = pose_targets(labels, L, lv, wj, ws, onset)
    if os.environ.get("AVATAR_TRAJ", "1") != "0":
        # 2026-12-05 ユーザー「かくかく動かさない」「人が目で見て違和感のない範囲で 1 コマを変える」/ Codex ループ15 指摘1:
        # 開きの目標を、1 コマの変化 V・加速度 A の上限つきの滑らかな曲線にする。V・A は話す見本映像(MiniMax)の唇の
        # 1 コマの変化 P99〜最大 を口の画像の開きの単位に直した値(.15 / .12)
        from mouth_traj import solve as traj_solve, check as traj_check
        V = float(os.environ.get("AVATAR_TRAJ_V", "0.15")); A = float(os.environ.get("AVATAR_TRAJ_A", "0.12"))
        w_ = np.where(close_t, 30.0, 1.0)
        g_ = traj_solve(np.where(close_t, 0.0, jaw_t), w_, V, A)
        close_t = np.asarray(close_t, bool) & (g_ < 0.06)          # 閉じ口のポーズは曲線が閉じに届いたコマだけ
        log(f"口の曲線: {traj_check(g_, V, A)}")
        jaw_t = g_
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
        # 2026-12-05 ユーザー指摘「髪が変に動く」: 0.6 秒ごとに 0.17 秒で上下していた → 1.5 秒以上あけ、小さく、0.4 秒かけて
        gap_s, a_sc, rise = (1.5, 0.5, 12) if os.environ.get("AVATAR_CALMHEAD", "1") != "0" else (0.6, 1.0, 5)
        if dlv[k] > 0.12 and lv[k:k + 4].max() > 0.55 and k - last > gap_s * fps:
            amp = a_sc * (1.2 + 1.6 * lv[k:k + 4].max())
            for j in range(rise + 9):
                if k + j < n:
                    nod[k + j] += amp * (math.sin(math.pi * j / rise) if j < rise else -0.25 * math.sin(math.pi * (j - rise) / 9))
            last = k
    nod = ema(nod, 0.5)
    # 首振り・傾き: ゆっくりした揺れ(話している間は少し大きく)
    t = np.arange(n) / fps
    def wander(amp, seed):
        r = np.random.default_rng(seed)
        return sum(amp / (i + 1) * np.sin(2 * math.pi * f * t + r.uniform(0, 6.3)) for i, f in enumerate([0.13, 0.29, 0.53]))
    yaw = wander(2.4, args.seed) * (0.5 + 0.5 * speaking)
    roll = wander(1.2, args.seed + 1) * (0.5 + 0.5 * speaking)
    # 2026-12-05 ユーザー指摘「首が横に揺れているのがおかしい」: 首振りは頭を横に平行移動して描くので、首の上を頭が
    # 横に滑って見えた(±4 → 顔の幅の ±5%)。横の移動は 15%、傾きは 50% にする(うなずき・呼吸はそのまま)
    yaw = yaw * float(os.environ.get("AVATAR_YAWSC", "0.15"))
    # 2026-12-05 ユーザー指摘「顔が上下に少し動いていておかしい」: うなずきも頭を首の上で縦に平行移動して描くので
    # ずれて見えた(47 で 1080p 換算 ±7px)。うなずきは 25%、呼吸(上半身ごと)は 50% にする
    NODSC = float(os.environ.get("AVATAR_NODSC", "0.25"))
    roll = roll * float(os.environ.get("AVATAR_ROLLSC", "0.5"))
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
    d = dict(fps=fps, n=n, duration=n / fps, audio=os.path.abspath(args.audio), head_pad=head_pad, text=text, labels=labels,
             jaw=jaw.round(3).tolist(), shape=shape.round(3).tolist(), blink=blink.round(3).tolist(), brow=brow.round(3).tolist(),
             yaw=yaw.round(3).tolist(), nod=(nod * NODSC).round(3).tolist(), roll=roll.round(3).tolist(),
             breath=(lungs * float(os.environ.get("AVATAR_BREATHSC", "0.5"))).round(3).tolist(),
             level=lv.round(3).tolist(), words=wlist, lines=lines,
             jaw_t=jaw_t.round(3).tolist(), shape_t=shape_t.round(3).tolist(), close_t=close_t.tolist(),
             fam_t=vowel_families(labels, L))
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
    def __init__(self, out, base=None, rig=None):
        ldir = os.path.join(out, "library")
        self.items = json.load(open(os.path.join(ldir, "library.json"), encoding="utf-8"))
        self.imgs = [imread(os.path.join(ldir, it["file"]), cv2.IMREAD_UNCHANGED) for it in self.items]
        self.open = [i for i, it in enumerate(self.items) if not it["blink"]]
        self.blinks = [i for i, it in enumerate(self.items) if it["blink"]]
        # LivePortrait のポーズ集は「口とあご・目のまわりだけを元の写真に貼る」「混ぜずに1枚」で使う
        self.lp = base is not None and any(it["src"].startswith(BASE_POSE) for it in self.items)
        if self.lp:
            self._setup_lp(base, rig)

    def _setup_lp(self, base, rig):
        self.base = base
        H, W = base.shape[:2]
        ml, mr = rig["mouth_l"], rig["mouth_r"]; mw = float(np.linalg.norm(mr - ml)); mc = (ml + mr) / 2
        top = float(rig["nose"][1]) + mw * .12
        bot = float(rig["chin"][1]) + mw * .35          # 口を開けるとあごが下がるので、あご先の下まで覆う
        m = np.zeros((H, W), np.uint8)
        cv2.ellipse(m, (int(mc[0]), int((top + bot) / 2)), (int(mw * 1.0), int((bot - top) / 2)), 0, 0, 360, 255, -1)
        m0 = m.copy()                          # 色合わせの帯は楕円の外で取る(広げた範囲の外は首・襟・髪にかかる)
        # ループ11 指摘1: 大きく開くとポーズのあご先は口幅の .25、下あごは .12 下がるのに、楕円は下あごの左右に届かず
        # あごの輪郭が元の写真のまま残っていた。あごの輪郭(68点の 3〜13)を口の中心から外へ広げた下顔面も貼る
        if os.environ.get("AVATAR_JAWMASK", "0") != "0" and rig.get("src") == "lm" and rig.get("pts") is not None:
            pts = np.float32(rig["pts"])
            jaw = pts[3:14]
            jaw = mc + (jaw - mc) * 1.12 + np.float32([0, mw * .30])          # 輪郭の外(首側)まで
            poly = np.vstack([[jaw[0][0], top], jaw, [jaw[-1][0], top]]).astype(np.int32)
            cv2.fillPoly(m, [poly], 255)
        hard = m > 0
        self.mmask = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), mw * .10)[..., None]
        e = np.zeros((H, W), np.uint8)
        for ep in rig["eyes"]:
            c = ep.mean(0); ew = float(np.ptp(ep[:, 0])) + 1
            cv2.ellipse(e, (int(c[0]), int(c[1])), (int(ew * .9), int(ew * .6)), 0, 0, 360, 255, -1)
        self.emask = cv2.GaussianBlur(e.astype(np.float32) / 255, (0, 0), mw * .06)[..., None]
        # 色の差をならす: 口の範囲の外側の輪(肌)で、元の写真との差の中央値を足す
        r = int(mw * .25) | 1
        ring = (cv2.dilate(m0, np.ones((r, r), np.uint8)) > 0) & ~(m0 > 0) & (base[..., 3] > 200)
        ref = base[..., :3].astype(np.float32)
        self.fixed = []
        for im in self.imgs:
            f = im.astype(np.float32)
            ok = ring & (im[..., 3] > 200)
            if ok.sum() > 50:
                f[..., :3] += np.median(ref[ok] - f[..., :3][ok], axis=0)
            self.fixed.append(np.clip(f + .5, 0, 255).astype(np.uint8))
        self.imgs = None                       # LivePortrait のときは fixed だけ使う(メモリを半分以下に)
        self.cur, self.hold = None, 0
        # 口まわりの見た目の差(合成後、check_talk のぱたぱたと同じ範囲・同じ式)。歯の量・口角・明暗の違いもここに入る
        ec = [ep.mean(0) for ep in rig["eyes"]]; e = float(np.linalg.norm(ec[1] - ec[0])) * 1.25
        y0, y1, x0, x1 = int(mc[1] - e * .35), int(mc[1] + e * .45), int(mc[0] - e * .45), int(mc[0] + e * .45)
        y0, x0 = max(0, y0), max(0, x0)
        self._roi = (y0, y1, x0, x1)
        self._pd = None

    def pick(self, jaw, shape, blink):
        if self.lp:
            return self._pick_lp(jaw, shape, blink)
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

    def plan_lp(self, jt, st, close, geo=None, fam_t=None):
        """全コマのポーズを動的計画法でまとめて選ぶ(ループ1 の指摘2・4)。
        となりのコマとは 開きの段が1以内・開きの差 0.31 以内 にしかつながない(閉じ→大きく開いた口へ1コマで跳ばない)。
        ま・ば・ぱ のコマは 閉じ口(元の写真)か 唇を押しつけた口 だけ"""
        P = self.open; K = len(P); T = len(jt)
        J = np.array([self.items[i]["jaw"] for i in P]); S = np.array([self.items[i]["shape"] for i in P])
        src = [self.items[i]["src"] for i in P]
        lvl = np.array([int(n[1]) if n[:1] == "m" and n[1:2].isdigit() else 0 for n in src])
        closed_ok = np.array([n.startswith(BASE_POSE) or n.startswith("mbp") for n in src])
        # 段は1つずつ(2段まで許すと v8 で跳び・ぱたぱたが3組とも増えた)
        # 2026-12-05: 1 コマで変えてよい開きの差(上限・急なコスト・定額コスト・補間の制限をまとめて動かす)
        fj = float(os.environ.get("AVATAR_FASTJ", "0.25"))
        maxdj = float(os.environ.get("AVATAR_MAXDJ", str(fj)))
        allowed = (np.abs(J[:, None] - J[None, :]) <= maxdj) | (closed_ok[:, None] & closed_ok[None, :])   # 閉じ口どうし(元の写真⇔唇を押しつけた口)は行き来できる
        # 切り替えのコスト: 替えるだけで 0.15、口の形(横に引く⇔すぼめる)が大きく変わるほど高く
        dJ = np.abs(J[:, None] - J[None, :])
        trans = np.where(allowed, 0.15 * (1 - np.eye(K)) + 0.6 * (np.abs(S[:, None] - S[None, :]) / 0.65) ** 2
                         + 2.0 * (np.maximum(0, dJ - (fj - 0.03)) / 0.08) ** 2, np.inf)      # 大きな段差は中間のポーズを通す
        lam = float(os.environ.get("AVATAR_PIXCOST", "0.5"))
        if lam > 0:
            y0, y1, x0, x1 = self._roi
            b0 = self.base[y0:y1, x0:x1, :3].astype(np.float32); m0 = self.mmask[y0:y1, x0:x1]
            C = [b0 if self.items[i]["src"].startswith(BASE_POSE) else b0 * (1 - m0) + self.fixed[i][y0:y1, x0:x1, :3] * m0 for i in P]
            D = np.array([[float(np.abs(a - b).mean()) for b in C] for a in C])
            self._pd = D
            trans = trans + lam * np.maximum(0, (D - 8) / 8)      # 見た目が大きく変わる切り替えは高く(有限なので必要な開閉は選べる)
        # ループ5 指摘1: 開きの差 .25 を超える 1 コマの切り替えに定額のコスト(.25〜.31 は許されていたが見た目は跳ぶ)
        jump = float(os.environ.get("AVATAR_JUMPCOST", "2.0"))
        if jump > 0:
            trans = trans + jump * (dJ > fj)
        jt = np.asarray(jt, float); st = np.asarray(st, float); close = np.asarray(close, bool)
        sw = float(os.environ.get("AVATAR_SHAPEW", "0.6"))
        U = ((J[None, :] - np.where(close, -0.15, jt)[:, None]) / 0.12) ** 2 + ((S[None, :] - st[:, None]) / sw) ** 2
        U[close] = np.where(closed_ok[None, :], U[close], np.inf)
        if fam_t is not None and os.environ.get("AVATAR_FAMLOCK", "1") != "0":
            pf = np.array([n.split("_")[1][:1] if n[:1] == "m" and "_" in n else "-" for n in src])
            for t in range(min(T, len(fam_t))):
                if not close[t]:
                    U[t] = np.where((pf == fam_t[t]) | (pf == "-"), U[t], np.inf)
        if geo:
            fam = np.array([n.split("_")[1][:1] if n[:1] == "m" and "_" in n else "-" for n in src])
            # ループ9 指摘3: 形の系列をまたぐ切り替えは、外唇の輪郭が近いほど安く(同じ開きでも口角・輪郭が変わって 1 コマで跳ぶ)
            cw = float(os.environ.get("AVATAR_CONTOURW", "0"))
            if cw > 0:
                Cn = [geo.get(i, {}).get("contour") for i in P]
                dC = np.zeros((K, K))
                for a in range(K):
                    for b in range(K):
                        if fam[a] != fam[b] and Cn[a] is not None and Cn[b] is not None:
                            dC[a, b] = float(np.sqrt(np.mean(np.sum((Cn[a] - Cn[b]) ** 2, 1))))
                trans = trans + cw * np.minimum((dC / 0.025) ** 2, 4.0)
            # ループ9 指摘5: 「い・え」(形の目標が横に引く側)では、同じくらいの開きの中で口角が上がりすぎない(笑い口でない)ポーズを
            sw2 = float(os.environ.get("AVATAR_SMILEW", "0.2"))
            if sw2 > 0:
                Sm = np.array([geo.get(i, {}).get("smile", np.nan) for i in P])
                ok = ~np.isnan(Sm)
                for t in range(T):
                    if close[t] or st[t] < 0.35 or jt[t] < 0.05:
                        continue
                    near = ok & (np.abs(J - jt[t]) <= 0.06)
                    if near.sum() < 2:
                        continue
                    s_t = np.percentile(Sm[near], 25)
                    U[t] = U[t] + np.where(ok, sw2 * np.minimum((np.maximum(0, Sm - s_t) / 0.03) ** 2, 4.0), 0.0)
        # ループ6 指摘3: 目標が動くコマでは、ポーズの開きの変化が目標の変化に沿うように(替えないほうが安くて口が止まっていた)。
        # 閉じ・休みには動きを求めない
        track = float(os.environ.get("AVATAR_TRACK", "0"))
        dJm = J[None, :] - J[:, None]                                  # i → j の開きの変化
        def huber(x, d=1.0):
            a = np.abs(x); return np.where(a <= d, 0.5 * a * a, d * (a - 0.5 * d))
        D = U[0].copy(); back = np.zeros((T, K), np.int32)
        for t in range(1, T):
            c = D[:, None] + trans
            dj = jt[t] - jt[t - 1]
            if track > 0 and not close[t] and not close[t - 1] and jt[t] > 0.05 and jt[t - 1] > 0.05 and abs(dj) >= 0.025:
                c = c + track * huber((dJm - dj) / 0.08)
            back[t] = np.argmin(c, 0); D = c[back[t], np.arange(K)] + U[t]
        path = [int(np.argmin(D))]
        for t in range(T - 1, 0, -1):
            path.append(int(back[t][path[-1]]))
        return [P[k] for k in path[::-1]]

    def compose_lp(self, idx, blink):
        """選んだポーズの口とあごだけを元の写真に貼り、まばたきは目のまわりだけ貼る"""
        base = self.base.astype(np.float32)
        img = base if self.items[idx]["src"].startswith(BASE_POSE) else base * (1 - self.mmask) + self.fixed[idx] * self.mmask
        if self.blinks and blink > 0.15:
            want = 1 - float(np.clip(blink, 0, 1))
            e_open = max(1e-6, max(it.get("eye", 1.0) for it in self.items))
            b = min(self.blinks, key=lambda i: abs(self.items[i].get("eye", 0) / e_open - want))
            if self.items[b].get("eye", 0) / e_open < 0.85:
                img = img * (1 - self.emask) + self.fixed[b] * self.emask
        return np.clip(img + .5, 0, 255).astype(np.uint8), idx

    def _pick_lp(self, jaw, shape, blink):
        """一番近い1枚を使う(混ぜると唇の位置のずれで二重になる)。切り替えは少し粘らせて、ぱたぱたさせない"""
        d = np.array([math.hypot((self.items[i]["jaw"] - jaw) / 0.12, (self.items[i]["shape"] - shape) / 0.6) for i in self.open])
        best = self.open[int(np.argmin(d))]
        if self.cur is not None and best != self.cur:
            dc = d[self.open.index(self.cur)]
            if self.hold < 2 or dc < d.min() + 0.35:          # 2コマは続ける / ほとんど差が無ければ替えない
                best = self.cur
        self.hold = self.hold + 1 if best == self.cur else 0
        self.cur = best
        base = self.base.astype(np.float32)
        img = base if self.items[best]["src"].startswith(BASE_POSE) else base * (1 - self.mmask) + self.fixed[best] * self.mmask
        if self.blinks and blink > 0.15:                      # まばたき: 目の開きが近いコマの目のまわりだけ
            want = 1 - float(np.clip(blink, 0, 1))
            e_open = max(1e-6, max(it.get("eye", 1.0) for it in self.items))
            b = min(self.blinks, key=lambda i: abs(self.items[i].get("eye", 0) / e_open - want))
            if self.items[b].get("eye", 0) / e_open < 0.85:
                img = img * (1 - self.emask) + self.fixed[b] * self.emask
        return np.clip(img + .5, 0, 255).astype(np.uint8), best


def render(args):
    out = args.out
    meta = json.load(open(os.path.join(out, "prep.json"), encoding="utf-8")); d = json.load(open(os.path.join(out, "drive.json"), encoding="utf-8"))
    base = imread(os.path.join(out, "base.png"), cv2.IMREAD_UNCHANGED)
    rig = rig_load(meta["rig"])
    face = FaceRig(base, rig); body = BodyRig(base[..., 3], rig)
    lib = Library(out, base, rig) if meta["mode"] == "library" else None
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
                            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "18", "-row-mt", "1", "-deadline", "good",
                            "-cpu-used", "4", "-auto-alt-ref", "0", webm], stdin=subprocess.PIPE)
    plate = imread(os.path.join(out, "plate.png"))
    bg = cv2.resize(imread(args.bg), (W, H)) if args.bg and args.bg.lower().endswith(IMG_EXT) else plate
    if getattr(args, "compose", "bg") == "original":
        # 2026-12-05 ユーザー指定「背景と合成するか、元の画像のままリップシンクだけか、生成時に選べるように」:
        # original は元の写真の背景のまま。グリーンバックは元の緑(人物の外の色の中央値)の無地、ふつうの写真は人物を消して埋めた元の背景
        src_img = imread(os.path.join(out, "source.png"))
        if src_img is not None and src_img.shape[:2] == (H, W) and is_greenscreen(src_img):
            outside = base[..., 3] < 10
            col = np.median(src_img[outside], 0) if outside.any() else np.float32([0, 255, 0])
            bg = np.empty((H, W, 3), np.uint8); bg[:] = col.astype(np.uint8)
        else:
            bg = plate
    prev = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                             "-i", d["audio"], "-map", "0:v", "-map", "1:a", "-af", "apad", "-shortest", "-c:v", "libx264", "-preset", "veryfast",
                             "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", mp4], stdin=subprocess.PIPE)
    # 髪のバネ: 頭の動きに少し遅れてついていく
    hx = hy = vx = vy = 0.0; w = 2 * math.pi * 1.7; dt = 1 / fps
    z = 0.85 if os.environ.get("AVATAR_CALMHEAD", "1") != "0" else 0.32     # 揺れ戻し(びよびよ)を抑える
    meas = []
    interp = None
    if lib is not None and lib.lp and "jaw_t" in d and os.environ.get("AVATAR_INTERP", "1") != "0":
        # ループ7 指摘3(b): 同じ形の系列の上下2枚を、唇・あごの点で位置合わせして混ぜる(段の間をなめらかに)。
        # ループ9: ポーズの唇の点(輪郭・口角)をポーズ選びにも使うので、選ぶ前に作る
        from mouth_interp import MouthInterp
        interp = MouthInterp(lib)
        log(f"口の補間: 系列 {', '.join(f'{f}={len(v)}' for f, v in interp.fam.items())}"
            + (f" / 点がぶれて外したポーズ {interp.unstable}" if getattr(interp, "unstable", 0) else ""))
    plan = lib.plan_lp(d["jaw_t"], d["shape_t"], d["close_t"], geo=interp.geometry() if interp is not None else None, fam_t=d.get("fam_t"))         if lib is not None and lib.lp and "jaw_t" in d else None
    if plan is not None:
        with open(os.path.join(out, "picks.json"), "w", encoding="utf-8") as f:
            json.dump([dict(k=k, jaw_t=d["jaw_t"][k], shape_t=d["shape_t"][k], close=d["close_t"][k], pose=lib.items[i]["src"],
                            pose_jaw=lib.items[i]["jaw"], pose_shape=lib.items[i]["shape"]) for k, i in enumerate(plan)], f, ensure_ascii=False)
    for k in range(n):
        jaw, shp, bl, br = d["jaw"][k], d["shape"][k], d["blink"][k], d["brow"][k]
        if lib is None:
            img = face.render(jaw, shp, bl, br)
        elif interp is not None:
            img, used = interp.compose(plan[k], d["jaw_t"][k], d["close_t"][k], bl)
        elif plan is not None:
            img, used = lib.compose_lp(plan[k], bl)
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
    # 2026-12-05 47.png(全身の縦長): 中央そろえで覆うと顔が画面の外に出た。あごが画面の 25%〜85% の外に出るなら、
    # あごを 45% の高さに置く位置までずらす(はみ出しは画面の端まで)。胸から上の写真では何も変わらない
    if meta.get("rig"):
        chy = float(meta["rig"]["chin"][1]) * s
        if oy + chy > H * 0.85 or oy + chy < H * 0.25:     # 顔が画面の外・端に出る時だけ(turtleneck は .67 で動かない)
            oy = float(np.clip(H * 0.45 - chy, H - cH * s, 0))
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
    ap.add_argument("--lead", type=int, default=int(os.environ.get("AVATAR_LEAD", "0")), help="口を音より何コマ先に動かすか")
    ap.add_argument("--tail", type=float, default=0.5)
    ap.add_argument("--head", type=float, default=0.3,
                    help="声の前に足す無音の秒数(声が頭から始まると、動画が口を開けた状態で始まるため)。0 で足さない")
    ap.add_argument("--seed", type=int, default=7)
    # 仕上げ
    ap.add_argument("--bg", help="背景(画像/動画)。--compose bg のときに使う。省略すると元写真から人物を消した背景")
    ap.add_argument("--compose", choices=["original", "bg"],
                    help="original: 元の画像のまま口だけ動かす(元の大きさ・背景、字幕などなし) / "
                         "bg: 背景と合成して HyperFrames で字幕・名前の帯つきの 16:9 にする。省略時は --bg があれば bg、無ければ original")
    ap.add_argument("--canvas", default="1920x1080", help="HyperFrames の画面サイズ")
    ap.add_argument("--behind", help="人物の後ろに置く大見出し")
    ap.add_argument("--name", help="名前の帯の名前"); ap.add_argument("--role", help="名前の帯の肩書き")
    ap.add_argument("--accent", default="#2ee6a6", help="名前の帯の色")
    ap.add_argument("--no-render", action="store_true", help="HyperFrames のプロジェクトだけ作る")
    args = ap.parse_args()
    if args.compose is None:
        args.compose = "bg" if args.bg else "original"
    if args.compose == "original" and args.bg:
        ap.error("--compose original では --bg は使いません(背景と合成するなら --compose bg)")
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
        if args.compose == "original":
            # 元の画像のまま: 描画した preview.mp4(元の大きさ・音つき)をそのまま完成にする
            shutil.copy(os.path.join(args.out, "preview.mp4"), os.path.join(args.out, "final.mp4"))
            log(f"完成(元の画像のまま): {os.path.join(args.out, 'final.mp4')}")
        else:
            hf(args)


if __name__ == "__main__":
    main()
