"""母音テスト素材: あー いー うー えー おー ×2 → ん → ふつうの発話 を言うキャラ動画と、別人の声の「TTS」(正解ラベル付き)"""
import numpy as np, cv2, subprocess, math, json
from scipy.signal import lfilter
import pyopenjtalk
sr, FPS, W, H = 16000, 30, 1280, 720
FM = {"a": (900, 1400, 2900), "i": (320, 2800, 3400), "u": (350, 1500, 2700), "e": (520, 2400, 3100), "o": (520, 950, 2800), "N": (280, 1200, 2600)}

def voice(lab, dur, f0=210, scale=1.0, amp=1.0):
    n = int(dur * sr); t = np.arange(n) / sr
    f = f0 * (1 + .03 * np.sin(2 * math.pi * 4 * t))
    ph = np.cumsum(f) / sr
    src = (np.diff(np.floor(ph), prepend=0) > 0).astype(float)          # 声帯の振動(パルス列)
    src = lfilter([1], [1, -0.95], src)
    out = src
    for F, B in zip(FM[lab], (90, 110, 150)):
        F *= scale; r = math.exp(-math.pi * B / sr); th = 2 * math.pi * F / sr
        out = lfilter([1 - r], [1, -2 * r * math.cos(th), r * r], out)
    env = np.minimum(1, np.minimum(t / .03, (dur - t) / .03).clip(0))
    o = out * env; o = o / (np.abs(o).max() + 1e-9) * .3 * amp
    if lab == "N": o *= .5
    return o

def noise(dur, amp=.05):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(4, 2500, "high", fs=sr, output="sos"), np.random.default_rng(0).normal(0, amp, int(dur * sr)))

def wav(path, y):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", path], input=y.astype(np.float32).tobytes(), check=True)

# ---------- 元動画の台本 ----------
script = [("SIL", 2.0)]
for _ in range(2):
    for v in "aiueo":
        script += [(v, 0.9), ("SIL", 0.35)]
script += [("N", 0.8), ("SIL", 0.6)]
rng = np.random.default_rng(5)
for _ in range(22):                                                    # ふつうの発話っぽく
    script += [(str(rng.choice(list("aiueo"))), float(rng.uniform(.1, .2)))]
    if rng.random() < .15: script += [("SIL", .25)]
script += [("SIL", 1.0)]
audio, lab_t = [], []
for lab, d in script:
    audio.append(np.zeros(int(d * sr)) if lab == "SIL" else voice(lab, d))
    lab_t.append((lab, d))
src = np.concatenate(audio); wav("test/v_src.wav", src)
DUR = len(src) / sr

def frame_label(t):
    acc = 0
    for lab, d in lab_t:
        if acc <= t < acc + d: return lab
        acc += d
    return "SIL"

MOUTH = {"a": (30, 22), "i": (38, 5), "u": (13, 9), "e": (34, 12), "o": (19, 16)}
def draw(lab, eye, dx, dy):
    f = np.zeros((H, W, 3), np.uint8); f[:] = (60, 190, 40)
    cx, cy = 640 + dx, 300 + dy
    cv2.ellipse(f, (cx, 640 + dy), (230, 170), 0, 180, 360, (70, 60, 170), -1); cv2.rectangle(f, (cx - 230, 640 + dy), (cx + 230, H), (70, 60, 170), -1)
    cv2.rectangle(f, (cx - 45, 420 + dy), (cx + 45, 500 + dy), (190, 215, 245), -1)
    cv2.ellipse(f, (cx, cy - 20), (185, 200), 0, 0, 360, (40, 35, 45), -1); cv2.ellipse(f, (cx, cy + 20), (150, 165), 0, 0, 360, (200, 220, 248), -1)
    cv2.ellipse(f, (cx, cy - 95), (160, 70), 0, 180, 360, (40, 35, 45), -1)
    for ex in (-62, 62):
        if eye > .2:
            h = int(38 * eye); cv2.ellipse(f, (cx + ex, cy + 10), (26, h), 0, 0, 360, (60, 40, 30), -1); cv2.circle(f, (cx + ex + 6, cy + 10 - h // 3), max(2, h // 4), (255, 255, 255), -1)
        else:
            cv2.line(f, (cx + ex - 26, cy + 14), (cx + ex + 26, cy + 14), (60, 40, 30), 4)
    if lab in MOUTH:
        w, h = MOUTH[lab]; cv2.ellipse(f, (cx, cy + 95), (w, h), 0, 0, 360, (50, 40, 120), -1)
        if lab == "i": cv2.rectangle(f, (cx - w + 8, cy + 92), (cx + w - 8, cy + 96), (245, 245, 245), -1)
    else:
        cv2.line(f, (cx - 22, cy + 95), (cx + 22, cy + 95), (50, 40, 120), 3)
    return cv2.GaussianBlur(f, (3, 3), 0)

vw = cv2.VideoWriter("test/_v.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
blinks = [1.0, 9.6, 13.0]
for k in range(int(DUR * FPS)):
    t = k / FPS; e = 1.0
    for b in blinks:
        if 0 <= t - b < .12: e = .05
    lab = frame_label(t)
    fr = draw(lab, e, int(5 * math.sin(t * 2.1)), int(3 * math.sin(t * 1.3)))
    vw.write(np.clip(fr.astype(np.int16) + rng.integers(-3, 4, fr.shape), 0, 255).astype(np.uint8))
vw.release()
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "test/_v.mp4", "-i", "test/v_src.wav", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "test/vowel_gb.mp4"], check=True)

# ---------- 「TTS」: 台詞を別人の声(低め・響きも違う)で ----------
TEXT = "こんにちは、今日はいい天気ですね。ちょっと散歩に行きませんか？"
ph = pyopenjtalk.g2p(TEXT).split()
parts, truth = [], []
def add(lab, d, y):
    parts.append(y); truth.append((lab, d))
add("SIL", .4, np.zeros(int(.4 * sr)))
for p in ph:
    if p == "pau": add("SIL", .3, np.zeros(int(.3 * sr)))
    elif p.lower() in "aiueo":
        d = .07 if p.isupper() else float(rng.uniform(.09, .14))
        add(p.lower() if not p.isupper() else "DEV", d, voice(p.lower(), d, f0=150, scale=.88, amp=.35 if p.isupper() else 1))
    elif p == "N": add("N", .08, voice("N", .08, f0=150, scale=.88))
    elif p == "cl": add("CL", .08, np.zeros(int(.08 * sr)))
    elif p in ("m", "b", "p", "my", "by", "py"): add("M", .04, np.zeros(int(.04 * sr)))
    elif p in ("s", "sh", "ts", "ch", "h", "f", "k", "t", "ky"): add("C", .05, noise(.05))
    else: add("C", .03, np.zeros(int(.03 * sr)))
add("SIL", .4, np.zeros(int(.4 * sr)))
tts = np.concatenate(parts); wav("test/v_tts.wav", tts)
json.dump({"text": TEXT, "truth": truth}, open("test/v_truth.json", "w", encoding="utf-8"), ensure_ascii=False)
print("ok", round(DUR, 1), "s /", round(len(tts) / sr, 2), "s")
