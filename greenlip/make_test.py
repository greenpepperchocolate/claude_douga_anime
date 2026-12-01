"""テスト素材: グリーンバックで話すアニメ風キャラ動画 / 声っぽい音声 / パンする背景動画"""
import numpy as np, cv2, subprocess, math
W, H, FPS, DUR = 1280, 720, 30, 8.0
sr = 16000
rng = np.random.default_rng(1)

def speech(dur, seed):
    r = np.random.default_rng(seed); n = int(dur * sr); t = np.arange(n) / sr
    env = np.zeros(n); k = 0.3
    while k < dur - 0.4:                                  # 音節: 0.12〜0.3秒、間に休み
        L = r.uniform(.12, .3); a = r.uniform(.4, 1)
        i0, i1 = int(k * sr), int((k + L) * sr); env[i0:i1] = a * np.sin(np.linspace(0, math.pi, i1 - i0)) ** .6
        k += L + (r.uniform(.35, .7) if r.random() < .2 else r.uniform(.02, .08))
    f0 = 180 + 30 * np.sin(2 * math.pi * .7 * t)
    ph = 2 * math.pi * np.cumsum(f0) / sr
    v = sum(np.sin(h * ph) / h for h in range(1, 12)) * env * .25
    return v.astype(np.float32), env

def wav(path, y):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", path], input=y.tobytes(), check=True)

# 元動画の声(口の動きの元)と、合成に使う別の「TTS」音声
src_voice, src_env = speech(DUR, 3)
tts, _ = speech(6.5, 11)
wav("test/src_voice.wav", src_voice); wav("test/tts.wav", tts)

def draw(mouth, eye, dx, dy):
    f = np.zeros((H, W, 3), np.uint8); f[:] = (60, 190, 40)                 # BGR グリーン
    cx, cy = 640 + dx, 300 + dy
    cv2.ellipse(f, (cx, 640 + dy), (230, 170), 0, 180, 360, (70, 60, 170), -1)        # 体(赤い服)
    cv2.rectangle(f, (cx - 230, 640 + dy), (cx + 230, H), (70, 60, 170), -1)
    cv2.rectangle(f, (cx - 45, 420 + dy), (cx + 45, 500 + dy), (190, 215, 245), -1)    # 首
    cv2.ellipse(f, (cx, cy - 20), (185, 200), 0, 0, 360, (40, 35, 45), -1)            # 髪
    cv2.ellipse(f, (cx, cy + 20), (150, 165), 0, 0, 360, (200, 220, 248), -1)          # 顔
    cv2.ellipse(f, (cx, cy - 95), (160, 70), 0, 180, 360, (40, 35, 45), -1)           # 前髪
    for ex in (-62, 62):                                                           # 目
        h = max(2, int(38 * eye))
        if eye > .2:
            cv2.ellipse(f, (cx + ex, cy + 10), (26, h), 0, 0, 360, (60, 40, 30), -1)
            cv2.circle(f, (cx + ex + 6, cy + 10 - h // 3), max(2, h // 4), (255, 255, 255), -1)
        else:
            cv2.line(f, (cx + ex - 26, cy + 14), (cx + ex + 26, cy + 14), (60, 40, 30), 4)
    mh = int(4 + 36 * mouth)                                                       # 口
    cv2.ellipse(f, (cx, cy + 95), (30 + int(8 * mouth), mh // 2 + 2), 0, 0, 360, (50, 40, 120), -1)
    if mouth < .08:
        cv2.line(f, (cx - 22, cy + 95), (cx + 22, cy + 95), (50, 40, 120), 3)
    f = cv2.GaussianBlur(f, (3, 3), 0)
    return f

vw = cv2.VideoWriter("test/_gb.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
blinks = [1.5, 4.2, 6.8]
for k in range(int(DUR * FPS)):
    t = k / FPS
    m = float(np.clip(src_env[min(len(src_env) - 1, int(t * sr))] * 1.2, 0, 1))
    e = 1.0
    for b in blinks:
        if 0 <= t - b < .12: e = .05
        elif 0 <= t - b < .17: e = .5
    dx = int(5 * math.sin(t * 2.1)); dy = int(3 * math.sin(t * 1.3))
    if 3.0 < t < 4.0:                                                            # 大きく身を乗り出す区間(使わせたくない)
        dx += int(60 * math.sin(math.pi * (t - 3))); dy += int(25 * math.sin(math.pi * (t - 3)))
    fr = draw(m, e, dx, dy)
    fr = np.clip(fr.astype(np.int16) + rng.integers(-3, 4, fr.shape), 0, 255).astype(np.uint8)   # カメラノイズ
    vw.write(fr)
vw.release()
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "test/_gb.mp4", "-i", "test/src_voice.wav", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "test/talk_gb.mp4"], check=True)

# 背景: 街並みっぽい絵を手持ちカメラ風にパン
big = np.zeros((900, 2400, 3), np.uint8); big[:] = (225, 200, 170)
for x in range(0, 2400, 140):
    hgt = int(rng.integers(300, 600)); col = tuple(int(c) for c in rng.integers(90, 230, 3))
    cv2.rectangle(big, (x, 900 - hgt), (x + 130, 900), col, -1)
    for wy in range(900 - hgt + 30, 860, 60):
        for wx in range(x + 15, x + 120, 40):
            cv2.rectangle(big, (wx, wy), (wx + 22, wy + 30), (250, 230, 160) if rng.random() < .4 else (70, 70, 80), -1)
cv2.rectangle(big, (0, 780), (2400, 900), (110, 110, 120), -1)
vw = cv2.VideoWriter("test/_bg.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for k in range(int(7 * FPS)):
    t = k / FPS; ox = int(300 + 90 * t + 6 * math.sin(t * 5)); oy = int(120 + 8 * math.sin(t * 3.3))
    vw.write(cv2.resize(big[oy:oy + 760, ox:ox + 1351], (W, H)))
vw.release()
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "test/_bg.mp4", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "test/street.mp4"], check=True)
print("ok")
