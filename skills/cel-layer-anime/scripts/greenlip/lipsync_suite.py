"""リップシンクの試験一式: 写真と声の組み合わせを複数作って check_talk.py で測り、表にまとめる。
1組だけ良くなる変更(合わせ込み)を見つけるために、毎回すべての組で比べる。

使い方(専用環境 ~/.venvs/lipsync の python):
  python lipsync_suite.py --tag v7            # ../work_suite/v7/<組>/ に作り、../work_suite/v7/summary.md を書く
  python lipsync_suite.py --tag v7 --only A   # 1組だけ
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CASES = {
    "A": dict(image="動画素材/turtleneck.png", audio="音声素材/turtleneck.wav",
              text="はじめまして。今日は、写真一枚から作った動画で、ご挨拶させていただきます。どうぞよろしくお願いします。",
              note="実写調の女性・落ち着いた声(本番)"),
    "B": dict(image="動画素材/turtleneck.png", audio="音声素材/avatar_test.wav",
              text="こんにちは、今日はいい天気ですね。ちょっと散歩に行きませんか？", note="同じ写真・別の女性の声"),
    "C": dict(image="prompts/silent_base_first_frame.png", audio="音声素材/lipsync_test_male.wav",
              text="まもなく、三番線に電車がまいります。危ないですから、黄色い線までお下がりください。もっと前へは進まないでください。",
              note="グリーンバックの別人物・男性の早口(ま・ん・っ が多い)"),
}
KEYS = [("sync_corr_lag0", "同期の相関"), ("sync_corr_vowel", "同期(母音)"), ("closed_when_quiet", "無音で閉じ"), ("open_when_talking", "声で開く"),
        ("talk_frozen_max", "止まる最長"), ("talk_frozen_runs6", "止まる(6コマ以上)"), ("render_still_max", "描画で止まる最長"), ("render_still_runs6", "描画で止まる6+"), ("render_stuck5", "目標が動くのに止まる"), ("round_ou", "口幅 お/う ÷あ"), ("mora_moves", "口の動き/拍"), ("shape_switches", "形の切替/母音の切替"), ("head_jerk", "頭のかくつき"), ("lip_speed_p95", "唇の速さP95(見本.016)"), ("lip_acc_p95", "唇の加速度P95(見本.014)"), ("mouth_jumps", "ぱたぱた"), ("mouth_jumps_abs8", "ぱたぱた(差8超)"), ("sharp_ratio_eyes_nose", "鮮明さ"), ("upper_band_dark_p90", "二重線90%"),
        ("pose_jumps_over_0.25", "ポーズの跳び"), ("pose_m5_rate", "m5"), ("closed_on_mbp", "まばぱ閉じ")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    base = os.path.join(ROOT, "work_suite", a.tag); os.makedirs(base, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    rows = []
    for name, c in CASES.items():
        if a.only and name not in a.only:
            continue
        out = os.path.join(base, name)
        pv = os.path.join(out, "preview.mp4")
        # 途中で止まった回の書きかけ(数十バイト)は作り直す
        if not os.path.exists(pv) or os.path.getsize(pv) < 10000:
            with open(out + ".log", "w", encoding="utf-8") as log:
                r = subprocess.run([sys.executable, os.path.join(HERE, "avatar.py"), "all", "--image", os.path.join(ROOT, c["image"]),
                                    "--lp", "--mouth-driver", "wav2lip", "--audio", os.path.join(ROOT, c["audio"]), "--text", c["text"],
                                    "--no-render", "--out", out], stdout=log, stderr=subprocess.STDOUT, env=env)
            if r.returncode:
                rows.append((name, c["note"], None)); print(f"{name}: avatar.py が失敗しました({out}.log)"); continue
        ref = os.path.join(HERE, "test", "ref_labels", name + ".json")   # 母音を考えた同期の基準(組ごとに固定)
        r = subprocess.run([sys.executable, os.path.join(HERE, "check_talk.py"), "--work", out]
                           + (["--ref-labels", ref] if os.path.exists(ref) else []), capture_output=True, env=env)
        m = json.load(open(os.path.join(out, "eval", "metrics.json"), encoding="utf-8")) if r.returncode == 0 else None
        rows.append((name, c["note"], m))
        print(f"{name}: 完了")
    md = [f"# リップシンク試験一式: {a.tag}", "",
          "| 組 | " + " | ".join(k[1] for k in KEYS) + " | 開き始めの差 ms(中央値 / 絶対値90%) | 母音の開き a/i/u/e/o |",
          "|---|" + "---|" * (len(KEYS) + 2)]
    for name, note, m in rows:
        if m is None:
            md.append(f"| {name} | 失敗 |"); continue
        on = m.get("onset_err_ms") or {}
        vg = m.get("vowel_gap_median") or {}
        md.append(f"| {name} | " + " | ".join(str(m.get(k[0], "-")) for k in KEYS)
                  + f" | {on.get('median', '-')} / {on.get('abs_p90', '-')} | " + "/".join(str(vg.get(v, "-")) for v in "aiueo") + " |")
    md += ["", "組の説明: " + " / ".join(f"{n}={c['note']}" for n, c in CASES.items()),
           "目安: 同期 0.6 以上(母音を考えた同期を主に見る)、無音で閉じ 0.8 以上、声で開く 0.7 以上、鮮明さ 0.8 以上、二重線は元の写真に近いほど良い、ポーズの跳び 0、目標が動くのに止まる 0、m5 は 0.05 以下、まばぱ閉じ 0.9 以上、開き始めの差の絶対値 70ms 以内"]
    open(os.path.join(base, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
