"""vowel 方式の口の割り当てを、テスト素材の正解(test/v_truth.json)と比べて一致率を出す。

  python score_vowel.py --work test_work --fps 30 --lead 0
正解の「子音(C)」「無声化した母音(DEV)」のコマは、口の形が決まらないので採点から外す。
口を閉じる音(休み・ん・っ・ま/ば/ぱ行の頭)は、どれも「閉じ」として同じ扱いにする。
"""
import argparse
import json
import os
import sys

CLOSED = {"SIL", "N", "CL", "M"}


def mouth(lab):
    return "closed" if lab in CLOSED else lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="test_work")
    ap.add_argument("--truth", default="test/v_truth.json")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--lead", type=int, default=0, help="sync で口を先に動かしたコマ数(その分ずらして比べる)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    pred = json.load(open(os.path.join(args.work, "vowels.json"), encoding="utf-8"))
    truth = json.load(open(args.truth, encoding="utf-8"))["truth"]
    bounds, t = [], 0.0
    for lab, d in truth:
        bounds.append((t, t + d, lab))
        t += d

    def truth_at(sec):
        for a, b, lab in bounds:
            if a <= sec < b:
                return lab
        return "SIL"

    T = [truth_at((k + 0.5) / args.fps) for k in range(len(pred))]
    P = [mouth(p) for p in pred]
    if args.lead:                                   # 口を先に出した分、予測を後ろへずらして比べる
        P = ["closed"] * args.lead + P[:-args.lead]
    used = [k for k, lab in enumerate(T) if lab not in ("C", "DEV")]
    exact = sum(P[k] == mouth(T[k]) for k in used)
    near = sum(mouth(T[k]) in P[max(0, k - 1):k + 2] for k in used)
    print(f"採点したコマ: {len(used)} / 全 {len(P)}")
    print(f"一致: {exact / len(used):.1%}  (±1コマ許容: {near / len(used):.1%})")
    for v in ["a", "i", "u", "e", "o", "closed"]:
        ks = [k for k in used if mouth(T[k]) == v]
        if ks:
            print(f"  {v:6s}: {sum(P[k] == v for k in ks)}/{len(ks)}")


if __name__ == "__main__":
    main()
