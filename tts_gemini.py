"""Gemini TTS で若い女性の声を作り、音声素材/ に WAV で保存する。

使い方:
    python tts_gemini.py
    python tts_gemini.py --text "別のセリフ" --voice Aoede --name test2
必要: pip install google-genai python-dotenv / ~/.env に GEMINI_API_KEY
"""
import argparse
import base64
import sys
import wave
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai

OUT_DIR = Path(__file__).resolve().parent / "音声素材"
MODEL = "gemini-3.8-flash-tts"
TEXT = "こんにちは、セリハです。宜しくお願いします"
# 読み方の指示（台詞として読まれないよう annotations で渡す）
STYLE = ("10代の女の子が、少し高めの若々しく澄んだ声で、明るく元気に自己紹介する。"
         "初々しく自然な話し方で、はっきり。作りすぎたアニメ声にはせず、叫ばない")


def synthesize(client, text, voice, style):
    res = client.interactions.create(
        model=MODEL,
        input=[{"type": "user_input", "content": [{
            "type": "text",
            "text": text,
            "annotations": [{"type": "speech_metadata", "style": style}],
        }]}],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": voice}]},
    )
    if res.output_audio is None or not res.output_audio.data:
        raise RuntimeError("音声が返ってきませんでした")
    return base64.b64decode(res.output_audio.data)


def free_path(name):
    """既存ファイルは上書きせず、連番を付ける"""
    path, n = OUT_DIR / f"{name}.wav", 2
    while path.exists():
        path, n = OUT_DIR / f"{name}_{n}.wav", n + 1
    return path


def inspect(path):
    """長さと音量を測り、無音でないことを確かめる"""
    with wave.open(str(path), "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise RuntimeError(f"想定外のサンプル幅です: {width * 8}bit")
    y = np.frombuffer(raw, np.int16).astype(np.float64) / 32768
    sec = len(y) / ch / rate
    peak = float(np.abs(y).max()) if len(y) else 0.0
    rms = float(np.sqrt((y ** 2).mean())) if len(y) else 0.0
    print(f"{sec:.2f}秒 / {rate}Hz / {ch}ch / peak={peak:.3f} / rms={rms:.3f}")
    if sec < 1 or peak < 0.05:
        raise RuntimeError("音声が短すぎるか、ほぼ無音です")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--voice", default="Leda")
    ap.add_argument("--style", default=STYLE)
    ap.add_argument("--name", default="seriha")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(Path.home() / ".env")
    data = synthesize(genai.Client(), args.text, args.voice, args.style)
    if data[:4] != b"RIFF":
        raise RuntimeError("返ってきたデータが WAV 形式ではありません")

    OUT_DIR.mkdir(exist_ok=True)
    out = free_path(args.name)
    out.write_bytes(data)
    print(f"保存: {out} (voice={args.voice})")
    inspect(out)


if __name__ == "__main__":
    main()
