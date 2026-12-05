# claude_douga_anime — グリーンバックの話者動画に TTS の声で口パクさせ、背景と合成する

動画生成 AI で作り直さずに、**背景・人物・声を層に分けたまま**重ねて、口パク付きの動画を作るツール一式です。
昔のセルアニメと同じく、「どのコマにどの口の絵を出すか（タイムシート）」をコードで決めます。

- 元の動画はそのまま流し、**唇のまわりだけ**を「あ・い・う・え・お・閉じ」の口に差し替える（体や手の動きは残る）
- 人物は**透過の動画**（ProRes 4444 の `.mov`、VP9 の `.webm`）で書き出すので、背景や位置はあとから何度でも変えられる
- Claude Code のスキル `cel-layer-anime` も同梱（`skills/`）

## 流れ

| 段階 | スクリプト | 出るもの |
|---|---|---|
| 1. 声 | `tts_gemini.py` | Gemini TTS の WAV |
| 2. 解析 | `greenlip/greenlip.py analyze --mode vowel` | 母音ごとの口のコマ（`work/cels.json`、透過セル、確認用の `report.png`） |
| 3. 口の並び | `greenlip/greenlip.py sync --text "台詞"` | `work/timesheet.json` |
| 4. 人物層 | `lipsync_mouth.py` | 透過の人物 `.mov` / `.webm` |
| 5. 撮影（合成） | `composite.py` | 完成の `.mp4` |

```bash
python tts_gemini.py --text "こんにちは、セリハです。" --voice Leda --name seriha
python greenlip/greenlip.py analyze --mode vowel --video 動画素材/話者.mp4 --work work
python greenlip/greenlip.py sync --audio 音声素材/seriha.wav --text "こんにちは、セリハです。" --fps 24 --work work
python lipsync_mouth.py --video 動画素材/話者.mp4 --timesheet work/timesheet.json --out 層/seriha_person.mov
python composite.py --person 層/seriha_person.mov --audio 音声素材/seriha.wav --bg 背景素材/背景.png \
  --size 480x864 --bg-x 0.8 --out 完成/seriha_9x16.mp4
```

`--fps` は元の動画と同じにします。横長にするときは `--size 1280x720 --pos 0.36,1.0` のように、人物の足元の位置を指定します。
出力は上書きしません（同じ名前があると止まります）。

## 元の動画の撮り方（生成のしかた）

- 正面のまま、グリーンバック。緑の服や小物は避ける
- 最初に口を閉じて3秒（途中で1回まばたき）
- 「あー・いー・うー・えー・おー」を1音1秒、間を少し空けて2回
- 声も入れる（口の位置と母音の答え合わせに使う）

**注意**: 口だけを差し替えるので、あごは元の動画の動きのまま動きます。元の動画が話していると、声と関係なくあごが上下します。
いちばん良いのは、土台に「黙っている動画」を別に用意することです。`--base` で渡すと、体と頭は土台のまま、
口の素材から唇とあごを貼るので、あごは声に合わせてだけ動きます（仮の土台で、閉じた口のあごの上下 9.6% → 2.5%）。

```bash
python lipsync_mouth.py --video 動画素材/話者.mp4 --base 動画素材/黙っている.mp4 --timesheet work/timesheet.json --out 層/seriha_person_v3.mov
```

黙っている動画の生成プロンプト（MiniMax H3、I2VA）は `skills/cel-layer-anime/SKILL.md` の 10 にあります。

## 準備

Python 3.10。mediapipe は他のパッケージと protobuf の版がぶつかりやすいので、専用の仮想環境を作ります。

```bash
python -m venv ~/.venvs/lipsync
~/.venvs/lipsync/Scripts/python -m pip install mediapipe==0.10.21 scipy matplotlib pyopenjtalk-plus google-genai python-dotenv
```

- mediapipe 0.10.21 が `opencv-contrib-python` を一緒に入れます（顔の68点検出 `cv2.face` 付き）
- ffmpeg（`prores_ks` と `libvpx-vp9` が使えるもの）
- Gemini の API キーを `~/.env` に `GEMINI_API_KEY=...` で置く

顔のモデルは同梱していません。`greenlip/models/` に置きます。

```bash
mkdir greenlip/models
curl -L -o greenlip/models/lbfmodel.yaml https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml
curl -L -o greenlip/models/haar_face.xml https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml
curl -L -o greenlip/models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## 検証

正解ラベル付きのテスト素材で、母音の割り当ての一致率を測れます。

```bash
cd greenlip && mkdir -p test
python make_test_vowel.py
python greenlip.py all --mode vowel --video test/vowel_gb.mp4 --audio test/v_tts.wav \
  --text "こんにちは、今日はいい天気ですね。ちょっと散歩に行きませんか？" --lead 0 \
  --bg test/vowel_gb.mp4 --work test_work --out test_work/out.mp4
python score_vowel.py --work test_work --fps 30 --lead 0
```

2026-12-01 の結果: 台詞あり 90.5%（±1コマ許容で 95.2%）、台詞なし 80.3%。

## 透過の動画について

| 形式 | 使い道 |
|---|---|
| ProRes 4444（`.mov`） | Premiere・DaVinci・After Effects・Final Cut |
| VP9（`.webm`） | Web・ブラウザ |

普通の MP4（H.264）は透過を持てません。VP9 の透明度は、ffmpeg で読むときに `-c:v libvpx-vp9` を付けないと消えます。

## Claude Code のスキル

`skills/cel-layer-anime/` を `~/.claude/skills/` にコピーすると、`/cel-layer-anime` で呼べます。
手順、確かめた数字、実際に作ってわかった落とし穴を `SKILL.md` にまとめています。スクリプトは `scripts/` にも同じものがあります。

## ファイル

| ファイル | 内容 |
|---|---|
| `tts_gemini.py` | Gemini TTS（`gemini-3.8-flash-tts`）で声を作る |
| `greenlip/greenlip.py` | グリーン抜き、口と目の計測、口のコマ選び、タイムシート、セル方式の合成 |
| `greenlip/make_test.py` / `make_test_vowel.py` | テスト素材（正解ラベル付き）を作る |
| `greenlip/score_vowel.py` | 母音の割り当ての一致率を出す |
| `lipsync_mouth.py` | 唇まわりを差し替えた、透過の人物層を書き出す（`--base` で黙っている土台に唇とあごを貼る） |
| `greenlip/avatar.py` | 写真1枚・動画・表情差分から話すキャラを作り、HyperFrames で字幕・名前の帯まで仕上げる。LivePortrait（表情コマ）・Wav2Lip（口の動き）も任意で使える（`greenlip/README.md` の後半） |
| `greenlip/bridges/` | LivePortrait・Wav2Lip を別の仮想環境で動かすつなぎのスクリプト |
| `composite.py` | 背景・人物層・声を合成する（位置、色合わせ、影、背景動画のカメラ追従） |
| `skills/cel-layer-anime/` | Claude Code のスキル |
