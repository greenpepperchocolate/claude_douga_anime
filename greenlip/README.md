# greenlip — グリーンバックの話者動画から口パク用のコマを自動で選び、TTSで口パク動画を作る

## 流れ
1. **analyze**：動画を1コマずつ読み、グリーンを抜いて、次の3つを数値にする
   - 口の開き（ランドマーク方式：唇の上下の距離 ÷ 口の幅／ROI方式：口の範囲で暗い画素が占める割合）
   - 目の開き（同じく、目の上下 ÷ 目の幅／目の範囲の暗い画素の割合）
   - 頭の位置ずれ（頭のシルエットの位相相関。ランドマーク方式なら位置・大きさ・傾き）
2. **コマ選択**：頭の位置が基準に近く（上位40%）、ブレていないコマだけを候補にして、
   - `cel` 方式：口とじ・半開き・開き・まばたきの4枚を選ぶ（アニメ的。チラつきが少ない）
   - `pool` 方式：口の開きを8段階に分けて約32枚残し、声の大きさに一番近いコマをその都度選ぶ（実写寄りの自然さ）
3. **位置合わせ**：選んだコマを「口とじ」のコマにぴったり重ね（相似変換または平行移動）、全部同じ枠で切り抜いて透過PNGにする
4. **sync**：TTS音声の声の帯域（250〜3800Hz）の大きさをコマごとに測り、口の絵を決める。
   開くのは速く閉じるのはゆっくり、同じ絵は最低2コマ、口は音より1コマ先に動かす。まばたきは2.5〜5.5秒おきに口が閉じている所へ入れる
5. **render**：背景（画像／動画）に重ねてMP4を書き出す。背景動画ならカメラの動きを測ってキャラも一緒に動かせる

### 口・目の場所の見つけ方（自動で切り替え）
- **実写の人**：顔ランドマーク（68点）を使う
- **元動画に声が入っていれば答え合わせ**：ランドマークの「口の開き」と「元の声」の相関が0.3未満なら（アニメ顔など）、ランドマークは捨てて
  「声が大きいほど暗くなる場所＝口」「口より上で、ときどき大きく変わる場所＝目」を自動で探す
- 声が無い動画で、ランドマークも使えないとき：`--mouth` `--eyes` で範囲を指定（`work/ref_grid.png` に目盛り付きのコマが出る）

## 母音(あいうえお)口パク — `--mode vowel`(リアル寄り)
**元動画の撮り方**:正面のまま
1. 口を閉じて3秒(途中で1回まばたき)
2. 「あー・いー・うー・えー・おー」を1音1秒ずつ、間を少し空けて。これを2回
3. 普通の台詞を10秒ほど(声も録る)

**選び方**:声が0.35秒以上伸びている区間を順に あ・い・う・え・お とみなし、声の響き(フォルマント)で順番どおりか答え合わせ。
各区間の真ん中60%から、頭の位置が基準に近くブレていないコマを選ぶ。口とじは声が出ていないコマから選ぶ(「い」と取り違えないため)。

**TTS側**:`--text` に台詞を渡すと、読み(母音・ん・っ・ま/ば/ぱ行の頭)を出し、
TTS音声の響きと照らし合わせて「どの音がいつ鳴っているか」を割り当てる。ん・っ・ま/ば/ぱ行の頭は口を閉じる。
台詞が無いときは響きだけで推定する(精度は下がる)。

```bash
python3 greenlip.py all --mode vowel --video aiueo_gb.mp4 --audio tts.wav \
  --text "こんにちは、今日はいい天気ですね。" --bg street.mp4 --out out.mp4 --track shake
```
テスト音声での正解との一致:台詞あり 90%(±1コマ許容 95%)/台詞なし 80%

## 準備
```bash
pip install opencv-contrib-python numpy scipy matplotlib pyopenjtalk   # ffmpeg も必要
mkdir models
curl -L -o models/lbfmodel.yaml https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml
curl -L -o models/haar_face.xml https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml
```

## 使い方
```bash
# 全部まとめて
python3 greenlip.py all --video talk_gb.mp4 --audio tts.wav --bg street.mp4 --out out.mp4 --track shake

# 段階ごと（コマ選びを確認してから合成したいとき）
python3 greenlip.py analyze --video talk_gb.mp4            # → work/report.png で選ばれたコマを確認
python3 greenlip.py sync    --audio tts.wav                 # → work/timesheet.json
python3 greenlip.py render  --audio tts.wav --bg bg.jpg --out out.mp4 --pos 0.7,1.0 --height 0.8
```

## よく使うオプション
| オプション | 意味 |
|---|---|
| `--mode cel / pool / vowel` | 4枚だけ／口の開き別に多め／あいうえお別 |
| `--text "台詞"` / `--text-file` | vowel 方式で TTS に読ませた台詞 |
| `--vowel-order aiueo` | 元動画で伸ばして言った母音の順番 |
| `--face auto / landmark / roi` | 口・目の測り方。`--mouth x,y,w,h --eyes x,y,w,h` で範囲を手で指定 |
| `--stable-pct 40` | 頭の位置が基準に近い上位何%を候補にするか（動きの多い動画は上げる） |
| `--key-t1 22 --key-t2 42` | グリーンの抜け具合（緑が残る→上げる／髪が欠ける→下げる） |
| `--th-half 0.12 --th-open 0` | 口のしきい値（開きの0は声から自動） |
| `--fps 30 --hold 2 --lead 1` | 出力fps／同じ口を最低何コマ／口を音より何コマ先に |
| `--pos 0.72,1.0 --height 0.8` | キャラの足元中央の位置と高さ（画面比） |
| `--track scene / shake` | 景色に貼り付く／画面内の位置は保って手ブレだけ追う |
| `--color-match 0.2 --shadow 0.25` | 色味を背景に寄せる強さ／足元の影 |

## 撮るときのコツ
- 最初の1〜2秒は口を閉じて正面を向く、途中で1〜2回まばたきする
- 撮るときに台詞を声に出して読むと（音声付きで撮ると）、口の位置の自動検出と答え合わせが効く
- 緑の服・緑の小物は避ける。照明はグリーンにムラが出ないように

---

# avatar.py — 写真1枚 / 動画 / 表情画像セット → 話すキャラ → HyperFrames で仕上げ

## 入力は4通り
| 入力 | オプション | 口・目の作り方 |
|---|---|---|
| 写真1枚 | `--image me.jpg` | 顔の目印から変形で作る(口の開き×横に引く/すぼめる、ま・ば・ぱの閉じ口、まばたき、眉)。モデル不要 |
| 動画(グリーンバックでも普通の背景でも) | `--video talk.mp4` | フレームを画像化 → 口の開き・形・目を測る → 口の開き6段×形3段×目のマスごとに良いコマを選び、基準コマにそろえてポーズ集にする |
| 表情差分の画像セット | `--poses dir/` | 画像AIで「口だけ変えて」と作った差分などを同じく測ってポーズ集に |
| 外部サービスで口パク済みの動画 | `external --talking-video x.mp4` | Veed / MiniMax / LTX-2.3 などの出力を切り抜いて HyperFrames で仕上げるだけ |

アニメ顔など顔の目印が取れないときは `--mouth x,y,w,h --eyes x,y,w,h`。

## 動きの決め方(DevOps Tonight の記事の良いところを取り入れたもの)
- **口は2つの数値**:開き(閉じ〜大きく、0未満は唇を押しつける)と形(横に引く〜すぼめる)。
  台詞を読みに変換して音声の響きと照らし合わせ(MiniMax で歌詞を渡すと精度が上がるのと同じ考え方)、
  あ・い・う・え・お・ん・っ・ま/ば/ぱ行の頭を時間どおりに割り当てる → 声の大きさで開きを調整 → 1コマ先行 → バネでなめらかに移る
- **ポーズ集は近い2枚だけを混ぜる**(無いものは作らない)
- **眉**は声の高さ、**うなずき**は強く言い始めた所、**首振り・傾き**はゆっくりした揺れ、
  **息**は0.25秒以上の休みで吸って話しながら吐く(肩が上下)、**髪**は頭に少し遅れてバネでついていく、**まばたき**は2.5〜5.5秒おきで区切りの直後に寄せる
- **答え合わせ**:書き出したコマで口の開きを測り、頼んだ値との相関を `check.png` に出す(テストで 0.91〜0.98)

## 出力
- `char.webm` … 透過のキャラ(HyperFrames の素材)
- `preview.mp4` … 背景と重ねた確認用
- `plate.png` … 人物を消した背景(体が揺れても後ろが空かない)
- `drive.json` / `drive.png` … コマごとの口・眉・うなずき・息・まばたきと、単語・字幕の時間
- `hf/` … HyperFrames プロジェクト(背景 → 人物の後ろの大見出し → キャラ → 名前の帯・字幕・粒子)
- `final.mp4` … HyperFrames でレンダリングした完成品

テロップやグラフィックは `hf/index.html` を編集(または Claude に頼む)して `npx hyperframes render` で書き出し直す。

## 使い方
```bash
pip install opencv-contrib-python numpy scipy matplotlib pyopenjtalk rembg onnxruntime   # + ffmpeg, Node.js, Chrome
python avatar.py all --image me.jpg --audio voice.wav --text "こんにちは、今日は…" \
  --behind "TONIGHT" --name "名前" --role "肩書き" --out work_me
python avatar.py all --video talk.mp4 --audio tts.wav --text-file script.txt --bg studio.mp4 --out work_v
python avatar.py external --talking-video veed_out.mp4 --text-file script.txt --bg studio.jpg --out work_ext
```

## 限界(記事と同じく正直に)
- 写真1枚の変形なので、首の向きは数度まで、手は動かない、髪は1枚の布のように動く
- 写真からの口は「描いた口の中(歯・舌)」なので、アップで見ると絵っぽい。リアルさが欲しいときは、画像AIで口差分を作って `--poses` に入れるか、外部サービスの口パクを `external` で取り込む
- 切り抜きは既定で軽いモデル(u2net)。髪をきれいに抜くなら `--matte birefnet`(メモリ8GB以上推奨)
- LivePortrait・Wav2Lip は既定では使わない。使うときは下の「LivePortrait / Wav2Lip を使う」を参照(利用条件に注意)

## LivePortrait / Wav2Lip を使う(任意)

記事の作り方に近づけるための追加です。どちらも別の仮想環境で動かし、`avatar.py` からはサブプロセスで呼びます(`bridges/`)。

| 使うもの | オプション | していること |
|---|---|---|
| LivePortrait | `prepare --image me.jpg --lp` | 写真1枚から表情のコマを作る(動画は作らない)。口の開き6段 × 形(普通・横に引く・すぼめる・笑う)、まばたき、ま・ば・ぱの閉じ口。できたコマは `lp_poses/` に置き、`--poses` と同じくポーズ集にする。`--lp-full` で眉・首の向きのコマも `lp_extra/` に作る |
| Wav2Lip | `drive --mouth-driver wav2lip` | 声に合わせて Wav2Lip に口を描かせ(`wav2lip_mouth.mp4`)、**その絵は使わず**、唇のすき間と口の幅だけを測って口の開き・形にする(`wav2lip_measure.json`)。ま・ば・ぱの閉じ口と、声のない所は台詞側の値を残す |

```bash
# 写真1枚 → LivePortrait の表情コマ → Wav2Lip で測った口の動き → HyperFrames
python avatar.py all --image me.jpg --lp --audio voice.wav --text "台詞" --mouth-driver wav2lip --out work_lp
# 動画から作るポーズ集を、Wav2Lip の口の動きで動かす
python avatar.py all --video talk.mp4 --audio voice.wav --text "台詞" --mouth-driver wav2lip --out work_w2l
```

### 入れ方(Windows・CPU で動作確認)
```bash
git clone --depth 1 https://github.com/KwaiVGI/LivePortrait.git ~/tools/LivePortrait
git clone --depth 1 https://github.com/Rudrabha/Wav2Lip.git ~/tools/Wav2Lip
py -3.10 -m venv ~/.venvs/talkhead
~/.venvs/talkhead/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
~/.venvs/talkhead/Scripts/python -m pip install "numpy<2" pyyaml opencv-python scipy imageio imageio-ffmpeg tqdm rich ffmpeg-python onnx onnxruntime scikit-image tyro pykalman pillow librosa soundfile numba huggingface_hub gdown
# LivePortrait の重み(公式 Hugging Face)
cd ~/tools/LivePortrait/pretrained_weights && ~/.venvs/talkhead/Scripts/python -c "from huggingface_hub import snapshot_download; snapshot_download('KwaiVGI/LivePortrait', local_dir='.', allow_patterns=['liveportrait/*','insightface/*'])"
# Wav2Lip の顔検出と重み(公式 README のリンク。今の配布は TorchScript の Wav2Lip-SD-NOGAN.pt / -GAN.pt)
curl -L -o ~/tools/Wav2Lip/face_detection/detection/sfd/s3fd.pth https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth
cd ~/tools/Wav2Lip/checkpoints && ~/.venvs/talkhead/Scripts/python -m gdown --folder https://drive.google.com/drive/folders/153HLrqlBNxzZcHi17PEvP09kkAfzRshM
```
場所を変えたときは `--lp-dir` `--w2l-dir` `--w2l-ckpt` `--tools-python`(または環境変数 `LIVEPORTRAIT_DIR` `WAV2LIP_DIR` `TALKHEAD_PYTHON`)で指定します。
GPU が無くても動きます(2026-12-03 に Windows・CPU で確認。LivePortrait は表情コマ29枚で約3分、Wav2Lip は5秒の台詞で約30秒)。

**注意**: Wav2Lip は本物の声で試すこと(`make_test_vowel.py` の機械合成の母音にはほとんど反応しない)。Wav2Lip の口はぼやけるので、唇の目印のすき間と口のまわりの暗さを足して3コマでならして測っている。

### 利用条件(必ず確認)
- **Wav2Lip** の公開モデルは LRS2 で学習されており、**研究・個人・非商用に限る**と明記されています。販売物・依頼の仕事には使わないでください(商用は sync.so の有料版)
- **LivePortrait** のコードは MIT ですが、顔検出に使う InsightFace のモデル(buffalo_l)は非商用の条件です。商用で使う前に各モデルの条件を確認してください
- 既定(`--lp` なし、`--mouth-driver rules`)はどちらも使いません
