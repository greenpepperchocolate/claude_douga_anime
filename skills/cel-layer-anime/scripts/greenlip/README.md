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
