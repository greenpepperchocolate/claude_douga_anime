---
name: cel-layer-anime
description: 動画生成AIで動きを作らず、背景・人物セル・TTS音声を層に分けて重ね、口パク付きのアニメ風／実写リポート風動画やセル撮影台ページを作る。グリーンバックの話者動画（あいうえお を伸ばして言う）と Gemini TTS の声で、口だけ差し替えたリップシンク動画と透過の人物層（ProRes 4444 / WebM）を作り、背景と合成する。「口パク」「リップシンク」「グリーンバックの動画に声を合わせて」「背景と合成して」「透過の人物」などの依頼で使う。同期版 anthropic-skills:cel-layer-anime の手元更新版。
---

# セル撮影台方式の口パク動画づくり

> **この手元版について**（2026-12-01 作成）: 同期版 `anthropic-skills:cel-layer-anime` に、実際の素材で作った時の手順・スクリプト・落とし穴を足したもの。同期版のフォルダは claude.ai の同期で上書きされるので直接書き換えない。直すのはこのフォルダ（`~/.claude/skills/cel-layer-anime/`）。
> 1〜7 は同期版の内容（一部追記）、**8 以降が実地で足した手順**。スクリプトは `scripts/` にある。

昔のセルアニメと同じ考え方で作る。絵は描き直さず、**層（レイヤー）を重ねて、どのコマにどの絵を出すか（タイムシート）をコードで決める**。
i2v（動画生成AI）と違い、あとから背景の差し替え、人物の位置・大きさ・服の色の変更が自由にできる。これが一番の利点なので、層は最後まで分けたまま持つ。

## 1. 層の構成（奥から）
| 層 | 中身 | 動かし方 |
|---|---|---|
| 空 | 雲の下を塗り足した空だけの絵 | 固定 |
| 雲 | 雲だけ切り出した透過絵 | 横に流す（端は90pxでフェードしてループ） |
| 景色 | 町並み・木・川など | 水面は1行ずつ横にずらして揺らす（水面マスク内だけ） |
| 空の文字 | タイトルなど | 景色より奥に置くと町並みの後ろに回り込む |
| 人物セル | 透過PNG。ポーズ×口×まばたき | タイムシートで差し替え |
| 色替え層 | 服などの部分マスク | 色相だけ回す（陰影は保つ） |
| 説明の文字・字幕 | | 一番手前。路面の文字は地面の遠近（ホモグラフィ）に合わせて変形 |

実写vlogの場合: 元映像のコマに画像AIで「空だけ塗って」と頼み、塗った部分を抜くと「町並みと木」だけの層ができる。これで文字を町並みの後ろに置ける。

## 2. 素材の作り方
### 2a. 画像AIで描く場合
- 背景は人のいない1枚を描き、空・雲・景色に分ける（雲の下は塗り足し）。
- 人物は人物だけのセル。**口パク・まばたき・手の動きは「その部分だけ変えて」と指示して作り、変わった部分だけを貼る**。全体を描き直すとチラつく。色がずれたら色補正で合わせる。こうすれば位置補正はほぼ要らない。
- 1ポーズにつき最低「口とじ・半開き・開き・まばたき」の4枚。リアル寄りにするなら「あ・い・う・え・お・閉じ（ん）」も用意する。
- ファイル名の規則: `ポーズ名`, `ポーズ名__m_half`, `ポーズ名__m_open`, `ポーズ名__blink`（母音なら `__v_a` 〜 `__v_o`）。

### 2b. グリーンバックの話者動画から選ぶ場合（自動選択ロジック）
撮影の台本（正面のまま、30秒ほど）:
1. 口を閉じて3秒。途中で1回まばたき
2. 「あー・いー・うー・えー・おー」を1音1秒、間を少し空けて2回
3. 普通の台詞を10秒（声も録る）

処理:
1. **クロマキー**: 画面の上端と左右端からキー色を推定（YCrCbのCr,Cbの中央値）。色差 d から `a = clip((d-22)/(42-22))` で柔らかいアルファを作る。小さい連結成分を消し、Gを max(R,B) までに制限してスピル（緑の色かぶり）を除く。
2. **コマごとに数値化**（幅640pxに縮小して解析）:
   - 頭の位置ずれ: 頭のシルエット（上側45%）の位相相関（cv2.phaseCorrelate、Hanning窓付き）。
   - 口と目: 実写ならHaar＋LBF 68点で、口の開き＝内唇の上下÷口幅、目の開き＝EAR。
     **元動画に声があれば、口の開きと声の大きさの相関で答え合わせ**し、0.3未満（アニメ顔で起きる）なら捨てる。
     その場合は ROI 方式に切り替える。「声が大きいほど暗くなる画素」を口、「口より上でときどき大きく変わる画素」を目として自動で見つける（位置ずれを打ち消して重ねたグレーで、声との画素ごとの相関と標準偏差を取る）。スコアは範囲内で暗い画素が占める割合。
   - ブレ: Laplacianの分散。
3. **候補を絞る**: 頭の位置が基準に近い上位40%で、ブレていないコマだけ。前後・左右の小さな揺れは後で補正できる。顔の向き（横向き・うつむき）は補正できないので、ポーズを変えたい場合はポーズごとに分けて選ぶ。
4. **選ぶ**:
   - 口とじは**声が出ていないコマから**選び、これを基準コマにする（「い」の横に引いた口は閉じた口と見分けにくいため）。
   - 開き・半開きは、基準と姿勢が近く、口の開きが最大・中間のコマ。
   - まばたきは**目の開き÷ふだんの値（60パーセンタイル）**が0.45未満のコマ。まばたきは全体の数%しかないので、最小〜最大で正規化すると揺れを拾ってしまう。まばたき中は輪郭が減ってシャープさが下がるので、シャープさの条件は外す。
   - 母音: 声が0.35秒以上続く区間を順に a,i,u,e,o とみなし、LPCフォルマントで順番どおりか照合する。各区間の真ん中60%から選ぶ。
5. **位置合わせ**: 選んだコマを基準コマに重ねる（ランドマークなら口とあご以外の点で相似変換、ROIなら平行移動）。**全コマを同じ枠で切り抜く**。
6. 確認用に、スコアの推移と選んだコマを並べた report.png、座標指定用の目盛り付きコマ（ref_grid.png）を出す。

## 3. タイムシート
コマごとに出す絵のファイル名を並べたもの。例: `{"fps":30, "seq":["closed.png", ...], "level":[...]}`。
複数キャラは `{"fps":24,"dur":23,"H":[絵の名前...],"N":[...],"f":[[Hの番号,Nの番号], ...]}` の形にする。台詞は `[開始,終了,文]` の配列で、字幕にもそのまま使う。

### 3a. 音量で決める口パク（3段階）
- 声の帯域（250〜3800Hz、Butterworthで帯域フィルタ）の **線形RMS** をコマごとに取る。
- `gate = max(p10*2, peak*0.04)`、`peak = p98` として、`lv = clip((amp-gate)/(peak-gate))**0.8`。dBだとほとんど「開き」に張り付く。
- 開くときはすぐ、閉じるときは `prev*0.55 + v*0.45` でゆっくり。口は音より1コマ先に動かす。
- しきい値: 半開き0.12、開きは声のあるコマの中央値（0.3〜0.75にクリップ）。ヒステリシスは±0.03。同じ絵は最低2コマ。

### 3b. 母音で決める口パク（リアル寄り）
- 台詞を `pyopenjtalk.g2p()` で音素にし、状態の並びに変換する。
  - 母音 → その口（大文字は無声化）
  - `N`・`cl`・`m/b/p/my/by/py` → 閉じ口（m/b/pは省略可）
  - `pau` → 休み（省略可）
- TTS音声から、コマごとに LPC（14次、30ms窓、プリエンファシス0.97）で F1・F2 を取る。
- 目安値 `a(850,1350) i(320,2750) u(360,1550) e(500,2350) o(500,900) N(280,1250)` と、対数フォルマントで距離を測る（重み F1 0.25 / F2 0.2）。
  **話者の倍率は全体で1つだけ推定**する（−0.35〜+0.2をグリッド探索）。平均と幅でならす方式は、台詞の母音の偏りで崩れる（実際に「あ」が「お」になった）。
- Viterbi（各状態に留まる／次へ／省略可なら1つ飛ばす）で、状態の並びを各コマに割り当てる。
  - 母音のコスト: フォルマント距離×0.8、無音なら＋2.5
  - 休み: 3×lv
  - 「っ」: 3×lv＋0.3
  - 「ん」: min(距離×0.8＋0.2, 1.6)
  - m/b/p: 1.3
- 後処理で短い音を消さない。1コマしかない口は、長い隣から1コマ借りて2コマにする。
- 声が小さい「あ・え・お」は半開きの絵で代用する。台詞が無いときは、響きだけで推定して短い揺れをまとめる。
- 実績（合成テスト）: 台詞ありで90%（±1コマ許容で95%）、台詞なしで80%。

### まばたき
2.5〜5.5秒おき。1秒以内で口が閉じている場所に、0.1秒（30fpsで3コマ）入れる。

## 4. 撮影（合成）
- 合成: アルファを使って `out = cel*a + bg*(1-a)`。
  人物はセルの足元中央を `pos` に置き、`height×画面の高さ` に拡大する（cv2.warpAffineの行列を1つにまとめる）。
- 雲: シートを `(速さ×経過秒) % W` だけずらして2枚並べ、境目の両側90pxをフェードさせる。
- 水面: 水面の行 y ごとに、`dx = A*((.3+1.7f)*sin(.72y+2.4t) + .6f*sin(.17y-1.3t))` だけ元絵の1行をずらし、水面マスクで切り抜く。
- カメラ追従（背景が動画のとき）:
  1. goodFeaturesToTrack → calcOpticalFlowPyrLK → estimateAffinePartial2D（RANSAC）でコマごとの動きを測る。
  2. 測った動きを3×3行列で掛け合わせていく。
  3. 使い方は2通り。`scene` はキャラを景色に貼り付ける。`shake` は `C - 平滑化したC` だけ使い、手ブレだけ追う。
- 色合わせ: セルのLABの平均と幅を、背景に20%ほど寄せる（明るさは半分だけ）。
- 接地影: アルファをぼかして少し下にずらし、背景を暗くする。
- 書き出し: 生のBGRをffmpegにパイプで渡す。
  `-c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p`
  音声には `-af apad -shortest` を付け、音声の後ろに0.4秒足す。

## 5. セル撮影台ページ（触れる成果物）を作る場合
1つの自己完結HTMLにする。canvas 1280×720 で毎フレーム層を描く。
- 層パネル: 層ごとに表示・非表示を切り替える。
- 「分解して見る」: 各層を `translateZ` で奥行き方向に離し、`perspective:2200px` と `rotateX(10deg) rotateY(40deg)` で斜めから見せる。各層にラベル札（名前と動かし方）を付ける。
- 人物はドラッグで移動、枠の角で拡大（足元中央を基準）。「コピーを足す」で同じセルを複数置く。
- ポーズ×口の表: 押すとそのポーズに固定。口は台詞に合わせて自動で選ばれる。
- 色替え: 上着のマスク内の画素をHSVにし、色相をずらして重ねる（彩度と明度は少し上げる）。
- 下に露出のタイムライン: キャラごとに色を分け、絵が変わるコマに目盛りを打つ。再生・シーク・字幕を付ける。
- 声と環境音（川・海）は Audio で鳴らし、背景に合わせてクロスフェードする。
- 起動時に「分解→重なる」導入アニメ（reduced-motion のときは省略）。

## 6. 落とし穴チェック
- アニメ顔に実写用ランドマークを使うと、口の開閉が逆になる → 声との相関で必ず確かめる。
- 「い」の口は閉じ口に見える → 閉じ口は無音のコマから選ぶ。
- 頭が大きく動いたコマを口パクに使うとガタつく → 姿勢が近いコマだけ使い、全コマを同じ枠で切る。
- 音量を dB で正規化すると口が開きっぱなしになる → 線形RMS＋ゲート。
- 短い音（散歩の「あ」「ん」など）を「最低2コマ」の処理で消さない。
- 選んだ数枚の絵を切り替える方式では、元動画の体の動きは出ない。動きを残すなら、ポーズ別に選ぶか、元動画を全コマ使って口元だけ差し替える（8 の `lipsync_mouth.py`）。
- **口元だけ差し替える時、土台の動画が話していると、あごが元の動画の動きで勝手に動く**（9 を参照）。土台には黙っている動画を使う。

## 7. 検証のしかた
実素材が無いときは、合成のテスト素材を作って試す。
- 図形で描いた顔が、母音・まばたき・揺れ・大きく身を乗り出す区間を含めて話すグリーンバック動画。
- フォルマント合成の声（パルス列＋F1/F2/F3の共振）。
- パンする背景動画。

正解ラベルと比べて一致率を出す。出力は ffmpeg でコマを抜き出し、tile で並べて目視確認する。

## 8. グリーンバックの話者動画で作る手順（スクリプト付き）
`scripts/` を案件フォルダにコピーして使う。フォルダは `動画素材/`（話者動画）`背景素材/` `音声素材/` `層/` `完成/`。
**Python は専用環境 `~/.venvs/lipsync` で動かす**（mediapipe 0.10.21 + opencv-contrib-python 4.11 + scipy + matplotlib + pyopenjtalk-plus）。システムの Python では mediapipe が protobuf の版違いで落ち、cv2.face も無い。

| 段階 | コマンド | 出るもの |
|---|---|---|
| 声 | `python tts_gemini.py --text "台詞" --voice Leda --name 名前` | `音声素材/名前.wav`（上書きしない。連番を付ける） |
| 2b 解析 | `python greenlip/greenlip.py analyze --mode vowel --video 動画素材/話者.mp4 --work work` | `work/cels/*.png`（透過セル）`cels.json` `report.png` |
| 3b 口の並び | `python greenlip/greenlip.py sync --audio 声.wav --text "台詞" --fps 元動画のfps --work work` | `work/timesheet.json` |
| 人物層 | `python lipsync_mouth.py --video 動画素材/話者.mp4 --timesheet work/timesheet.json --out 層/人物.mov` | 透過の `人物.mov`（ProRes 4444）`人物.webm`（VP9）`人物.json` |
| 4 撮影 | `python composite.py --person 層/人物.mov --audio 声.wav --bg 背景素材/背景.png --size 480x864 --bg-x 0.8 --out 完成/縦.mp4` | 完成の mp4（横長は `--size 1280x720 --pos 0.36,1.0`） |
| セル方式で比べる | `python greenlip/greenlip.py render --audio 声.wav --bg 背景.png --size 480x864 --work work --out 完成/cel.mp4` | 体が動かない、絵の切り替えだけの版 |
| 7 検証 | `python greenlip/make_test_vowel.py`（先に `greenlip/test/` を作る）→ `analyze`/`sync --lead 0` → `python greenlip/score_vowel.py --work test_work --lead 0` | 正解との一致率 |

- 顔のモデル: `greenlip/models/` に `lbfmodel.yaml` `haar_face.xml`（「必要なもの」）と、MediaPipe の `face_landmarker.task`（storage.googleapis.com の mediapipe-models/face_landmarker/float16/1/）。
- `lipsync_mouth.py` の口の選び方（スキルの決まりどおり）: あ〜お は `cels.json` のコマ（声が伸びた区間の真ん中60%、声の響きで照合済み）。閉じは**声が出ていないコマのうち唇の間が一番狭いコマ**。候補（同じ口の別のコマ）も、母音は同じ母音区間の真ん中60%、閉じは無音のコマに限る。MediaPipe は位置合わせと形の比較だけに使う。
- 差し替えるのは唇の外周の内側とその少し外だけ（あご・髪は元のまま）。元動画のコマは「あごの開きが出したい口に近い」コマを動的計画法で選び直す（1コマずつ進む／止まる／2コマ進む／折り返す）。
- 人物層は縁を 2px 削り（`--choke 2`）、G を max(R,B) までに抑える。合成はアルファを掛けてから変形する（縁に緑・黒がにじまない）。人物層の左右の切れ目が画面の内側に来る時だけ、端を 14px ぼかす。
- 透過の動画: ProRes 4444（`-c:v prores_ks -profile:v 4444 -pix_fmt yuva444p10le`）は編集ソフト用、VP9（`-c:v libvpx-vp9 -pix_fmt yuva420p -auto-alt-ref 0`）は Web 用。**普通の MP4（H.264）は透過を持てない**。VP9 の透明度は読む時も `-c:v libvpx-vp9` を付けないと消える（ffprobe の pix_fmt は yuv420p と出るが `alpha_mode=1` なら入っている）。
- 書き出しは上書きしない。作り直しは `_v2` など別名で出す。

## 9. 実地でわかったこと（2026-12-01、MiniMax H3 製のグリーンバック話者動画 480x864 24fps）
- **確認の数字**: テスト素材の一致率は 台詞あり 90.5%（±1コマ 95.2%）/ 台詞なし 80.3%（同期版の実績どおり）。本番では母音区間の照合 10/10、出力の口の開き あ0.36 い0.17 う0.03 え0.28 お0.25 閉じ0.01、口の開きと声の相関 0.60。
- **AI 生成の半写実の顔では、LBF 68点の口の開きと声の相関が 0.04** で不採用になり ROI 方式へ。MediaPipe も 0.19 と低い。原因は「い・う」は声があっても口が小さいこと（ずらしても上がらない）。相関だけで捨てず、母音区間ごとの口の開きの中央値（あ0.34 い0.13 う0.03 え0.28 お0.32）で形が正しいかを確かめる。
- **スキルの「閉じ」の選び方（声が無いコマで ROI の暗さが最小）では、口が開き始めたコマを拾った**（AI 動画は声より先に口が開く）。無音のコマの中で、唇の間が実際に一番狭いコマを選ぶ。
- **閉じた口を、あごが下がったコマに貼ると、口の下がふくらんで見える**。あご・頬まで貼ると、髪との境目ににじみや二重線が出る。→ 唇まわりだけ貼り、元動画のコマをあごの開きで選び直す（ずれ 0.066→0.026）。それでも、口を閉じた104コマ中11コマであごが下がり、あごの上下幅は閉じた口でも約15%、頭も46px 上下する。
- **一番の対策は、土台を「黙っている動画」にすること**（10、`--base`）。
- Windows の注意: OpenCV は日本語を含むパスのモデルを読めない（英数字の一時フォルダへ写して読む）。画像は `cv2.imdecode(np.fromfile(...))` で読む。JSON は必ず `encoding="utf-8"` で読み書きする（既定は cp932）。
- 背景と出力の縦横比が違う時は、引き伸ばさず拡大して切る（`cover`）。縦の胸から上の素材を横長に置くと、肩と手が途中で切れて見える。横長が必要なら横長の素材を用意する。
- Gemini TTS は `gemini-3.8-flash-tts`、若い声は `Leda`。10代の声は指示文で「15歳の女子高校生、高めで軽く…作りすぎたアニメ声にはしない」と書く（文字起こしでの判定は「10代後半〜20代前半」まで）。声の複製（voice replication）は成人本人の録音が必要で、AI の音声は使えない。

## 10. 黙っている土台動画で唇とあごを貼る（2026-12-03 実装）
- 同じキャラ・同じ構図・服・照明・グリーンバックで、**口を閉じたまま、頭はほぼ動かさず、まばたきと小さな体の揺れだけ**の動画を別に生成する（MiniMax H3 の I2VA。最初のコマは あいうえお の動画の口を閉じたコマ、同じ 480x864・24fps）。
- `python lipsync_mouth.py --video あいうえお.mp4 --base 黙っている.mp4 --out 層/人物.mov`
  - 土台の体・頭・まばたきはそのまま流す（コマは往復して台詞の長さに合わせる。あごで選び直す動的計画法は使わない）。
  - 口の素材から**唇とあご**（鼻の下〜頬の下〜あごの線）を貼る。位置・大きさ・傾きは目と鼻の点（STABLE）で合わせ、貼る範囲は土台のあごと貼るあごの両方を覆う凸包。色の差は境目の肌（髪・緑を除く）の中央値でならす。
  - 閉じの口は土台の口をそのまま使う（`--closed-from mouth` で素材の閉じ口を貼る）。口の素材のコマは、土台の顔の向きに一番近い候補を区間ごとに選ぶ。
  - 土台と口の素材の fps は同じにする（違うと止まる）。大きさが違っても顔の点で合わせる。
- 確かめた数字（仮の土台＝口を閉じたコマを少し揺らした動画、台詞 10.2 秒）: 閉じた口でのあごの上下幅 9.6% → **2.5%**、あごの開きと口の形の相関 0.68 → **0.95**、唇の開きと口の形の相関 0.93 → 0.94。口の形ごとの顔の並びで、境目のにじみ・二重線なし。**本物の黙っている動画ではまだ試していない**（届いたら同じ測り方で確かめる）。
- H3 のプロンプト（I2VA、10 秒。服や髪はキャラに合わせて書き換える）:

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description: [Shot 1] Semi-realistic 3D-rendered portrait, a static medium close-up frames a teenage Japanese high-school girl from the chest up, centered and facing the camera directly, against a flat, evenly lit chroma-key green background, exactly as in <Picture 1>. She has long straight black hair falling past her shoulders and wears a white-collared school shirt with a red striped bow tie; her identity, hairstyle, clothing, framing and lighting stay identical to <Picture 1> throughout. For the entire 10 seconds she stays silent: her lips remain completely closed and relaxed, her jaw stays still, and she does not speak, smile, or move her mouth at any moment. At about 00:02.500 she blinks once naturally, and she blinks once more at about 00:07.000; otherwise her eyes stay open, looking straight into the lens. Her shoulders and chest rise and fall very gently with slow, calm breathing, while her head stays almost perfectly still, facing forward, with no nodding, tilting, or turning. Her hair hangs still and no strands cross her face or mouth. The lighting stays even and unchanged, and the green background remains uniform with no shadows or color shifts. The camera holds a static shot for the whole duration.

overall_soundscape: Near silence for the whole video: only a very faint, steady room tone. No voice, no humming, no audible breathing, no rustling of clothes.

non_diegetic_music: None.
```

## 11. avatar.py — 写真1枚 / 動画 / 表情差分 → 話すキャラ → HyperFrames（2026-12-03 追加）
- `scripts/greenlip/avatar.py`。使い方・出力は `scripts/greenlip/README.md` の後半。`greenlip.py` の音声処理・母音の割り当て・クロマキー・顔の目印を流用する（同じフォルダに置く）。
- 口は「開き」と「形（横に引く〜すぼめる）」の2つの数値。ポーズ集は近い2枚だけを混ぜる。眉＝声の高さ、うなずき＝強く言い始め、息＝0.25秒以上の休み、髪＝頭に遅れるバネ。答え合わせは書き出したコマで口の開きを測る（`check.png`）。
- **LivePortrait（任意）**: `prepare --image x --lp` で写真1枚から表情コマ（口の開き6段×普通・横に引く・すぼめる・笑う、まばたき、ま・ば・ぱの閉じ口）を作り、ポーズ集にする。`bridges/lp_poses.py` を別の仮想環境 `~/.venvs/talkhead` で動かす。
- **Wav2Lip（任意）**: `drive --mouth-driver wav2lip` で Wav2Lip に口を描かせ、絵は使わず唇のすき間と口の幅だけを測る。`bridges/w2l_mouth.py`。
- 実地でわかったこと（Windows・GPU なし、2026-12-03）:
  - LivePortrait は CPU で float16 の autocast を使うと止まったように遅い → `flag_use_half_precision=False`（ブリッジで設定済み）。切ると1枚数秒、29枚で約3分。
  - LivePortrait の `init_retargeting_image` は画像の配列を受け付けない（`!= None` で落ちる）。英数字だけの一時フォルダに書いてパスで渡す。
  - `hf download` の `--exclude a b` は後ろの指定をファイル名として扱い、除外したいものだけを落とす。重みは `snapshot_download(allow_patterns=["liveportrait/*","insightface/*"])` で取る。
  - 公式 Google Drive の Wav2Lip の重みは今は TorchScript（`Wav2Lip-SD-NOGAN.pt` / `-GAN.pt`）。`torch.jit.load` で読む。
  - **機械で合成した母音（`test/v_tts.wav`）では Wav2Lip の口はほとんど動かない**。テストは本物の TTS の声で行う。
  - Wav2Lip の口は 96px でぼやけるので、暗い行を数える測り方（`dark_height`）では開きが 0 になる。唇の目印のすき間＋暗さの深さを足して3コマでならすと、声との相関 0.29 → 0.54。
  - グリーンバックの MiniMax H3 動画（口を閉じたコマが無く、歯が見える顔）での結果: 動画のポーズ集＋Wav2Lip 相関 0.81、LivePortrait の表情コマ＋Wav2Lip 相関 0.93（書き出したコマでの答え合わせ）。HyperFrames の書き出しまで Windows で通る。
  - 9:16 で字幕が2行になると、名前の帯と重なる（`hf/index.html` で位置を直す）。
  - 普通の背景の写真は人物の切り抜きに rembg を使う。`pip install rembg` のままだと opencv-python-headless が入り、cv2.face 入りの opencv-contrib-python とぶつかる → `pip install --no-deps rembg` のあと `pooch jsonschema tqdm pymatting scikit-image onnxruntime` だけ入れる（2026-12-03、~/.venvs/lipsync で mediapipe・protobuf 4.25 のまま動作）。
  - `--out` などのパスは avatar.py が絶対パスに直す（つなぎのスクリプトは別のフォルダで動くため、相対パスだと lp_source.png が見つからず落ちていた）。
  - 写真1枚（実写調・普通の背景）＋ `--lp` ＋ `--mouth-driver wav2lip` で 9.7 秒の台詞: 相関 0.95、CPU で約6分。LivePortrait のポーズ集は 29 枚中 10 枚（口の開き×形のマスごとに1枚）。**LivePortrait のコマを全部使って3枚を混ぜる改造は、コマどうしの位置ずれで唇が二重ににじみ、相関 0.28 に落ちたので不採用**（混ぜる前に唇の点で合わせる必要がある）。
- 利用条件: Wav2Lip の公開モデルは研究・個人・非商用限定。LivePortrait が使う InsightFace のモデルも非商用。販売物・依頼の仕事では既定（`--lp` なし・`--mouth-driver rules`）を使う。

## 必要なもの
Python: opencv-contrib-python, numpy, scipy, matplotlib, pyopenjtalk（母音方式。Windows では pyopenjtalk-plus）、mediapipe 0.10.21（口の差し替え）、google-genai + python-dotenv（TTS。キーは `~/.env` の GEMINI_API_KEY）、ffmpeg（prores_ks・libvpx-vp9 付き）。
LBFモデル（`lbfmodel.yaml`、GitHub kurnianggoro/GSOC2017）と Haar（`haarcascade_frontalface_default.xml`）は実写の顔用。無くても ROI 方式で動く。