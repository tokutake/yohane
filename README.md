# Street Girl — VRM 1.0 アバター

![turnaround](docs/images/turnaround.png)

オーバーサイズのジャケット、キャップ、腰まであるラベンダーグレーのウェーブヘア、フード、厚底スニーカーのキャラクター。
Blender の Python スクリプトだけで生成しています（手作業のモデリングなし）。
そのため、スクリプトを実行すれば同じモデルを何度でも作り直せます。

## 仕様

| 項目 | 値 |
|---|---|
| 形式 | VRM 1.0（`character.vrm`）、glTF 2.0 バイナリ（`character_blender.glb`） |
| 身長 | 1.58 m（足元 y=0、+Z が正面、Tポーズ） |
| ポリゴン | 76,882 三角形（上限 70,000 を一時的に超過） |
| メッシュ / マテリアル | 4 / 4（Body・Face・Hair・Outfit、各1マテリアルにアトラス化） |
| テクスチャ | 2048²（衣装）、1024²（肌）、512²（顔パーツ）、512²（髪） |
| シェーダー | MToon（VRMC_materials_mtoon）、輪郭線はワールド座標指定 |
| ボーン | 96（ヒューマノイド 52 + 髪・ストラップの揺れ物） |
| 揺れ物 | 16 グループ / 60 ジョイント、コライダー 9（頭・首・胸・腰・上腕・太もも） |
| 表情 | 17 プリセット＋neutral：happy, angry, sad, relaxed, surprised, aa, ih, ou, ee, oh, blink, blinkLeft, blinkRight, lookUp/Down/Left/Right |
| 視線 | 表情方式（lookAt type = expression） |
| ファイルサイズ | VRM 約 5.1 MB |

![expressions](docs/images/expressions.png)
![poses](docs/images/poses.png)

## v2（一から作り直した版）

`v2/` は、上の版のコードを使わずに一から作り直したモデルです（`v2/character_v2.vrm`）。旧版は比較用に残しています。

![v2 turnaround](v2/images/turnaround.png)
![v2 expressions](v2/images/expressions.png)

- 体・服・靴は陰関数曲面をマーチングキューブで面にし、境界を切り抜いて作成。顔は目と口に実際の開口があり、表情で変形します。
- 5 マテリアル、107 ボーン、揺れ物 15 本、表情 17 種。`build.py` が 2 種類を書き出します（軽量化は `v2/lod.mjs`、`npm install` が必要）。

| ファイル | 三角形数 | サイズ | 技術チェック |
|---|---|---|---|
| `v2/character_v2.vrm`（高精細） | 約 16.8 万 | 10.1 MB | 14/15（三角形数の上限 7 万を超過） |
| `v2/character_v2_lite.vrm`（ゲーム用） | 約 6.95 万 | 5.9 MB | 15/15 |

```bash
pip install bpy==5.3.0 numpy scipy scikit-image pillow
```

```bash
python3 v2/build.py
```

```bash
node blender/qa_check.mjs v2/character_v2_lite.vrm
```

```bash
bash v2/measure_all.sh
```

Unity での確認は [`unity/README.md`](unity/README.md) を参照（まだ実機では未実行）。

## ファイル

| パス | 内容 |
|---|---|
| `character.vrm` | 納品用 VRM 1.0 |
| `character_blender.glb` | VRM 化する前の glTF（他ツール向け） |
| `blender/build.py` | モデル生成の入口（体・頭・髪・服・小物・リグ・アトラス化・GLB 出力） |
| `blender/vrm_export.py` | GLB → VRM 1.0 変換（ヒューマノイド、表情、揺れ物、MToon、メタ情報） |
| `blender/qa_check.mjs` | 技術仕様の自動チェック（glTF Validator ほか 15 項目） |
| `blender/shot.cjs`, `blender/vrm_viewer.html` | three-vrm で表示・ポーズ・表情を確認するためのレンダリング |
| `blender/promo.py` | 宣伝用画像の組み立て |
| `blender/measure.py`, `measure_render.py`, `compare.py`, `measure_all.sh` | 参考画像（正面図）との寸法比較。比率で差を % 表示（参考画像はリポジトリに含めない） |
| `docs/quality-checklist.md` | 商用品質チェックリストと判定結果 |
| `docs/vroid-guide.md` | VRoid Studio で作る場合の手順（比較用） |

## 作り直し方

```bash
pip install bpy==5.3.0 numpy pillow
```

```bash
npm install
```

```bash
npm run build:blender
```

```bash
node blender/qa_check.mjs character.vrm
```

参考画像との寸法比較（ビルド後に実行）:

```bash
bash blender/measure_all.sh
```

確認用の画像を出すには（Chromium と Playwright が必要）:

```bash
node blender/shot.cjs character.vrm out front q back face "face:expr=happy" "q:test=sit"
```

## 利用条件（VRM メタ、現在は仮の設定）

アバターの使用は作者のみ、商用は個人の非営利まで、再配布と改変は禁止、クレジット表記が必要です。
これは仮の設定です。販売・配布の前に、オーナーが `blender/vrm_export.py` の `meta` を決めてください。

## 未確認・オーナーに引き継ぐ項目

- Unity（UniVRM）と VRChat での読み込み・表情・揺れの確認（手順は `docs/quality-checklist.md` の A10）。
- 利用規約の決定（D3）と、参考画像のデザインの権利確認（D4）。
- 見た目（C 項目）の最終確認。判定はこちらがレンダリング画像で行ったため。
