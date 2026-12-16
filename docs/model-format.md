# モデル形式

UniG2P-NAR モデルの変換後のディレクトリ構成、書き出しスクリプト、golden fixture の形式をまとめます。

## モデルディレクトリ

`out/model-v0.3.0/` などに次の 2 ファイルを置きます。

- `model.json`: `format` は `unig2p-go-model-v1`。`spec` と `meta` は公開 INT8 ONNX モデルの `metadata_props` にある `unig2p.spec` と `unig2p.meta` を JSON として読み込んだ値です。
- `model.safetensors`: 学習チェックポイントの EMA 重みを保存したもの。テンソル名と形状は `unig2p_train.nar_model.UniG2PNarModel` の state dict と一致し、`model.` 接頭辞は付きません。

`model.json` の `meta.nar_config` はチェックポイントの `NarConfig` と一致していなければならず、一致しない場合は書き出しを中止します。v0.3.0 では `self_cond_ctc` と `self_cond_layer` が追加され、チェックポイントとの比較対象になります。`self_cond_ctc` が false または省略された v0.1.0 / v0.2.0 モデルは従来の経路で読み込まれます。

`self_cond_ctc` が true のとき、ローダーは次の中間 CTC 用テンソルを追加で読み込みます。

- `inter_norm.weight` / `inter_norm.bias`: `[d_model]`
- `inter_upsample.weight` / `inter_upsample.bias`: `[upsample*d_refiner, d_model]`
- `inter_head.weight` / `inter_head.bias`: `[dec_vocab, d_refiner]`
- `cond_proj.weight` / `cond_proj.bias`: `[d_model, dec_vocab]`

`self_cond_layer`（0 始まり）番目のエンコーダ層の直後に、`x[:, 3:, :]` を `inter_norm` → `silu(inter_upsample)` → `inter_head` → 各フレームの softmax を `upsample` 方向に平均 → `cond_proj` で射影し、ヘッダー 3 スロットを除く本体へ残差加算します（`nar_model.py` と同一）。

## safetensors の重み表現

`unig2p-go-model-v1` は FP32 を基本としつつ、`model.safetensors` の各テンソルの dtype からコンパクト表現を自動判別します。

- **FP32**（既定）: 全テンソルが F32。`out/model-v0.3.0/model.safetensors` は 710 テンソル、350,498,224 bytes。
- **INT8**（`--dtype int8`）: 2D の線形・router 重み（`*.weight`、ただし `emb.byte_emb.weight` を除く）を対称 per-output-channel の `I8` で保存し、同じ名前の `.scale` テンソルに `F32` の行ごとのスケール（形状 `[out]`）を保存します。量子化式は `q = round(w / scale).clamp(-127, 127)`、`scale = max(|w_row|) / 127`（ゼロ行は `1e-12`）です。バイアス、LayerNorm、depthwise conv、byte embedding は F32 のままです。`out/model-v0.3.0-int8/model.safetensors` は 1,023 テンソル（そのうち 313 が `.scale`）、89,255,760 bytes。
- **F16**（`--dtype f16`）: 上記と同じ対象の 2D 重みを `F16` で保存し、それ以外は F32 のままです。
- ローダーは I8 重みを読み込み時に `float32(q) * scale[row]` で FP32 に復元します（推論計算は FP32 のまま）。`I8` テンソルに対応する `.scale` が欠落している場合、スケールの形状が `[out]` でない場合、未知のテンソルが残る場合はエラーにします。

旧 v0.1.0 の `out/model-v0.1.0/model.safetensors` は全テンソル F32、446 テンソル、195,401,152 bytes です。

## 書き出し

`tools/export_model.py` がモデルの書き出しと golden fixture の生成を行います。既定値は v0.3.0 向けです。

```powershell
python tools/export_model.py
python tools/export_model.py --dtype int8 --out-dir out/model-v0.3.0-int8 --skip-golden
```

主な引数は `--checkpoint`、`--onnx`、`--spec`、`--out-dir`、`--golden-out`、`--dtype fp32|int8|f16`、`--train-dir`、`--runtime-dir` です。`--skip-golden` を付けるとモデルだけを書き出します。出力ファイルは毎回上書きされ、再実行しても同じ結果になります。形状チェックはハードコードされた v0.1.0 用の値ではなく、`nar_config` と参照モデルの state dict から動的に行います。

## 出典

- チェックポイント: `D:\project\unig2p\runs\nar_v030\latest.pt`（SHA-256 `e56397e61ad8dcfc8cc51d35f581424c216e7113c668e9d4cf4368565d412781`、v0.3.0、32 experts、87.6M params）
- ONNX モデル: `D:\project\unig2p\out\unig2p-v0.3.0\unig2p.int8.onnx`（SHA-256 `58a732d1b23d0c9690878294bfca9df394a5562be49c8e5d3c3cc6e4310fad27`、91,092,871 bytes）
- メタデータ: 上記 ONNX の `unig2p.spec`（version 0.3.0、16 言語・9 形式）と `unig2p.meta`。
- 旧 v0.1.0 の出典と golden は `out/model-v0.1.0/` と `testdata/golden.json` に保持しています。
- ライセンス: UniG2P の重みとコードは Apache License 2.0（`D:\project\unig2p\LICENSE`）。

## golden fixture

`testdata/golden_v030.json` は v0.3.0 用、`testdata/golden.json` は v0.1.0 互換用です。形式はともに `format: "unig2p-go-golden-v1"`、`model_format: "unig2p-go-model-v1"`、`model_sha256`、`cases` を持ち、v0.3.0 fixture には `model_dtype` も入ります。

各 case は `name`、`text`、`lang`、`fmt`、`overrides`（`surface` / `reading`）と次の出力を持ちます。

- `fp32_ids`: FP32 PyTorch モデルを単一パスで実行し（`GenerateIDs` と同じ NFC のみ、チャンク・正規化なし）、logits の argmax に CTC greedy collapse を適用した `[<bos>=1] + 連続重複と blank=0 を除いたトークン列 + [<eos>=2]`。
- `fp32_text`: FP32 PyTorch 重みで Python ランタイムの `Predict` 相当（軽量正規化、長文チャンク、ARPAbet 修復、override）を通した最終テキスト。Go の `Predict` と完全一致することを検証します。
- `int8_ids`: 公開 INT8 ONNX モデルの `generate_ids`（単一パス）の結果。
- `int8_text`: 公開 INT8 ONNX モデルの `predict`（正規化・チャンク・修復込み）の結果。活性値も動的量子化するため `fp32_text` と異なる場合があります。
- `q8_ids` / `q8_text`（v0.3.0 fixture）: 上記 INT8 重み保存方式と同じ式で量子化・復元した重みを PyTorch モデルに読み込んで得た単一パス ID と `Predict` テキスト。Go の `out/model-v0.3.0-int8` の検証に使います。

v0.1.0 の `testdata/golden.json` は既存ケースを維持しつつ、`Predict` が `ko`/`ipa` のセグメント分割を行うようになった `ko_ipa` のテキストを現行ランタイム相当に更新しています。
