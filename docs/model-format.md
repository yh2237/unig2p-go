# モデル形式

UniG2P-NAR モデルの変換後のディレクトリ構成、書き出しスクリプト、golden fixture の形式をまとめます。

## モデルディレクトリ

`out/model-v0.4.0/` などに次の 2 ファイルを置きます。

- `model.json`: `format` は `unig2p-go-model-v1`。`spec` と `meta` は公開 INT8 ONNX モデルの `metadata_props` にある `unig2p.spec` と `unig2p.meta` を JSON として読み込んだ値です。
- `model.safetensors`: 学習チェックポイントの EMA 重みを保存したもの。テンソル名と形状は `unig2p_train.nar_model.UniG2PNarModel` の state dict と一致し、`model.` 接頭辞は付きません。

`model.json` の `meta.nar_config` はチェックポイントの `NarConfig` と一致していなければならず、一致しない場合は書き出しを中止します。v0.3.0 では `self_cond_ctc` と `self_cond_layer` が追加され、v0.4.0 では 2 段目の `self_cond_layer2` が追加されました。`self_cond_ctc` が false または省略された v0.1.0 / v0.2.0 モデルは従来の経路で読み込まれます。

`self_cond_ctc` が true のとき、ローダーは次の中間 CTC 用テンソルを追加で読み込みます。

- `inter_norm.weight` / `inter_norm.bias`: `[d_model]`
- `inter_upsample.weight` / `inter_upsample.bias`: `[upsample*d_refiner, d_model]`
- `inter_head.weight` / `inter_head.bias`: `[dec_vocab, d_refiner]`
- `cond_proj.weight` / `cond_proj.bias`: `[d_model, dec_vocab]`

`self_cond_layer2` が 0 以上のときは同じ形状の `inter_norm_2.*`、`inter_upsample_2.*`、`inter_head_2.*`、`cond_proj_2.*` も読み込みます。v0.4.0 では `self_cond_layer=3`（4 層目）と `self_cond_layer2=5`（6 層目）の 2 か所で適用されます。

`self_cond_layer`（0 始まり）番目のエンコーダ層の直後に、`x[:, 3:, :]` を `inter_norm` → `silu(inter_upsample)` → `inter_head` → 各フレームの softmax を `upsample` 方向に平均 → `cond_proj` で射影し、ヘッダー 3 スロットを除く本体へ残差加算します（`nar_model.py` と同一）。`self_cond_layer2` でも同じ処理を `_2` テンソルで行います。

## safetensors の重み表現

`unig2p-go-model-v1` は FP32 を基本としつつ、`model.safetensors` の各テンソルの dtype からコンパクト表現を自動判別します。

- **FP32**（既定）: 全テンソルが F32。`out/model-v0.4.0/model.safetensors` は 730 テンソル、355,507,936 bytes（約 355.5 MB）。
- **INT8**（`--dtype int8`）: 2D の線形・router 重み（`*.weight`、ただし `emb.byte_emb.weight` を除く）を対称 per-output-channel の `I8` で保存し、同じ名前の `.scale` テンソルに `F32` の行ごとのスケール（形状 `[out]`）を保存します。量子化式は `q = round(w / scale).clamp(-127, 127)`、`scale = max(|w_row|) / 127`（ゼロ行は `1e-12`）です。バイアス、LayerNorm、depthwise conv、byte embedding は F32 のままです。`out/model-v0.4.0-int8/model.safetensors` は 1,049 テンソル（そのうち 319 が I8、319 が `.scale`）、90,544,216 bytes（約 90.5 MB）。
- **F16**（`--dtype f16`）: 上記と同じ対象の 2D 重みを `F16` で保存し、それ以外は F32 のままです。
- ローダーは通常の I8 重みを読み込み時に `float32(q) * scale[row]` で FP32 に復元します。MoE のエキスパート重み（`e_fc1` / `e_fc2`）だけは `q` と `scale` を保持したまま推論し、FP32 へは展開しません。`I8` テンソルに対応する `.scale` が欠落している場合、スケールの形状が `[out]` でない場合、未知のテンソルが残る場合はエラーにします。

旧形式の `out/model-v0.3.0/model.safetensors` は 710 テンソル、350,498,224 bytes、`out/model-v0.3.0-int8/model.safetensors` は 1,023 テンソル（そのうち 313 が `.scale`）、89,255,760 bytes です。`out/model-v0.1.0/model.safetensors` は全テンソル F32、446 テンソル、195,401,152 bytes です。

## 書き出し

`tools/export_model.py` がモデルの書き出しと golden fixture の生成を行います。引数の既定値は v0.3.0 向けなので、v0.4.0 を書き出すときは次のように指定します。

```powershell
python tools/export_model.py --checkpoint D:\project\unig2p\runs\nar_v040\latest.pt --onnx D:\project\unig2p\out\unig2p-v0.4.0\unig2p.int8.onnx --out-dir out/model-v0.4.0 --golden-out testdata/golden_v040.json
python tools/export_model.py --checkpoint D:\project\unig2p\runs\nar_v040\latest.pt --onnx D:\project\unig2p\out\unig2p-v0.4.0\unig2p.int8.onnx --out-dir out/model-v0.4.0-int8 --dtype int8 --skip-golden
```

主な引数は `--checkpoint`、`--onnx`、`--spec`、`--out-dir`、`--golden-out`、`--dtype fp32|int8|f16`、`--train-dir`、`--runtime-dir` です。`--skip-golden` を付けるとモデルだけを書き出します。出力ファイルは毎回上書きされ、再実行しても同じ結果になります。形状チェックはハードコードされた v0.1.0 用の値ではなく、`nar_config` と参照モデルの state dict から動的に行います。

## 出典

- チェックポイント: `D:\project\unig2p\runs\nar_v040\latest.pt`（SHA-256 `2386768905f1a5d2cbaad38775fc057444f03b6783e655889ca37eafc21e33e7`、v0.4.0、128 experts、88.9M params）
- ONNX モデル: `D:\project\unig2p\out\unig2p-v0.4.0\unig2p.int8.onnx`（SHA-256 `cc2679f42ec8416863afe2b87ecb1e8636bab140f94da5740764ab6c422f7726`、92,429,481 bytes）
- メタデータ: 上記 ONNX の `unig2p.spec`（16 言語・9 形式）と `unig2p.meta`。
- 旧 v0.3.0 のモデルは `out/model-v0.3.0/` と `out/model-v0.3.0-int8/`、golden は `testdata/golden_v030.json` に、v0.1.0 のモデルと golden は `out/model-v0.1.0/` と `testdata/golden.json` に保持しています。
- ライセンス: UniG2P の重みとコードは Apache License 2.0（`D:\project\unig2p\LICENSE`）。

## golden fixture

`testdata/golden_v040.json` は v0.4.0 用、`testdata/golden_v030.json` は v0.3.0 用、`testdata/golden.json` は v0.1.0 互換用です。形式はともに `format: "unig2p-go-golden-v1"`、`model_format: "unig2p-go-model-v1"`、`model_sha256`、`cases` を持ち、v0.3.0 と v0.4.0 の fixture には `model_dtype` も入ります。v0.4.0 の fixture は 45 ケースを含み、`TestGoldenV040FP32Parity` と `TestGoldenV040Int8ResidentParity` で使用します。

各 case は `name`、`text`、`lang`、`fmt`、`overrides`（`surface` / `reading`）と次の出力を持ちます。

- `fp32_ids`: FP32 PyTorch モデルを単一パスで実行し（`GenerateIDs` と同じ NFC のみ、チャンク・正規化なし）、logits の argmax に CTC greedy collapse を適用した `[<bos>=1] + 連続重複と blank=0 を除いたトークン列 + [<eos>=2]`。
- `fp32_text`: FP32 PyTorch 重みで現在の Python ランタイムの `Predict` 相当（0-TN、長文チャンク、ARPAbet 修復、override）を通した最終テキスト。Go の `Predict` と完全一致することを検証します。
- `int8_ids`: 公開 INT8 ONNX モデルの `generate_ids`（単一パス）の結果。
- `int8_text`: 公開 INT8 ONNX モデルの `predict`（チャンク・修復込み）の結果。活性値も動的量子化するため `fp32_text` と異なる場合があります。
- `q8_ids` / `q8_text`（v0.3.0 / v0.4.0 fixture）: 上記 INT8 重み保存方式と同じ式で量子化・復元した重みを PyTorch モデルに読み込んで得た単一パス ID と `Predict` テキスト。Go の `out/model-v0.3.0-int8` と `out/model-v0.4.0-int8` の検証に使います。

v0.1.0 の `testdata/golden.json` は既存ケースを維持しつつ、現行ランタイムの出力に合わせて `ko`/`ipa` ケースのテキストを更新しています。
