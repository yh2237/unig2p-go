# モデル形式

UniG2P-NAR モデルの変換後のディレクトリ構成、書き出しスクリプト、golden fixture の形式をまとめます。

## モデルディレクトリ

`out/model-v0.1.0/` に次の 2 ファイルを置きます。

- `model.json`: `format` は `unig2p-go-model-v1`。`spec` と `meta` は公開 INT8 ONNX モデルの `metadata_props` にある `unig2p.spec` と `unig2p.meta` を JSON として読み込んだ値です。
- `model.safetensors`: 学習チェックポイントの EMA 重みを float32 で保存したもの。テンソル数は 446 で、キーと形状は `unig2p_train.nar_model.UniG2PNarModel` の state dict と一致します。`model.` 接頭辞は付きません。

`model.json` の `meta.nar_config` はチェックポイントの `NarConfig` と一致していなければならず、一致しない場合は書き出しを中止します。

## 書き出し

`tools/export_model.py` がモデルの書き出しと `testdata/golden.json` の生成を行います。引数を省略すると、このマシンの UniG2P プロジェクトのパスを使います。

```powershell
python tools/export_model.py
```

主な引数は `--checkpoint`、`--onnx`、`--spec`、`--out-dir`、`--golden-out`、`--train-dir`、`--runtime-dir` です。`--skip-golden` を付けるとモデルだけを書き出します。出力ファイルは毎回上書きされ、再実行しても同じ結果になります。

## 出典

- チェックポイント: `D:\project\unig2p\runs\nar_v2_prod\latest.pt`（step 215000、EMA 重みを使用）
- ONNX モデル: `D:\project\unig2p\out\unig2p-v0.1.0\unig2p.int8.onnx`（SHA-256 `88b91e77eafc5583b5e098d3cbefa691a32b6bdcb69cf0aec43709770990ccc0`）
- メタデータ: 上記 ONNX の `unig2p.spec`（version 0.1.1）と `unig2p.meta`。`spec/spec.json` は version 0.2.0 で ONNX のメタデータと異なるため、`model.json` には使いません。
- ライセンス: UniG2P の重みとコードは Apache License 2.0（`D:\project\unig2p\LICENSE`）。

## golden fixture

`testdata/golden.json` は次の構造です。

- `format`: `unig2p-go-golden-v1`
- `model_format`: `unig2p-go-model-v1`
- `model_sha256`: 書き出した `model.safetensors` の SHA-256
- `cases`: 入力と出力の組の配列

各 case は `name`、`text`、`lang`、`fmt`、`overrides`、`fp32_ids`、`fp32_text`、`int8_ids`、`int8_text` を持ちます。`overrides` の要素は `surface` と `reading` です。

`fp32_ids` は FP32 PyTorch モデルの logits の argmax に CTC greedy collapse を適用した結果で、`int8_ids` は公開 INT8 ONNX モデルの `generate_ids` の結果です。どちらも `[<bos>=1] + 連続重複と blank=0 を除いたトークン列 + [<eos>=2]` の形です。`fp32_text` と `int8_text` はそれぞれの ID 列を `_decode_ids` で文字列にしたものです。量子化の差により FP32 と INT8 で結果が異なる場合は、両方をそのまま記録します。
