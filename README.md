# unig2p-go

UniG2P-NAR の推論を純 Go で実行するライブラリと CLI です。推論には gograd を使い、実行時に ONNX Runtime や Python は必要ありません。UniG2P v0.4.0（2-Stage Self-Conditioned CTC + 3-Layer Refiner + 128 Sparse MoE）の 16 言語モデルに対応し、v0.1.0 / v0.2.0 / v0.3.0 の NAR モデルもそのまま利用できます。

## モデル

`model.json` と `model.safetensors` を含むディレクトリを `--model` に指定します。モデルはリポジトリ直下で次のコマンドを実行して書き出します。

```powershell
# v0.4.0 の FP32 モデルと golden fixture（testdata/golden_v040.json）を書き出す
python tools/export_model.py --checkpoint D:\project\unig2p\runs\nar_v040\latest.pt --onnx D:\project\unig2p\out\unig2p-v0.4.0\unig2p.int8.onnx --out-dir out/model-v0.4.0 --golden-out testdata/golden_v040.json

# 約 90.5 MB の INT8 重み版（MoE エキスパートを INT8 常駐のまま推論し省メモリ化）
python tools/export_model.py --checkpoint D:\project\unig2p\runs\nar_v040\latest.pt --onnx D:\project\unig2p\out\unig2p-v0.4.0\unig2p.int8.onnx --out-dir out/model-v0.4.0-int8 --dtype int8 --skip-golden
```

ファイル形式の詳細は [docs/model-format.md](docs/model-format.md) を参照してください。重みは UniG2P のチェックポイントを変換したもので、UniG2P のコードと重みは Apache License 2.0、gograd は MIT License で提供されます。

## CLI

```powershell
go run ./cmd/unig2p-go --model out/model-v0.4.0-int8 --lang ja --fmt kana_pron "今日は図書館に行く。"
# きょーわとしょかんにいく.

go run ./cmd/unig2p-go --model out/model-v0.4.0-int8 --lang ja --fmt kana_pron --override "図書館=ほんのいえ" "今日は図書館に行く。"
# きょーわほんのいえにいく.

go run ./cmd/unig2p-go --model out/model-v0.4.0-int8 --lang ja --fmt kana_pron --dict user_dict.tsv "今日は図書館に行く。"
```

本文を省略するか `--stdin` を付けると、標準入力を 1 行ずつ処理し、1 行につき 1 結果を出力します。空行は空行として出力します。フラグは `TEXT` より前に置いてください。

| オプション | 内容 |
| :--- | :--- |
| `--model` | `model.json` と `model.safetensors` を含むディレクトリ（必須） |
| `--lang` | 出力先の言語（必須。`ja`, `en`, `zh`, `es`, `pt`, `ko`, `fr`, `de`, `nl`, `vi`, `fi`, `ro`, `sv`, `sw`, `yue`, `is`） |
| `--fmt` | 出力形式（必須。`kana`, `kana_pron`, `kana_accent`, `ipa`, `arpabet`, `pinyin`, `pinyin_pron`, `hangul_pron` *(experimental)*） |
| `--dict` | ユーザー辞書ファイル（`.json`, `.tsv`, `表記=読み` テキスト、複数指定可） |
| `--override` | `表記=読み`（複数指定可） |
| `--workers` | 行列積に使う CPU ワーカー数（正の整数。既定は `GOMAXPROCS`） |
| `--stdin` | 標準入力から読む（`TEXT` とは同時指定不可） |

## 推論時の挙動（純粋 0-Dict / 0-TN）

`Model.Predict` は Python ランタイム `unig2p_ort.py` v0.4.0 と同一の純粋 0-Dict / 0-TN 推論を行います。言語別のテキスト正規化ルールや外部辞書は含みません。

入力テキストは改行（`\r\n` / `\n`）を行単位で分離し、絵文字や制御文字を除去した上で全角英数字を折り畳みます。エンコード後のスロット数が `spec.encoder.max_len` を超える場合は、文末・句読点・空白・文字単位で境界を選んで自動分割し、`overrides` スパンを保護する仕組みです。文単位の逐次変換には `PredictStream` / `PredictStreamWithOptions` を用意しており、不正な UTF-8 バイト断片は Python の `errors="ignore"` と同様に破棄します。

## ライブラリ

```go
package main

import (
	"log"

	unig2p "github.com/yh2237/unig2p-go"
)

func main() {
	model, err := unig2p.Load("out/model-v0.4.0-int8", unig2p.WithWorkers(4))
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	overrides := []unig2p.OverrideRule{
		{Surface: "図書館", Reading: "ほんのいえ"},
	}
	text, err := model.Predict("今日は図書館に行く。", "ja", "kana_pron", overrides)
	if err != nil {
		log.Fatal(err)
	}
	log.Println(text)
}
```

## モデル形式とメモリ

v0.4.0 では 2-Stage Self-Conditioned CTC（Layer 4 / Layer 6）、3-Layer Refiner、128 Sparse MoE（88.9M params）、16 言語に対応します。

INT8 常駐 MoE 版（`out/model-v0.4.0-int8`、約 90.5 MB）は MoE エキスパート重みを FP32 展開せず `int8 + scale` のまま常駐させて推論するため、読み込み後のヒープ使用量を約 120 MiB に抑えます。FP32 版（`out/model-v0.4.0`、約 355.5 MB）は全 730 テンソルを F32 で保存します。

## 現在の制限

推論は CPU のみ対応しており、GPU 実行には未対応です。また、数値・通貨・記号などを安定して読む場合は、前段でのテキスト正規化（TN）パイプラインとの併用を推奨します。
