# unig2p-go

UniG2P-NAR の推論を純 Go で実行するライブラリと CLI です。推論には gograd を使い、実行時に ONNX Runtime や Python は必要ありません。UniG2P v0.3.0 の 16 言語モデルに対応し、v0.1.0 / v0.2.0 の NAR モデルもそのまま利用できます。

## モデル

`model.json` と `model.safetensors` を含むディレクトリを `--model` に指定します。モデルはリポジトリ直下で次のコマンドを実行して書き出します。

```powershell
# v0.3.0 の FP32 モデルと golden fixture（testdata/golden_v030.json）を書き出す
python tools/export_model.py --checkpoint D:\project\unig2p\runs\nar_v030\latest.pt --onnx D:\project\unig2p\out\unig2p-v0.3.0\unig2p.int8.onnx --out-dir out/model-v0.3.0 --golden-out testdata/golden_v030.json

# 約 90 MB の INT8 重み版（2D 線形・router 重みを per-channel I8 + F32 scale で保存）
python tools/export_model.py --checkpoint D:\project\unig2p\runs\nar_v030\latest.pt --onnx D:\project\unig2p\out\unig2p-v0.3.0\unig2p.int8.onnx --out-dir out/model-v0.3.0-int8 --dtype int8 --skip-golden
```

既定の出力先は `out/model-v0.3.0/`、既定の golden fixture は `testdata/golden_v030.json` です。既存の `out/model-v0.1.0/` と `testdata/golden.json` は v0.1.0 用としてそのまま残しています。ファイル形式の詳細は [docs/model-format.md](docs/model-format.md) を参照してください。

重みは UniG2P のチェックポイントを変換したもので、UniG2P のコードと重みは Apache License 2.0、gograd は MIT License で提供されます。

## CLI

```powershell
go run ./cmd/unig2p-go --model out/model-v0.3.0 --lang ja --fmt kana_pron "今日は図書館に行く。"
# きょーわとしょかんにいく.

go run ./cmd/unig2p-go --model out/model-v0.3.0 --lang ja --fmt kana_pron --override "図書館=ほんのいえ" "今日は図書館に行く。"
# きょーわほんのいえにいく.

go run ./cmd/unig2p-go --model out/model-v0.3.0 --lang en --fmt arpabet --override "Zundamon=Z AH0 N D AE1 M AH0 N" "PyTorch and Zundamon."
# P AY1 T AO2 R KH / AH0 N D / Z AH0 N D AE1 M AH0 N .
```

本文を省略するか `--stdin` を付けると、標準入力を 1 行ずつ処理し、1 行につき 1 結果を出力します。空行は空行として出力します。

```powershell
@"
今日はいい天気ですね。
今日は図書館に行く。
"@ | go run ./cmd/unig2p-go --model out/model-v0.3.0 --lang ja --fmt kana_pron
```

- `--model`: `model.json` と `model.safetensors` を含むディレクトリ（必須）
- `--lang`: 出力先の言語（必須。v0.3.0: `ja`, `en`, `zh`, `es`, `pt`, `ko`, `fr`, `de`, `nl`, `vi`, `fi`, `ro`, `sv`, `sw`, `yue`, `is`）
- `--fmt`: 出力形式（必須。`kana`, `kana_pron`, `kana_accent`, `ipa`, `arpabet`, `pinyin`, `pinyin_pron`, `hangul_pron`, `romaji` など。利用可能な形式は `model.json` の `spec.encoder.formats` に従います）
- `--override`: `表記=読み` を複数指定できます
- `--workers`: 行列積に使う CPU ワーカー数（正の整数。既定は `GOMAXPROCS`）
- `--no-norm`: 軽量テキスト正規化を無効にします（既定で有効）
- `--stdin`: 標準入力から読む（`TEXT` とは同時に指定できません）
- `TEXT`: 他に指定しなければ標準入力から読みます。フラグは `TEXT` より前に置いてください。

利用できる言語と形式は `model.json` の `spec.encoder.langs` と `spec.encoder.formats` に従います。

## 推論時の挙動

`Model.Predict` は Python ランタイム `unig2p_ort.py` v0.2.0 / v0.3.0 と同等の後処理を行います。

- **軽量テキスト正規化**: `unig2p_norm.py` を移植。`en` / `ja` / `zh` の数字・通貨・単位・時刻・URL・メールなどを辞書なしで展開し、override の表記はそのまま保持します。無効にするには `PredictWithOptions(..., PredictOptions{Normalize: false})` または CLI の `--no-norm` を使います。
- **長文の自動チャンク**: エンコード後のスロット数が `spec.encoder.max_len` を超える場合、改行・文末・句読点・空白・文字単位の優先順位で境界を選んで分割し、`overrides` をまたいで適用します。`ko`/`ipa` は Python ランタイムと同じ `text_segments` 相当の分割を行います。
- **ARPAbet 修復**: `en` の `arpabet` などで、辞書なしの `repair_arpabet` と同じ修復を no-override 経路に適用します。
- **UTF-8 デコード**: 不正な UTF-8 バイト断片は `U+FFFD` に置換せず破棄します（Python の `errors="ignore"` と同じ）。

`GenerateIDs` は従来どおり、テキスト正規化やチャンク分割を行わずに 1 回の推論で `[<bos>] + CTC collapse 済みトークン列 + [<eos>]` を返します。

## ライブラリ

```go
package main

import (
	"log"

	unig2p "github.com/yh2237/unig2p-go"
)

func main() {
	model, err := unig2p.Load("out/model-v0.3.0", unig2p.WithWorkers(4))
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

	texts, err := model.PredictBatch([]string{"今日は図書館に行く。", "今日はいい天気ですね。"}, "ja", "kana_pron", overrides)
	if err != nil {
		log.Fatal(err)
	}
	log.Println(texts)

	ids, err := model.GenerateIDs("今日は図書館に行く。", "ja", "kana_pron", overrides)
	if err != nil {
		log.Fatal(err)
	}
	log.Println(ids)
}
```

`WithWorkers` を省略すると `GOMAXPROCS` を使います。`Model` は並行推論に対応しています。`PredictOptions` を使う場合は `PredictWithOptions` / `PredictBatchWithOptions` を利用できます。

## モデル形式とサイズ

- **v0.3.0 対応**: Self-Conditioned CTC（`self_cond_ctc` / `self_cond_layer` による Layer-4 中間 CTC + `cond_proj` フィードバック）、任意の expert 数の sparse MoE（現行 v0.3.0 は 32 experts / 87.6M params）、16 言語、9 形式に対応します。
- **FP32 モデル**: 全 710 テンソルを F32 で保存します。`out/model-v0.3.0/model.safetensors` は 350,498,224 bytes（約 350 MB）です。
- **INT8 重みモデル**: 2D の線形・router `.weight` を対称 per-channel I8 + F32 scale（`<name>.scale`）で保存し、埋め込み・LayerNorm・畳み込み・バイアスは F32 のままです。`out/model-v0.3.0-int8/model.safetensors` は 89,255,760 bytes（約 89 MB、テンソル数 1,023）です。
- **F16 重みモデル**: `--dtype f16` で 2D 線形・router `.weight` を F16 にして保存できます。埋め込み・LayerNorm・畳み込み・バイアスは F32 のままです。
- コンパクト形式（I8/F16）は `Load` 時に FP32 へ展開して推論するため、読み込み後のメモリ使用量は FP32 相当です。ファイルサイズと配布サイズが小さくなります。
- 対応する `model.json` の形式は `unig2p-go-model-v1` のままです。v0.1.0 / v0.2.0 のモデルも `self_cond_ctc` 省略時の従来経路で推論できます。

## 現在の制限

- 重みは CPU 向けです。オフロードや GPU 実行は未対応です。
- 量子化（INT8/F16）は重みの保存形式のみで、活性値の動的量子化や混合精度演算は行いません。
- 出力は書き出した FP32 PyTorch 重みと一致します。公開 INT8 ONNX モデルは活性値も動的量子化するため、一部ケースで出力が異なります（golden fixture に記録しています）。

## テスト

```powershell
go test ./...
go test -bench . -benchtime 1x
```

- `TestGoldenParity` は `out/model-v0.1.0/` と `testdata/golden.json` の v0.1.0 互換を検証します。
- `TestGoldenV030FP32Parity` は `out/model-v0.3.0/` と `testdata/golden_v030.json` で FP32 PyTorch 参照との完全一致（16 言語、正規化、長文チャンク、ARPAbet 修復、override を含む）を検証します。
- `TestGoldenV030Int8WeightParity` は `out/model-v0.3.0-int8/` と `golden_v030.json` の `q8_ids` / `q8_text`（同じ量子化・復元式の PyTorch 参照）を検証します。
- モデルファイルが存在しないテストは自動でスキップされます。
