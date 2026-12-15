# unig2p-go

UniG2P-NAR の推論を純 Go で実行するライブラリと CLI です。推論には gograd を使い、実行時に ONNX Runtime や Python は必要ありません。

## モデル

`model.json` と `model.safetensors` を含むディレクトリを `--model` に指定します。モデルはリポジトリ直下で次のコマンドを実行して書き出します。

```powershell
python tools/export_model.py
```

既定の出力先は `out/model-v0.1.0/` です。ファイル形式の詳細は [docs/model-format.md](docs/model-format.md) を参照してください。

重みは UniG2P v0.1.0 のチェックポイントを FP32 に変換したもので、UniG2P のコードと重みは Apache License 2.0、gograd は MIT License で提供されます。

## CLI

```powershell
go run ./cmd/unig2p-go --model out/model-v0.1.0 --lang ja --fmt kana_pron "今日は図書館に行く。"
# きょーわとしょかんにいく.

go run ./cmd/unig2p-go --model out/model-v0.1.0 --lang ja --fmt kana_pron --override "図書館=ほんのいえ" "今日は図書館に行く。"
# きょーわほんのいえにいく.

go run ./cmd/unig2p-go --model out/model-v0.1.0 --lang en --fmt arpabet --override "Zundamon=Z AH0 N D AE1 M AH0 N" "PyTorch and Zundamon."
# P AY1 T AO2 R KH / AH0 N D / Z AH0 N D AE1 M AH0 N .
```

本文を省略するか `--stdin` を付けると、標準入力を 1 行ずつ処理し、1 行につき 1 結果を出力します。空行は空行として出力します。

```powershell
@"
今日はいい天気ですね。
今日は図書館に行く。
"@ | go run ./cmd/unig2p-go --model out/model-v0.1.0 --lang ja --fmt kana_pron
# きょーわいいてんきですね.
# きょーわとしょかんにいく.
```

- `--model`: `model.json` と `model.safetensors` を含むディレクトリ（必須）
- `--lang`: 出力先の言語（必須。例: `ja`, `en`, `zh`, `ko`, `es`, `pt`, `fr`, `de`）
- `--fmt`: 出力形式（必須。例: `kana_pron`, `kana`, `kana_accent`, `arpabet`, `ipa`, `pinyin`, `pinyin_pron`, `romaji`, `hangul_pron`）
- `--override`: `表記=読み` を複数指定できます
- `--workers`: 行列積に使う CPU ワーカー数（正の整数。既定は `GOMAXPROCS`）
- `--stdin`: 標準入力から読む（`TEXT` とは同時に指定できません）
- `TEXT`: 他に指定しなければ標準入力から読みます。フラグは `TEXT` より前に置いてください。

利用できる言語と形式は `model.json` の `spec.encoder.langs` と `spec.encoder.formats` に従います。

## ライブラリ

```go
package main

import (
	"log"

	unig2p "github.com/yh2237/unig2p-go"
)

func main() {
	model, err := unig2p.Load("out/model-v0.1.0", unig2p.WithWorkers(4))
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

	ids, err := model.GenerateIDs("今日は図書館に行く。", "ja", "kana_pron", overrides)
	if err != nil {
		log.Fatal(err)
	}
	log.Println(ids)
}
```

`GenerateIDs` は `[<bos>] + CTC で重複と blank を除いたトークン列 + [<eos>]` の ID 列を返します。`WithWorkers` を省略すると `GOMAXPROCS` を使います。`Model` は並行推論に対応しています。

## 現在の制限

- 重みは FP32 のみで、`model.safetensors` は 195,401,152 bytes（約 195 MB）です。INT8 や事前量子化モデルの読み込みには未対応です。
- 実行は CPU 向けです。
- 対応するモデル形式は `unig2p-go-model-v1` の UniG2P-NAR（v0.1.0）のみです。
- 出力は書き出した FP32 PyTorch 重みと一致します。公開 INT8 ONNX と結果が異なるケースが 1 件あり、その差分は `testdata/golden.json` に記録しています。

## テスト

```powershell
go test ./...
```

`TestGoldenParity` は `out/model-v0.1.0/model.safetensors` がある場合に `testdata/golden.json` の `fp32_text` と `fp32_ids` を検証し、モデルがなければスキップします。
