package unig2p_test

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	unig2p "github.com/yh2237/unig2p-go"
)

func syntheticConfig() unig2p.ModelConfig {
	encSpecial := map[string]int{
		"<pad>":       0,
		"<bos>":       1,
		"<eos>":       2,
		"<unk>":       3,
		"<ovr_start>": 4,
		"<ovr_sep>":   5,
		"<ovr_end>":   6,
	}
	decSpecial := map[string]int{
		"<pad>": 0,
		"<bos>": 1,
		"<eos>": 2,
		"<unk>": 3,
	}
	idToToken := make([]string, 10)
	copy(idToToken, []string{"<pad>", "<bos>", "<eos>", "<unk>", "A", "B", "あ", "é"})
	for i := 8; i < len(idToToken); i++ {
		idToToken[i] = fmt.Sprintf("<t%d>", i)
	}
	return unig2p.ModelConfig{
		Format: unig2p.ModelFormatV1,
		Spec: unig2p.Spec{
			Version:       "test",
			Normalization: "NFC",
			Encoder: unig2p.EncoderSpec{
				VocabSize:    288,
				ByteOffset:   32,
				BytesPerChar: 4,
				MaxLen:       16,
				Special:      encSpecial,
				Langs:        map[string]int{"ja": 16, "en": 17},
				Formats:      map[string]int{"kana": 24, "ipa": 27},
				PadID:        0,
				BOSID:        1,
				EOSID:        2,
				OvrStartID:   4,
				OvrSepID:     5,
				OvrEndID:     6,
			},
			Decoder: unig2p.DecoderSpec{
				VocabSize:          512,
				ByteFallbackOffset: 256,
				MaxLen:             64,
				Special:            decSpecial,
				IDToToken:          idToToken,
				PadID:              0,
				BOSID:              1,
				EOSID:              2,
				UNKID:              3,
			},
		},
		Meta: unig2p.ModelMeta{Arch: "nar_ctc"},
	}
}

func charSlot(cfg unig2p.ModelConfig, ch string) [4]int {
	enc := cfg.Spec.Encoder
	raw := []byte(ch)
	if len(raw) > enc.BytesPerChar {
		panic("char exceeds bytes_per_char")
	}
	var row [4]int
	for i, b := range raw {
		row[i] = enc.ByteOffset + int(b)
	}
	for i := len(raw); i < enc.BytesPerChar; i++ {
		row[i] = enc.PadID
	}
	return row
}

func equalSlots(a, b [][4]int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestEncodeInputBasicAndNormalization(t *testing.T) {
	cfg := syntheticConfig()
	slots, err := cfg.EncodeInput("e\u0301", "ja", "kana", nil)
	if err != nil {
		t.Fatalf("EncodeInput: %v", err)
	}
	want := [][4]int{
		{1, 0, 0, 0},
		{16, 0, 0, 0},
		{24, 0, 0, 0},
		charSlot(cfg, "é"),
		{2, 0, 0, 0},
	}
	if !equalSlots(slots, want) {
		t.Fatalf("slots = %v, want %v", slots, want)
	}

	slots, err = cfg.EncodeInput("あa", "en", "ipa", nil)
	if err != nil {
		t.Fatalf("EncodeInput: %v", err)
	}
	want = [][4]int{
		{1, 0, 0, 0},
		{17, 0, 0, 0},
		{27, 0, 0, 0},
		charSlot(cfg, "あ"),
		charSlot(cfg, "a"),
		{2, 0, 0, 0},
	}
	if !equalSlots(slots, want) {
		t.Fatalf("slots = %v, want %v", slots, want)
	}
}

func TestEncodeInputUnknownLangAndFormat(t *testing.T) {
	cfg := syntheticConfig()
	if _, err := cfg.EncodeInput("a", "xx", "kana", nil); err == nil {
		t.Fatal("expected error for unknown lang")
	}
	if _, err := cfg.EncodeInput("a", "ja", "xx", nil); err == nil {
		t.Fatal("expected error for unknown format")
	}
}

func TestEncodeInputOverrides(t *testing.T) {
	cfg := syntheticConfig()
	overrides := []unig2p.OverrideRule{
		{Surface: "a", Reading: "x"},
		{Surface: "ab", Reading: "y"},
		{Surface: "", Reading: "ignored"},
		{Surface: "e\u0301", Reading: "z"},
	}
	slots, err := cfg.EncodeInput("ab e\u0301", "ja", "kana", overrides)
	if err != nil {
		t.Fatalf("EncodeInput: %v", err)
	}
	want := [][4]int{
		{1, 0, 0, 0},
		{16, 0, 0, 0},
		{24, 0, 0, 0},
		{4, 0, 0, 0},
		charSlot(cfg, "a"),
		charSlot(cfg, "b"),
		{5, 0, 0, 0},
		charSlot(cfg, "y"),
		{6, 0, 0, 0},
		charSlot(cfg, " "),
		{4, 0, 0, 0},
		charSlot(cfg, "é"),
		{5, 0, 0, 0},
		charSlot(cfg, "z"),
		{6, 0, 0, 0},
		{2, 0, 0, 0},
	}
	if !equalSlots(slots, want) {
		t.Fatalf("slots = %v, want %v", slots, want)
	}
}

func TestEncodeInputOverrideTieStable(t *testing.T) {
	cfg := syntheticConfig()
	overrides := []unig2p.OverrideRule{
		{Surface: "ab", Reading: "x"},
		{Surface: "ab", Reading: "y"},
	}
	slots, err := cfg.EncodeInput("ab", "ja", "kana", overrides)
	if err != nil {
		t.Fatalf("EncodeInput: %v", err)
	}
	want := [][4]int{
		{1, 0, 0, 0},
		{16, 0, 0, 0},
		{24, 0, 0, 0},
		{4, 0, 0, 0},
		charSlot(cfg, "a"),
		charSlot(cfg, "b"),
		{5, 0, 0, 0},
		charSlot(cfg, "x"),
		{6, 0, 0, 0},
		{2, 0, 0, 0},
	}
	if !equalSlots(slots, want) {
		t.Fatalf("slots = %v, want %v", slots, want)
	}
}

func TestEncodeInputTruncationAndInlineCopyError(t *testing.T) {
	cfg := syntheticConfig()
	cfg.Spec.Encoder.MaxLen = 6

	slots, err := cfg.EncodeInput("abc", "ja", "kana", nil)
	if err != nil {
		t.Fatalf("EncodeInput: %v", err)
	}
	want := [][4]int{
		{1, 0, 0, 0},
		{16, 0, 0, 0},
		{24, 0, 0, 0},
		charSlot(cfg, "a"),
		charSlot(cfg, "b"),
		{2, 0, 0, 0},
	}
	if !equalSlots(slots, want) {
		t.Fatalf("slots = %v, want %v", slots, want)
	}

	cfg.Meta.Raw = map[string]json.RawMessage{"inline_copy_id": json.RawMessage("511")}
	_, err = cfg.EncodeInput("abc", "ja", "kana", nil)
	if err == nil {
		t.Fatal("expected error with inline_copy_id present")
	}
	for _, part := range []string{"Input requires 7 slots", "at most 6", "Split it into shorter utterances."} {
		if !strings.Contains(err.Error(), part) {
			t.Fatalf("error %q does not contain %q", err.Error(), part)
		}
	}

	cfg.Meta.Raw = map[string]json.RawMessage{"inline_copy_id": json.RawMessage("null")}
	if _, err := cfg.EncodeInput("abc", "ja", "kana", nil); err == nil {
		t.Fatal("expected error when inline_copy_id key is present with null")
	}
}

func TestEncodeInputCharTooLong(t *testing.T) {
	cfg := syntheticConfig()
	cfg.Spec.Encoder.BytesPerChar = 2
	if _, err := cfg.EncodeInput("あ", "ja", "kana", nil); err == nil {
		t.Fatal("expected error for 3-byte char with bytes_per_char=2")
	}
}

func TestCollapseCTCIDs(t *testing.T) {
	cfg := syntheticConfig()
	cases := []struct {
		name string
		in   []int
		want []int
	}{
		{"empty", nil, []int{1, 2}},
		{"blanks", []int{0, 0, 0}, []int{1, 2}},
		{"collapse", []int{0, 0, 5, 5, 0, 5, 0, 0, 6, 6, 0}, []int{1, 5, 5, 6, 2}},
		{"leading", []int{4, 4, 0, 4}, []int{1, 4, 4, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := cfg.CollapseCTCIDs(tc.in)
			if len(got) != len(tc.want) {
				t.Fatalf("CollapseCTCIDs(%v) = %v, want %v", tc.in, got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Fatalf("CollapseCTCIDs(%v) = %v, want %v", tc.in, got, tc.want)
				}
			}
		})
	}
}

func TestDecodeIDs(t *testing.T) {
	cfg := syntheticConfig()
	byteID := func(b byte) int { return cfg.Spec.Decoder.ByteFallbackOffset + int(b) }
	ids := []int{
		1,
		0,
		3,
		4,
		5,
		byteID(0xE3), byteID(0x81), byteID(0x82),
		6,
		2,
		4,
	}
	if got, want := cfg.DecodeIDs(ids), "ABああ"; got != want {
		t.Fatalf("DecodeIDs = %q, want %q", got, want)
	}

	ids = []int{
		4,
		byteID(0xFF), byteID(0xFE),
		byteID(0xE3), byteID(0x81),
		2,
	}
	if got, want := cfg.DecodeIDs(ids), "A"; got != want {
		t.Fatalf("DecodeIDs invalid bytes = %q, want %q", got, want)
	}
	// Valid UTF-8 encoding of U+FFFD is preserved, while stray invalid bytes vanish.
	ids = []int{
		4,
		byteID(0xEF), byteID(0xBF), byteID(0xBD),
		byteID(0xC3),
		2,
	}
	if got, want := cfg.DecodeIDs(ids), "A\uFFFD"; got != want {
		t.Fatalf("DecodeIDs valid replacement char = %q, want %q", got, want)
	}

	ids = []int{
		4,
		cfg.Spec.Decoder.ByteFallbackOffset + 300,
		200,
		-1,
		5,
	}
	if got, want := cfg.DecodeIDs(ids), "AB"; got != want {
		t.Fatalf("DecodeIDs out of range = %q, want %q", got, want)
	}
}

func TestLoadConfig(t *testing.T) {
	dir := t.TempDir()
	raw := `{
		"format": "unig2p-go-model-v1",
		"spec": {
			"version": "test",
			"encoder": {
				"vocab_size": 288,
				"byte_offset": 32,
				"bytes_per_char": 4,
				"max_len": 192,
				"special": {
					"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
					"<ovr_start>": 4, "<ovr_sep>": 5, "<ovr_end>": 6
				},
				"langs": {"ja": 16},
				"formats": {"ipa": 27}
			},
			"decoder": {
				"vocab_size": 512,
				"byte_fallback_offset": 256,
				"max_len": 256,
				"special": {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3},
				"id_to_token": ["<pad>", "<bos>", "<eos>", "<unk>", "a"]
			}
		},
		"meta": {
			"arch": "nar_ctc",
			"inline_copy_id": 511,
			"nar_config": {
				"enc_vocab": 288, "dec_vocab": 512, "max_len": 192,
				"d_model": 320, "n_heads": 4, "n_layers": 6,
				"n_experts": 8, "d_expert": 512, "d_shared": 256,
				"upsample": 4, "d_refiner": 192, "n_refiner": 2,
				"dropout": 0.08, "moe_every": 2
			}
		}
	}`
	if err := os.WriteFile(filepath.Join(dir, "model.json"), []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := unig2p.LoadConfig(dir)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Spec.Normalization != "NFC" {
		t.Fatalf("Normalization = %q, want NFC", cfg.Spec.Normalization)
	}
	if cfg.Spec.Encoder.BOSID != 1 || cfg.Spec.Decoder.UNKID != 3 {
		t.Fatalf("resolved specials incorrect: %+v %+v", cfg.Spec.Encoder, cfg.Spec.Decoder)
	}
	if !cfg.Meta.HasInlineCopyID() || cfg.Meta.InlineCopyID == nil || *cfg.Meta.InlineCopyID != 511 {
		t.Fatalf("inline_copy_id not preserved: %+v", cfg.Meta)
	}
	if cfg.Meta.NarConfig.DModel != 320 || cfg.Meta.NarConfig.MoeEvery != 2 {
		t.Fatalf("nar_config not parsed: %+v", cfg.Meta.NarConfig)
	}
	if _, err := cfg.EncodeInput(strings.Repeat("a", 200), "ja", "ipa", nil); err == nil {
		t.Fatal("expected truncation error because inline_copy_id is present")
	}

	if err := os.WriteFile(filepath.Join(dir, "model.json"), []byte(`{"format":"wrong"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := unig2p.LoadConfig(dir); err == nil {
		t.Fatal("expected error for wrong format")
	}
}

func TestLoadConfigRejectsMismatchedSpec(t *testing.T) {
	base := map[string]any{
		"format": unig2p.ModelFormatV1,
		"spec": map[string]any{
			"version": "test",
			"encoder": map[string]any{
				"vocab_size":     288,
				"byte_offset":    32,
				"bytes_per_char": 4,
				"max_len":        192,
				"special": map[string]int{
					"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
					"<ovr_start>": 4, "<ovr_sep>": 5, "<ovr_end>": 6,
				},
				"langs":   map[string]int{"ja": 16},
				"formats": map[string]int{"ipa": 27},
			},
			"decoder": map[string]any{
				"vocab_size":           512,
				"byte_fallback_offset": 256,
				"max_len":              256,
				"special":              map[string]int{"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3},
				"id_to_token":          []string{"<pad>", "<bos>", "<eos>", "<unk>", "a"},
			},
		},
		"meta": map[string]any{
			"arch": "nar_ctc",
			"nar_config": map[string]any{
				"enc_vocab": 288, "dec_vocab": 512, "max_len": 192,
				"d_model": 320, "n_heads": 4, "n_layers": 6,
				"n_experts": 8, "d_expert": 512, "d_shared": 256,
				"upsample": 4, "d_refiner": 192, "n_refiner": 2,
				"dropout": 0.08, "moe_every": 2,
			},
		},
	}
	write := func(t *testing.T, mutate func(map[string]any)) string {
		t.Helper()
		data, err := json.Marshal(base)
		if err != nil {
			t.Fatal(err)
		}
		var root map[string]any
		if err := json.Unmarshal(data, &root); err != nil {
			t.Fatal(err)
		}
		if mutate != nil {
			mutate(root)
		}
		data, err = json.Marshal(root)
		if err != nil {
			t.Fatal(err)
		}
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "model.json"), data, 0o644); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	if _, err := unig2p.LoadConfig(write(t, nil)); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
	for name, mutate := range map[string]func(map[string]any){
		"max_len": func(root map[string]any) {
			root["spec"].(map[string]any)["encoder"].(map[string]any)["max_len"] = 128
		},
		"enc_vocab": func(root map[string]any) {
			root["spec"].(map[string]any)["encoder"].(map[string]any)["vocab_size"] = 300
		},
		"dec_vocab": func(root map[string]any) {
			root["spec"].(map[string]any)["decoder"].(map[string]any)["vocab_size"] = 600
		},
		"language_id": func(root map[string]any) {
			root["spec"].(map[string]any)["encoder"].(map[string]any)["langs"].(map[string]any)["ja"] = 288
		},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := unig2p.LoadConfig(write(t, mutate)); err == nil {
				t.Fatalf("invalid %s config accepted", name)
			}
		})
	}
}

func TestOptionalModelConfig(t *testing.T) {
	path := filepath.Join("out", "model-v0.1.0", "model.json")
	if _, err := os.Stat(path); os.IsNotExist(err) {
		t.Skip("model config not exported")
	} else if err != nil {
		t.Fatal(err)
	}
	cfg, err := unig2p.LoadConfig(filepath.Join("out", "model-v0.1.0"))
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if cfg.Spec.Encoder.MaxLen <= 0 || len(cfg.Spec.Decoder.IDToToken) == 0 {
		t.Fatalf("loaded config looks empty: %+v", cfg.Spec)
	}
}
