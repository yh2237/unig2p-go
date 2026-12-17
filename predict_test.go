package unig2p

import (
	"strings"
	"testing"
)

func bareTestModel() *Model {
	return &Model{cfg: ModelConfig{
		Format: ModelFormatV1,
		Spec: Spec{
			Normalization: "NFC",
			Encoder: EncoderSpec{
				MaxLen: 192,
				Langs:  map[string]int{"en": 17, "ja": 16, "zh": 18, "ko": 21},
				Formats: map[string]int{
					"kana": 24, "kana_pron": 25, "kana_accent": 26,
					"ipa": 27, "arpabet": 28, "pinyin": 29, "pinyin_pron": 30,
				},
			},
		},
	}}
}

func TestSanitizeInput(t *testing.T) {
	cases := []struct{ lang, in, want string }{
		{"en", "Hello 😀👍🏽!", "Hello !"},
		{"en", "A\u200DB\uFE0FC", "ABC"},
		{"en", "☀️❄", ""},
		{"en", "ＡＢＣ１２３！　", "ABC123! "},
		{"ja", "ＡＢＣ１２３！　", "ABC123！　"},
		{"zh", "ａｂｃ０９！", "abc09！"},
		{"ko", "ＡＢ１２", "AB12"},
		{"yue", "ＡＢ１２", "AB12"},
	}
	for _, tc := range cases {
		if got := sanitizeInput(tc.in, tc.lang); got != tc.want {
			t.Errorf("sanitizeInput(%q,%s) = %q, want %q", tc.in, tc.lang, got, tc.want)
		}
	}
}

func TestPlanPredictionNewlines(t *testing.T) {
	m := bareTestModel()
	for _, text := range []string{"", "\n\n", "   ", "\t\r\n", "😀😀"} {
		segs, _, err := m.planPrediction(text, "en", "ipa", nil, false)
		if err != nil {
			t.Fatalf("planPrediction(%q): %v", text, err)
		}
		if len(segs) != 0 {
			t.Errorf("planPrediction(%q) = %+v, want no segments", text, segs)
		}
	}

	segs, repair, err := m.planPrediction("line one\r\nline two\r\n\r\nline three", "en", "ipa", nil, false)
	if err != nil {
		t.Fatalf("planPrediction: %v", err)
	}
	if repair {
		t.Fatal("unexpected arpabet repair for ipa")
	}
	wantSep := []string{"", "\n", "\n\n"}
	wantChunk := []string{"line one", "line two", "line three"}
	if len(segs) != len(wantChunk) {
		t.Fatalf("segments = %+v, want %d", segs, len(wantChunk))
	}
	for i, seg := range segs {
		if seg.sep != wantSep[i] {
			t.Errorf("seg[%d].sep = %q, want %q", i, seg.sep, wantSep[i])
		}
		if len(seg.chunks) != 1 || seg.chunks[0] != wantChunk[i] {
			t.Errorf("seg[%d].chunks = %q, want [%q]", i, seg.chunks, wantChunk[i])
		}
		if strings.ContainsAny(strings.Join(seg.chunks, ""), "\r\n") {
			t.Errorf("seg[%d] chunks contain raw newline: %q", i, seg.chunks)
		}
		_ = seg
	}

	segs, _, err = m.planPrediction("\nline one", "en", "ipa", nil, false)
	if err != nil {
		t.Fatalf("planPrediction leading newline: %v", err)
	}
	if len(segs) != 1 || segs[0].sep != "" || segs[0].chunks[0] != "line one" {
		t.Errorf("leading newline plan = %+v", segs)
	}
}

func TestPredictWhitespaceAndValidation(t *testing.T) {
	m := bareTestModel()
	for _, text := range []string{"", "\n\n", "   ", "😀😀"} {
		got, err := m.PredictWithOptions(text, "en", "ipa", nil, PredictOptions{Normalize: false})
		if err != nil || got != "" {
			t.Errorf("PredictWithOptions(%q) = %q, %v; want empty", text, got, err)
		}
	}
	if _, err := m.PredictWithOptions("hello", "xx", "ipa", nil, PredictOptions{}); err == nil ||
		!strings.Contains(err.Error(), "Supported") || !strings.Contains(err.Error(), "en") {
		t.Errorf("invalid lang error = %v, want supported list", err)
	}
	if _, err := m.PredictWithOptions("hello", "en", "xx", nil, PredictOptions{}); err == nil ||
		!strings.Contains(err.Error(), "Supported") || !strings.Contains(err.Error(), "ipa") {
		t.Errorf("invalid format error = %v, want supported list", err)
	}
	if _, err := m.PredictBatchWithOptions(nil, "xx", "ipa", nil, PredictOptions{}); err == nil {
		t.Error("PredictBatchWithOptions accepted invalid lang")
	}
	called := false
	if err := m.PredictStreamWithOptions("   ", "en", "ipa", nil, PredictOptions{}, func(string) error {
		called = true
		return nil
	}); err != nil || called {
		t.Errorf("whitespace stream: err=%v called=%v", err, called)
	}
	if err := m.PredictStreamWithOptions("", "xx", "ipa", nil, PredictOptions{}, func(string) error {
		return nil
	}); err == nil {
		t.Error("PredictStreamWithOptions accepted invalid lang")
	}
}

func TestPostprocessPrediction(t *testing.T) {
	cases := []struct {
		in, fmtName string
		repair      bool
		want        string
	}{
		{"あ''い/え\n  \nです / ね", "kana_accent", false, "あ'い / え\n\nです / ね"},
		{"たのし''い / です.", "kana_accent", false, "たのし'い / です."},
		{"P / / B /", "arpabet", true, "P / B"},
		{"/ P AY1 T / / AO1 R /", "arpabet", true, "P AY1 T / AO1 R"},
	}
	for _, tc := range cases {
		if got := postprocessPrediction(tc.in, tc.fmtName, tc.repair); got != tc.want {
			t.Errorf("postprocessPrediction(%q,%s,%v) = %q, want %q", tc.in, tc.fmtName, tc.repair, got, tc.want)
		}
	}
}
