package unig2p

import (
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestSplitStreamSegments(t *testing.T) {
	tests := []struct {
		name string
		text string
		want []string
	}{
		{
			name: "sentences",
			text: "Hello world. Next sentence! Done?",
			want: []string{"Hello world. ", "Next sentence! ", "Done?"},
		},
		{
			name: "japanese",
			text: "今日は晴れです。明日は雨です！",
			want: []string{"今日は晴れです。", "明日は雨です！"},
		},
		{
			name: "period after decimal",
			text: "3.14 is pi. ok",
			want: []string{"3.14 is pi. ", "ok"},
		},
		{
			name: "quotes",
			text: "He said \"Hi.\" Then left.",
			want: []string{"He said \"Hi.\" ", "Then left."},
		},
		{
			name: "newlines",
			text: "line one\nline two\r\n  line three",
			want: []string{"line one\n", "line two\r\n", "  line three"},
		},
		{
			name: "abbreviations",
			text: "Dr. Smith met Mr. Brown. See e.g. this. Done.",
			want: []string{"Dr. Smith met Mr. Brown. ", "See e.g. this. ", "Done."},
		},
		{
			name: "more abbreviations",
			text: "Mr. and Mrs. Jones left. Bye.",
			want: []string{"Mr. and Mrs. Jones left. ", "Bye."},
		},
		{
			name: "etc abbreviation",
			text: "Use vs. that and Prof. Lee etc. Done.",
			want: []string{"Use vs. that and Prof. Lee etc. Done."},
		},
		{
			name: "empty",
			text: "",
			want: nil,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := splitStreamSegments(tc.text)
			if !slices.Equal(got, tc.want) {
				t.Fatalf("splitStreamSegments(%q) = %q, want %q", tc.text, got, tc.want)
			}
		})
	}
}

func TestStreamGluePrefix(t *testing.T) {
	cases := []struct {
		emitted   bool
		pendingNL int
		fmtName   string
		want      string
	}{
		{false, 0, "ipa", ""},
		{false, 1, "ipa", ""},
		{true, 1, "ipa", "\n"},
		{true, 2, "ipa", "\n\n"},
		{true, 1, "kana_pron", "\n"},
		{true, 1, "kana_accent", "\n"},
		{true, 0, "arpabet", " "},
		{true, 0, "ipa", " "},
		{true, 0, "pinyin", " "},
		{true, 0, "pinyin_pron", " "},
		{true, 0, "romaji", " "},
		{true, 0, "kana_accent", " / "},
		{true, 0, "kana", ""},
		{true, 0, "kana_pron", ""},
		{true, 0, "hangul_pron", ""},
	}
	for _, tc := range cases {
		if got := streamGluePrefix(tc.emitted, tc.pendingNL, tc.fmtName); got != tc.want {
			t.Errorf("streamGluePrefix(%v,%v,%q) = %q, want %q", tc.emitted, tc.pendingNL, tc.fmtName, got, tc.want)
		}
	}
}

func TestPredictStreamV030(t *testing.T) {
	const modelDir = "out/model-v0.3.0"
	if _, err := os.Stat(modelDir + "/model.safetensors"); err != nil {
		t.Skipf("model not available: %v", err)
	}
	model, err := Load(modelDir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()

	text := "今日はいい天気ですね。明日も晴れるといいですね。"
	var got []string
	if err := model.PredictStream(text, "ja", "kana_pron", nil, func(s string) error {
		got = append(got, s)
		return nil
	}); err != nil {
		t.Fatalf("PredictStream: %v", err)
	}
	segments := splitStreamSegments(text)
	if len(got) != len(segments) || len(got) != 2 {
		t.Fatalf("PredictStream emitted %d segments, want %d", len(got), len(segments))
	}
	for i, seg := range segments {
		want, err := model.PredictWithOptions(seg, "ja", "kana_pron", nil, PredictOptions{Normalize: false})
		if err != nil {
			t.Fatalf("Predict segment %d: %v", i, err)
		}
		if got[i] != want {
			t.Errorf("segment %d = %q, want %q", i, got[i], want)
		}
	}

	stop := errors.New("stop")
	calls := 0
	err = model.PredictStream(text, "ja", "kana_pron", nil, func(string) error {
		calls++
		return stop
	})
	if !errors.Is(err, stop) || calls != 1 {
		t.Fatalf("emit error: err=%v calls=%d, want stop and 1", err, calls)
	}

	called := false
	if err := model.PredictStream("", "ja", "kana_pron", nil, func(string) error {
		called = true
		return nil
	}); err != nil || called {
		t.Fatalf("empty input: err=%v called=%v", err, called)
	}

	checkStream := func(input, lang, fmtName string, wantPrefix string) {
		t.Helper()
		var parts []string
		if err := model.PredictStream(input, lang, fmtName, nil, func(s string) error {
			parts = append(parts, s)
			return nil
		}); err != nil {
			t.Fatalf("PredictStream(%q,%s,%s): %v", input, lang, fmtName, err)
		}
		if len(parts) != 2 {
			t.Fatalf("PredictStream(%q,%s,%s) emitted %d parts, want 2: %q", input, lang, fmtName, len(parts), parts)
		}
		if !strings.HasPrefix(parts[1], wantPrefix) {
			t.Errorf("PredictStream(%q,%s,%s) second part = %q, want prefix %q", input, lang, fmtName, parts[1], wantPrefix)
		}
	}
	checkStream("Hello world. How are you?", "en", "ipa", " ")
	checkStream("This is a test. Another sentence.", "en", "arpabet", " ")
	checkStream("Dr. Smith met Mr. Brown. Bye.", "en", "ipa", " ")
	checkStream(text, "ja", "kana_accent", " / ")
	checkStream("Hello world.\nHow are you?", "en", "ipa", "\n")
}
