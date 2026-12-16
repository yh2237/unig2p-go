package unig2p

import "testing"

func chunkTestConfig() ModelConfig {
	return ModelConfig{Format: ModelFormatV1, Spec: Spec{Normalization: "NFC", Encoder: EncoderSpec{MaxLen: 20}}}
}

func TestPlanChunksMatchesPython(t *testing.T) {
	cases := []struct {
		name      string
		text      string
		overrides []OverrideRule
		chunks    []string
		seps      []string
	}{
		{
			name:      "short",
			text:      "short text",
			overrides: nil,
			chunks:    []string{"short text"},
			seps:      []string{""},
		},
		{
			name:      "english_long",
			text:      "This is a fairly long English sentence with spaces and clauses, yes.",
			overrides: nil,
			chunks:    []string{"This is a fairly", "long English", "sentence with", "spaces and", "clauses, yes."},
			seps:      []string{" ", " ", " ", " ", ""},
		},
		{
			name:      "newlines",
			text:      "line one\nline two\nline three is longer here",
			overrides: nil,
			chunks:    []string{"line one", "line two", "line three is", "longer here"},
			seps:      []string{"\n", "\n", " ", ""},
		},
		{
			name:      "ja_long",
			text:      "これはとても長い日本語の文章で、句読点や空白が含まれています。次の文もあります。",
			overrides: nil,
			chunks:    []string{"これはとても長い日本語の文章で、", "句読点や空白が含まれています。", "次の文もあります。"},
			seps:      []string{"", "", ""},
		},
		{
			name:      "override",
			text:      "図書館に行って本を借りました。図書館は静かでした。",
			overrides: []OverrideRule{{Surface: "図書館", Reading: "ほんのいえ"}},
			chunks:    []string{"図書館に行って本", "を借りました。", "図書館は静かでし", "た。"},
			seps:      []string{"", "", "", ""},
		},
		{
			name:      "spaces",
			text:      "  leading and trailing spaces  ",
			overrides: nil,
			chunks:    []string{"  leading and", "trailing spaces"},
			seps:      []string{" ", "  "},
		},
		{
			name:      "multi_space",
			text:      "a  b   c    d",
			overrides: nil,
			chunks:    []string{"a  b   c    d"},
			seps:      []string{""},
		},
		{
			name:      "short_override",
			text:      "abc",
			overrides: []OverrideRule{{Surface: "abc", Reading: "x"}},
			chunks:    []string{"abc"},
			seps:      []string{""},
		},
	}
	cfg := chunkTestConfig()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			chunks, seps, err := cfg.planChunks(tc.text, tc.overrides)
			if err != nil {
				t.Fatalf("planChunks: %v", err)
			}
			if len(chunks) != len(tc.chunks) || len(seps) != len(tc.seps) {
				t.Fatalf("plan = %q %q, want %q %q", chunks, seps, tc.chunks, tc.seps)
			}
			for i := range chunks {
				if chunks[i] != tc.chunks[i] || seps[i] != tc.seps[i] {
					t.Fatalf("plan[%d] = %q/%q, want %q/%q", i, chunks[i], seps[i], tc.chunks[i], tc.seps[i])
				}
			}
		})
	}
}

func TestJoinChunkOutputsMatchesPython(t *testing.T) {
	{
		got := joinChunkOutputs([]string{"hello", "world"}, []string{" ", ""})
		if got != "hello world" {
			t.Errorf("join = %q, want %q", got, "hello world")
		}
	}
	{
		got := joinChunkOutputs([]string{"hello ", " world"}, []string{" ", ""})
		if got != "hello world" {
			t.Errorf("join = %q, want %q", got, "hello world")
		}
	}
	{
		got := joinChunkOutputs([]string{"hello", "world"}, []string{"\n", ""})
		if got != "hello\nworld" {
			t.Errorf("join = %q, want %q", got, "hello\nworld")
		}
	}
	{
		got := joinChunkOutputs([]string{"hello\n", "world"}, []string{"\n", ""})
		if got != "hello\nworld" {
			t.Errorf("join = %q, want %q", got, "hello\nworld")
		}
	}
	{
		got := joinChunkOutputs([]string{"hello", " world"}, []string{"  ", ""})
		if got != "hello world" {
			t.Errorf("join = %q, want %q", got, "hello world")
		}
	}
	{
		got := joinChunkOutputs([]string{"", "a"}, []string{" ", ""})
		if got != " a" {
			t.Errorf("join = %q, want %q", got, " a")
		}
	}
	{
		got := joinChunkOutputs([]string{"a", ""}, []string{" ", ""})
		if got != "a " {
			t.Errorf("join = %q, want %q", got, "a ")
		}
	}
}

func TestTextSegmentsMatchesPython(t *testing.T) {
	{
		segs := textSegments("안녕하세요. 오늘 날씨가 좋네요.", "ko", "ipa")
		want := []textSegment{{sep: "", text: "안녕하세요. 오늘 날씨가"}, {sep: " ", text: "좋네요."}}
		if len(segs) != len(want) {
			t.Fatalf("segments len = %d, want %d", len(segs), len(want))
		}
		for i := range segs {
			if segs[i] != want[i] {
				t.Fatalf("segment[%d] = %q/%q, want %q/%q", i, segs[i].sep, segs[i].text, want[i].sep, want[i].text)
			}
		}
	}
	{
		segs := textSegments("안녕하세요. 오늘 날씨가 정말 좋네요. 친구들과 함께 공원에 가서 점심을 먹고 이야기를 나눴습니다. 오후에는 도서관에 가서 책을 빌렸고 저녁에는 집에서 음악을 들었습니다.", "ko", "ipa")
		want := []textSegment{{sep: "", text: "안녕하세요. 오늘 날씨가 정말"}, {sep: " ", text: "좋네요. 친구들과 함께 공원에"}, {sep: " ", text: "가서 점심을 먹고 이야기를"}, {sep: " ", text: "나눴습니다. 오후에는 도서관에"}, {sep: " ", text: "가서 책을 빌렸고 저녁에는"}, {sep: " ", text: "집에서 음악을 들었습니다."}}
		if len(segs) != len(want) {
			t.Fatalf("segments len = %d, want %d", len(segs), len(want))
		}
		for i := range segs {
			if segs[i] != want[i] {
				t.Fatalf("segment[%d] = %q/%q, want %q/%q", i, segs[i].sep, segs[i].text, want[i].sep, want[i].text)
			}
		}
	}
	{
		segs := textSegments("가ㄱㄱㄱㄱㄱㄱㄱ나  ㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴㄴ", "ko", "ipa")
		want := []textSegment{{sep: "", text: "가"}, {sep: "", text: "ㄱㄱㄱㄱㄱ"}, {sep: "", text: "ㄱㄱ"}, {sep: "", text: "나"}, {sep: "  ", text: "ㄴㄴㄴㄴㄴ"}, {sep: "", text: "ㄴㄴㄴㄴㄴ"}, {sep: "", text: "ㄴㄴㄴㄴㄴ"}, {sep: "", text: "ㄴㄴㄴㄴㄴ"}}
		if len(segs) != len(want) {
			t.Fatalf("segments len = %d, want %d", len(segs), len(want))
		}
		for i := range segs {
			if segs[i] != want[i] {
				t.Fatalf("segment[%d] = %q/%q, want %q/%q", i, segs[i].sep, segs[i].text, want[i].sep, want[i].text)
			}
		}
	}
	{
		segs := textSegments("  leading space word  ", "ko", "ipa")
		want := []textSegment{{sep: "  ", text: "leading space"}, {sep: " ", text: "word  "}}
		if len(segs) != len(want) {
			t.Fatalf("segments len = %d, want %d", len(segs), len(want))
		}
		for i := range segs {
			if segs[i] != want[i] {
				t.Fatalf("segment[%d] = %q/%q, want %q/%q", i, segs[i].sep, segs[i].text, want[i].sep, want[i].text)
			}
		}
	}
	{
		segs := textSegments("   ", "ko", "ipa")
		want := []textSegment{{sep: "", text: "   "}}
		if len(segs) != len(want) {
			t.Fatalf("segments len = %d, want %d", len(segs), len(want))
		}
		for i := range segs {
			if segs[i] != want[i] {
				t.Fatalf("segment[%d] = %q/%q, want %q/%q", i, segs[i].sep, segs[i].text, want[i].sep, want[i].text)
			}
		}
	}
}
