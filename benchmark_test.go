package unig2p

import (
	"os"
	"path/filepath"
	"testing"
)

const benchmarkModelDir = "out/model-v0.3.0"

const benchmarkModelInt8Dir = "out/model-v0.3.0-int8"

type predictBenchCase struct {
	name string
	text string
	lang string
	fmt  string
}

var predictBenchCases = []predictBenchCase{
	{
		name: "ja_20",
		text: "今日はとても良い天気ですね、散歩しましょう。",
		lang: "ja",
		fmt:  "kana_pron",
	},
	{
		name: "ja_50",
		text: "今日はとても良い天気なので、友達と一緒に公園へ行って、美味しいお昼ご飯を食べながらたくさん話しました。",
		lang: "ja",
		fmt:  "kana_pron",
	},
	{
		name: "en_50",
		text: "The quick brown fox jumps over the lazy dog today.",
		lang: "en",
		fmt:  "arpabet",
	},
}

var (
	benchmarkTextSink string
	benchmarkIDsSink  []int
)

func loadBenchmarkModelFrom(b *testing.B, dir string, opts ...Option) *Model {
	b.Helper()
	if _, err := os.Stat(filepath.Join(dir, "model.json")); err != nil {
		b.Skipf("model not available: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		b.Skipf("model not available: %v", err)
	}
	m, err := Load(dir, opts...)
	if err != nil {
		b.Fatalf("Load: %v", err)
	}
	b.Cleanup(func() {
		if err := m.Close(); err != nil {
			b.Errorf("Close: %v", err)
		}
	})
	return m
}

func loadBenchmarkModel(b *testing.B, opts ...Option) *Model {
	b.Helper()
	return loadBenchmarkModelFrom(b, benchmarkModelDir, opts...)
}

func benchmarkPredictDir(b *testing.B, dir string, opts ...Option) {
	m := loadBenchmarkModelFrom(b, dir, opts...)
	for _, tc := range predictBenchCases {
		b.Run(tc.name, func(b *testing.B) {
			if _, err := m.Predict(tc.text, tc.lang, tc.fmt, nil); err != nil {
				b.Fatalf("warm-up Predict: %v", err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				text, err := m.Predict(tc.text, tc.lang, tc.fmt, nil)
				if err != nil {
					b.Fatalf("Predict: %v", err)
				}
				benchmarkTextSink = text
			}
		})
	}
}

func BenchmarkPredict(b *testing.B) {
	benchmarkPredictDir(b, benchmarkModelDir)
}

func BenchmarkPredictWorkers1(b *testing.B) {
	benchmarkPredictDir(b, benchmarkModelDir, WithWorkers(1))
}

func BenchmarkPredictInt8(b *testing.B) {
	benchmarkPredictDir(b, benchmarkModelInt8Dir)
}

func BenchmarkGenerateIDs(b *testing.B) {
	m := loadBenchmarkModel(b)
	for _, tc := range predictBenchCases {
		if tc.name != "ja_50" && tc.name != "en_50" {
			continue
		}
		b.Run(tc.name, func(b *testing.B) {
			if _, err := m.GenerateIDs(tc.text, tc.lang, tc.fmt, nil); err != nil {
				b.Fatalf("warm-up GenerateIDs: %v", err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ids, err := m.GenerateIDs(tc.text, tc.lang, tc.fmt, nil)
				if err != nil {
					b.Fatalf("GenerateIDs: %v", err)
				}
				benchmarkIDsSink = ids
			}
		})
	}
}
