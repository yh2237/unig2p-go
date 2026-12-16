package unig2p

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
)

type goldenV030File struct {
	Format      string           `json:"format"`
	ModelFormat string           `json:"model_format"`
	ModelDtype  string           `json:"model_dtype"`
	ModelSHA256 string           `json:"model_sha256"`
	Cases       []goldenV030Case `json:"cases"`
}

type goldenV030Case struct {
	Name      string         `json:"name"`
	Text      string         `json:"text"`
	Lang      string         `json:"lang"`
	Fmt       string         `json:"fmt"`
	Overrides []OverrideRule `json:"overrides"`
	FP32IDs   []int          `json:"fp32_ids"`
	FP32Text  string         `json:"fp32_text"`
	Int8IDs   []int          `json:"int8_ids"`
	Int8Text  string         `json:"int8_text"`
	Q8IDs     []int          `json:"q8_ids"`
	Q8Text    *string        `json:"q8_text"`
}

func loadGoldenV030(t *testing.T, path string) goldenV030File {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("golden fixture not available: %v", err)
	}
	var golden goldenV030File
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	if golden.Format != "unig2p-go-golden-v1" {
		t.Fatalf("unexpected golden format %q", golden.Format)
	}
	if golden.ModelFormat != ModelFormatV1 {
		t.Fatalf("unexpected golden model_format %q", golden.ModelFormat)
	}
	return golden
}

func TestGoldenV030FP32Parity(t *testing.T) {
	const (
		modelDir   = "out/model-v0.3.0"
		goldenPath = "testdata/golden_v030.json"
	)
	if _, err := os.Stat(modelDir + "/model.safetensors"); err != nil {
		t.Skipf("model not available: %v", err)
	}
	golden := loadGoldenV030(t, goldenPath)
	model, err := Load(modelDir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()

	for _, tc := range golden.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			ids, err := model.GenerateIDs(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
			if err != nil {
				t.Fatalf("GenerateIDs: %v", err)
			}
			if !slices.Equal(ids, tc.FP32IDs) {
				t.Errorf("GenerateIDs mismatch\n got: %v\nwant: %v", ids, tc.FP32IDs)
			}
			text, err := model.Predict(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
			if err != nil {
				t.Fatalf("Predict: %v", err)
			}
			if text != tc.FP32Text {
				t.Errorf("Predict mismatch\n got: %q\nwant: %q", text, tc.FP32Text)
			}
		})
	}
}

func TestGoldenV030Int8WeightParity(t *testing.T) {
	const (
		modelDir   = "out/model-v0.3.0-int8"
		goldenPath = "testdata/golden_v030.json"
	)
	if _, err := os.Stat(modelDir + "/model.safetensors"); err != nil {
		t.Skipf("int8 model not available: %v", err)
	}
	golden := loadGoldenV030(t, goldenPath)
	model, err := Load(modelDir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()

	for _, tc := range golden.Cases {
		if tc.Q8Text == nil {
			continue
		}
		t.Run(tc.Name, func(t *testing.T) {
			ids, err := model.GenerateIDs(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
			if err != nil {
				t.Fatalf("GenerateIDs: %v", err)
			}
			if !slices.Equal(ids, tc.Q8IDs) {
				t.Errorf("GenerateIDs mismatch\n got: %v\nwant: %v", ids, tc.Q8IDs)
			}
			text, err := model.Predict(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
			if err != nil {
				t.Fatalf("Predict: %v", err)
			}
			if text != *tc.Q8Text {
				t.Errorf("Predict mismatch\n got: %q\nwant: %q", text, *tc.Q8Text)
			}
		})
	}
}

func TestPredictBatchAndOptionsV030(t *testing.T) {
	const modelDir = "out/model-v0.3.0"
	if _, err := os.Stat(modelDir + "/model.safetensors"); err != nil {
		t.Skipf("model not available: %v", err)
	}
	golden := loadGoldenV030(t, "testdata/golden_v030.json")
	model, err := Load(modelDir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer model.Close()

	byName := make(map[string]goldenV030Case, len(golden.Cases))
	for _, tc := range golden.Cases {
		byName[tc.Name] = tc
	}
	jaNames := []string{"ja_pron_override_library", "ja_norm_units", "ja_pron_long_chunk"}
	texts := make([]string, 0, len(jaNames)+1)
	for _, name := range jaNames {
		texts = append(texts, byName[name].Text)
	}
	texts = append(texts, "")
	got, err := model.PredictBatch(texts, "ja", "kana_pron", nil)
	if err != nil {
		t.Fatalf("PredictBatch: %v", err)
	}
	if len(got) != len(texts) || got[len(got)-1] != "" {
		t.Fatalf("PredictBatch empty input handling: %v", got)
	}
	for _, name := range jaNames {
		tc := byName[name]
		one, err := model.PredictBatch([]string{tc.Text}, tc.Lang, tc.Fmt, tc.Overrides)
		if err != nil {
			t.Fatalf("PredictBatch(%s): %v", name, err)
		}
		if one[0] != tc.FP32Text {
			t.Errorf("PredictBatch(%s) = %q, want %q", name, one[0], tc.FP32Text)
		}
	}
	// With normalization disabled, raw GenerateIDs decoding holds for a short case.
	tc := byName["ja_pron_override_library"]
	noNorm, err := model.PredictWithOptions(tc.Text, tc.Lang, tc.Fmt, tc.Overrides, PredictOptions{Normalize: false})
	if err != nil {
		t.Fatalf("PredictWithOptions: %v", err)
	}
	if noNorm != tc.FP32Text {
		t.Errorf("PredictWithOptions(no norm) = %q, want %q", noNorm, tc.FP32Text)
	}
}
