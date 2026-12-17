package unig2p

import (
	"os"
	"slices"
	"testing"
)

func TestGoldenV040FP32Parity(t *testing.T) {
	const (
		modelDir   = "out/model-v0.4.0"
		goldenPath = "testdata/golden_v040.json"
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
			gotText, err := model.Predict(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
			if err != nil {
				t.Fatalf("Predict: %v", err)
			}
			if gotText != tc.FP32Text {
				t.Errorf("Predict mismatch\n got: %q\nwant: %q", gotText, tc.FP32Text)
			}
			if len(tc.FP32IDs) > 0 && len(tc.Text) < 120 {
				gotIDs, err := model.GenerateIDs(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
				if err != nil {
					t.Fatalf("GenerateIDs: %v", err)
				}
				if !slices.Equal(gotIDs, tc.FP32IDs) {
					t.Errorf("GenerateIDs mismatch\n got: %v\nwant: %v", gotIDs, tc.FP32IDs)
				}
			}
		})
	}
}

func TestGoldenV040Int8ResidentParity(t *testing.T) {
	const (
		modelDir   = "out/model-v0.4.0-int8"
		goldenPath = "testdata/golden_v040.json"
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
		if tc.Q8Text == nil {
			continue
		}
		t.Run(tc.Name, func(t *testing.T) {
			gotText, err := model.Predict(tc.Text, tc.Lang, tc.Fmt, tc.Overrides)
			if err != nil {
				t.Fatalf("Predict: %v", err)
			}
			if gotText != *tc.Q8Text {
				t.Errorf("INT8 Predict mismatch\n got: %q\nwant: %q", gotText, *tc.Q8Text)
			}
		})
	}
}
