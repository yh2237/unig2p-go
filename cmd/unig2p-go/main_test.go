package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	unig2p "github.com/yh2237/unig2p-go"
)

func TestParseOverride(t *testing.T) {
	tests := []struct {
		name    string
		value   string
		want    unig2p.OverrideRule
		wantErr bool
	}{
		{name: "basic", value: "図書館=ほんのいえ", want: unig2p.OverrideRule{Surface: "図書館", Reading: "ほんのいえ"}},
		{name: "reading with equals", value: "a=b=c", want: unig2p.OverrideRule{Surface: "a", Reading: "b=c"}},
		{name: "missing separator", value: "abc", wantErr: true},
		{name: "empty surface", value: "=reading", wantErr: true},
		{name: "empty reading", value: "surface=", wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseOverride(tc.value)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("parseOverride(%q) succeeded, want error", tc.value)
				}
				return
			}
			if err != nil {
				t.Fatalf("parseOverride(%q): %v", tc.value, err)
			}
			if got != tc.want {
				t.Fatalf("parseOverride(%q) = %+v, want %+v", tc.value, got, tc.want)
			}
		})
	}
}

func TestRunArgErrors(t *testing.T) {
	tests := []struct {
		name string
		args []string
		want string
	}{
		{name: "missing model", args: []string{"--lang", "ja", "--fmt", "kana"}, want: "--model"},
		{name: "missing lang", args: []string{"--model", "x", "--fmt", "kana"}, want: "--lang"},
		{name: "missing format", args: []string{"--model", "x", "--lang", "ja"}, want: "--fmt"},
		{name: "bad override", args: []string{"--model", "x", "--lang", "ja", "--fmt", "kana", "--override", "bad", "a"}, want: "SURFACE=READING"},
		{name: "zero workers", args: []string{"--model", "x", "--lang", "ja", "--fmt", "kana", "--workers", "0", "a"}, want: "--workers"},
		{name: "text and stdin", args: []string{"--model", "x", "--lang", "ja", "--fmt", "kana", "--stdin", "a"}, want: "not both"},
		{name: "extra argument", args: []string{"--model", "x", "--lang", "ja", "--fmt", "kana", "a", "b"}, want: "unexpected argument"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run(tc.args, strings.NewReader(""), &stdout, &stderr)
			if code == 0 {
				t.Fatalf("run(%v) exited 0, want non-zero", tc.args)
			}
			if !strings.Contains(stderr.String(), "unig2p-go: ") {
				t.Fatalf("stderr %q lacks prefix", stderr.String())
			}
			if !strings.Contains(stderr.String(), tc.want) {
				t.Fatalf("stderr %q does not contain %q", stderr.String(), tc.want)
			}
		})
	}
}

type goldenFile struct {
	Cases []goldenCase `json:"cases"`
}

type goldenCase struct {
	Name      string                `json:"name"`
	Text      string                `json:"text"`
	Lang      string                `json:"lang"`
	Fmt       string                `json:"fmt"`
	Overrides []unig2p.OverrideRule `json:"overrides"`
	FP32IDs   []int                 `json:"fp32_ids"`
	FP32Text  string                `json:"fp32_text"`
}

func TestCLIGolden(t *testing.T) {
	const modelDir = "../../out/model-v0.1.0"
	if _, err := os.Stat(filepath.Join(modelDir, "model.safetensors")); err != nil {
		t.Skipf("model not available: %v", err)
	}
	data, err := os.ReadFile("../../testdata/golden.json")
	if err != nil {
		t.Skipf("golden fixture not available: %v", err)
	}
	var golden goldenFile
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatalf("parse golden.json: %v", err)
	}
	var tc *goldenCase
	for i := range golden.Cases {
		if golden.Cases[i].Name == "ja_pron_override_library" {
			tc = &golden.Cases[i]
			break
		}
	}
	if tc == nil {
		t.Fatal("golden case ja_pron_override_library not found")
	}

	args := []string{"--model", modelDir, "--lang", tc.Lang, "--fmt", tc.Fmt}
	for _, o := range tc.Overrides {
		args = append(args, "--override", o.Surface+"="+o.Reading)
	}
	args = append(args, tc.Text)

	var stdout, stderr bytes.Buffer
	code := run(args, strings.NewReader(""), &stdout, &stderr)
	if code != 0 {
		t.Fatalf("run exited %d: %s", code, stderr.String())
	}
	if stderr.Len() != 0 {
		t.Fatalf("unexpected stderr: %s", stderr.String())
	}
	if got, want := strings.TrimSuffix(stdout.String(), "\n"), tc.FP32Text; got != want {
		t.Fatalf("stdout = %q, want %q", got, want)
	}
}

func TestCLIV030NormalizationAndNoNorm(t *testing.T) {
	const modelDir = "../../out/model-v0.3.0"
	if _, err := os.Stat(filepath.Join(modelDir, "model.safetensors")); err != nil {
		t.Skipf("model not available: %v", err)
	}
	data, err := os.ReadFile("../../testdata/golden_v030.json")
	if err != nil {
		t.Skipf("golden fixture not available: %v", err)
	}
	var golden goldenFile
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatalf("parse golden_v030.json: %v", err)
	}
	byName := make(map[string]goldenCase, len(golden.Cases))
	for _, tc := range golden.Cases {
		byName[tc.Name] = tc
	}
	cfg, err := unig2p.LoadConfig(modelDir)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}

	for _, name := range []string{"ja_norm_units", "ja_pron_override_norm", "ja_pron_long_chunk_override"} {
		tc, ok := byName[name]
		if !ok {
			t.Fatalf("golden_v030 case %s not found", name)
		}
		args := []string{"--model", modelDir, "--lang", tc.Lang, "--fmt", tc.Fmt}
		for _, o := range tc.Overrides {
			args = append(args, "--override", o.Surface+"="+o.Reading)
		}
		args = append(args, tc.Text)
		var stdout, stderr bytes.Buffer
		if code := run(args, strings.NewReader(""), &stdout, &stderr); code != 0 {
			t.Fatalf("run(%s) exited %d: %s", name, code, stderr.String())
		}
		if stderr.Len() != 0 {
			t.Fatalf("unexpected stderr for %s: %s", name, stderr.String())
		}
		if got := strings.TrimSuffix(stdout.String(), "\n"); got != tc.FP32Text {
			t.Errorf("%s stdout = %q, want %q", name, got, tc.FP32Text)
		}
	}

	tc := byName["ja_norm_units"]
	args := []string{"--model", modelDir, "--lang", tc.Lang, "--fmt", tc.Fmt, "--no-norm", tc.Text}
	var stdout, stderr bytes.Buffer
	if code := run(args, strings.NewReader(""), &stdout, &stderr); code != 0 {
		t.Fatalf("run --no-norm exited %d: %s", code, stderr.String())
	}
	wantNoNorm := cfg.DecodeIDs(tc.FP32IDs)
	if got := strings.TrimSuffix(stdout.String(), "\n"); got != wantNoNorm {
		t.Errorf("--no-norm stdout = %q, want %q", got, wantNoNorm)
	}
}

func TestCLIHelpListsV030Languages(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := run([]string{"--help"}, strings.NewReader(""), &stdout, &stderr); code != 0 {
		t.Fatalf("--help exited %d", code)
	}
	help := stderr.String()
	for _, part := range []string{"--dict", "v0.4.0", "yue", "is", "fi", "ro", "sv", "sw"} {
		if !strings.Contains(help, part) {
			t.Errorf("help does not mention %q:\n%s", part, help)
		}
	}
}

func TestCLIDictAndOverride(t *testing.T) {
	const modelDir = "../../out/model-v0.3.0"
	if _, err := os.Stat(filepath.Join(modelDir, "model.safetensors")); err != nil {
		t.Skipf("model not available: %v", err)
	}
	data, err := os.ReadFile("../../testdata/golden_v030.json")
	if err != nil {
		t.Skipf("golden fixture not available: %v", err)
	}
	var golden goldenFile
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatalf("parse golden_v030.json: %v", err)
	}
	var tc *goldenCase
	for i := range golden.Cases {
		if golden.Cases[i].Name == "ja_pron_override_names" {
			tc = &golden.Cases[i]
			break
		}
	}
	if tc == nil || len(tc.Overrides) != 2 {
		t.Fatal("golden case ja_pron_override_names with two overrides not found")
	}
	dictPath := filepath.Join(t.TempDir(), "dict.json")
	dictData := []byte(`{"` + tc.Overrides[0].Surface + `": "` + tc.Overrides[0].Reading + `"}`)
	if err := os.WriteFile(dictPath, dictData, 0o600); err != nil {
		t.Fatalf("write dict: %v", err)
	}
	args := []string{"--model", modelDir, "--lang", tc.Lang, "--fmt", tc.Fmt, "--dict", dictPath}
	args = append(args, "--override", tc.Overrides[1].Surface+"="+tc.Overrides[1].Reading, tc.Text)
	var stdout, stderr bytes.Buffer
	if code := run(args, strings.NewReader(""), &stdout, &stderr); code != 0 {
		t.Fatalf("run exited %d: %s", code, stderr.String())
	}
	if got, want := strings.TrimSuffix(stdout.String(), "\n"), tc.FP32Text; got != want {
		t.Fatalf("stdout = %q, want %q", got, want)
	}
}

func TestCLIMissingDict(t *testing.T) {
	var stdout, stderr bytes.Buffer
	path := filepath.Join(t.TempDir(), "missing.tsv")
	code := run([]string{"--model", "x", "--lang", "ja", "--fmt", "kana", "--dict", path, "a"}, strings.NewReader(""), &stdout, &stderr)
	if code == 0 {
		t.Fatal("run with missing dictionary exited 0")
	}
	if !strings.Contains(stderr.String(), "unig2p-go: ") || !strings.Contains(stderr.String(), "dictionary") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}
