package unig2p

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func writeTempFile(t *testing.T, dir, name, content string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	return path
}

func TestLoadOverridesFormats(t *testing.T) {
	dir := t.TempDir()
	tests := []struct {
		name    string
		file    string
		content string
		want    []OverrideRule
		wantErr bool
	}{
		{
			name:    "json object",
			file:    "dict.json",
			content: `{"図書館": "ほんのいえ", "Zundamon": "Z AH0 N D AE1 M AH0 N"}`,
			want: []OverrideRule{
				{Surface: "図書館", Reading: "ほんのいえ"},
				{Surface: "Zundamon", Reading: "Z AH0 N D AE1 M AH0 N"},
			},
		},
		{
			name:    "json array",
			file:    "dict.JSON",
			content: `[{"surface": "銀行", "reading": "yin2 hang2"}, {"surface": "重庆", "reading": "chong2 qing4"}]`,
			want: []OverrideRule{
				{Surface: "銀行", Reading: "yin2 hang2"},
				{Surface: "重庆", Reading: "chong2 qing4"},
			},
		},
		{
			name:    "tsv and equals",
			file:    "dict.tsv",
			content: "# comment\r\n\r\n図書館\tほんのいえ\r\na=b=c\r\n  surface = reading  \n",
			want: []OverrideRule{
				{Surface: "図書館", Reading: "ほんのいえ"},
				{Surface: "a", Reading: "b=c"},
				{Surface: "surface", Reading: "reading"},
			},
		},
		{name: "json missing reading", file: "bad.json", content: `[{"surface": "a"}]`, wantErr: true},
		{name: "json empty reading", file: "empty.json", content: `{"a": ""}`, wantErr: true},
		{name: "json scalar", file: "scalar.json", content: `true`, wantErr: true},
		{name: "text bad line", file: "bad.txt", content: "no separator\n", wantErr: true},
		{name: "text empty reading", file: "empty.txt", content: "surface=\n", wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			path := writeTempFile(t, dir, tc.file, tc.content)
			got, err := LoadOverrides(path)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("LoadOverrides(%s) succeeded, want error", tc.file)
				}
				return
			}
			if err != nil {
				t.Fatalf("LoadOverrides(%s): %v", tc.file, err)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("LoadOverrides(%s) = %+v, want %+v", tc.file, got, tc.want)
			}
		})
	}
	if _, err := LoadOverrides(filepath.Join(dir, "missing.json")); err == nil {
		t.Fatal("LoadOverrides on missing file succeeded")
	}
}
