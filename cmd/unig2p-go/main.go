package main

import (
	"bufio"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"

	unig2p "github.com/yh2237/unig2p-go"
)

type overrideList []unig2p.OverrideRule

func (o *overrideList) String() string {
	if o == nil {
		return ""
	}
	var parts []string
	for _, r := range *o {
		parts = append(parts, r.Surface+"="+r.Reading)
	}
	return strings.Join(parts, ",")
}

func (o *overrideList) Set(value string) error {
	rule, err := parseOverride(value)
	if err != nil {
		return err
	}
	*o = append(*o, rule)
	return nil
}

type stringList []string

func (s *stringList) String() string {
	if s == nil {
		return ""
	}
	return strings.Join(*s, ",")
}

func (s *stringList) Set(value string) error {
	*s = append(*s, value)
	return nil
}

func parseOverride(value string) (unig2p.OverrideRule, error) {
	surface, reading, ok := strings.Cut(value, "=")
	if !ok || surface == "" || reading == "" {
		return unig2p.OverrideRule{}, fmt.Errorf("expected non-empty SURFACE=READING, got %q", value)
	}
	return unig2p.OverrideRule{Surface: surface, Reading: reading}, nil
}

func sortedKeys(m map[string]int) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return strings.Join(keys, ", ")
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("unig2p-go", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	var (
		modelDir  string
		lang      string
		fmtName   string
		overrides overrideList
		dicts     stringList
		workers   int
		readStdin bool
		noNorm    bool
	)
	fs.StringVar(&modelDir, "model", "", "model directory containing model.json and model.safetensors")
	fs.StringVar(&lang, "lang", "", "target language (v0.4.0: ja, en, zh, es, pt, ko, fr, de, nl, vi, fi, ro, sv, sw, yue, is)")
	fs.StringVar(&fmtName, "fmt", "", "output format, e.g. kana_pron, kana, kana_accent, ipa, arpabet, pinyin")
	fs.Var(&overrides, "override", "SURFACE=READING (repeatable)")
	fs.Var(&dicts, "dict", "override dictionary file (.json, .tsv, or .txt); repeatable")
	fs.IntVar(&workers, "workers", 0, "CPU workers for matrix multiplication")
	fs.BoolVar(&readStdin, "stdin", false, "read one utterance per line from stdin")
	fs.BoolVar(&noNorm, "no-norm", false, "deprecated no-op (runtime is strictly 0-TN)")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: unig2p-go --model DIR --lang LANG --fmt FMT [--override SURFACE=READING]... [--dict PATH]... [--workers N] [--stdin] [TEXT]")
		fmt.Fprintln(stderr, "  supported v0.4.0 languages: ja, en, zh, es, pt, ko, fr, de, nl, vi, fi, ro, sv, sw, yue, is")
		fmt.Fprintln(stderr, "  formats: kana, kana_pron, kana_accent, ipa, arpabet, pinyin, pinyin_pron, hangul_pron")
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		fmt.Fprintf(stderr, "unig2p-go: %v\n", err)
		return 2
	}
	if fs.NArg() > 1 {
		fmt.Fprintf(stderr, "unig2p-go: unexpected argument %q\n", fs.Arg(1))
		return 2
	}
	if readStdin && fs.NArg() == 1 {
		fmt.Fprintln(stderr, "unig2p-go: provide either TEXT or --stdin, not both")
		return 2
	}
	if modelDir == "" {
		fmt.Fprintln(stderr, "unig2p-go: --model is required")
		return 2
	}
	if lang == "" {
		fmt.Fprintln(stderr, "unig2p-go: --lang is required")
		return 2
	}
	if fmtName == "" {
		fmt.Fprintln(stderr, "unig2p-go: --fmt is required")
		return 2
	}
	workersSet := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "workers" {
			workersSet = true
		}
	})
	if workersSet && workers <= 0 {
		fmt.Fprintf(stderr, "unig2p-go: --workers must be positive, got %d\n", workers)
		return 2
	}
	combined := make([]unig2p.OverrideRule, 0, len(overrides))
	for _, path := range dicts {
		rules, err := unig2p.LoadOverrides(path)
		if err != nil {
			fmt.Fprintf(stderr, "unig2p-go: failed to load override dictionary %s: %v\n", path, err)
			return 2
		}
		combined = append(combined, rules...)
	}
	combined = append(combined, overrides...)

	cfg, err := unig2p.LoadConfig(modelDir)
	if err != nil {
		fmt.Fprintf(stderr, "unig2p-go: %v\n", err)
		return 1
	}
	if _, ok := cfg.Spec.Encoder.Langs[lang]; !ok {
		fmt.Fprintf(stderr, "unig2p-go: unknown lang %q (languages: %s)\n", lang, sortedKeys(cfg.Spec.Encoder.Langs))
		return 2
	}
	if _, ok := cfg.Spec.Encoder.Formats[fmtName]; !ok {
		fmt.Fprintf(stderr, "unig2p-go: unknown format %q (formats: %s)\n", fmtName, sortedKeys(cfg.Spec.Encoder.Formats))
		return 2
	}

	var opts []unig2p.Option
	if workersSet {
		opts = append(opts, unig2p.WithWorkers(workers))
	}
	model, err := unig2p.Load(modelDir, opts...)
	if err != nil {
		fmt.Fprintf(stderr, "unig2p-go: %v\n", err)
		return 1
	}
	defer model.Close()

	predictLine := func(lineNo int, text string) bool {
		if text == "" {
			fmt.Fprintln(stdout)
			return true
		}
		result, err := model.PredictWithOptions(text, lang, fmtName, combined, unig2p.PredictOptions{Normalize: !noNorm})
		if err != nil {
			if lineNo > 0 {
				fmt.Fprintf(stderr, "unig2p-go: line %d: %v\n", lineNo, err)
			} else {
				fmt.Fprintf(stderr, "unig2p-go: %v\n", err)
			}
			return false
		}
		fmt.Fprintln(stdout, result)
		return true
	}

	if !readStdin && fs.NArg() == 1 {
		if !predictLine(0, fs.Arg(0)) {
			return 1
		}
		return 0
	}

	reader := bufio.NewReader(stdin)
	lineNo := 0
	for {
		line, err := reader.ReadString('\n')
		if err != nil && err != io.EOF {
			fmt.Fprintf(stderr, "unig2p-go: read stdin: %v\n", err)
			return 1
		}
		if len(line) == 0 && err == io.EOF {
			break
		}
		lineNo++
		if !predictLine(lineNo, strings.TrimRight(line, "\r\n")) {
			return 1
		}
		if err == io.EOF {
			break
		}
	}
	return 0
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}
