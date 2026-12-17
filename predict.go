package unig2p

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// PredictOptions controls runtime post-processing in Predict.
type PredictOptions struct {
	// Normalize enables the lightweight, dictionary-free text normalizer
	// matching unig2p_norm.normalize_for_g2p. Zero value disables it; Predict
	// uses Normalize=true by default.
	Normalize bool
}

type chunkUnit struct {
	piece      string
	cost       int
	isOverride bool
}

func isSpacePiece(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

func runePrefix(runes, prefix []rune) bool {
	if len(prefix) > len(runes) {
		return false
	}
	for i := range prefix {
		if runes[i] != prefix[i] {
			return false
		}
	}
	return true
}

func (c ModelConfig) buildChunkUnits(text string, overrides []OverrideRule) []chunkUnit {
	runes := []rune(text)
	if len(overrides) == 0 {
		units := make([]chunkUnit, len(runes))
		for i, r := range runes {
			units[i] = chunkUnit{piece: string(r), cost: 1}
		}
		return units
	}
	type rule struct {
		surface []rune
		cost    int
	}
	rules := make([]rule, 0, len(overrides))
	for _, r := range overrides {
		if r.Surface == "" {
			continue
		}
		surface := []rune(c.normalize(r.Surface))
		reading := []rune(c.normalize(r.Reading))
		rules = append(rules, rule{
			surface: surface,
			cost:    len(surface) + len(reading) + 3,
		})
	}
	sort.SliceStable(rules, func(i, j int) bool {
		return len(rules[i].surface) > len(rules[j].surface)
	})
	units := make([]chunkUnit, 0, len(runes))
	for i := 0; i < len(runes); {
		hit := -1
		for k := range rules {
			if runePrefix(runes[i:], rules[k].surface) {
				hit = k
				break
			}
		}
		if hit >= 0 {
			s := string(runes[i : i+len(rules[hit].surface)])
			units = append(units, chunkUnit{piece: s, cost: rules[hit].cost, isOverride: true})
			i += len(rules[hit].surface)
		} else {
			units = append(units, chunkUnit{piece: string(runes[i]), cost: 1})
			i++
		}
	}
	return units
}

func containsAnyRune(s string, runes []rune) bool {
	for _, r := range runes {
		if strings.ContainsRune(s, r) {
			return true
		}
	}
	return false
}

func (c ModelConfig) planChunksFromUnits(text string, units []chunkUnit) ([]string, []string, error) {
	budget := c.Spec.Encoder.MaxLen - 4
	if budget < 1 {
		return nil, nil, fmt.Errorf("Encoder max_len %d is too small to encode text.", c.Spec.Encoder.MaxLen)
	}
	textRunes := []rune(text)
	n := len(units)
	costPrefix := make([]int, n+1)
	offsets := make([]int, n+1)
	for i, u := range units {
		costPrefix[i+1] = costPrefix[i] + u.cost
		offsets[i+1] = offsets[i] + utf8.RuneCountInString(u.piece)
	}
	if costPrefix[n] <= budget {
		return []string{text}, []string{""}, nil
	}
	sentenceEnd := []rune("。！？.!?")
	clauseEnd := []rune("、，,;；:")
	trailQuotes := []rune("\"'”’」』）)]】》〉〕")

	chooseBoundary := func(start, maxEnd int) int {
		for k := maxEnd; k > start; k-- {
			end := offsets[k]
			if end > offsets[start] && textRunes[end-1] == '\n' {
				return k
			}
		}
		for k := maxEnd; k > start; k-- {
			j := offsets[k] - 1
			for j >= offsets[start] && (unicode.IsSpace(textRunes[j]) || containsAnyRune(string(textRunes[j]), trailQuotes)) {
				j--
			}
			if j >= offsets[start] && containsAnyRune(string(textRunes[j]), sentenceEnd) {
				return k
			}
		}
		for k := maxEnd; k > start; k-- {
			j := offsets[k] - 1
			for j >= offsets[start] && unicode.IsSpace(textRunes[j]) {
				j--
			}
			if j >= offsets[start] && containsAnyRune(string(textRunes[j]), clauseEnd) {
				return k
			}
		}
		for k := maxEnd; k > start; k-- {
			end := offsets[k]
			if (end > offsets[start] && unicode.IsSpace(textRunes[end-1])) || (end < len(textRunes) && unicode.IsSpace(textRunes[end])) {
				return k
			}
		}
		return maxEnd
	}

	var chunks []string
	var separators []string
	start := 0
	for start < n {
		maxEnd := start
		for maxEnd < n && costPrefix[maxEnd+1]-costPrefix[start] <= budget {
			maxEnd++
		}
		if maxEnd == start {
			u := units[start]
			if u.isOverride {
				return nil, nil, fmt.Errorf("Override span %q requires %d encoder slots, exceeding the per-chunk budget of %d. Use a shorter override reading.", u.piece, u.cost, budget)
			}
			return nil, nil, fmt.Errorf("Encoder max_len %d is too small to encode text.", c.Spec.Encoder.MaxLen)
		}
		k := n
		if maxEnd != n {
			k = chooseBoundary(start, maxEnd)
		}
		chunkEnd := k
		var sepParts []string
		for chunkEnd > start && !units[chunkEnd-1].isOverride && isSpacePiece(units[chunkEnd-1].piece) {
			sepParts = append(sepParts, units[chunkEnd-1].piece)
			chunkEnd--
		}
		for i, j := 0, len(sepParts)-1; i < j; i, j = i+1, j-1 {
			sepParts[i], sepParts[j] = sepParts[j], sepParts[i]
		}
		nextStart := k
		for nextStart < n && !units[nextStart].isOverride && isSpacePiece(units[nextStart].piece) {
			sepParts = append(sepParts, units[nextStart].piece)
			nextStart++
		}
		if chunkEnd == start {
			chunkEnd = k
			sepParts = nil
			nextStart = k
		}
		var chunkBuilder strings.Builder
		for _, u := range units[start:chunkEnd] {
			chunkBuilder.WriteString(u.piece)
		}
		sepBuilder := strings.Join(sepParts, "")
		chunks = append(chunks, chunkBuilder.String())
		separators = append(separators, sepBuilder)
		start = nextStart
	}
	return chunks, separators, nil
}

func (c ModelConfig) planChunks(text string, overrides []OverrideRule) ([]string, []string, error) {
	normed := c.normalize(text)
	return c.planChunksFromUnits(normed, c.buildChunkUnits(normed, overrides))
}

func joinChunkOutputs(outputs, separators []string) string {
	if len(outputs) == 0 {
		return ""
	}
	result := outputs[0]
	for i := 1; i < len(outputs); i++ {
		sep := ""
		if i-1 < len(separators) {
			sep = separators[i-1]
		}
		nxt := outputs[i]
		if sep == "" {
			result += nxt
			continue
		}
		if strings.ContainsAny(sep, "\r\n") {
			glue := sep
			if strings.HasSuffix(result, "\n") || strings.HasSuffix(result, "\r") {
				glue = strings.NewReplacer("\r", "", "\n", "").Replace(glue)
			}
			if strings.HasPrefix(nxt, "\n") || strings.HasPrefix(nxt, "\r") {
				glue = strings.NewReplacer("\r", "", "\n", "").Replace(glue)
			}
			result += glue + nxt
			continue
		}
		glue := sep
		prevWS := false
		if result != "" {
			r, _ := utf8.DecodeLastRuneInString(result)
			prevWS = unicode.IsSpace(r)
		}
		nextWS := false
		if nxt != "" {
			r, _ := utf8.DecodeRuneInString(nxt)
			nextWS = unicode.IsSpace(r)
		}
		if prevWS {
			glue = strings.TrimLeftFunc(glue, unicode.IsSpace)
		}
		if nextWS {
			glue = strings.TrimRightFunc(glue, unicode.IsSpace)
		}
		if prevWS && nextWS && glue == "" {
			nxt = strings.TrimLeftFunc(nxt, unicode.IsSpace)
		}
		result += glue + nxt
	}
	if len(separators) >= len(outputs) {
		result += separators[len(outputs)-1]
	}
	return result
}

func (m *Model) predictChunks(chunks, separators []string, lang, fmtName string, overrides []OverrideRule) (string, error) {
	outputs := make([]string, len(chunks))
	for i, chunk := range chunks {
		if chunk == "" {
			outputs[i] = ""
			continue
		}
		ids, err := m.GenerateIDs(chunk, lang, fmtName, overrides)
		if err != nil {
			return "", err
		}
		outputs[i] = m.cfg.DecodeIDs(ids)
	}
	return joinChunkOutputs(outputs, separators), nil
}

type textSegment struct {
	sep  string
	text string
}

func isHangulJamo(r rune) bool {
	return r >= 0x3131 && r <= 0x318E
}

func hasRepeatedJamo(runes []rune) bool {
	for i := 0; i+2 < len(runes); i++ {
		if isHangulJamo(runes[i]) && runes[i+1] == runes[i] && runes[i+2] == runes[i] {
			return true
		}
	}
	return false
}

func allJamo(runes []rune) bool {
	if len(runes) == 0 {
		return false
	}
	for _, r := range runes {
		if !isHangulJamo(r) {
			return false
		}
	}
	return true
}

func splitJamoRuns(runes []rune) [][]rune {
	var pieces [][]rune
	start := 0
	for i := 0; i < len(runes); {
		if isHangulJamo(runes[i]) {
			j := i
			for j < len(runes) && isHangulJamo(runes[j]) {
				j++
			}
			if j-i >= 2 {
				if i > start {
					pieces = append(pieces, runes[start:i])
				}
				pieces = append(pieces, runes[i:j])
				start = j
			}
			i = j
		} else {
			i++
		}
	}
	if start < len(runes) {
		pieces = append(pieces, runes[start:])
	}
	return pieces
}

func textSegments(text, lang, fmtName string) []textSegment {
	if (lang != "ko" || fmtName != "ipa") || strings.TrimSpace(text) == "" {
		return []textSegment{{sep: "", text: text}}
	}
	runes := []rune(text)
	type wordMatch struct {
		space []rune
		word  []rune
	}
	var matches []wordMatch
	for i := 0; i < len(runes); {
		spaceStart := i
		for i < len(runes) && unicode.IsSpace(runes[i]) {
			i++
		}
		spaceEnd := i
		wordStart := i
		for i < len(runes) && !unicode.IsSpace(runes[i]) {
			i++
		}
		if i == wordStart {
			break
		}
		matches = append(matches, wordMatch{
			space: runes[spaceStart:spaceEnd],
			word:  runes[wordStart:i],
		})
	}
	out := make([]textSegment, 0, len(matches))
	locked := false
	for _, m := range matches {
		space := string(m.space)
		word := m.word
		if hasRepeatedJamo(word) {
			for _, piece := range splitJamoRuns(word) {
				size := 16
				if allJamo(piece) {
					size = 5
				}
				for i := 0; i < len(piece); i += size {
					end := i + size
					if end > len(piece) {
						end = len(piece)
					}
					out = append(out, textSegment{sep: space, text: string(piece[i:end])})
					space = ""
				}
			}
			locked = true
		} else if len(out) > 0 && !locked && utf8.RuneCountInString(out[len(out)-1].text)+utf8.RuneCountInString(space)+len(word) <= 16 {
			out[len(out)-1].text = out[len(out)-1].text + space + string(word)
		} else {
			for i := 0; i < len(word); i += 16 {
				end := i + 16
				if end > len(word) {
					end = len(word)
				}
				sep := ""
				if i == 0 {
					sep = space
				}
				out = append(out, textSegment{sep: sep, text: string(word[i:end])})
			}
			locked = false
		}
	}
	// trailing whitespace attaches to the final value, not its separator.
	trailingStart := len(runes)
	for trailingStart > 0 && unicode.IsSpace(runes[trailingStart-1]) {
		trailingStart--
	}
	if trailing := string(runes[trailingStart:]); trailing != "" {
		out[len(out)-1].text += trailing
	}
	return out
}

var keycapEmojiRe = regexp.MustCompile(`[0-9#*]\x{fe0f}?\x{20e3}`)

func sanitizeInput(text, lang string) string {
	cjk := lang == "ja" || lang == "zh" || lang == "yue" || lang == "ko"
	cleaned := keycapEmojiRe.ReplaceAllString(text, "")
	removedEmoji := cleaned != text
	var b strings.Builder
	for _, r := range cleaned {
		if r == 0x200D || r == 0x20E3 || r == 0xFE0E || r == 0xFE0F ||
			(r >= 0x231A && r <= 0x23FF) || (r >= 0x2B00 && r <= 0x2BFF) ||
			(r >= 0x1F000 && r <= 0x1FAFF) || (r >= 0x2600 && r <= 0x27BF) {
			removedEmoji = true
			continue
		}
		if cjk {
			if (r >= '０' && r <= '９') || (r >= 'Ａ' && r <= 'Ｚ') || (r >= 'ａ' && r <= 'ｚ') {
				r -= 0xFEE0
			}
		} else if r >= 0xFF01 && r <= 0xFF5E {
			r -= 0xFEE0
		} else if r == 0x3000 {
			r = ' '
		}
		b.WriteRune(r)
	}
	out := b.String()
	if removedEmoji {
		out = strings.TrimSpace(kanaMultiSpaceRe.ReplaceAllString(out, " "))
	}
	return out
}

var (
	kanaApostropheRe   = regexp.MustCompile(`'{2,}`)
	kanaSlashSpacingRe = regexp.MustCompile(`[ \t]*/[ \t]*`)
	kanaMultiSpaceRe   = regexp.MustCompile(`[ \t]{2,}`)
)

func cleanKanaAccent(text string) string {
	if text == "" {
		return text
	}
	text = kanaApostropheRe.ReplaceAllString(text, "'")
	text = kanaSlashSpacingRe.ReplaceAllString(text, " / ")
	text = kanaMultiSpaceRe.ReplaceAllString(text, " ")
	return strings.TrimSpace(text)
}

func postprocessPrediction(text, fmtName string, repair bool) string {
	if repair {
		lines := strings.Split(text, "\n")
		for i, line := range lines {
			if strings.TrimSpace(line) != "" {
				lines[i] = repairARPAbet(line)
			} else {
				lines[i] = ""
			}
		}
		return strings.Join(lines, "\n")
	}
	if fmtName == "kana_accent" {
		lines := strings.Split(text, "\n")
		for i, line := range lines {
			if strings.TrimSpace(line) != "" {
				lines[i] = cleanKanaAccent(line)
			} else {
				lines[i] = ""
			}
		}
		return strings.Join(lines, "\n")
	}
	return text
}

func sortedMapKeys(m map[string]int) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func (m *Model) validateLangFmt(lang, fmtName string) error {
	if _, ok := m.cfg.Spec.Encoder.Langs[lang]; !ok {
		return fmt.Errorf("unsupported language %q. Supported: [%s]", lang, strings.Join(sortedMapKeys(m.cfg.Spec.Encoder.Langs), ", "))
	}
	if _, ok := m.cfg.Spec.Encoder.Formats[fmtName]; !ok {
		return fmt.Errorf("unsupported format %q. Supported: [%s]", fmtName, strings.Join(sortedMapKeys(m.cfg.Spec.Encoder.Formats), ", "))
	}
	return nil
}

func splitNewlinePieces(text string) []string {
	var parts []string
	start := 0
	for i := 0; i < len(text); {
		if text[i] == '\r' || text[i] == '\n' {
			parts = append(parts, text[start:i])
			j := i + 1
			if text[i] == '\r' && i+1 < len(text) && text[i+1] == '\n' {
				j = i + 2
			}
			parts = append(parts, text[i:j])
			i = j
			start = j
		} else {
			_, size := utf8.DecodeRuneInString(text[i:])
			if size < 1 {
				size = 1
			}
			i += size
		}
	}
	parts = append(parts, text[start:])
	return parts
}

type predictionSegment struct {
	sep        string
	chunks     []string
	separators []string
	overrides  []OverrideRule
}

func (m *Model) planSingleLine(line, lang, fmtName string, overrides []OverrideRule, normalize bool) ([]predictionSegment, error) {
	if line == "" || strings.TrimSpace(line) == "" {
		return nil, nil
	}
	line = sanitizeInput(line, lang)
	if strings.TrimSpace(line) == "" {
		return nil, nil
	}
	budget := m.cfg.Spec.Encoder.MaxLen - 4
	normalized := m.cfg.normalize(line)
	if len(overrides) == 0 {
		var chunks, separators []string
		var err error
		if utf8.RuneCountInString(normalized) <= budget {
			chunks, separators = []string{line}, []string{""}
		} else {
			chunks, separators, err = m.cfg.planChunksFromUnits(normalized, m.cfg.buildChunkUnits(normalized, nil))
			if err != nil {
				return nil, err
			}
		}
		return []predictionSegment{{chunks: chunks, separators: separators}}, nil
	}
	units := m.cfg.buildChunkUnits(normalized, overrides)
	totalCost := 0
	for _, u := range units {
		totalCost += u.cost
	}
	var chunks, separators []string
	var err error
	if totalCost <= budget {
		chunks, separators = []string{line}, []string{""}
	} else {
		chunks, separators, err = m.cfg.planChunksFromUnits(normalized, units)
		if err != nil {
			return nil, err
		}
	}
	return []predictionSegment{{chunks: chunks, separators: separators, overrides: overrides}}, nil
}

func (m *Model) planPrediction(text, lang, fmtName string, overrides []OverrideRule, normalize bool) ([]predictionSegment, bool, error) {
	if err := m.validateLangFmt(lang, fmtName); err != nil {
		return nil, false, err
	}
	if text == "" || strings.TrimSpace(text) == "" {
		return nil, false, nil
	}
	repair := len(overrides) == 0 && fmtName == "arpabet"
	if !strings.ContainsAny(text, "\r\n") {
		segments, err := m.planSingleLine(text, lang, fmtName, overrides, normalize)
		return segments, repair, err
	}
	pieces := splitNewlinePieces(text)
	var all []predictionSegment
	pendingNL := ""
	for idx, piece := range pieces {
		if idx%2 == 1 {
			if len(all) > 0 {
				pendingNL += "\n"
			}
			continue
		}
		lineSegs, err := m.planSingleLine(piece, lang, fmtName, overrides, normalize)
		if err != nil {
			return nil, false, err
		}
		if len(lineSegs) == 0 {
			continue
		}
		if pendingNL != "" {
			lineSegs[0].sep = pendingNL + lineSegs[0].sep
			pendingNL = ""
		}
		all = append(all, lineSegs...)
	}
	return all, repair, nil
}

// Predict runs the model and decodes the predicted tokens into text. Lightweight
// text normalization, long-text chunking, and ARPAbet repair are enabled.
func (m *Model) Predict(text, lang, fmtName string, overrides []OverrideRule) (string, error) {
	return m.PredictWithOptions(text, lang, fmtName, overrides, PredictOptions{Normalize: true})
}

// PredictWithOptions is Predict with explicit runtime options.
func (m *Model) PredictWithOptions(text, lang, fmtName string, overrides []OverrideRule, opts PredictOptions) (string, error) {
	segments, repair, err := m.planPrediction(text, lang, fmtName, overrides, opts.Normalize)
	if err != nil {
		return "", err
	}
	if len(segments) == 0 {
		return "", nil
	}
	var result strings.Builder
	for _, seg := range segments {
		out, err := m.predictChunks(seg.chunks, seg.separators, lang, fmtName, seg.overrides)
		if err != nil {
			return "", err
		}
		result.WriteString(seg.sep)
		result.WriteString(out)
	}
	return postprocessPrediction(result.String(), fmtName, repair), nil
}

func (m *Model) decodeSingle(text, lang, fmtName string, overrides []OverrideRule) (string, error) {
	ids, err := m.GenerateIDs(text, lang, fmtName, overrides)
	if err != nil {
		return "", err
	}
	return m.cfg.DecodeIDs(ids), nil
}

// PredictBatch predicts texts one by one with default Predict semantics.
func (m *Model) PredictBatch(texts []string, lang, fmtName string, overrides []OverrideRule) ([]string, error) {
	return m.PredictBatchWithOptions(texts, lang, fmtName, overrides, PredictOptions{Normalize: true})
}

// PredictBatchWithOptions predicts texts one by one with explicit options.
func (m *Model) PredictBatchWithOptions(texts []string, lang, fmtName string, overrides []OverrideRule, opts PredictOptions) ([]string, error) {
	if err := m.validateLangFmt(lang, fmtName); err != nil {
		return nil, err
	}
	out := make([]string, len(texts))
	for i, text := range texts {
		if text == "" {
			out[i] = ""
			continue
		}
		res, err := m.PredictWithOptions(text, lang, fmtName, overrides, opts)
		if err != nil {
			return nil, err
		}
		out[i] = res
	}
	return out, nil
}

func parseJSONOverrides(data []byte) ([]OverrideRule, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("JSON override dictionary must be an object or a list of objects")
	}
	switch trimmed[0] {
	case '{':
		dec := json.NewDecoder(bytes.NewReader(trimmed))
		if _, err := dec.Token(); err != nil {
			return nil, err
		}
		rules := make([]OverrideRule, 0)
		for dec.More() {
			tok, err := dec.Token()
			if err != nil {
				return nil, err
			}
			surface, ok := tok.(string)
			if !ok {
				return nil, fmt.Errorf("JSON override dictionary keys must be strings")
			}
			var reading string
			if err := dec.Decode(&reading); err != nil {
				return nil, err
			}
			if surface == "" || reading == "" {
				return nil, fmt.Errorf("Override surfaces and readings must be non-empty strings")
			}
			rules = append(rules, OverrideRule{Surface: surface, Reading: reading})
		}
		if _, err := dec.Token(); err != nil {
			return nil, err
		}
		return rules, nil
	case '[':
		var items []struct {
			Surface *string `json:"surface"`
			Reading *string `json:"reading"`
		}
		if err := json.Unmarshal(trimmed, &items); err != nil {
			return nil, err
		}
		rules := make([]OverrideRule, 0, len(items))
		for _, item := range items {
			if item.Surface == nil || item.Reading == nil {
				return nil, fmt.Errorf("JSON override list entries need 'surface' and 'reading' keys")
			}
			if *item.Surface == "" || *item.Reading == "" {
				return nil, fmt.Errorf("Override surfaces and readings must be non-empty strings")
			}
			rules = append(rules, OverrideRule{Surface: *item.Surface, Reading: *item.Reading})
		}
		return rules, nil
	default:
		return nil, fmt.Errorf("JSON override dictionary must be an object or a list of objects")
	}
}

// LoadOverrides loads override rules from a JSON, TSV, or KEY=VALUE text file.
func LoadOverrides(path string) ([]OverrideRule, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if strings.EqualFold(filepath.Ext(path), ".json") {
		return parseJSONOverrides(data)
	}
	var rules []OverrideRule
	for lineno, raw := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var surface, reading string
		if s, r, ok := strings.Cut(line, "\t"); ok {
			surface, reading = s, r
		} else if s, r, ok := strings.Cut(line, "="); ok {
			surface, reading = s, r
		} else {
			return nil, fmt.Errorf("Invalid override line %d: expected SURFACE<TAB>READING or SURFACE=READING", lineno+1)
		}
		surface, reading = strings.TrimSpace(surface), strings.TrimSpace(reading)
		if surface == "" || reading == "" {
			return nil, fmt.Errorf("Invalid override line %d: empty surface or reading", lineno+1)
		}
		rules = append(rules, OverrideRule{Surface: surface, Reading: reading})
	}
	return rules, nil
}

func isStreamSpace(r rune) bool {
	return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f)
}

func isStreamClosing(r rune) bool {
	switch r {
	case '"', '\'', '”', '’', '」', '』', '）', ')', ']', '】', '》', '〉', '〕':
		return true
	}
	return false
}

func isStreamSentenceEnd(r rune) bool {
	switch r {
	case '。', '！', '？', '!', '?':
		return true
	}
	return false
}

var streamAbbrevRe = regexp.MustCompile(`(?i)\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.$`)

func splitStreamSegments(text string) []string {
	runes := []rune(text)
	n := len(runes)
	var segments []string
	start, i := 0, 0
	for i < n {
		ch := runes[i]
		isPeriod := ch == '.' && (i+1 == n || isStreamSpace(runes[i+1]) ||
			isStreamClosing(runes[i+1]) || runes[i+1] == '.' || runes[i+1] == '!' || runes[i+1] == '?') &&
			!streamAbbrevRe.MatchString(string(runes[start:i+1]))
		if isStreamSentenceEnd(ch) || isPeriod {
			i++
			for i < n && (isStreamSentenceEnd(runes[i]) || runes[i] == '.') {
				i++
			}
			for i < n && isStreamClosing(runes[i]) {
				i++
			}
			for i < n && isStreamSpace(runes[i]) && runes[i] != '\r' && runes[i] != '\n' {
				i++
			}
			segments = append(segments, string(runes[start:i]))
			start = i
		} else if ch == '\r' || ch == '\n' {
			for i < n && (runes[i] == '\r' || runes[i] == '\n') {
				i++
			}
			segments = append(segments, string(runes[start:i]))
			start = i
		} else {
			i++
		}
	}
	if start < n {
		segments = append(segments, string(runes[start:]))
	}
	return segments
}

func streamGluePrefix(emitted bool, pendingNL int, fmtName string) string {
	if !emitted {
		return ""
	}
	if pendingNL > 0 {
		return strings.Repeat("\n", pendingNL)
	}
	if fmtName == "kana_accent" {
		return " / "
	}
	switch fmtName {
	case "arpabet", "ipa", "pinyin", "pinyin_pron", "romaji":
		return " "
	}
	return ""
}

// PredictStream predicts long text sentence by sentence and calls emit for each segment.
func (m *Model) PredictStream(text, lang, fmtName string, overrides []OverrideRule, emit func(string) error) error {
	return m.PredictStreamWithOptions(text, lang, fmtName, overrides, PredictOptions{Normalize: true}, emit)
}

// PredictStreamWithOptions is PredictStream with explicit runtime options.
func (m *Model) PredictStreamWithOptions(text, lang, fmtName string, overrides []OverrideRule, opts PredictOptions, emit func(string) error) error {
	if err := m.validateLangFmt(lang, fmtName); err != nil {
		return err
	}
	if text == "" || strings.TrimSpace(text) == "" {
		return nil
	}
	emitted := false
	pendingNL := 0
	for _, rawSeg := range splitStreamSegments(text) {
		normNL := strings.ReplaceAll(strings.ReplaceAll(rawSeg, "\r\n", "\n"), "\r", "\n")
		nlCount := strings.Count(normNL, "\n")
		body := strings.TrimSpace(rawSeg)
		if body == "" {
			if nlCount > 0 && emitted {
				pendingNL += nlCount
			}
			continue
		}
		out, err := m.PredictWithOptions(body, lang, fmtName, overrides, opts)
		if err != nil {
			return err
		}
		if out == "" {
			continue
		}
		prefix := streamGluePrefix(emitted, pendingNL, fmtName)
		if err := emit(prefix + out); err != nil {
			return err
		}
		emitted = true
		pendingNL = nlCount
	}
	return nil
}
