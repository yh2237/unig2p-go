package unig2p

import (
	"fmt"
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

// Predict runs the model and decodes the predicted tokens into text. Lightweight
// text normalization, long-text chunking, and ARPAbet repair are enabled.
func (m *Model) Predict(text, lang, fmtName string, overrides []OverrideRule) (string, error) {
	return m.PredictWithOptions(text, lang, fmtName, overrides, PredictOptions{Normalize: true})
}

// PredictWithOptions is Predict with explicit runtime options.
func (m *Model) PredictWithOptions(text, lang, fmtName string, overrides []OverrideRule, opts PredictOptions) (string, error) {
	if text == "" {
		return "", nil
	}
	if opts.Normalize {
		text = normalizeForG2P(text, lang, fmtName, overrides)
	}
	budget := m.cfg.Spec.Encoder.MaxLen - 4
	if len(overrides) == 0 && lang == "ko" && fmtName == "ipa" {
		var result strings.Builder
		for _, seg := range textSegments(text, lang, fmtName) {
			var decoded string
			var err error
			if utf8.RuneCountInString(m.cfg.normalize(seg.text)) <= budget {
				var ids []int
				ids, err = m.GenerateIDs(seg.text, lang, fmtName, nil)
				if err == nil {
					decoded = m.cfg.DecodeIDs(ids)
				}
			} else {
				normalized := m.cfg.normalize(seg.text)
				var chunks, separators []string
				chunks, separators, err = m.cfg.planChunksFromUnits(normalized, m.cfg.buildChunkUnits(normalized, nil))
				if err == nil {
					decoded, err = m.predictChunks(chunks, separators, lang, fmtName, nil)
				}
			}
			if err != nil {
				return "", err
			}
			result.WriteString(seg.sep)
			result.WriteString(decoded)
		}
		return result.String(), nil
	}
	normalized := m.cfg.normalize(text)
	if len(overrides) == 0 {
		var res string
		var err error
		if utf8.RuneCountInString(normalized) <= budget {
			res, err = m.decodeSingle(text, lang, fmtName, nil)
		} else {
			units := m.cfg.buildChunkUnits(normalized, nil)
			var chunks, separators []string
			chunks, separators, err = m.cfg.planChunksFromUnits(normalized, units)
			if err == nil {
				res, err = m.predictChunks(chunks, separators, lang, fmtName, nil)
			}
		}
		if err != nil {
			return "", err
		}
		if fmtName == "arpabet" {
			return repairARPAbet(res), nil
		}
		return res, nil
	}
	units := m.cfg.buildChunkUnits(normalized, overrides)
	totalCost := 0
	for _, u := range units {
		totalCost += u.cost
	}
	if totalCost <= budget {
		return m.decodeSingle(text, lang, fmtName, overrides)
	}
	chunks, separators, err := m.cfg.planChunksFromUnits(normalized, units)
	if err != nil {
		return "", err
	}
	return m.predictChunks(chunks, separators, lang, fmtName, overrides)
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
