package unig2p

import (
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"
)

func ctrlSlot(id int) [4]int {
	return [4]int{id, 0, 0, 0}
}

// EncodeInput encodes text, language, format, and override rules into slots.
func (c ModelConfig) EncodeInput(text, lang, fmtName string, overrides []OverrideRule) ([][4]int, error) {
	enc := c.Spec.Encoder
	langID, ok := enc.Langs[lang]
	if !ok {
		return nil, fmt.Errorf("unig2p: unsupported lang %q", lang)
	}
	fmtID, ok := enc.Formats[fmtName]
	if !ok {
		return nil, fmt.Errorf("unig2p: unsupported format %q", fmtName)
	}
	if enc.MaxLen <= 0 {
		return nil, fmt.Errorf("unig2p: encoder max_len must be positive, got %d", enc.MaxLen)
	}

	text = c.normalize(text)
	slots := make([][4]int, 0, len(text)+8)
	slots = append(slots, ctrlSlot(enc.BOSID), ctrlSlot(langID), ctrlSlot(fmtID))

	addStr := func(s string) error {
		for _, r := range s {
			raw := []byte(string(r))
			if len(raw) > enc.BytesPerChar || len(raw) > 4 {
				return fmt.Errorf("unig2p: UTF-8 char %q exceeds %d bytes", r, enc.BytesPerChar)
			}
			var row [4]int
			for i, b := range raw {
				row[i] = enc.ByteOffset + int(b)
			}
			for i := len(raw); i < enc.BytesPerChar && i < len(row); i++ {
				row[i] = enc.PadID
			}
			slots = append(slots, row)
		}
		return nil
	}

	if len(overrides) == 0 {
		if err := addStr(text); err != nil {
			return nil, err
		}
	} else {
		type rule struct {
			surface string
			reading string
		}
		rules := make([]rule, 0, len(overrides))
		for _, r := range overrides {
			if r.Surface == "" {
				continue
			}
			rules = append(rules, rule{
				surface: c.normalize(r.Surface),
				reading: c.normalize(r.Reading),
			})
		}
		sort.SliceStable(rules, func(i, j int) bool {
			return utf8.RuneCountInString(rules[i].surface) > utf8.RuneCountInString(rules[j].surface)
		})

		for i := 0; i < len(text); {
			hit := -1
			for k := range rules {
				if strings.HasPrefix(text[i:], rules[k].surface) {
					hit = k
					break
				}
			}
			if hit >= 0 {
				r := rules[hit]
				slots = append(slots, ctrlSlot(enc.OvrStartID))
				if err := addStr(r.surface); err != nil {
					return nil, err
				}
				slots = append(slots, ctrlSlot(enc.OvrSepID))
				if err := addStr(r.reading); err != nil {
					return nil, err
				}
				slots = append(slots, ctrlSlot(enc.OvrEndID))
				i += len(r.surface)
			} else {
				_, size := utf8.DecodeRuneInString(text[i:])
				if size <= 0 {
					size = 1
				}
				if err := addStr(text[i : i+size]); err != nil {
					return nil, err
				}
				i += size
			}
		}
	}

	if len(slots) >= enc.MaxLen {
		if c.Meta.HasInlineCopyID() {
			return nil, fmt.Errorf(
				"Input requires %d slots including control and override values, but this model accepts at most %d. Split it into shorter utterances.",
				len(slots)+1, enc.MaxLen,
			)
		}
		slots = slots[:enc.MaxLen-1]
	}
	slots = append(slots, ctrlSlot(enc.EOSID))
	return slots, nil
}

// CollapseCTCIDs converts raw CTC token IDs into decoder input IDs.
func (c ModelConfig) CollapseCTCIDs(rawIDs []int) []int {
	dec := c.Spec.Decoder
	result := make([]int, 0, len(rawIDs)+2)
	result = append(result, dec.BOSID)
	prev := -1
	for _, token := range rawIDs {
		if token != prev {
			if token != dec.PadID {
				result = append(result, token)
			}
			prev = token
		}
	}
	result = append(result, dec.EOSID)
	return result
}

// DecodeIDs decodes decoder token IDs into text.
func (c ModelConfig) DecodeIDs(ids []int) string {
	dec := c.Spec.Decoder
	var out strings.Builder
	var buf []byte

	flush := func() {
		if len(buf) == 0 {
			return
		}
		out.WriteString(decodeUTF8Replace(buf))
		buf = buf[:0]
	}

	for _, tid := range ids {
		if tid == dec.EOSID {
			break
		}
		if tid == dec.PadID || tid == dec.BOSID || tid == dec.UNKID {
			continue
		}
		if tid >= dec.ByteFallbackOffset {
			b := tid - dec.ByteFallbackOffset
			if b >= 0 && b <= 255 {
				buf = append(buf, byte(b))
			}
		} else if tid >= 4 {
			if tid < len(dec.IDToToken) {
				flush()
				out.WriteString(dec.IDToToken[tid])
			}
		}
	}
	flush()
	return out.String()
}

// decodeUTF8Replace decodes UTF-8 bytes, replacing each maximal invalid
// subsequence with U+FFFD like Python's bytes.decode("utf-8", "replace").
func decodeUTF8Replace(b []byte) string {
	var out strings.Builder
	for len(b) > 0 {
		c := b[0]
		if c < 0x80 {
			out.WriteByte(c)
			b = b[1:]
			continue
		}
		var need int
		lo, hi := byte(0x80), byte(0xBF)
		switch {
		case c >= 0xC2 && c <= 0xDF:
			need = 1
		case c == 0xE0:
			need = 2
			lo = 0xA0
		case c >= 0xE1 && c <= 0xEC:
			need = 2
		case c == 0xED:
			need = 2
			hi = 0x9F
		case c >= 0xEE && c <= 0xEF:
			need = 2
		case c == 0xF0:
			need = 3
			lo = 0x90
		case c >= 0xF1 && c <= 0xF3:
			need = 3
		case c == 0xF4:
			need = 3
			hi = 0x8F
		default:
			out.WriteRune(utf8.RuneError)
			b = b[1:]
			continue
		}

		i := 1
		valid := true
		for pos := 0; pos < need; pos++ {
			if i >= len(b) {
				valid = false
				break
			}
			minB, maxB := byte(0x80), byte(0xBF)
			if pos == 0 {
				minB, maxB = lo, hi
			}
			if b[i] < minB || b[i] > maxB {
				valid = false
				break
			}
			i++
		}
		if valid {
			r, size := utf8.DecodeRune(b[:i])
			out.WriteRune(r)
			b = b[size:]
		} else {
			out.WriteRune(utf8.RuneError)
			b = b[i:]
		}
	}
	return out.String()
}
