package unig2p

import (
	"sort"
	"strings"
)

var arpaVowels = stringSet("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW")

var arpaConsonants = stringSet(
	"B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N",
	"NG", "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
)

var arpaPunct = stringSet("/", ".", ",", "!", "?", ";", ":", "-", "'", "\"", "(", ")")

var arpaValid = buildArpaValid()

var arpaFix = map[string][]string{
	"EE0": {"IY0"}, "EE1": {"IY1"}, "EE2": {"IY2"},
	"EA0": {"IY0"}, "EA1": {"IY1"}, "EA2": {"IY2"},
	"AR0": {"AA0", "R"}, "AR1": {"AA1", "R"}, "AR2": {"AA2", "R"},
	"E0": {"EH0"}, "E1": {"EH1"}, "E2": {"EH2"},
	"A0": {"AH0"}, "A1": {"AH1"}, "A2": {"AH2"},
	"I0": {"IH0"}, "I1": {"IH1"}, "I2": {"IH2"},
	"O0": {"OW0"}, "O1": {"OW1"}, "O2": {"OW2"},
	"U0": {"UH0"}, "U1": {"UH1"}, "U2": {"UH2"},
	"J": {"JH"}, "H": {"HH"}, "C": {"K"}, "Q": {"K"},
	"X": {"K", "S"}, "KH": {"K"}, "NY": {"N", "Y"}, "SY": {"S", "Y"},
}

var arpaPieces = buildArpaPieces()

func stringSet(values ...string) map[string]struct{} {
	out := make(map[string]struct{}, len(values))
	for _, v := range values {
		out[v] = struct{}{}
	}
	return out
}

func buildArpaValid() map[string]struct{} {
	out := make(map[string]struct{}, len(arpaConsonants)+len(arpaPunct)+3*len(arpaVowels))
	for k := range arpaConsonants {
		out[k] = struct{}{}
	}
	for k := range arpaPunct {
		out[k] = struct{}{}
	}
	for v := range arpaVowels {
		for _, s := range []string{"0", "1", "2"} {
			out[v+s] = struct{}{}
		}
	}
	return out
}

func buildArpaPieces() []string {
	set := make(map[string]struct{})
	for k := range arpaValid {
		set[k] = struct{}{}
	}
	for k := range arpaVowels {
		set[k] = struct{}{}
	}
	for k := range arpaFix {
		set[k] = struct{}{}
	}
	pieces := make([]string, 0, len(set))
	for k := range set {
		pieces = append(pieces, k)
	}
	sort.Slice(pieces, func(i, j int) bool {
		if len(pieces[i]) != len(pieces[j]) {
			return len(pieces[i]) > len(pieces[j])
		}
		return pieces[i] > pieces[j]
	})
	return pieces
}

func hasRunePrefix(s, prefix []rune) bool {
	if len(prefix) > len(s) {
		return false
	}
	for i := range prefix {
		if s[i] != prefix[i] {
			return false
		}
	}
	return true
}

// repairARPAbet implements dictionary-free ARPAbet grammar repair for rare CTC
// spacing/stress glitches, mirroring unig2p_ort.repair_arpabet.
func repairARPAbet(text string) string {
	if text == "" {
		return text
	}
	out := make([]string, 0)
	for _, raw := range strings.Fields(text) {
		if _, ok := arpaValid[raw]; ok {
			out = append(out, raw)
			continue
		}
		tok := strings.ToUpper(raw)
		if _, ok := arpaValid[tok]; ok {
			out = append(out, tok)
			continue
		}
		if _, ok := arpaVowels[tok]; ok {
			out = append(out, tok+"0")
			continue
		}
		if fix, ok := arpaFix[tok]; ok {
			out = append(out, fix...)
			continue
		}
		if len(tok) >= 2 && (tok[len(tok)-1] == '0' || tok[len(tok)-1] == '1' || tok[len(tok)-1] == '2') {
			if _, ok := arpaConsonants[tok[:len(tok)-1]]; ok {
				out = append(out, tok[:len(tok)-1])
				continue
			}
		}
		tokRunes := []rune(tok)
		seg := make([]string, 0)
		for i, n := 0, len(tokRunes); i < n; {
			matched := false
			for _, piece := range arpaPieces {
				pr := []rune(piece)
				if !hasRunePrefix(tokRunes[i:], pr) {
					continue
				}
				if _, ok := arpaValid[piece]; ok {
					seg = append(seg, piece)
				} else if _, ok := arpaVowels[piece]; ok {
					seg = append(seg, piece+"0")
				} else if fix, ok := arpaFix[piece]; ok {
					seg = append(seg, fix...)
				}
				i += len(pr)
				matched = true
				break
			}
			if !matched {
				i++
			}
		}
		out = append(out, seg...)
	}
	cleaned := make([]string, 0, len(out))
	for _, tok := range out {
		if tok == "/" && (len(cleaned) == 0 || cleaned[len(cleaned)-1] == "/") {
			continue
		}
		cleaned = append(cleaned, tok)
	}
	for len(cleaned) > 0 && cleaned[len(cleaned)-1] == "/" {
		cleaned = cleaned[:len(cleaned)-1]
	}
	return strings.Join(cleaned, " ")
}
