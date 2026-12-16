package unig2p

import (
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

const wsChars = `\t\n\v\f\r \x{001c}-\x{001f}\x{0085}\x{00a0}\x{1680}\x{2000}-\x{200a}\x{2028}\x{2029}\x{202f}\x{205f}\x{3000}`
const wsPattern = `[` + wsChars + `]`

var (
	fullwidthReplacer = strings.NewReplacer(
		"０", "0", "１", "1", "２", "2", "３", "3", "４", "4",
		"５", "5", "６", "6", "７", "7", "８", "8", "９", "9",
		"％", "%", "＄", "$",
	)
	zhPunctTranslator = strings.NewReplacer(
		",", "，", ".", "。", "!", "！", "?", "？", ":", "：", ";", "；",
	)
	zhPunctSpaceRe = regexp.MustCompile(`[ \t]*([，。！？：；])[ \t]*`)
	zhLatinRe      = regexp.MustCompile(`[A-Za-z0-9]*[A-Za-z][A-Za-z0-9]*`)
)

const zhNumPattern = `(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?`

var (
	zhNumRe    = regexp.MustCompile(zhNumPattern)
	zhPctRe    = regexp.MustCompile(`(` + zhNumPattern + `)` + wsPattern + `*[%％]`)
	zhDollarRe = regexp.MustCompile(`\$` + wsPattern + `*(` + zhNumPattern + `)`)
	zhYenRe    = regexp.MustCompile(`[¥￥]` + wsPattern + `*(` + zhNumPattern + `)`)
	zhEuroRe   = regexp.MustCompile(`€` + wsPattern + `*(` + zhNumPattern + `)`)
	zhPoundRe  = regexp.MustCompile(`£` + wsPattern + `*(` + zhNumPattern + `)`)
	zhTimeRe   = regexp.MustCompile(`([0-9]{1,2}):([0-9]{2})`)
	zhYearRe   = regexp.MustCompile(`([0-9]{4})年`)

	zhDigits = []rune("零一二三四五六七八九")
)

type regexMatch struct {
	start  int
	end    int
	full   string
	groups []string
	starts []int
	ends   []int
}

func (m regexMatch) group(i int) string {
	if i < 0 || i >= len(m.groups) {
		return ""
	}
	return m.groups[i]
}

func (m regexMatch) groupStart(i int) int {
	if i < 0 || i >= len(m.starts) {
		return -1
	}
	return m.starts[i]
}

func (m regexMatch) groupEnd(i int) int {
	if i < 0 || i >= len(m.ends) {
		return -1
	}
	return m.ends[i]
}

// replaceRegex mirrors Python's re.sub leftmost non-overlapping replacement
// while allowing boundary predicates that Go's RE2 syntax cannot express.
func replaceRegex(text string, re *regexp.Regexp, accept func(string, regexMatch) bool, repl func(string, regexMatch) string) string {
	var b strings.Builder
	pos, last := 0, 0
	for pos <= len(text) {
		loc := re.FindStringSubmatchIndex(text[pos:])
		if loc == nil {
			break
		}
		start, end := pos+loc[0], pos+loc[1]
		groups := make([]string, len(loc)/2)
		starts := make([]int, len(loc)/2)
		ends := make([]int, len(loc)/2)
		for i := range groups {
			a, z := loc[2*i], loc[2*i+1]
			if a < 0 || z < 0 {
				starts[i], ends[i] = -1, -1
				groups[i] = ""
				continue
			}
			starts[i], ends[i] = pos+a, pos+z
			groups[i] = text[pos+a : pos+z]
		}
		m := regexMatch{start: start, end: end, full: text[start:end], groups: groups, starts: starts, ends: ends}
		ok := accept == nil || accept(text, m)
		if ok {
			b.WriteString(text[last:start])
			if repl != nil {
				b.WriteString(repl(text, m))
			} else {
				b.WriteString(m.full)
			}
			last = end
			pos = end
			continue
		}
		_, size := utf8.DecodeRuneInString(text[start:])
		if size < 1 {
			size = 1
		}
		pos = start + size
	}
	if last < len(text) {
		b.WriteString(text[last:])
	}
	return b.String()
}

func isUnicodeDigit(r rune) bool {
	return unicode.Is(unicode.Nd, r)
}

func beforeNotDigit(text string, idx int) bool {
	if idx <= 0 {
		return true
	}
	r, _ := utf8.DecodeLastRuneInString(text[:idx])
	return !isUnicodeDigit(r)
}

func afterNotDigit(text string, idx int) bool {
	if idx >= len(text) {
		return true
	}
	r, _ := utf8.DecodeRuneInString(text[idx:])
	return !isUnicodeDigit(r)
}

func beforeNotDigitHyphen(text string, idx int) bool {
	if idx <= 0 {
		return true
	}
	r, _ := utf8.DecodeLastRuneInString(text[:idx])
	return !isUnicodeDigit(r) && r != '-'
}

func afterNotDigitHyphen(text string, idx int) bool {
	if idx >= len(text) {
		return true
	}
	r, _ := utf8.DecodeRuneInString(text[idx:])
	return !isUnicodeDigit(r) && r != '-'
}

func beforeNotDigitDotComma(text string, idx int) bool {
	if idx <= 0 {
		return true
	}
	r, _ := utf8.DecodeLastRuneInString(text[:idx])
	return !isUnicodeDigit(r) && r != '.' && r != ','
}

func isASCIIAlnum(b byte) bool {
	return (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z')
}

func normalizeForG2P(text, lang, fmtName string, overrides []OverrideRule) string {
	if text == "" {
		return text
	}
	if !shouldProcessNorm(text, lang, fmtName) {
		return text
	}
	if len(overrides) == 0 {
		return normalizeSegment(text, lang, fmtName)
	}
	rules := make([]OverrideRule, 0, len(overrides))
	for _, r := range overrides {
		if r.Surface != "" {
			rules = append(rules, r)
		}
	}
	if len(rules) == 0 {
		return normalizeSegment(text, lang, fmtName)
	}
	sort.SliceStable(rules, func(i, j int) bool {
		return utf8.RuneCountInString(rules[i].Surface) > utf8.RuneCountInString(rules[j].Surface)
	})
	var parts []string
	bufStart := 0
	for i := 0; i < len(text); {
		hit := -1
		for k := range rules {
			if strings.HasPrefix(text[i:], rules[k].Surface) {
				hit = k
				break
			}
		}
		if hit >= 0 {
			if i > bufStart {
				parts = append(parts, normalizeSegment(text[bufStart:i], lang, fmtName))
			}
			parts = append(parts, rules[hit].Surface)
			i += len(rules[hit].Surface)
			bufStart = i
		} else {
			_, size := utf8.DecodeRuneInString(text[i:])
			if size <= 0 {
				size = 1
			}
			i += size
		}
	}
	if bufStart < len(text) {
		parts = append(parts, normalizeSegment(text[bufStart:], lang, fmtName))
	}
	return strings.Join(parts, "")
}

func shouldProcessNorm(text, lang, fmtName string) bool {
	const triggerChars = "0123456789０１２３４５６７８９%％$€£¥￥＄@"
	if strings.Contains(text, "://") || strings.ContainsAny(text, triggerChars) {
		return true
	}
	return lang == "zh" && (fmtName == "pinyin" || fmtName == "pinyin_pron") && strings.ContainsAny(text, ",.!?;:")
}

func normalizeSegment(seg, lang, fmtName string) string {
	if seg == "" {
		return seg
	}
	if lang == "zh" && (fmtName == "pinyin" || fmtName == "pinyin_pron") {
		return normalizeZh(seg)
	}
	if lang == "ja" && (fmtName == "kana" || fmtName == "kana_pron" || fmtName == "kana_accent") {
		return normalizeJa(seg)
	}
	if lang == "en" {
		return normalizeEn(seg)
	}
	return seg
}

func translateDigits(s string) string {
	return fullwidthReplacer.Replace(s)
}

func isASCIINumByte(b byte) bool { return b >= '0' && b <= '9' }

func intToZH(n int64) string {
	if n < 0 {
		return "负" + intToZH(-n)
	}
	if n == 0 {
		return string(zhDigits[0])
	}
	if n >= 100_000_000 {
		high, rest := n/100_000_000, n%100_000_000
		out := intToZH(high) + "亿"
		if rest > 0 {
			if rest < 10_000_000 {
				out += string(zhDigits[0])
			}
			out += intToZH(rest)
		}
		return out
	}
	if n >= 10_000 {
		high, rest := n/10_000, n%10_000
		out := intToZH(high) + "万"
		if rest > 0 {
			if rest < 1_000 {
				out += string(zhDigits[0])
			}
			out += intToZH(rest)
		}
		return out
	}
	out := ""
	zeroPending := false
	units := []struct {
		unit int64
		name string
	}{{1000, "千"}, {100, "百"}, {10, "十"}, {1, ""}}
	for _, u := range units {
		if u.unit == 1 {
			if n > 0 {
				if zeroPending && out != "" {
					out += string(zhDigits[0])
				}
				out += string(zhDigits[n])
			}
			break
		}
		digit := n / u.unit
		n %= u.unit
		if digit > 0 {
			if zeroPending && out != "" {
				out += string(zhDigits[0])
			}
			if !(u.unit == 10 && digit == 1 && out == "") {
				out += string(zhDigits[digit])
			}
			out += u.name
			zeroPending = false
		} else if out != "" {
			zeroPending = true
		}
	}
	return out
}

func zhNumber(token string) string {
	token = strings.ReplaceAll(token, ",", "")
	if strings.Contains(token, ".") {
		integer, frac, _ := strings.Cut(token, ".")
		var fb strings.Builder
		for _, ch := range frac {
			if ch >= '0' && ch <= '9' {
				fb.WriteRune(zhDigits[ch-'0'])
			}
		}
		n, err := strconv.ParseInt(integer, 10, 64)
		if err != nil {
			return token
		}
		return intToZH(n) + "点" + fb.String()
	}
	n, err := strconv.ParseInt(token, 10, 64)
	if err != nil {
		return token
	}
	return intToZH(n)
}

func zhTimeRepl(m regexMatch) string {
	hour, _ := strconv.Atoi(m.group(1))
	minuteRaw := m.group(2)
	minute, _ := strconv.Atoi(minuteRaw)
	out := intToZH(int64(hour)) + "点"
	if minute == 0 {
		return out
	}
	if strings.HasPrefix(minuteRaw, "0") {
		out += string(zhDigits[0]) + string(zhDigits[minute])
	} else {
		out += intToZH(int64(minute))
	}
	return out + "分"
}

func normalizeZhPlain(seg string) string {
	seg = replaceRegex(seg, zhPctRe, nil, func(_ string, m regexMatch) string {
		return "百分之" + zhNumber(m.group(1))
	})
	seg = replaceRegex(seg, zhDollarRe, nil, func(_ string, m regexMatch) string {
		return zhNumber(m.group(1)) + "美元"
	})
	seg = replaceRegex(seg, zhYenRe, nil, func(_ string, m regexMatch) string {
		return zhNumber(m.group(1)) + "元"
	})
	seg = replaceRegex(seg, zhEuroRe, nil, func(_ string, m regexMatch) string {
		return zhNumber(m.group(1)) + "欧元"
	})
	seg = replaceRegex(seg, zhPoundRe, nil, func(_ string, m regexMatch) string {
		return zhNumber(m.group(1)) + "英镑"
	})
	seg = replaceRegex(seg, zhTimeRe,
		func(text string, m regexMatch) bool {
			return beforeNotDigit(text, m.start) && afterNotDigit(text, m.end)
		},
		func(_ string, m regexMatch) string { return zhTimeRepl(m) },
	)
	seg = replaceRegex(seg, zhYearRe,
		func(text string, m regexMatch) bool { return beforeNotDigit(text, m.start) },
		func(_ string, m regexMatch) string {
			var b strings.Builder
			for _, ch := range m.group(1) {
				if ch >= '0' && ch <= '9' {
					b.WriteRune(zhDigits[ch-'0'])
				}
			}
			b.WriteString("年")
			return b.String()
		},
	)
	seg = replaceRegex(seg, zhNumRe, nil, func(_ string, m regexMatch) string {
		return zhNumber(m.group(0))
	})
	seg = zhPunctTranslator.Replace(seg)
	seg = zhPunctSpaceRe.ReplaceAllString(seg, "$1")
	return seg
}

func normalizeZh(seg string) string {
	seg = translateDigits(seg)
	var out strings.Builder
	last := 0
	for _, loc := range zhLatinRe.FindAllStringIndex(seg, -1) {
		if loc[0] > last {
			out.WriteString(normalizeZhPlain(seg[last:loc[0]]))
		}
		out.WriteString(seg[loc[0]:loc[1]])
		last = loc[1]
	}
	if last < len(seg) {
		out.WriteString(normalizeZhPlain(seg[last:]))
	}
	return out.String()
}

var (
	jaDigits  = []string{"ぜろ", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"}
	jaUnitMap = map[string]string{
		"ml": "ミリリットル", "km": "キロメートル", "cm": "センチメートル",
		"mm": "ミリメートル", "kg": "キログラム", "mg": "ミリグラム",
		"gb": "ギガバイト", "mb": "メガバイト", "kb": "キロバイト", "tb": "テラバイト",
		"hz": "ヘルツ", "khz": "キロヘルツ", "mhz": "メガヘルツ", "ghz": "ギガヘルツ",
		"ms": "ミリセカンド",
	}
	jaPhoneRe  = regexp.MustCompile(`(0[0-9]{1,3}-[0-9]{2,4}-[0-9]{3,4})`)
	jaPostalRe = regexp.MustCompile(`〒?` + wsPattern + `*([0-9]{3})-([0-9]{4})`)
	jaEmailRe  = regexp.MustCompile(`[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]+`)
	jaURLRe    = regexp.MustCompile(`https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%|-]+`)
	jaPctRe    = regexp.MustCompile(`([0-9]+(?:\.[0-9]+)?)` + wsPattern + `*[%％](引き|引)?`)
	jaUnitRe   = regexp.MustCompile(`(?i)((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)[ \t]*(ml|km|cm|mm|kg|GB|MB|KB|TB|kHz|MHz|GHz|Hz|mg|ms)`)
)

func jaIntToKana(n int64) string {
	if n == 0 {
		return "ぜろ"
	}
	if n >= 100_000_000 {
		high, rest := n/100_000_000, n%100_000_000
		out := jaIntToKana(high) + "おく"
		if rest > 0 {
			out += jaIntToKana(rest)
		}
		return out
	}
	if n >= 10_000 {
		high, rest := n/10_000, n%10_000
		out := jaIntToKana(high) + "まん"
		if rest > 0 {
			out += jaIntToKana(rest)
		}
		return out
	}
	out := ""
	digit := n / 1000
	n %= 1000
	if digit > 0 {
		out += [...]string{"", "せん", "にせん", "さんぜん", "よんせん", "ごせん", "ろくせん", "ななせん", "はっせん", "きゅうせん"}[digit]
	}
	digit = n / 100
	n %= 100
	if digit > 0 {
		out += [...]string{"", "ひゃく", "にひゃく", "さんびゃく", "よんひゃく", "ごひゃく", "ろっぴゃく", "ななひゃく", "はっぴゃく", "きゅうひゃく"}[digit]
	}
	digit = n / 10
	n %= 10
	if digit > 0 {
		if digit == 1 {
			out += "じゅう"
		} else {
			out += jaDigits[digit] + "じゅう"
		}
	}
	if n > 0 {
		out += jaDigits[n]
	}
	return out
}

func jaNumberToKana(token string) string {
	token = strings.ReplaceAll(token, ",", "")
	if strings.Contains(token, ".") {
		integer, frac, _ := strings.Cut(token, ".")
		n, err := strconv.ParseInt(integer, 10, 64)
		if err != nil {
			return token
		}
		var fb strings.Builder
		for _, ch := range frac {
			if ch >= '0' && ch <= '9' {
				fb.WriteString(jaDigits[ch-'0'])
			}
		}
		return jaIntToKana(n) + "てん" + fb.String()
	}
	n, err := strconv.ParseInt(token, 10, 64)
	if err != nil {
		return token
	}
	return jaIntToKana(n)
}

func jaDigitReading(digits, zero string) string {
	var b strings.Builder
	for _, r := range digits {
		if r == '0' {
			b.WriteString(zero)
		} else if r >= '1' && r <= '9' {
			b.WriteString(jaDigits[r-'0'])
		}
	}
	return b.String()
}

func jaSpellSymbols(text string) string {
	return strings.NewReplacer(
		".", "ドット", "_", "アンダーバー", "-", "ハイフン",
		"+", "プラス", "%", "パーセント", "@", "アット",
	).Replace(text)
}

func jaEmailRepl(email string) string {
	local, domain, _ := strings.Cut(email, "@")
	return jaSpellSymbols(local) + "アット" + jaSpellSymbols(domain)
}

func jaURLRepl(url string) string {
	prefix := ""
	rest := url
	if strings.HasPrefix(url, "https://") {
		prefix, rest = "エイチティーティーピーエス", url[len("https://"):]
	} else if strings.HasPrefix(url, "http://") {
		prefix, rest = "エイチティーティーピー", url[len("http://"):]
	}
	rest = strings.NewReplacer(
		".", "ドット", "/", "スラッシュ", ":", "コロン", "?", "クエスチョン",
		"=", "イコール", "&", "アンド", "_", "アンダーバー", "-", "ハイフン",
		"%", "パーセント", "#", "シャープ", "~", "チルダ", "@", "アット",
		"$", "ドル", "+", "プラス", "*", "アスタリスク", "!", "エクスクラメーション",
		",", "カンマ", ";", "セミコロン",
	).Replace(rest)
	if rest != "" {
		return prefix + " " + rest
	}
	return prefix
}

func jaPhoneRepl(phone string) string {
	groups := strings.Split(phone, "-")
	parts := make([]string, len(groups))
	for i, g := range groups {
		parts[i] = jaDigitReading(g, "ぜろ")
	}
	return strings.Join(parts, " の ")
}

func jaPostalRepl(first, second string) string {
	return jaDigitReading(first, "まる") + " の " + jaDigitReading(second, "まる")
}

func jaPctRepl(number, suffix string) string {
	out := jaNumberToKana(number) + " パーセント"
	if suffix != "" {
		out += "びき"
	}
	return out
}

func normalizeJa(seg string) string {
	seg = translateDigits(seg)
	var protected []string
	protect := func(value string) string {
		token := "\x00" + strconv.Itoa(len(protected)) + "\x00"
		protected = append(protected, value)
		return token
	}
	seg = replaceRegex(seg, jaEmailRe, nil, func(_ string, m regexMatch) string {
		return protect(jaEmailRepl(m.full))
	})
	seg = replaceRegex(seg, jaURLRe, nil, func(_ string, m regexMatch) string {
		return protect(jaURLRepl(m.full))
	})
	seg = replaceRegex(seg, jaPhoneRe, func(text string, m regexMatch) bool {
		return beforeNotDigitHyphen(text, m.start) && afterNotDigitHyphen(text, m.end)
	}, func(_ string, m regexMatch) string {
		return jaPhoneRepl(m.group(1))
	})
	seg = replaceRegex(seg, jaPostalRe, func(text string, m regexMatch) bool {
		return beforeNotDigitHyphen(text, m.groupStart(1)) && afterNotDigitHyphen(text, m.groupEnd(2))
	}, func(_ string, m regexMatch) string {
		return jaPostalRepl(m.group(1), m.group(2))
	})
	seg = replaceRegex(seg, jaPctRe, nil, func(_ string, m regexMatch) string {
		return jaPctRepl(m.group(1), m.group(2))
	})
	seg = replaceRegex(seg, jaUnitRe, func(text string, m regexMatch) bool {
		if !beforeNotDigitDotComma(text, m.groupStart(1)) {
			return false
		}
		if m.end < len(text) && isASCIIAlnum(text[m.end]) {
			return false
		}
		return true
	}, func(text string, m regexMatch) string {
		number := strings.ReplaceAll(m.group(1), ".", "てん")
		unit := jaUnitMap[strings.ToLower(m.group(2))]
		prefix := ""
		if m.start > 0 {
			prev, _ := utf8.DecodeLastRuneInString(text[:m.start])
			if !unicode.IsSpace(prev) {
				prefix = " "
			}
		}
		return prefix + number + unit
	})
	var b strings.Builder
	for i := 0; i < len(seg); i++ {
		if seg[i] == '.' && i > 0 && i+1 < len(seg) && isASCIINumByte(seg[i-1]) && isASCIINumByte(seg[i+1]) {
			b.WriteString("てん")
		} else {
			b.WriteByte(seg[i])
		}
	}
	seg = b.String()
	for idx, value := range protected {
		seg = strings.ReplaceAll(seg, "\x00"+strconv.Itoa(idx)+"\x00", value)
	}
	return seg
}

var (
	enEmailRe   = regexp.MustCompile(`[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]+`)
	enURLRe     = regexp.MustCompile(`https?://[^` + wsChars + `]+`)
	enDollarRe  = regexp.MustCompile(`\$` + wsPattern + `*(` + zhNumPattern + `)`)
	enPoundRe   = regexp.MustCompile(`£` + wsPattern + `*(` + zhNumPattern + `)`)
	enEuroRe    = regexp.MustCompile(`€` + wsPattern + `*(` + zhNumPattern + `)`)
	enYenRe     = regexp.MustCompile(`[¥￥]` + wsPattern + `*(` + zhNumPattern + `)`)
	enPctRe     = regexp.MustCompile(`(` + zhNumPattern + `)` + wsPattern + `*[%％]`)
	enTimeRe    = regexp.MustCompile(`([0-9]{1,2}):([0-9]{2})`)
	enDecimalRe = regexp.MustCompile(`([0-9]+(?:\.[0-9]+)+)`)
)

func enCurrencyRepl(number, singular, plural string) string {
	raw := strings.ReplaceAll(number, ",", "")
	unit := plural
	if raw == "1" {
		unit = singular
	}
	return raw + " " + unit
}

func splitRuneStrings(s string) []string {
	out := make([]string, 0, utf8.RuneCountInString(s))
	for _, r := range s {
		out = append(out, string(r))
	}
	return out
}

func normalizeEn(seg string) string {
	seg = translateDigits(seg)
	var protected []string
	protect := func(value string) string {
		token := "\x00" + strconv.Itoa(len(protected)) + "\x00"
		protected = append(protected, value)
		return token
	}
	seg = replaceRegex(seg, enEmailRe, nil, func(_ string, m regexMatch) string {
		local, domain, _ := strings.Cut(m.full, "@")
		local = strings.ReplaceAll(local, ".", " dot ")
		domain = strings.ReplaceAll(domain, ".", " dot ")
		return protect(local + " at " + domain)
	})
	seg = replaceRegex(seg, enURLRe, nil, func(_ string, m regexMatch) string {
		url := m.full
		url = strings.ReplaceAll(url, "https://", "https ")
		url = strings.ReplaceAll(url, "http://", "http ")
		url = strings.ReplaceAll(url, ".", " dot ")
		url = strings.ReplaceAll(url, "/", " slash ")
		url = strings.ReplaceAll(url, ":", " colon ")
		url = strings.ReplaceAll(url, "?", " question mark ")
		url = strings.ReplaceAll(url, "&", " and ")
		url = strings.ReplaceAll(url, "=", " equals ")
		return protect(url)
	})
	seg = replaceRegex(seg, enDollarRe, nil, func(_ string, m regexMatch) string {
		return enCurrencyRepl(m.group(1), "dollar", "dollars")
	})
	seg = replaceRegex(seg, enPoundRe, nil, func(_ string, m regexMatch) string {
		return enCurrencyRepl(m.group(1), "pound", "pounds")
	})
	seg = replaceRegex(seg, enEuroRe, nil, func(_ string, m regexMatch) string {
		return enCurrencyRepl(m.group(1), "euro", "euros")
	})
	seg = replaceRegex(seg, enYenRe, nil, func(_ string, m regexMatch) string {
		return enCurrencyRepl(m.group(1), "yen", "yen")
	})
	seg = replaceRegex(seg, enPctRe, nil, func(_ string, m regexMatch) string {
		return strings.ReplaceAll(m.group(1), ",", "") + " percent"
	})
	seg = replaceRegex(seg, enTimeRe, func(text string, m regexMatch) bool {
		return beforeNotDigit(text, m.start) && afterNotDigit(text, m.end)
	}, func(_ string, m regexMatch) string {
		return m.group(1) + " " + m.group(2)
	})
	seg = replaceRegex(seg, enDecimalRe,
		func(text string, m regexMatch) bool {
			if m.start > 0 {
				prev, _ := utf8.DecodeLastRuneInString(text[:m.start])
				if isUnicodeDigit(prev) || prev == '.' {
					return false
				}
			}
			if m.end < len(text) {
				r, size := utf8.DecodeRuneInString(text[m.end:])
				if isUnicodeDigit(r) {
					return false
				}
				if r == '.' && m.end+size < len(text) {
					r2, _ := utf8.DecodeRuneInString(text[m.end+size:])
					if isUnicodeDigit(r2) {
						return false
					}
				}
			}
			return true
		},
		func(_ string, m regexMatch) string {
			parts := strings.Split(m.group(1), ".")
			out := parts[0]
			for _, part := range parts[1:] {
				out += " point " + strings.Join(splitRuneStrings(part), " ")
			}
			return out
		},
	)
	for idx, value := range protected {
		seg = strings.ReplaceAll(seg, "\x00"+strconv.Itoa(idx)+"\x00", value)
	}
	return seg
}
