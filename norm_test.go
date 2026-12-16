package unig2p

import "testing"

func TestNormalizeForG2PMatchesPython(t *testing.T) {
	cases := []struct{ lang, fmtName, in, want string }{
		{"zh", "pinyin", "2026年12月5日，价格是1,980元，涨了25%。", "二零二六年十二月五日，价格是一千九百八十元，涨了百分之二十五。"},
		{"zh", "pinyin", "$12.50 ¥100 €5 £3 12:30 12:05 12:00", "十二点五零美元 一百元 五欧元 三英镑 十二点三十分 十二点零五分 十二点"},
		{"zh", "pinyin", "5G iPhone 15 OpenAI 用 3.5 和 1,234,567 个", "5G iPhone 十五 OpenAI 用 三点五 和 一百二十三万四千五百六十七 个"},
		{"zh", "pinyin", "中文，标点！测试？分号；冒号：", "中文，标点！测试？分号；冒号："},
		{"zh", "pinyin", "２０２６年１２月５日，价格５０％", "二零二六年十二月五日，价格百分之五十"},
		{"ja", "kana", "2026年12月5日に3.5km歩いて、50%引きで1,980円です。", "2026年12月5日に 3てん5キロメートル歩いて、ごじゅう パーセントびきで1,980円です。"},
		{"ja", "kana_pron", "〒123-4567 と 090-1234-5678 と 03-1234-5678", "いちにさん の よんごろくなな と ぜろきゅうぜろ の いちにさんよん の ごろくななはち と ぜろさん の いちにさんよん の ごろくななはち"},
		{"ja", "kana_pron", "info@example.com https://example.com/a?b=1", "infoアットexampleドットcom エイチティーティーピーエス exampleドットcomスラッシュaクエスチョンbイコール1"},
		{"ja", "kana_pron", "50%と5%引きと1,000mlと3.5km", "ごじゅう パーセントとご パーセントびきと 1,000ミリリットルと 3てん5キロメートル"},
		{"ja", "kana_pron", "1234円 3.5 2026年 1123-4567", "1234円 3てん5 2026年 1123-4567"},
		{"ja", "kana_accent", "２０２６年１２月５日 ５０％", "2026年12月5日 ごじゅう パーセント"},
		{"en", "ipa", "It costs $12.50, about 25% off at 12:30 on 2026-12-05.", "It costs 12 point 5 0 dollars, about 25 percent off at 12 30 on 2026-12-05."},
		{"en", "arpabet", "test@example.com https://example.com/a?b=1", "test at example dot com https example dot com slash a question mark b equals 1"},
		{"en", "ipa", "£3 €5 ¥100 $1 $2 1.2.3 3.14 1,000 items", "3 pounds 5 euros 100 yen 1 dollar 2 dollars 1 point 2 point 3 3 point 1 4 1,000 items"},
		{"en", "ipa", "２０２６年 ３．５ ５０％", "2026年 3．5 50 percent"},
		{"ko", "ipa", "안녕하세요. 오늘 날씨가 좋네요.", "안녕하세요. 오늘 날씨가 좋네요."},
	}
	for _, tc := range cases {
		if got := normalizeForG2P(tc.in, tc.lang, tc.fmtName, nil); got != tc.want {
			t.Errorf("normalize(%s,%s,%q) = %q, want %q", tc.lang, tc.fmtName, tc.in, got, tc.want)
		}
	}
}

func TestRepairARPAbetMatchesPython(t *testing.T) {
	cases := []struct{ in, want string }{
		{"", ""},
		{"AA", "AA0"},
		{"aa", "AA0"},
		{"AA0", "AA0"},
		{"KY", "K Y"},
		{"KH", "K"},
		{"LAH0", "L AH0"},
		{"SHY", "SH Y"},
		{"Y0", "Y"},
		{"X", "K S"},
		{"J", "JH"},
		{"H", "HH"},
		{"C", "K"},
		{"Q", "K"},
		{"NY", "N Y"},
		{"SY", "S Y"},
		{"EE1", "IY1"},
		{"EA2", "IY2"},
		{"AR0", "AA0 R"},
		{"A1", "AH1"},
		{"I2", "IH2"},
		{"O0", "OW0"},
		{"U2", "UH2"},
		{"P AY1 T AO2 R KH / AH0 N D / Z AH0 N D AE1 M AH0 N .", "P AY1 T AO2 R K / AH0 N D / Z AH0 N D AE1 M AH0 N ."},
		{"??", "? ?"},
	}
	for _, tc := range cases {
		if got := repairARPAbet(tc.in); got != tc.want {
			t.Errorf("repairARPAbet(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}
