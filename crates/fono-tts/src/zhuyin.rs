// SPDX-License-Identifier: GPL-3.0-only
//! Zhuyin (Bopomofo) front end for Kokoro `v1.1-zh` (feature `tts-local`).
//!
//! Kokoro's Chinese model is not trained on IPA or on pinyin syllables. Its
//! vocabulary is the Bopomofo alphabet: an initial, a final, and a separate
//! tone digit, with a handful of compact single-character tokens for the
//! zero-initial finals (`iao` → 要, `iong` → 用, …). This module turns the
//! readings produced by [`crate::pinyin`] into those tokens.
//!
//! Tone sandhi comes first: 不 before a fourth tone becomes second, 一 before
//! a fourth or neutral tone becomes second and before anything else becomes
//! fourth, and in a run of adjacent third tones every syllable but the last
//! becomes second. Erhua is not applied.

use crate::pinyin::Reading;

/// Kokoro `v1.1-zh`'s fixed token vocabulary, transcribed from the upstream
/// `hexgrad/Kokoro-82M-v1.1-zh` `config.json`. Id 0 (`$`) is the boundary
/// token and is supplied by the engine, so it is absent here.
#[rustfmt::skip]
pub const BOPOMOFO_VOCAB: &[(char, i64)] = &[
    (';', 1), (':', 2), (',', 3), ('.', 4), ('!', 5), ('?', 6),
    ('/', 7), ('—', 9), ('…', 10), ('"', 11), ('(', 12), (')', 13),
    ('“', 14), ('”', 15), (' ', 16), ('̃', 17), ('ʣ', 18), ('ʥ', 19),
    ('ʦ', 20), ('ʨ', 21), ('ᵝ', 22), ('ㄓ', 23), ('A', 24), ('I', 25),
    ('ㄅ', 30), ('O', 31), ('ㄆ', 32), ('Q', 33), ('R', 34), ('S', 35),
    ('T', 36), ('ㄇ', 37), ('ㄈ', 38), ('W', 39), ('ㄉ', 40), ('Y', 41),
    ('ᵊ', 42), ('a', 43), ('b', 44), ('c', 45), ('d', 46), ('e', 47),
    ('f', 48), ('ㄊ', 49), ('h', 50), ('i', 51), ('j', 52), ('k', 53),
    ('l', 54), ('m', 55), ('n', 56), ('o', 57), ('p', 58), ('q', 59),
    ('r', 60), ('s', 61), ('t', 62), ('u', 63), ('v', 64), ('w', 65),
    ('x', 66), ('y', 67), ('z', 68), ('ɑ', 69), ('ɐ', 70), ('ɒ', 71),
    ('æ', 72), ('ㄋ', 73), ('ㄌ', 74), ('β', 75), ('ɔ', 76), ('ɕ', 77),
    ('ç', 78), ('ㄍ', 79), ('ɖ', 80), ('ð', 81), ('ʤ', 82), ('ə', 83),
    ('ㄎ', 84), ('ㄦ', 85), ('ɛ', 86), ('ɜ', 87), ('ㄏ', 88), ('ㄐ', 89),
    ('ɟ', 90), ('ㄑ', 91), ('ɡ', 92), ('ㄒ', 93), ('ㄔ', 94), ('ㄕ', 95),
    ('ㄗ', 96), ('ㄘ', 97), ('ㄙ', 98), ('月', 99), ('ㄚ', 100), ('ɨ', 101),
    ('ɪ', 102), ('ʝ', 103), ('ㄛ', 104), ('ㄝ', 105), ('ㄞ', 106), ('ㄟ', 107),
    ('ㄠ', 108), ('ㄡ', 109), ('ɯ', 110), ('ɰ', 111), ('ŋ', 112), ('ɳ', 113),
    ('ɲ', 114), ('ɴ', 115), ('ø', 116), ('ㄢ', 117), ('ɸ', 118), ('θ', 119),
    ('œ', 120), ('ㄣ', 121), ('ㄤ', 122), ('ɹ', 123), ('ㄥ', 124), ('ɾ', 125),
    ('ㄖ', 126), ('ㄧ', 127), ('ʁ', 128), ('ɽ', 129), ('ʂ', 130), ('ʃ', 131),
    ('ʈ', 132), ('ʧ', 133), ('ㄨ', 134), ('ʊ', 135), ('ʋ', 136), ('ㄩ', 137),
    ('ʌ', 138), ('ɣ', 139), ('ㄜ', 140), ('ㄭ', 141), ('χ', 142), ('ʎ', 143),
    ('十', 144), ('压', 145), ('言', 146), ('ʒ', 147), ('ʔ', 148), ('阳', 149),
    ('要', 150), ('阴', 151), ('应', 152), ('用', 153), ('又', 154), ('中', 155),
    ('ˈ', 156), ('ˌ', 157), ('ː', 158), ('穵', 159), ('外', 160), ('万', 161),
    ('ʰ', 162), ('王', 163), ('ʲ', 164), ('为', 165), ('文', 166), ('瓮', 167),
    ('我', 168), ('3', 169), ('5', 170), ('1', 171), ('2', 172), ('4', 173),
    ('元', 175), ('云', 176), ('ᵻ', 177),
];

/// Pinyin initial → Bopomofo initial. `y` and `w` are spelling initials for
/// zero-initial syllable finals, so they never map to a Bopomofo letter.
#[rustfmt::skip]
const INITIALS: &[(&str, &str)] = &[
    ("zh", "ㄓ"), ("ch", "ㄔ"), ("sh", "ㄕ"), ("b", "ㄅ"), ("p", "ㄆ"),
    ("m", "ㄇ"), ("f", "ㄈ"), ("d", "ㄉ"), ("t", "ㄊ"), ("n", "ㄋ"),
    ("l", "ㄌ"), ("g", "ㄍ"), ("k", "ㄎ"), ("h", "ㄏ"), ("j", "ㄐ"),
    ("q", "ㄑ"), ("x", "ㄒ"), ("r", "ㄖ"), ("z", "ㄗ"), ("c", "ㄘ"),
    ("s", "ㄙ"),
];

/// Bopomofo final → its token. The compact entries are single characters the
/// upstream tokenizer reserves for whole finals (`iao` → 要, `ong` → 中, …).
fn final_token(final_part: &str) -> Option<&'static str> {
    Some(match final_part {
        "a" => "ㄚ",
        "o" => "ㄛ",
        "e" => "ㄜ",
        "ie" => "ㄝ",
        "ai" => "ㄞ",
        "ei" => "ㄟ",
        "ao" => "ㄠ",
        "ou" => "ㄡ",
        "an" => "ㄢ",
        "en" => "ㄣ",
        "ang" => "ㄤ",
        "eng" => "ㄥ",
        "er" => "ㄦ",
        "i" => "ㄧ",
        "u" => "ㄨ",
        "v" => "ㄩ",
        "ii" => "ㄭ",
        "iii" => "十",
        "ve" => "月",
        "ia" => "压",
        "ian" => "言",
        "iang" => "阳",
        "iao" => "要",
        "in" => "阴",
        "ing" => "应",
        "iong" => "用",
        "iou" => "又",
        "ong" => "中",
        "ua" => "穵",
        "uai" => "外",
        "uan" => "万",
        "uang" => "王",
        "uei" => "为",
        "uen" => "文",
        "ueng" => "瓮",
        "uo" => "我",
        "van" => "元",
        "vn" => "云",
        _ => return None,
    })
}

/// Rewrite the orthographic pinyin final into the key `final_token` expects:
/// undo the `iu`/`ui`/`un` folds, drop the `y`/`w` spelling initials, and
/// fold `u` onto `ü` after `j`/`q`/`x`/`y`.
fn normalise_final(initial: &str, final_part: &str) -> Option<&'static str> {
    match initial {
        "y" => final_token(match final_part {
            "a" => "ia",
            "ao" => "iao",
            "an" => "ian",
            "ang" => "iang",
            "e" => "ie",
            "ong" => "iong",
            "ou" => "iou",
            "u" => "v",
            "ue" => "ve",
            "uan" => "van",
            "un" => "vn",
            other => other,
        }),
        "w" => final_token(match final_part {
            "a" => "ua",
            "ai" => "uai",
            "an" => "uan",
            "ang" => "uang",
            "ei" => "uei",
            "en" => "uen",
            "eng" => "ueng",
            "o" => "uo",
            other => other,
        }),
        "j" | "q" | "x" => final_token(match final_part {
            "u" => "v",
            "ue" => "ve",
            "uan" => "van",
            "un" => "vn",
            "iu" => "iou",
            other => other,
        }),
        _ if final_part == "i" && matches!(initial, "z" | "c" | "s") => final_token("ii"),
        _ if final_part == "i" && matches!(initial, "zh" | "ch" | "sh" | "r") => final_token("iii"),
        _ => final_token(match final_part {
            "iu" => "iou",
            "ui" => "uei",
            "un" => "uen",
            other => other,
        }),
    }
}

/// Encode one TONE3 syllable as `[initial?, final, tone]` Bopomofo tokens.
pub fn syllable_tokens(syllable: &str) -> Option<Vec<String>> {
    let tone = tone_of(syllable)?;
    // `嗯`/`呣` are stored as bare nasal "syllables" (`n2`, `m2`): pypinyin
    // reads the letter as the whole syllable, so `split_syllable` finds no
    // final. The model wants the nasal initial plus the tone digit.
    match syllable.trim_end_matches(|c: char| c.is_ascii_digit()) {
        "n" => return Some(vec!["ㄋ".into(), tone.to_string()]),
        "m" => return Some(vec!["ㄇ".into(), tone.to_string()]),
        _ => {}
    }
    let (initial, final_part, tone) = crate::pinyin::split_syllable(syllable)?;
    let mut tokens = Vec::with_capacity(3);
    match initial.as_str() {
        "Ø" | "y" | "w" => {}
        other => {
            let mapped = INITIALS.iter().find(|(p, _)| *p == other).map(|(_, b)| *b)?;
            tokens.push(mapped.to_string());
        }
    }
    tokens.push(normalise_final(&initial, &final_part)?.to_string());
    tokens.push(tone.to_string());
    Some(tokens)
}

/// The trailing tone digit of a TONE3 syllable.
fn tone_of(syllable: &str) -> Option<u8> {
    syllable.chars().next_back()?.to_digit(10).and_then(|t| u8::try_from(t).ok())
}

fn set_tone(syllable: &mut String, tone: u8) {
    syllable.pop();
    syllable.push(char::from(b'0' + tone));
}

/// Apply 不, 一 and third-tone sandhi in place over a reading sequence.
/// Literals break runs of adjacent syllables.
pub fn apply_tone_sandhi(readings: &mut [Reading]) {
    let tone_at = |rs: &[Reading], i: usize| match rs.get(i) {
        Some(Reading::Syllable { syllable, .. }) => tone_of(syllable),
        _ => None,
    };
    let source_at = |rs: &[Reading], i: usize| match rs.get(i) {
        Some(Reading::Syllable { source, .. }) => Some(*source),
        _ => None,
    };

    // 不 before a fourth tone becomes second (不要 → bu2 yao4).
    for i in 0..readings.len() {
        if source_at(readings, i) == Some('不')
            && tone_at(readings, i) == Some(4)
            && tone_at(readings, i + 1) == Some(4)
        {
            if let Some(Reading::Syllable { syllable, .. }) = readings.get_mut(i) {
                set_tone(syllable, 2);
            }
        }
    }

    // 一 before a fourth or neutral tone becomes second, before anything else
    // becomes fourth; an ordinal 第一 keeps the first tone.
    for i in 0..readings.len() {
        if source_at(readings, i) != Some('一') || tone_at(readings, i) != Some(1) {
            continue;
        }
        let Some(next) = tone_at(readings, i + 1) else { continue };
        let new_tone = if source_at(readings, i.checked_sub(1).unwrap_or(usize::MAX)) == Some('第')
        {
            1
        } else if next == 4 || next == 5 {
            2
        } else {
            4
        };
        if let Some(Reading::Syllable { syllable, .. }) = readings.get_mut(i) {
            set_tone(syllable, new_tone);
        }
    }

    // In a run of adjacent third tones, every syllable but the last becomes
    // second (你好 → ni2 hao3, 我很好 → wo2 hen2 hao3).
    let mut i = 0;
    while i < readings.len() {
        if tone_at(readings, i) != Some(3) {
            i += 1;
            continue;
        }
        let start = i;
        while tone_at(readings, i + 1) == Some(3) {
            i += 1;
        }
        for j in start..i {
            if let Some(Reading::Syllable { syllable, .. }) = readings.get_mut(j) {
                set_tone(syllable, 2);
            }
        }
        i += 1;
    }
}

/// Normalise a literal token onto the model's vocabulary. CJK punctuation is
/// folded to its ASCII form; anything the model does not know is dropped.
fn literal_token(token: &str) -> Option<String> {
    let mut chars = token.chars();
    let c = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    let mapped = match c {
        '，' | '、' => ',',
        '。' | '．' => '.',
        '！' => '!',
        '？' => '?',
        '：' => ':',
        '；' => ';',
        '「' | '『' | '《' | '【' => '“',
        '」' | '』' | '》' | '】' => '”',
        '（' => '(',
        '）' => ')',
        other => other,
    };
    BOPOMOFO_VOCAB.iter().any(|(known, _)| *known == mapped).then(|| mapped.to_string())
}

/// Encode readings into Kokoro `v1.1-zh` token strings. `apply_tone_sandhi`
/// must run first.
#[must_use]
pub fn encode(readings: &[Reading]) -> Vec<String> {
    static WARN_SYLLABLE: std::sync::Once = std::sync::Once::new();
    let mut out = Vec::new();
    for reading in readings {
        match reading {
            Reading::Syllable { syllable, .. } => {
                if let Some(tokens) = syllable_tokens(syllable) {
                    out.extend(tokens);
                } else {
                    WARN_SYLLABLE.call_once(|| {
                        tracing::warn!(
                            "a pinyin syllable has no Bopomofo encoding; dropping such \
                             syllables (logged once)"
                        );
                    });
                }
            }
            Reading::Literal(token) => {
                if let Some(token) = literal_token(token) {
                    out.push(token);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syl(text: &str, source: char) -> Reading {
        Reading::Syllable { syllable: text.into(), source }
    }

    fn tokens(syllable: &str) -> Vec<String> {
        syllable_tokens(syllable).unwrap_or_else(|| panic!("{syllable} must encode"))
    }

    fn sandhi(readings: &mut [Reading]) -> Vec<String> {
        apply_tone_sandhi(readings);
        readings
            .iter()
            .filter_map(|r| match r {
                Reading::Syllable { syllable, .. } => Some(syllable.clone()),
                Reading::Literal(_) => None,
            })
            .collect()
    }

    #[test]
    fn vocab_has_no_duplicate_chars_or_ids() {
        let mut chars = std::collections::HashSet::new();
        let mut ids = std::collections::HashSet::new();
        for &(c, i) in BOPOMOFO_VOCAB {
            assert!(chars.insert(c), "duplicate char {c:?}");
            assert!(ids.insert(i), "duplicate id {i}");
        }
        assert_eq!(BOPOMOFO_VOCAB.len(), 171, "upstream config.json vocab (id 0 is the boundary)");
        for c in ['ㄓ', 'ㄭ', '十', '月', '中', '1', '2', '3', '4', '5'] {
            assert!(chars.contains(&c), "vocab missing {c:?}");
        }
    }

    #[test]
    fn maps_initial_and_final_to_bopomofo() {
        for (syl, want) in [
            ("ni3", vec!["ㄋ", "ㄧ", "3"]),
            ("hao3", vec!["ㄏ", "ㄠ", "3"]),
            ("zhong1", vec!["ㄓ", "中", "1"]),
            ("shi2", vec!["ㄕ", "十", "2"]),
            ("si1", vec!["ㄙ", "ㄭ", "1"]),
            ("er4", vec!["ㄦ", "4"]),
            ("de5", vec!["ㄉ", "ㄜ", "5"]),
        ] {
            assert_eq!(tokens(syl), want, "{syl}");
        }
    }

    #[test]
    fn zero_initial_and_rounded_vowels_map_to_compact_tokens() {
        for (syl, want) in [
            ("yi1", vec!["ㄧ", "1"]),
            ("ya1", vec!["压", "1"]),
            ("yao4", vec!["要", "4"]),
            ("yan2", vec!["言", "2"]),
            ("yang2", vec!["阳", "2"]),
            ("yin2", vec!["阴", "2"]),
            ("ying1", vec!["应", "1"]),
            ("yong4", vec!["用", "4"]),
            ("you4", vec!["又", "4"]),
            ("yue4", vec!["月", "4"]),
            ("yuan2", vec!["元", "2"]),
            ("yun2", vec!["云", "2"]),
            ("wen2", vec!["文", "2"]),
            ("wo3", vec!["我", "3"]),
            ("wai4", vec!["外", "4"]),
            ("wan4", vec!["万", "4"]),
            ("wang2", vec!["王", "2"]),
            ("weng1", vec!["瓮", "1"]),
            ("wu2", vec!["ㄨ", "2"]),
            ("jun1", vec!["ㄐ", "云", "1"]),
            ("juan1", vec!["ㄐ", "元", "1"]),
            ("xue2", vec!["ㄒ", "月", "2"]),
            ("ju1", vec!["ㄐ", "ㄩ", "1"]),
            ("nv3", vec!["ㄋ", "ㄩ", "3"]),
        ] {
            assert_eq!(tokens(syl), want, "{syl}");
        }
    }

    #[test]
    fn tone_sandhi_three_three() {
        let mut rs = vec![syl("ni3", '你'), syl("hao3", '好')];
        assert_eq!(sandhi(&mut rs), vec!["ni2", "hao3"]);

        let mut rs = vec![syl("wo3", '我'), syl("hen3", '很'), syl("hao3", '好')];
        assert_eq!(sandhi(&mut rs), vec!["wo2", "hen2", "hao3"]);
    }

    #[test]
    fn jiu_qiu_xiu_keep_their_iou_final() {
        // `split_syllable` folds iou → iu; the j/q/x arm must undo it like the
        // y/w arms do, or 九/就/秋/修 are dropped from every reply.
        assert_eq!(tokens("jiu1"), vec!["ㄐ", "又", "1"]);
        assert_eq!(tokens("qiu2"), vec!["ㄑ", "又", "2"]);
        assert_eq!(tokens("xiu4"), vec!["ㄒ", "又", "4"]);
    }

    #[test]
    fn ordinal_yi_keeps_first_tone_before_a_fourth_tone() {
        let mut rs = vec![syl("di4", '第'), syl("yi1", '一'), syl("duan4", '段')];
        assert_eq!(sandhi(&mut rs), vec!["di4", "yi1", "duan4"]);
        let mut rs = vec![syl("di4", '第'), syl("yi1", '一'), syl("ci4", '次')];
        assert_eq!(sandhi(&mut rs), vec!["di4", "yi1", "ci4"]);
    }

    #[test]
    fn bare_nasal_interjections_keep_their_tone() {
        assert_eq!(tokens("n2"), vec!["ㄋ", "2"]);
        assert_eq!(tokens("m2"), vec!["ㄇ", "2"]);
    }

    #[test]
    fn quotes_and_brackets_are_emitted() {
        let got = encode(&[
            Reading::Literal("「".into()),
            Reading::Literal("」".into()),
            Reading::Literal("《".into()),
            Reading::Literal("》".into()),
            Reading::Literal("（".into()),
            Reading::Literal("）".into()),
        ]);
        assert_eq!(got, vec!["“", "”", "“", "”", "(", ")"]);
    }

    #[test]
    fn tone_sandhi_yi_and_bu() {
        let mut rs = vec![syl("yi1", '一'), syl("tian1", '天')];
        assert_eq!(sandhi(&mut rs), vec!["yi4", "tian1"]);

        let mut rs = vec![syl("yi1", '一'), syl("duan4", '段')];
        assert_eq!(sandhi(&mut rs), vec!["yi2", "duan4"]);

        let mut rs = vec![syl("di4", '第'), syl("yi1", '一')];
        assert_eq!(sandhi(&mut rs), vec!["di4", "yi1"], "ordinals keep the first tone");

        let mut rs = vec![syl("bu4", '不'), syl("yao4", '要')];
        assert_eq!(sandhi(&mut rs), vec!["bu2", "yao4"]);

        let mut rs = vec![syl("bu4", '不'), syl("hao3", '好')];
        assert_eq!(sandhi(&mut rs), vec!["bu4", "hao3"]);

        let mut rs = vec![syl("yi1", '医'), syl("sheng1", '生')];
        assert_eq!(sandhi(&mut rs), vec!["yi1", "sheng1"], "医 is not 一");
    }

    #[test]
    fn punctuation_is_normalised_and_latin_survives() {
        let rs = vec![
            Reading::Literal("o".into()),
            Reading::Literal("k".into()),
            Reading::Literal("，".into()),
            syl("san1", '三'),
            Reading::Literal("。".into()),
        ];
        let got = encode(&rs);
        assert_eq!(got, vec!["o", "k", ",", "ㄙ", "ㄢ", "1", "."]);
    }

    #[test]
    fn unknown_literals_are_dropped() {
        assert!(encode(&[Reading::Literal("🦀".into())]).is_empty());
    }
}
