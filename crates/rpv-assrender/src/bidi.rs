//! Pure Rust implementation of the Unicode Bidirectional Algorithm (UAX #9).
//!
//! Covers character classification, paragraph direction (P2/P3), explicit embeddings,
//! overrides, and isolates (X1–X8 with `MAX_DEPTH = 125`), isolating run sequences (X9–X10),
//! weak type resolution (W1–W7), paired bracket resolution (N0 / BD16), neutral resolution
//! (N1–N2), implicit levels (I1–I2), and per-line whitespace/isolate reset (L1).
//!
//! Character mirroring (L4) is deliberately NOT performed here because `rpv-text` shapes RTL
//! runs via HarfRust, which applies `Bidi_Mirrored` substitution automatically.

const MAX_DEPTH: u8 = 125;
const MAX_PAIRING_DEPTH: usize = 63;

/// All 23 UAX #9 bidirectional character classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BidiClass {
    L,
    R,
    Al,
    En,
    Es,
    Et,
    An,
    Cs,
    Nsm,
    Bn,
    B,
    S,
    Ws,
    On,
    Lre,
    Rle,
    Lro,
    Rlo,
    Pdf,
    Lri,
    Rli,
    Fsi,
    Pdi,
}

impl BidiClass {
    fn is_removed_by_x9(self) -> bool {
        matches!(
            self,
            Self::Lre | Self::Rle | Self::Lro | Self::Rlo | Self::Pdf | Self::Bn
        )
    }

    fn is_isolate_initiator(self) -> bool {
        matches!(self, Self::Lri | Self::Rli | Self::Fsi)
    }

    fn is_l1_resettable(self) -> bool {
        matches!(
            self,
            Self::Ws
                | Self::Fsi
                | Self::Lri
                | Self::Rli
                | Self::Pdi
                | Self::Bn
                | Self::Rle
                | Self::Lre
                | Self::Rlo
                | Self::Lro
                | Self::Pdf
        )
    }

    fn is_neutral_or_isolate(self) -> bool {
        matches!(
            self,
            Self::B | Self::S | Self::Ws | Self::On | Self::Fsi | Self::Lri | Self::Rli | Self::Pdi
        )
    }
}

/// Returns `true` for explicit BiDi format control characters stripped before shaping.
pub(crate) fn is_bidi_control(ch: char) -> bool {
    matches!(
        ch as u32,
        0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069
    )
}

/// Classifies a Unicode scalar value according to UAX #9.
pub(crate) fn bidi_class(ch: char) -> BidiClass {
    let c = ch as u32;
    match c {
        // Explicit formatting controls.
        0x202A => BidiClass::Lre,
        0x202B => BidiClass::Rle,
        0x202C => BidiClass::Pdf,
        0x202D => BidiClass::Lro,
        0x202E => BidiClass::Rlo,
        0x2066 => BidiClass::Lri,
        0x2067 => BidiClass::Rli,
        0x2068 => BidiClass::Fsi,
        0x2069 => BidiClass::Pdi,

        // Directional marks.
        0x200E => BidiClass::L,
        0x200F => BidiClass::R,
        0x061C => BidiClass::Al,

        // Paragraph and segment separators.
        0x0A | 0x0D | 0x1C..=0x1E | 0x85 | 0x2029 => BidiClass::B,
        0x09 | 0x0B | 0x1F => BidiClass::S,

        // Whitespace (NBSP 0x00A0 and NNBSP 0x202F are CS, not WS).
        0x0C | 0x20 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x205F | 0x3000 => BidiClass::Ws,

        // Boundary neutrals.
        0x0000..=0x0008
        | 0x000E..=0x001B
        | 0x007F..=0x0084
        | 0x0086..=0x009F
        | 0x00AD
        | 0x200B..=0x200D
        | 0x2060..=0x2064
        | 0xFEFF => BidiClass::Bn,

        // Nonspacing marks (checked before broad RTL blocks).
        0x0300..=0x036F
        | 0x0483..=0x0489
        | 0x0591..=0x05BD
        | 0x05BF
        | 0x05C1
        | 0x05C2
        | 0x05C4
        | 0x05C5
        | 0x05C7
        | 0x0610..=0x061A
        | 0x064B..=0x065F
        | 0x0670
        | 0x06D6..=0x06DC
        | 0x06DF..=0x06E4
        | 0x06E7
        | 0x06E8
        | 0x06EA..=0x06ED
        | 0x0711
        | 0x0730..=0x074A
        | 0x07A6..=0x07B0
        | 0x07EB..=0x07F3
        | 0x07FD
        | 0x0816..=0x0819
        | 0x081B..=0x0823
        | 0x0825..=0x0827
        | 0x0829..=0x082D
        | 0x0859..=0x085B
        | 0x0898..=0x089F
        | 0x08CA..=0x08E1
        | 0x08E3..=0x0902
        | 0x1AB0..=0x1AFF
        | 0x1DC0..=0x1DFF
        | 0x20D0..=0x20FF
        | 0xFB1E
        | 0xFE00..=0xFE0F
        | 0xFE20..=0xFE2F
        | 0xE0100..=0xE01EF => BidiClass::Nsm,

        // European numbers (includes Persian/Extended Arabic-Indic digits 0x06F0..=0x06F9).
        0x0030..=0x0039
        | 0x00B2
        | 0x00B3
        | 0x00B9
        | 0x06F0..=0x06F9
        | 0x2070
        | 0x2074..=0x2079
        | 0x2080..=0x2089
        | 0xFF10..=0xFF19 => BidiClass::En,

        // European number separators.
        0x002B
        | 0x002D
        | 0x207A
        | 0x207B
        | 0x208A
        | 0x208B
        | 0x2212
        | 0xFB29
        | 0xFE62
        | 0xFE63
        | 0xFF0B
        | 0xFF0D => BidiClass::Es,

        // European number terminators.
        0x0023
        | 0x0024
        | 0x0025
        | 0x00A2..=0x00A5
        | 0x00B0
        | 0x00B1
        | 0x058F
        | 0x0609
        | 0x060A
        | 0x066A
        | 0x09F2
        | 0x09F3
        | 0x09FB
        | 0x0AF1
        | 0x0BF9
        | 0x0E3F
        | 0x17DB
        | 0x2030..=0x2034
        | 0x20A0..=0x20CF
        | 0x212E
        | 0x2213
        | 0xFE5F
        | 0xFE69
        | 0xFE6A
        | 0xFF03..=0xFF05
        | 0xFFE0
        | 0xFFE1
        | 0xFFE5
        | 0xFFE6 => BidiClass::Et,

        // Common number separators (includes NBSP 0x00A0 and NNBSP 0x202F).
        0x002C
        | 0x002E
        | 0x002F
        | 0x003A
        | 0x00A0
        | 0x060C
        | 0x202F
        | 0x2044
        | 0xFE50
        | 0xFE52
        | 0xFE55
        | 0xFF0C
        | 0xFF0E
        | 0xFF0F
        | 0xFF1A => BidiClass::Cs,

        // Arabic numbers.
        0x0600..=0x0605
        | 0x0660..=0x0669
        | 0x066B
        | 0x066C
        | 0x06DD
        | 0x0890
        | 0x0891
        | 0x08E2 => BidiClass::An,

        // Arabic letters (0xFD3E, 0xFD3F, and 0xFDFD are intentionally ON).
        0x0608
        | 0x060B
        | 0x060D
        | 0x061B..=0x064A
        | 0x066D..=0x066F
        | 0x0671..=0x06D5
        | 0x06E5
        | 0x06E6
        | 0x06EE
        | 0x06EF
        | 0x06FA..=0x070D
        | 0x0710
        | 0x0712..=0x072F
        | 0x074D..=0x07A5
        | 0x07B1
        | 0x0860..=0x086A
        | 0x0870..=0x088E
        | 0x08A0..=0x08C9
        | 0xFB50..=0xFD3D
        | 0xFD40..=0xFDCF
        | 0xFDF0..=0xFDFC
        | 0xFE70..=0xFEFC
        | 0x1EE00..=0x1EEFF => BidiClass::Al,

        // Other RTL scripts (Hebrew, NKo, Samaritan, Mandaic, supplementary RTL).
        0x0590..=0x05FF
        | 0x07C0..=0x07EA
        | 0x07F4..=0x07F5
        | 0x07FA
        | 0x07FE..=0x085E
        | 0xFB1D..=0xFB4F
        | 0x10800..=0x10FFF
        | 0x1E800..=0x1EDFF
        | 0x1EF00..=0x1EFFF => BidiClass::R,

        _ if ch.is_alphabetic() => BidiClass::L,
        _ => BidiClass::On,
    }
}

/// UAX #9 P2/P3 paragraph direction detection (first strong character outside isolates).
pub(crate) fn detect_paragraph_rtl(chars: &[char]) -> bool {
    let mut isolate_depth = 0usize;
    for &ch in chars {
        match ch as u32 {
            0x2066..=0x2068 => {
                isolate_depth += 1;
                continue;
            }
            0x2069 => {
                isolate_depth = isolate_depth.saturating_sub(1);
                continue;
            }
            _ => {}
        }
        if isolate_depth > 0 {
            continue;
        }
        match bidi_class(ch) {
            BidiClass::R | BidiClass::Al => return true,
            BidiClass::L => return false,
            _ => {}
        }
    }
    false
}

/// UAX #9 Rule L1 applied to one wrapped visual line segment.
pub(crate) fn apply_l1(chars: &[char], levels: &mut [u8], base_level: u8) {
    let len = chars.len().min(levels.len());
    for i in 0..len {
        let class = bidi_class(chars[i]);
        if matches!(class, BidiClass::S | BidiClass::B) {
            levels[i] = base_level;
            let mut j = i;
            while j > 0 {
                j -= 1;
                if bidi_class(chars[j]).is_l1_resettable() {
                    levels[j] = base_level;
                } else {
                    break;
                }
            }
        }
    }
    let mut j = len;
    while j > 0 {
        j -= 1;
        if bidi_class(chars[j]).is_l1_resettable() {
            levels[j] = base_level;
        } else {
            break;
        }
    }
}

#[derive(Clone, Copy)]
struct Status {
    level: u8,
    override_dir: Option<BidiClass>,
    is_isolate: bool,
}

#[inline]
fn next_odd(level: u8) -> u8 {
    (level + 1) | 1
}

#[inline]
fn next_even(level: u8) -> u8 {
    (level + 2) & !1
}

#[inline]
fn dir_of(level: u8) -> BidiClass {
    if level.is_multiple_of(2) {
        BidiClass::L
    } else {
        BidiClass::R
    }
}

#[inline]
fn opposite_dir(dir: BidiClass) -> BidiClass {
    if dir == BidiClass::L {
        BidiClass::R
    } else {
        BidiClass::L
    }
}

/// Returns `(canonical_pair_key, is_open)` for standard Unicode paired brackets (BD16).
fn paired_bracket(ch: char) -> Option<(char, bool)> {
    // Canonicalize compatibility angle brackets per BidiBrackets.txt.
    let canonical = match ch {
        '\u{2329}' => '\u{3008}',
        '\u{232A}' => '\u{3009}',
        other => other,
    };
    let (open, is_open) = match canonical {
        '(' => ('(', true),
        ')' => ('(', false),
        '[' => ('[', true),
        ']' => ('[', false),
        '{' => ('{', true),
        '}' => ('{', false),
        '\u{0F3A}' => ('\u{0F3A}', true),
        '\u{0F3B}' => ('\u{0F3A}', false),
        '\u{0F3C}' => ('\u{0F3C}', true),
        '\u{0F3D}' => ('\u{0F3C}', false),
        '\u{169B}' => ('\u{169B}', true),
        '\u{169C}' => ('\u{169B}', false),
        '\u{2045}' => ('\u{2045}', true),
        '\u{2046}' => ('\u{2045}', false),
        '\u{207D}' => ('\u{207D}', true),
        '\u{207E}' => ('\u{207D}', false),
        '\u{208D}' => ('\u{208D}', true),
        '\u{208E}' => ('\u{208D}', false),
        '\u{2308}' => ('\u{2308}', true),
        '\u{2309}' => ('\u{2308}', false),
        '\u{230A}' => ('\u{230A}', true),
        '\u{230B}' => ('\u{230A}', false),
        '\u{2768}' => ('\u{2768}', true),
        '\u{2769}' => ('\u{2768}', false),
        '\u{276A}' => ('\u{276A}', true),
        '\u{276B}' => ('\u{276A}', false),
        '\u{276C}' => ('\u{276C}', true),
        '\u{276D}' => ('\u{276C}', false),
        '\u{276E}' => ('\u{276E}', true),
        '\u{276F}' => ('\u{276E}', false),
        '\u{2770}' => ('\u{2770}', true),
        '\u{2771}' => ('\u{2770}', false),
        '\u{2772}' => ('\u{2772}', true),
        '\u{2773}' => ('\u{2772}', false),
        '\u{2774}' => ('\u{2774}', true),
        '\u{2775}' => ('\u{2774}', false),
        '\u{27C5}' => ('\u{27C5}', true),
        '\u{27C6}' => ('\u{27C5}', false),
        '\u{27E6}' => ('\u{27E6}', true),
        '\u{27E7}' => ('\u{27E6}', false),
        '\u{27E8}' => ('\u{27E8}', true),
        '\u{27E9}' => ('\u{27E8}', false),
        '\u{27EA}' => ('\u{27EA}', true),
        '\u{27EB}' => ('\u{27EA}', false),
        '\u{27EC}' => ('\u{27EC}', true),
        '\u{27ED}' => ('\u{27EC}', false),
        '\u{27EE}' => ('\u{27EE}', true),
        '\u{27EF}' => ('\u{27EE}', false),
        '\u{2983}' => ('\u{2983}', true),
        '\u{2984}' => ('\u{2983}', false),
        '\u{2985}' => ('\u{2985}', true),
        '\u{2986}' => ('\u{2985}', false),
        '\u{2987}' => ('\u{2987}', true),
        '\u{2988}' => ('\u{2987}', false),
        '\u{2989}' => ('\u{2989}', true),
        '\u{298A}' => ('\u{2989}', false),
        '\u{298B}' => ('\u{298B}', true),
        '\u{298C}' => ('\u{298B}', false),
        '\u{298D}' => ('\u{298D}', true),
        '\u{298E}' => ('\u{298D}', false),
        '\u{298F}' => ('\u{298F}', true),
        '\u{2990}' => ('\u{298F}', false),
        '\u{2991}' => ('\u{2991}', true),
        '\u{2992}' => ('\u{2991}', false),
        '\u{2993}' => ('\u{2993}', true),
        '\u{2994}' => ('\u{2993}', false),
        '\u{2995}' => ('\u{2995}', true),
        '\u{2996}' => ('\u{2995}', false),
        '\u{2997}' => ('\u{2997}', true),
        '\u{2998}' => ('\u{2997}', false),
        '\u{29D8}' => ('\u{29D8}', true),
        '\u{29D9}' => ('\u{29D8}', false),
        '\u{29DA}' => ('\u{29DA}', true),
        '\u{29DB}' => ('\u{29DA}', false),
        '\u{29FC}' => ('\u{29FC}', true),
        '\u{29FD}' => ('\u{29FC}', false),
        '\u{3008}' => ('\u{3008}', true),
        '\u{3009}' => ('\u{3008}', false),
        '\u{300A}' => ('\u{300A}', true),
        '\u{300B}' => ('\u{300A}', false),
        '\u{300C}' => ('\u{300C}', true),
        '\u{300D}' => ('\u{300C}', false),
        '\u{300E}' => ('\u{300E}', true),
        '\u{300F}' => ('\u{300E}', false),
        '\u{3010}' => ('\u{3010}', true),
        '\u{3011}' => ('\u{3010}', false),
        '\u{3014}' => ('\u{3014}', true),
        '\u{3015}' => ('\u{3014}', false),
        '\u{3016}' => ('\u{3016}', true),
        '\u{3017}' => ('\u{3016}', false),
        '\u{3018}' => ('\u{3018}', true),
        '\u{3019}' => ('\u{3018}', false),
        '\u{301A}' => ('\u{301A}', true),
        '\u{301B}' => ('\u{301A}', false),
        // U+FD3F is ornate right parenthesis (open in RTL), paired with U+FD3E (close).
        '\u{FD3F}' => ('\u{FD3F}', true),
        '\u{FD3E}' => ('\u{FD3F}', false),
        '\u{FE59}' => ('\u{FE59}', true),
        '\u{FE5A}' => ('\u{FE59}', false),
        '\u{FE5B}' => ('\u{FE5B}', true),
        '\u{FE5C}' => ('\u{FE5B}', false),
        '\u{FE5D}' => ('\u{FE5D}', true),
        '\u{FE5E}' => ('\u{FE5D}', false),
        '\u{FF08}' => ('\u{FF08}', true),
        '\u{FF09}' => ('\u{FF08}', false),
        '\u{FF3B}' => ('\u{FF3B}', true),
        '\u{FF3D}' => ('\u{FF3B}', false),
        '\u{FF5B}' => ('\u{FF5B}', true),
        '\u{FF5D}' => ('\u{FF5B}', false),
        '\u{FF5F}' => ('\u{FF5F}', true),
        '\u{FF60}' => ('\u{FF5F}', false),
        '\u{FF62}' => ('\u{FF62}', true),
        '\u{FF63}' => ('\u{FF62}', false),
        _ => return None,
    };
    Some((open, is_open))
}

/// X5c lookahead for `FSI`: returns `true` if the first strong character at isolate depth 0
/// before the matching `PDI` is `R` or `AL`.
fn fsi_is_rtl(orig_classes: &[BidiClass], start: usize) -> bool {
    let mut depth = 0usize;
    for &class in &orig_classes[start + 1..] {
        if class.is_isolate_initiator() {
            depth += 1;
            continue;
        }
        if class == BidiClass::Pdi {
            if depth == 0 {
                break;
            }
            depth -= 1;
            continue;
        }
        if depth > 0 {
            continue;
        }
        match class {
            BidiClass::R | BidiClass::Al => return true,
            BidiClass::L => return false,
            _ => {}
        }
    }
    false
}

/// Resolves UAX #9 embedding levels (X1–X10, W1–W7, N0–N2, I1–I2) for a paragraph/line.
pub(crate) fn resolve_levels(chars: &[char], base_rtl: bool) -> Vec<u8> {
    let len = chars.len();
    if len == 0 {
        return Vec::new();
    }
    let base_level: u8 = u8::from(base_rtl);
    let orig_classes: Vec<BidiClass> = chars.iter().map(|&ch| bidi_class(ch)).collect();
    let mut classes = orig_classes.clone();
    let mut levels = vec![base_level; len];

    // X1–X8: Explicit embeddings, overrides, and isolates.
    let mut stack = Vec::with_capacity(16);
    stack.push(Status {
        level: base_level,
        override_dir: None,
        is_isolate: false,
    });
    let mut overflow_isolate_count = 0usize;
    let mut overflow_embedding_count = 0usize;
    let mut valid_isolate_count = 0usize;

    for i in 0..len {
        let orig = orig_classes[i];
        match orig {
            BidiClass::Rle => {
                let top = *stack.last().unwrap();
                let target = next_odd(top.level);
                if target <= MAX_DEPTH
                    && overflow_isolate_count == 0
                    && overflow_embedding_count == 0
                {
                    stack.push(Status {
                        level: target,
                        override_dir: None,
                        is_isolate: false,
                    });
                } else if overflow_isolate_count == 0 {
                    overflow_embedding_count += 1;
                }
                levels[i] = stack.last().unwrap().level;
            }
            BidiClass::Lre => {
                let top = *stack.last().unwrap();
                let target = next_even(top.level);
                if target <= MAX_DEPTH
                    && overflow_isolate_count == 0
                    && overflow_embedding_count == 0
                {
                    stack.push(Status {
                        level: target,
                        override_dir: None,
                        is_isolate: false,
                    });
                } else if overflow_isolate_count == 0 {
                    overflow_embedding_count += 1;
                }
                levels[i] = stack.last().unwrap().level;
            }
            BidiClass::Rlo => {
                let top = *stack.last().unwrap();
                let target = next_odd(top.level);
                if target <= MAX_DEPTH
                    && overflow_isolate_count == 0
                    && overflow_embedding_count == 0
                {
                    stack.push(Status {
                        level: target,
                        override_dir: Some(BidiClass::R),
                        is_isolate: false,
                    });
                } else if overflow_isolate_count == 0 {
                    overflow_embedding_count += 1;
                }
                levels[i] = stack.last().unwrap().level;
            }
            BidiClass::Lro => {
                let top = *stack.last().unwrap();
                let target = next_even(top.level);
                if target <= MAX_DEPTH
                    && overflow_isolate_count == 0
                    && overflow_embedding_count == 0
                {
                    stack.push(Status {
                        level: target,
                        override_dir: Some(BidiClass::L),
                        is_isolate: false,
                    });
                } else if overflow_isolate_count == 0 {
                    overflow_embedding_count += 1;
                }
                levels[i] = stack.last().unwrap().level;
            }
            BidiClass::Rli | BidiClass::Lri | BidiClass::Fsi => {
                let top = *stack.last().unwrap();
                levels[i] = top.level;
                if let Some(dir) = top.override_dir {
                    classes[i] = dir;
                }
                let is_rtl = match orig {
                    BidiClass::Rli => true,
                    BidiClass::Lri => false,
                    _ => fsi_is_rtl(&orig_classes, i),
                };
                let target = if is_rtl {
                    next_odd(top.level)
                } else {
                    next_even(top.level)
                };
                if target <= MAX_DEPTH
                    && overflow_isolate_count == 0
                    && overflow_embedding_count == 0
                {
                    valid_isolate_count += 1;
                    stack.push(Status {
                        level: target,
                        override_dir: None,
                        is_isolate: true,
                    });
                } else {
                    overflow_isolate_count += 1;
                }
            }
            BidiClass::Pdi => {
                if overflow_isolate_count > 0 {
                    overflow_isolate_count -= 1;
                } else if valid_isolate_count > 0 {
                    overflow_embedding_count = 0;
                    while let Some(popped) = stack.pop() {
                        if popped.is_isolate {
                            break;
                        }
                    }
                    valid_isolate_count -= 1;
                }
                let top = *stack.last().unwrap();
                levels[i] = top.level;
                if let Some(dir) = top.override_dir {
                    classes[i] = dir;
                }
            }
            BidiClass::Pdf => {
                if overflow_isolate_count > 0 {
                    // Ignored inside an overflow isolate.
                } else if overflow_embedding_count > 0 {
                    overflow_embedding_count -= 1;
                } else if !stack.last().unwrap().is_isolate && stack.len() >= 2 {
                    stack.pop();
                }
                levels[i] = stack.last().unwrap().level;
            }
            BidiClass::B => {
                levels[i] = base_level;
            }
            BidiClass::Bn => {
                levels[i] = stack.last().unwrap().level;
            }
            _ => {
                let top = *stack.last().unwrap();
                levels[i] = top.level;
                if let Some(dir) = top.override_dir {
                    classes[i] = dir;
                }
            }
        }
    }

    // X9: Collect non-removed character positions and build maximal contiguous level runs.
    let active: Vec<usize> = (0..len)
        .filter(|&i| !orig_classes[i].is_removed_by_x9())
        .collect();
    if active.is_empty() {
        return vec![base_level; len];
    }

    // Map each char index to its position in `active` for fast sos/eos lookup.
    let mut active_pos = vec![usize::MAX; len];
    for (pos, &idx) in active.iter().enumerate() {
        active_pos[idx] = pos;
    }

    let mut level_runs: Vec<Vec<usize>> = Vec::new();
    let mut start = 0;
    while start < active.len() {
        let lvl = levels[active[start]];
        let mut end = start + 1;
        while end < active.len() && levels[active[end]] == lvl {
            end += 1;
        }
        level_runs.push(active[start..end].to_vec());
        start = end;
    }

    // BD9: Match isolate initiators with PDIs at the same embedding level.
    let mut matched_pdi: Vec<Option<usize>> = vec![None; len];
    let mut matched_initiator: Vec<Option<usize>> = vec![None; len];
    let mut iso_stack: Vec<(usize, u8)> = Vec::new();
    for &idx in &active {
        let class = orig_classes[idx];
        let lvl = levels[idx];
        if class.is_isolate_initiator() {
            iso_stack.push((idx, lvl));
        } else if class == BidiClass::Pdi
            && let Some(pos) = iso_stack.iter().rposition(|&(_, l)| l == lvl)
        {
            let (init_idx, _) = iso_stack.remove(pos);
            matched_pdi[init_idx] = Some(idx);
            matched_initiator[idx] = Some(init_idx);
            // Any unclosed initiators pushed inside are implicitly unmatched.
            iso_stack.truncate(pos);
        }
    }

    // X10: Chain level runs into Isolating Run Sequences (IRS).
    let mut run_starting_at: Vec<usize> = vec![usize::MAX; len];
    for (run_id, run) in level_runs.iter().enumerate() {
        run_starting_at[run[0]] = run_id;
    }

    let mut sequences: Vec<Vec<usize>> = Vec::new();
    for run in &level_runs {
        if matched_initiator[run[0]].is_some() {
            continue;
        }
        let mut seq = run.clone();
        while let Some(&last_idx) = seq.last() {
            if let Some(pdi_idx) = matched_pdi[last_idx] {
                let next_run_id = run_starting_at[pdi_idx];
                if next_run_id != usize::MAX {
                    seq.extend_from_slice(&level_runs[next_run_id]);
                    continue;
                }
            }
            break;
        }
        sequences.push(seq);
    }

    // Apply W1–W7, N0–N2, and I1–I2 to each isolating run sequence.
    for seq in sequences {
        let seq_len = seq.len();
        let irs_level = levels[seq[0]];
        let first_pos = active_pos[seq[0]];
        let prev_level = if first_pos > 0 {
            levels[active[first_pos - 1]]
        } else {
            base_level
        };
        let sos = dir_of(irs_level.max(prev_level));

        let last_idx = seq[seq_len - 1];
        let last_is_unmatched_isolate =
            orig_classes[last_idx].is_isolate_initiator() && matched_pdi[last_idx].is_none();
        let last_pos = active_pos[last_idx];
        let next_level = if last_is_unmatched_isolate || last_pos + 1 >= active.len() {
            base_level
        } else {
            levels[active[last_pos + 1]]
        };
        let eos = dir_of(irs_level.max(next_level));

        let mut seq_classes: Vec<BidiClass> = seq.iter().map(|&idx| classes[idx]).collect();
        let seq_orig: Vec<BidiClass> = seq.iter().map(|&idx| orig_classes[idx]).collect();

        // W1: Nonspacing marks take the previous character's type (or ON after isolate control).
        for p in 0..seq_len {
            if seq_classes[p] == BidiClass::Nsm {
                seq_classes[p] = if p == 0 {
                    sos
                } else {
                    let prev_class = seq_classes[p - 1];
                    if prev_class.is_isolate_initiator() || prev_class == BidiClass::Pdi {
                        BidiClass::On
                    } else {
                        prev_class
                    }
                };
            }
        }

        // W2: Change EN to AN when last strong type is AL.
        let mut last_strong = sos;
        for class in &mut seq_classes {
            match *class {
                BidiClass::L | BidiClass::R | BidiClass::Al => last_strong = *class,
                BidiClass::En if last_strong == BidiClass::Al => *class = BidiClass::An,
                _ => {}
            }
        }

        // W3: Change all ALs to R.
        for class in &mut seq_classes {
            if *class == BidiClass::Al {
                *class = BidiClass::R;
            }
        }

        // W4: Single ES between EN..EN -> EN; single CS between EN..EN -> EN or AN..AN -> AN.
        if seq_len >= 3 {
            for p in 1..seq_len - 1 {
                let prev = seq_classes[p - 1];
                let next = seq_classes[p + 1];
                match seq_classes[p] {
                    BidiClass::Es if prev == BidiClass::En && next == BidiClass::En => {
                        seq_classes[p] = BidiClass::En;
                    }
                    BidiClass::Cs if prev == BidiClass::En && next == BidiClass::En => {
                        seq_classes[p] = BidiClass::En;
                    }
                    BidiClass::Cs if prev == BidiClass::An && next == BidiClass::An => {
                        seq_classes[p] = BidiClass::An;
                    }
                    _ => {}
                }
            }
        }

        // W5: Contiguous sequences of ET adjacent to EN become EN.
        let mut p = 0;
        while p < seq_len {
            if seq_classes[p] != BidiClass::Et {
                p += 1;
                continue;
            }
            let run_start = p;
            while p < seq_len && seq_classes[p] == BidiClass::Et {
                p += 1;
            }
            let left_en = run_start > 0 && seq_classes[run_start - 1] == BidiClass::En;
            let right_en = p < seq_len && seq_classes[p] == BidiClass::En;
            if left_en || right_en {
                for slot in &mut seq_classes[run_start..p] {
                    *slot = BidiClass::En;
                }
            }
        }

        // W6: Remaining separators and terminators become ON.
        for class in &mut seq_classes {
            if matches!(*class, BidiClass::Es | BidiClass::Et | BidiClass::Cs) {
                *class = BidiClass::On;
            }
        }

        // W7: Change EN to L when previous strong type is L (falling back to sos).
        let mut last_strong = sos;
        for class in &mut seq_classes {
            match *class {
                BidiClass::L | BidiClass::R => last_strong = *class,
                BidiClass::En if last_strong == BidiClass::L => *class = BidiClass::L,
                _ => {}
            }
        }

        // N0: Paired brackets (BD16).
        let e = dir_of(irs_level);
        let o = opposite_dir(e);
        let mut bracket_stack: Vec<(char, usize)> = Vec::new();
        let mut bracket_pairs: Vec<(usize, usize)> = Vec::new();
        for p in 0..seq_len {
            if seq_classes[p] != BidiClass::On {
                continue;
            }
            let Some((key, is_open)) = paired_bracket(chars[seq[p]]) else {
                continue;
            };
            if is_open {
                if bracket_stack.len() >= MAX_PAIRING_DEPTH {
                    break;
                }
                bracket_stack.push((key, p));
            } else if let Some(match_pos) = bracket_stack.iter().rposition(|&(k, _)| k == key) {
                let (_, open_pos) = bracket_stack[match_pos];
                bracket_pairs.push((open_pos, p));
                bracket_stack.truncate(match_pos);
            }
        }
        bracket_pairs.sort_unstable_by_key(|&(open_pos, _)| open_pos);

        let strong_for_n0 = |c: BidiClass| match c {
            BidiClass::L => Some(BidiClass::L),
            BidiClass::R | BidiClass::En | BidiClass::An => Some(BidiClass::R),
            _ => None,
        };
        let assign_with_nsm = |seq_classes: &mut [BidiClass], pos: usize, dir: BidiClass| {
            seq_classes[pos] = dir;
            let mut next = pos + 1;
            while next < seq_len && seq_orig[next] == BidiClass::Nsm {
                seq_classes[next] = dir;
                next += 1;
            }
        };

        for (open_pos, close_pos) in bracket_pairs {
            let mut found_e = false;
            let mut found_o = false;
            for &class in &seq_classes[open_pos + 1..close_pos] {
                match strong_for_n0(class) {
                    Some(dir) if dir == e => {
                        found_e = true;
                        break;
                    }
                    Some(dir) if dir == o => found_o = true,
                    _ => {}
                }
            }
            let resolved = if found_e {
                Some(e)
            } else if found_o {
                let prev_strong = seq_classes[..open_pos]
                    .iter()
                    .rev()
                    .find_map(|&c| strong_for_n0(c))
                    .unwrap_or(sos);
                Some(if prev_strong == o { o } else { e })
            } else {
                None
            };
            if let Some(dir) = resolved {
                assign_with_nsm(&mut seq_classes, open_pos, dir);
                assign_with_nsm(&mut seq_classes, close_pos, dir);
            }
        }

        // N1 and N2: Resolve remaining neutral/isolate runs.
        let mut p = 0;
        while p < seq_len {
            if !seq_classes[p].is_neutral_or_isolate() {
                p += 1;
                continue;
            }
            let run_start = p;
            while p < seq_len && seq_classes[p].is_neutral_or_isolate() {
                p += 1;
            }
            let left = if run_start == 0 {
                sos
            } else {
                strong_for_n0(seq_classes[run_start - 1]).unwrap_or(sos)
            };
            let right = if p == seq_len {
                eos
            } else {
                strong_for_n0(seq_classes[p]).unwrap_or(eos)
            };
            let resolved = if left == right { left } else { e };
            for slot in &mut seq_classes[run_start..p] {
                *slot = resolved;
            }
        }

        // I1 and I2: Resolve implicit embedding levels.
        for (p, &idx) in seq.iter().enumerate() {
            let class = seq_classes[p];
            if irs_level.is_multiple_of(2) {
                match class {
                    BidiClass::R => levels[idx] = irs_level.saturating_add(1),
                    BidiClass::An | BidiClass::En => levels[idx] = irs_level.saturating_add(2),
                    _ => {}
                }
            } else {
                match class {
                    BidiClass::L | BidiClass::En | BidiClass::An => {
                        levels[idx] = irs_level.saturating_add(1);
                    }
                    _ => {}
                }
            }
        }
    }

    // Assign X9-removed characters the resolved level of the nearest preceding active char.
    let mut prev = base_level;
    for i in 0..len {
        if orig_classes[i].is_removed_by_x9() {
            levels[i] = prev;
        } else {
            prev = levels[i];
        }
    }

    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    fn levels_of(text: &str, base_rtl: bool) -> Vec<u8> {
        let chars: Vec<char> = text.chars().collect();
        resolve_levels(&chars, base_rtl)
    }

    #[test]
    fn classification_fixes_persian_digits_nbsp_and_rtl_blocks() {
        for digit in '\u{06F0}'..='\u{06F9}' {
            assert_eq!(bidi_class(digit), BidiClass::En, "{digit:?}");
        }
        assert_eq!(bidi_class('\u{00A0}'), BidiClass::Cs);
        assert_eq!(bidi_class('\u{202F}'), BidiClass::Cs);
        assert_eq!(bidi_class('\u{060C}'), BidiClass::Cs);
        assert_eq!(bidi_class('\u{061F}'), BidiClass::Al);
        assert_eq!(bidi_class('\u{0710}'), BidiClass::Al); // Syriac
        assert_eq!(bidi_class('\u{0780}'), BidiClass::Al); // Thaana
        assert_eq!(bidi_class('\u{0870}'), BidiClass::Al); // Arabic Ext-B
        assert_eq!(bidi_class('\u{064E}'), BidiClass::Nsm); // Arabic Fatha
        assert_eq!(bidi_class('\u{05B0}'), BidiClass::Nsm); // Hebrew Sheva
        assert_eq!(bidi_class('\u{FD3E}'), BidiClass::On);
        assert_eq!(bidi_class('\u{FD3F}'), BidiClass::On);
        assert_eq!(bidi_class('\u{2066}'), BidiClass::Lri);
        assert_eq!(bidi_class('\u{2067}'), BidiClass::Rli);
        assert_eq!(bidi_class('\u{2068}'), BidiClass::Fsi);
        assert_eq!(bidi_class('\u{2069}'), BidiClass::Pdi);
        assert_eq!(bidi_class('\u{202C}'), BidiClass::Pdf);
        assert_eq!(bidi_class('\t'), BidiClass::S);
    }

    #[test]
    fn p2_p3_skips_isolates_and_defaults_to_ltr() {
        let chars: Vec<char> = "\u{2067}مرحبا\u{2069} hello".chars().collect();
        assert!(!detect_paragraph_rtl(&chars));
        let chars: Vec<char> = "\u{2066}hello\u{2069} שלום".chars().collect();
        assert!(detect_paragraph_rtl(&chars));
        let chars: Vec<char> = "12345 ( )".chars().collect();
        assert!(!detect_paragraph_rtl(&chars));
    }

    #[test]
    fn w1_through_w7_resolve_numbers_separators_and_terminators() {
        // LTR: "12:30", "1,000", "-5", "$100", "50%" stay level 0.
        for s in ["a 12:30 b", "a 1,000 b", "a -5 b", "a $100 b", "a 50% b"] {
            let lvls = levels_of(s, false);
            assert!(lvls.iter().all(|&l| l == 0), "{s}: {lvls:?}");
        }
        // RTL Hebrew (R): "שלום 12:30 כאן" -> digits and ':' stay level 2 (EN under R).
        let heb = levels_of("שלום 12:30 כאן", true);
        assert_eq!(&heb[5..10], &[2, 2, 2, 2, 2], "{heb:?}");
        // RTL Hebrew: "$100" and "50%" -> terminator attaches to EN (level 2).
        let dollar = levels_of("שלום $100 כאן", true);
        assert_eq!(&dollar[5..9], &[2, 2, 2, 2], "{dollar:?}");
        let pct = levels_of("שלום 50% כאן", true);
        assert_eq!(&pct[5..8], &[2, 2, 2], "{pct:?}");
        // RTL Arabic (AL -> W2 turns EN into AN): "مرحبا 1,000 هنا" -> digits and ',' are level 2.
        let arb = levels_of("مرحبا 1,000 هنا", true);
        assert_eq!(&arb[6..11], &[2, 2, 2, 2, 2], "{arb:?}");
        // Persian digits after Arabic become AN (level 2 in RTL), after Latin stay EN (level 0 in LTR).
        let fa_rtl = levels_of("سلام ۰۱۲۳", true);
        assert_eq!(&fa_rtl[5..9], &[2, 2, 2, 2], "{fa_rtl:?}");
        let fa_ltr = levels_of("hi ۰۱۲۳", false);
        assert_eq!(&fa_ltr[3..7], &[0, 0, 0, 0], "{fa_ltr:?}");
        // Combining mark after isolate inherits ON (level 1 in RTL paragraph).
        let nsm = levels_of("\u{2066}abc\u{2069}\u{064E}ש", true);
        assert_eq!(nsm[5], 1, "{nsm:?}");
        assert_eq!(nsm[6], 1, "{nsm:?}");
    }

    #[test]
    fn n0_paired_brackets_follow_bd16() {
        // "שלום (world) כאן" (base RTL): '(' and ')' match paragraph dir e=R -> level 1.
        let rtl_lat = levels_of("שלום (world) כאן", true);
        assert_eq!(rtl_lat[5], 1, "{rtl_lat:?}");
        assert_eq!(&rtl_lat[6..11], &[2, 2, 2, 2, 2], "{rtl_lat:?}");
        assert_eq!(rtl_lat[11], 1, "{rtl_lat:?}");

        // "hello (שלום) world" (base LTR): '(' and ')' match paragraph dir e=L -> level 0.
        let ltr_heb = levels_of("hello (שלום) world", false);
        assert_eq!(ltr_heb[6], 0, "{ltr_heb:?}");
        assert_eq!(&ltr_heb[7..11], &[1, 1, 1, 1], "{ltr_heb:?}");
        assert_eq!(ltr_heb[11], 0, "{ltr_heb:?}");

        // Nested brackets in RTL: "שלום (a [ב])" -> outer contains R (ב), inner contains R (ב).
        let nested = levels_of("שלום (a [ב])", true);
        assert_eq!(nested[5], 1, "{nested:?}");
        assert_eq!(nested[8], 1, "{nested:?}");
        assert_eq!(nested[9], 1, "{nested:?}");
        assert_eq!(nested[10], 1, "{nested:?}");
        assert_eq!(nested[11], 1, "{nested:?}");

        // "a (123) ב" (base LTR): inside is EN (-> R, opposite of e=L), preceding strong is L -> pair is L (0).
        let en_pair = levels_of("a (123) ב", false);
        assert_eq!(en_pair[2], 0, "{en_pair:?}");
        assert_eq!(en_pair[6], 0, "{en_pair:?}");

        // Mismatched brackets fall back to N1/N2 without panic.
        let mismatched = levels_of("שלום (a] כאן", true);
        assert_eq!(mismatched.len(), "שלום (a] כאן".chars().count());

        // 63-deep bracket stack cap must stop cleanly without panic.
        let mut deep = "(".repeat(70);
        deep.push('ש');
        deep.push_str(&")".repeat(70));
        let deep_levels = levels_of(&deep, false);
        assert_eq!(deep_levels.len(), deep.chars().count());
    }

    #[test]
    fn explicit_isolates_pdf_pdi_and_max_depth_125() {
        // FSI auto-detects RTL vs LTR.
        let fsi_rtl = levels_of("a \u{2068}שלום\u{2069} b", false);
        assert_eq!(fsi_rtl[0], 0);
        assert_eq!(fsi_rtl[3], 1);
        assert_eq!(*fsi_rtl.last().unwrap(), 0);

        let fsi_ltr = levels_of("ש \u{2068}abc\u{2069} ב", true);
        assert_eq!(fsi_ltr[0], 1);
        assert_eq!(fsi_ltr[3], 2);
        assert_eq!(*fsi_ltr.last().unwrap(), 1);

        // PDF must NOT pop an open isolate (LRI).
        let pdf_no_pop = levels_of("\u{2066}a\u{202C}b\u{2069}", true);
        assert_eq!(pdf_no_pop[1], 2, "PDF must not pop LRI: {pdf_no_pop:?}");
        assert_eq!(pdf_no_pop[3], 2, "still inside LRI after PDF: {pdf_no_pop:?}");

        // PDI pops any unclosed embeddings inside the isolate (LRI pushes 2, RLE pushes 3).
        let pdi_pops = levels_of("\u{2066}\u{202B}ש\u{2069}a", false);
        assert_eq!(pdi_pops[2], 3, "RLE inside LRI raises 2 -> 3: {pdi_pops:?}");
        assert_eq!(pdi_pops[4], 0, "PDI closes LRI and unclosed RLE: {pdi_pops:?}");

        // Depth 125 accepted, overflow handled cleanly.
        let mut s = String::new();
        for _ in 0..70 {
            s.push('\u{202B}'); // RLE
            s.push('\u{202A}'); // LRE
        }
        s.push('a');
        for _ in 0..70 {
            s.push('\u{202C}');
            s.push('\u{202C}');
        }
        let lvls = levels_of(&s, false);
        // Explicit stack stops at MAX_DEPTH (125); rule I1/I2 may raise an odd 125 L to 126.
        assert!(lvls.iter().all(|&l| l <= MAX_DEPTH + 1), "max exceeded");
        assert!(lvls.iter().copied().max().unwrap() >= 124);
    }

    #[test]
    fn l1_resets_trailing_whitespace_and_segment_separators() {
        let chars: Vec<char> = "שלום abc \t ".chars().collect();
        let mut lvls = resolve_levels(&chars, true);
        assert_eq!(lvls[5], 2);
        apply_l1(&chars, &mut lvls, 1);
        // Trailing WS, S, WS reset to paragraph base level 1.
        assert_eq!(lvls[8], 1, "{lvls:?}");
        assert_eq!(lvls[9], 1, "{lvls:?}");
        assert_eq!(lvls[10], 1, "{lvls:?}");
        // Non-trailing LTR letters remain level 2.
        assert_eq!(&lvls[5..8], &[2, 2, 2], "{lvls:?}");
    }
}
