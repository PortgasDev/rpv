//! The int8 quantiser of `lab/nn/FORMAT.md`, "Int8 execution": symmetric, zero point 0, round half to even,
//! clamped to +-127; weights with one scale per output channel.

/// `clamp(roundeven(x / s), -127, 127)`, `x / s` in float32.
pub(crate) fn quantise(x: f32, s: f32) -> i32 {
    (x / s).round_ties_even().clamp(-127.0, 127.0) as i32
}

/// `s_c = max |w[c, :, :, :]| / 127` for OIHW weights with `cout` output channels (`1.0` for an all-zero channel).
pub(crate) fn weight_scales(w: &[f32], cout: usize) -> Vec<f32> {
    let per = w.len() / cout;
    w.chunks(per)
        .map(|c| {
            let s = c.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0;
            if s == 0.0 { 1.0 } else { s }
        })
        .collect()
}

/// Quantised OIHW weights and their per-output-channel scales.
pub(crate) fn quantise_weights(w: &[f32], cout: usize) -> (Vec<i8>, Vec<f32>) {
    let scales = weight_scales(w, cout);
    let per = w.len() / cout;
    let q = w
        .iter()
        .enumerate()
        .map(|(i, &x)| quantise(x, scales[i / per]) as i8)
        .collect();
    (q, scales)
}

/// The quantised weights times their scale, in float32: what the simulation convolves with.
pub(crate) fn dequantised_weights(w: &[f32], cout: usize) -> Vec<f32> {
    let (q, s) = quantise_weights(w, cout);
    let per = w.len() / cout;
    q.iter()
        .enumerate()
        .map(|(i, &x)| f32::from(x) * s[i / per])
        .collect()
}

#[cfg(test)]
/// Four int8 values in one word, the first in the lowest byte.
pub(crate) fn pack4(q: [i32; 4]) -> u32 {
    q.iter()
        .enumerate()
        .fold(0, |w, (i, &x)| w | (u32::from(x as i8 as u8) << (8 * i)))
}

/// Int8 weights in the layout of the packed convolution variants: one word per (tap, input quad, output channel),
/// index `((tap * ceil(cin / 4) + q) * 4 * ceil(cout / 4) + o`, `tap = ky * k + kx`; the four bytes are the input
/// channels `4 q .. 4 q + 3`, channels past `cin` and outputs past `cout` zero.
pub(crate) fn pack_int8_conv(q: &[i8], cout: usize, cin: usize, k: usize) -> Vec<u32> {
    let (cq, coutp) = (cin.div_ceil(4), cout.div_ceil(4) * 4);
    let mut out = vec![0u32; k * k * cq * coutp];
    for o in 0..cout {
        for ci in 0..cin {
            for tap in 0..k * k {
                let v = q[(o * cin + ci) * k * k + tap];
                out[(tap * cq + ci / 4) * coutp + o] |= u32::from(v as u8) << (8 * (ci % 4));
            }
        }
    }
    out
}

/// Int8 weights in `(k_chunk, tap, n_tile)` ColumnMajor tiles for `VK_KHR_cooperative_matrix`:
/// per `(k_chunk, tap, n_tile)`, 16 columns x `k_tile / 4` packed `u32` words
/// (`128` words for `k_tile=32`, `64` words for `k_tile=16`; channels/outputs past `cin`/`cout` zero-padded).
/// When `coop_spv::uses_pack2(cin as u32, k as u32, stride as u32, k_tile as u32)` holds,
/// consecutive horizontal tap pairs `(2*p, 2*p+1)` pack into the lower/upper 16 bytes of each `k_tile=32` column.
pub(crate) fn pack_int8_conv_coop(
    q: &[i8],
    cout: usize,
    cin: usize,
    k: usize,
    stride: usize,
    k_tile: usize,
) -> Vec<u32> {
    assert!(k_tile == 32 || k_tile == 16);
    let words_per_col = k_tile / 4;
    let tile_words = 16 * words_per_col;
    let n_tiles = cout.div_ceil(16);
    if crate::coop_spv::uses_pack2(cin as u32, k as u32, stride as u32, k_tile as u32) {
        let kx_pairs = k.div_ceil(2);
        let packed_taps = k * kx_pairs;
        let mut out = vec![0u32; packed_taps * n_tiles * tile_words];
        for o in 0..cout {
            let nt = o / 16;
            let ol = o % 16;
            for ci in 0..cin {
                for ky in 0..k {
                    for kx in 0..k {
                        let kp = kx / 2;
                        let ci_loc = (kx % 2) * 16 + ci;
                        let ql = ci_loc / 4;
                        let byte = ci_loc % 4;
                        let p_tap = ky * kx_pairs + kp;
                        let tap = ky * k + kx;
                        let idx = ((p_tap * n_tiles + nt) * 16 + ol) * words_per_col + ql;
                        let v = q[(o * cin + ci) * (k * k) + tap];
                        out[idx] |= u32::from(v as u8) << (8 * byte);
                    }
                }
            }
        }
        return out;
    }
    let k_chunks = cin.div_ceil(k_tile);
    let taps = k * k;
    let mut out = vec![0u32; k_chunks * taps * n_tiles * tile_words];
    for o in 0..cout {
        for ci in 0..cin {
            for tap in 0..taps {
                let kc = ci / k_tile;
                let ci_loc = ci % k_tile;
                let ql = ci_loc / 4;
                let byte = ci_loc % 4;
                let nt = o / 16;
                let ol = o % 16;
                let idx = (((kc * taps + tap) * n_tiles + nt) * 16 + ol) * words_per_col + ql;
                let v = q[(o * cin + ci) * taps + tap];
                out[idx] |= u32::from(v as u8) << (8 * byte);
            }
        }
    }
    out
}

/// Converts IEEE-754 binary16 bits to `f32` (exact for all finite values, including subnormals).
pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h) & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e: u32 = 127 - 14;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((m & 0x03ff) << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7f80_0000);
        }
        return f32::from_bits(sign | 0x7fc0_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Converts `f32` to IEEE-754 binary16 bits (round-to-nearest-even, clamped to `[-65504, 65504]`, NaN -> 0).
pub(crate) fn f32_to_f16_bits(x: f32) -> u16 {
    if !x.is_finite() {
        return if x.is_nan() {
            0
        } else if x.is_sign_negative() {
            0xfbff // -65504.0
        } else {
            0x7bff // +65504.0
        };
    }
    let c = x.clamp(-65504.0, 65504.0);
    let bits = c.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        // Subnormal: shift implicit 1 bit + mantissa right by (1 - new_exp + 13).
        let shift = (14 - new_exp) as u32;
        let full = mant | 0x0080_0000;
        let q = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let round = if rem > half || (rem == half && (q & 1) != 0) {
            1
        } else {
            0
        };
        return sign | (q + round) as u16;
    }
    let q = mant >> 13;
    let rem = mant & 0x1fff;
    let round = if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        1
    } else {
        0
    };
    let res = (new_exp as u32) << 10 | q;
    sign | ((res + round) as u16)
}

/// Packs OIHW `f32` weights (`cout`, `cin`, `k`, `k`) into the `16x16x16` FP16 cooperative-matrix
/// layout (`8 u32` = `16 f16` per column), optionally multiplying each input channel by `in_unscale[ci]`.
pub(crate) fn pack_fp16_conv_coop(
    w: &[f32],
    cout: usize,
    cin: usize,
    k: usize,
    in_unscale: Option<&[f32]>,
) -> Vec<u32> {
    let k_chunks = cin.div_ceil(16);
    let n_tiles = cout.div_ceil(16);
    let taps = k * k;
    let mut out = vec![0u32; k_chunks * taps * n_tiles * 16 * 8];
    for o in 0..cout {
        for ci in 0..cin {
            let scale = in_unscale.map_or(1.0, |u| u[ci]);
            let kc = ci / 16;
            let ci_loc = ci % 16;
            let wl = ci_loc / 2;
            let half = ci_loc % 2;
            let nt = o / 16;
            let ol = o % 16;
            for tap in 0..taps {
                let val = w[(o * cin + ci) * taps + tap] * scale;
                let idx = (((kc * taps + tap) * n_tiles + nt) * 16 + ol) * 8 + wl;
                out[idx] |= u32::from(f32_to_f16_bits(val)) << (16 * half);
            }
        }
    }
    out
}

#[cfg(test)]
mod coop_pack_tests {
    use super::*;

    #[test]
    fn f32_to_f16_bits_handles_special_values_and_ties_to_even() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xbc00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0x0000);
        assert_eq!(f32_to_f16_bits(1e9), 0x7bff);
        assert_eq!(f32_to_f16_bits(-1e9), 0xfbff);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7bff);
        // Smallest positive subnormal: 2^-24
        assert_eq!(f32_to_f16_bits(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_bits(2f32.powi(-25)), 0x0000); // tie to even (0)
        // 1.0 + 2^-11 is exact tie between 1.0 (even) and 1.0+2^-10 (odd) -> 1.0
        assert_eq!(f32_to_f16_bits(1.0 + 2f32.powi(-11)), 0x3c00);
        // (1.0 + 2^-10) + 2^-11 ties to even (1.0 + 2^-9)
        assert_eq!(
            f32_to_f16_bits(1.0 + 2f32.powi(-10) + 2f32.powi(-11)),
            0x3c02
        );
    }

    #[test]
    fn pack_fp16_conv_coop_pads_and_applies_unscale() {
        let (cin, cout, k) = (28usize, 32usize, 3usize);
        let w: Vec<f32> = (0..(cout * cin * k * k))
            .map(|i| ((i as i32 * 5 % 101) - 50) as f32 * 0.0625)
            .collect();
        let unscale: Vec<f32> = (0..cin)
            .map(|c| if c % 2 == 0 { 2.0 } else { 0.5 })
            .collect();
        let packed = pack_fp16_conv_coop(&w, cout, cin, k, Some(&unscale));
        assert_eq!(packed.len(), 2 * 9 * 2 * 16 * 8);
        let read_half = |tap: usize, o: usize, ci: usize| -> u16 {
            let idx =
                (((ci / 16) * 9 + tap) * 2 + (o / 16)) * 16 * 8 + (o % 16) * 8 + (ci % 16) / 2;
            ((packed[idx] >> (16 * (ci % 2))) & 0xffff) as u16
        };
        for o in 0..cout {
            for ci in 0..32 {
                for tap in 0..9 {
                    let want = if ci < cin {
                        f32_to_f16_bits(w[(o * cin + ci) * 9 + tap] * unscale[ci])
                    } else {
                        0
                    };
                    assert_eq!(read_half(tap, o, ci), want, "o={o} ci={ci} tap={tap}");
                }
            }
        }
    }

    #[test]
    fn pack_int8_conv_coop_pads_and_places_columns() {
        let (cin, cout, k) = (24usize, 24usize, 3usize);
        let q: Vec<i8> = (0..(cout * cin * k * k))
            .map(|i| ((i as i32 * 7 % 251) - 125) as i8)
            .collect();
        for k_tile in [32usize, 16] {
            let words_per_col = k_tile / 4;
            let k_chunks = cin.div_ceil(k_tile);
            let n_tiles = cout.div_ceil(16);
            let packed = pack_int8_conv_coop(&q, cout, cin, k, 1, k_tile);
            assert_eq!(
                packed.len(),
                k_chunks * k * k * n_tiles * 16 * words_per_col
            );
            let read_byte = |tap: usize, o: usize, ci: usize| -> i8 {
                let kc = ci / k_tile;
                let ci_loc = ci % k_tile;
                let idx = (((kc * k * k + tap) * n_tiles + (o / 16)) * 16 + (o % 16))
                    * words_per_col
                    + (ci_loc / 4);
                ((packed[idx] >> (8 * (ci % 4))) & 0xff) as u8 as i8
            };
            for o in 0..32 {
                for ci in 0..32 {
                    for tap in 0..9 {
                        let got = read_byte(tap, o, ci);
                        let want = if o < cout && ci < cin {
                            q[(o * cin + ci) * 9 + tap]
                        } else {
                            0
                        };
                        assert_eq!(
                            got, want,
                            "k_tile={k_tile} mismatch at tap={tap} o={o} ci={ci}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pack_int8_conv_coop_pack2_groups_horizontal_taps() {
        for k in [2usize, 3] {
            let (cin, cout) = (16usize, 16usize);
            let q: Vec<i8> = (0..(cout * cin * k * k))
                .map(|i| ((i as i32 * 11 % 241) - 120) as i8)
                .collect();
            let packed = pack_int8_conv_coop(&q, cout, cin, k, 1, 32);
            let kx_pairs = k.div_ceil(2);
            assert_eq!(packed.len(), k * kx_pairs * 16 * 8);
            for o in 0..cout {
                for ky in 0..k {
                    for kp in 0..kx_pairs {
                        let p_tap = ky * kx_pairs + kp;
                        for half in 0..2 {
                            let kx = kp * 2 + half;
                            for ci in 0..cin {
                                let ci_loc = half * 16 + ci;
                                let idx = ((p_tap * 16) + o) * 8 + ci_loc / 4;
                                let got = ((packed[idx] >> (8 * (ci % 4))) & 0xff) as u8 as i8;
                                let want = if kx < k {
                                    q[(o * cin + ci) * (k * k) + ky * k + kx]
                                } else {
                                    0
                                };
                                assert_eq!(got, want, "k={k} o={o} ky={ky} kx={kx} ci={ci}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn f16_bits_to_f32_exhaustive_roundtrip_and_specials() {
        for h in 0..=u16::MAX {
            let exp = (h >> 10) & 0x1f;
            let f = f16_bits_to_f32(h);
            if exp == 31 {
                if (h & 0x03ff) == 0 {
                    assert!(f.is_infinite());
                    assert_eq!(f.is_sign_negative(), (h & 0x8000) != 0);
                } else {
                    assert!(f.is_nan());
                }
            } else {
                assert_eq!(
                    f32_to_f16_bits(f),
                    h,
                    "roundtrip failed for 0x{h:04x} ({f})"
                );
            }
        }
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_bits_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x03ff), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x0400), 2.0f32.powi(-14));
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(f16_bits_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_bits_to_f32(0xfbff), -65504.0);
        assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_bits_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_bits_to_f32(0x7e00).is_nan());
    }
}
