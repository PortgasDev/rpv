//! Runtime-dispatched AVX2 SIMD kernels for VP8 prediction, IDCT and loop filtering.
//!
//! All `unsafe` code in `rpv-vp8` is isolated here. Set `RPV_VP8_SIMD=0` to force
//! the scalar reference paths.
#![allow(unsafe_code)]

use std::sync::OnceLock;

#[inline]
pub(crate) fn avx2_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if std::env::var_os("RPV_VP8_SIMD").is_some_and(|v| v == "0") {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

#[cfg(target_arch = "x86_64")]
const SIXTAP_F: [[i16; 6]; 8] = [
    [0, 0, 128, 0, 0, 0],
    [0, -6, 123, 12, -1, 0],
    [2, -11, 108, 36, -8, 1],
    [0, -9, 93, 50, -6, 0],
    [3, -16, 77, 77, -16, 3],
    [0, -6, 50, 93, -9, 0],
    [1, -8, 36, 108, -11, 2],
    [0, -1, 12, 123, -6, 0],
];

// ---------------------------------------------------------------------------
// Safe dispatch entrypoints (return `false` to fall back to scalar).
// ---------------------------------------------------------------------------

pub(crate) fn sixtap_h(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || mx == 0 || mx >= 8 || h == 0 || !matches!(w, 4 | 8 | 16) {
            return false;
        }
        if dst.len() < (h - 1) * dst_stride + w || src.len() < (h - 1) * src_stride + w + 5 {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe { avx2::sixtap_h(dst, dst_stride, src, src_stride, w, h, mx) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, dst_stride, src, src_stride, w, h, mx);
        false
    }
}

pub(crate) fn sixtap_v(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    my: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || my == 0 || my >= 8 || h == 0 || !matches!(w, 4 | 8 | 16) {
            return false;
        }
        if dst.len() < (h - 1) * dst_stride + w || src.len() < (h + 4) * src_stride + w {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe { avx2::sixtap_v(dst, dst_stride, src, src_stride, w, h, my) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, dst_stride, src, src_stride, w, h, my);
        false
    }
}

pub(crate) fn sixtap_hv(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled()
            || mx == 0
            || mx >= 8
            || my == 0
            || my >= 8
            || h == 0
            || h > 16
            || !matches!(w, 4 | 8 | 16)
        {
            return false;
        }
        if dst.len() < (h - 1) * dst_stride + w || src.len() < (h + 4) * src_stride + w + 5 {
            return false;
        }
        let mut tmp = [0u8; 21 * 16];
        // SAFETY: `avx2_enabled()` verified AVX2 support; `tmp` holds `21 * 16 >= (h + 5) * 16`.
        unsafe {
            avx2::sixtap_h(&mut tmp, 16, src, src_stride, w, h + 5, mx);
            avx2::sixtap_v(dst, dst_stride, &tmp, 16, w, h, my);
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, dst_stride, src, src_stride, w, h, mx, my);
        false
    }
}

pub(crate) fn bilinear_h(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || mx == 0 || mx >= 8 || h == 0 || !matches!(w, 4 | 8 | 16) {
            return false;
        }
        if dst.len() < (h - 1) * dst_stride + w || src.len() < (h - 1) * src_stride + w + 1 {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe { avx2::bilinear_h(dst, dst_stride, src, src_stride, w, h, mx) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, dst_stride, src, src_stride, w, h, mx);
        false
    }
}

pub(crate) fn bilinear_v(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    my: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || my == 0 || my >= 8 || h == 0 || !matches!(w, 4 | 8 | 16) {
            return false;
        }
        if dst.len() < (h - 1) * dst_stride + w || src.len() < h * src_stride + w {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe { avx2::bilinear_v(dst, dst_stride, src, src_stride, w, h, my) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, dst_stride, src, src_stride, w, h, my);
        false
    }
}

pub(crate) fn bilinear_hv(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled()
            || mx == 0
            || mx >= 8
            || my == 0
            || my >= 8
            || h == 0
            || h > 16
            || !matches!(w, 4 | 8 | 16)
        {
            return false;
        }
        if dst.len() < (h - 1) * dst_stride + w || src.len() < h * src_stride + w + 1 {
            return false;
        }
        let mut tmp = [0u8; 17 * 16];
        // SAFETY: `avx2_enabled()` verified AVX2 support; `tmp` holds `17 * 16 >= (h + 1) * 16`.
        unsafe {
            avx2::bilinear_h(&mut tmp, 16, src, src_stride, w, h + 1, mx);
            avx2::bilinear_v(dst, dst_stride, &tmp, 16, w, h, my);
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, dst_stride, src, src_stride, w, h, mx, my);
        false
    }
}

pub(crate) fn idct_add_inplace(dst: &mut [u8], stride: usize, block: &[i16; 16]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || dst.len() < 3 * stride + 4 {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe { avx2::idct_add_inplace(dst, stride, block) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, stride, block);
        false
    }
}

pub(crate) fn dc_add(dst: &mut [u8], stride: usize, block: &[i16; 16]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || dst.len() < 3 * stride + 4 {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe { avx2::dc_add(dst, stride, block) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, stride, block);
        false
    }
}

pub(crate) fn tm_n(buf: &mut [u8], stride: usize, base: usize, n: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || !matches!(n, 8 | 16) || base < stride + 1 {
            return false;
        }
        if buf.len() < base + (n - 1) * stride + n {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe { avx2::tm_n(buf, stride, base, n) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (buf, stride, base, n);
        false
    }
}

pub(crate) fn simple_h_edge(
    buf: &mut [u8],
    at: usize,
    stride: usize,
    cols: usize,
    limit: i32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || !matches!(cols, 8 | 16) || at < 2 * stride {
            return false;
        }
        if buf.len() < at + stride + cols {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe {
            if cols == 16 {
                avx2::simple_h_edge_16(buf, at, stride, limit);
            } else {
                avx2::simple_h_edge_8(buf, at, stride, limit);
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (buf, at, stride, cols, limit);
        false
    }
}

pub(crate) fn simple_v_edge(
    buf: &mut [u8],
    at: usize,
    stride: usize,
    rows: usize,
    limit: i32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || !matches!(rows, 8 | 16) || at < 2 {
            return false;
        }
        if buf.len() < at + (rows - 1) * stride + 2 {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe { avx2::simple_v_edge(buf, at, stride, rows, limit) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (buf, at, stride, rows, limit);
        false
    }
}

pub(crate) fn normal_h_edge(
    buf: &mut [u8],
    at: usize,
    stride: usize,
    cols: usize,
    edge_limit: i32,
    interior_limit: i32,
    hev: i32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || !matches!(cols, 8 | 16) || at < 4 * stride {
            return false;
        }
        if buf.len() < at + 3 * stride + cols {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe {
            if cols == 16 {
                avx2::normal_h_edge_16(buf, at, stride, edge_limit, interior_limit, hev);
            } else {
                avx2::normal_h_edge_8(buf, at, stride, edge_limit, interior_limit, hev);
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (buf, at, stride, cols, edge_limit, interior_limit, hev);
        false
    }
}

pub(crate) fn normal_v_edge(
    buf: &mut [u8],
    at: usize,
    stride: usize,
    rows: usize,
    edge_limit: i32,
    interior_limit: i32,
    hev: i32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || !matches!(rows, 8 | 16) || at < 4 {
            return false;
        }
        if buf.len() < at + (rows - 1) * stride + 4 {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe {
            avx2::normal_v_edge(buf, at, stride, rows, edge_limit, interior_limit, hev);
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (buf, at, stride, rows, edge_limit, interior_limit, hev);
        false
    }
}

pub(crate) fn sub_h_edge(
    buf: &mut [u8],
    at: usize,
    stride: usize,
    cols: usize,
    edge_limit: i32,
    interior_limit: i32,
    hev: i32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || !matches!(cols, 8 | 16) || at < 4 * stride {
            return false;
        }
        if buf.len() < at + 3 * stride + cols {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe {
            if cols == 16 {
                avx2::sub_h_edge_16(buf, at, stride, edge_limit, interior_limit, hev);
            } else {
                avx2::sub_h_edge_8(buf, at, stride, edge_limit, interior_limit, hev);
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (buf, at, stride, cols, edge_limit, interior_limit, hev);
        false
    }
}

pub(crate) fn sub_v_edge(
    buf: &mut [u8],
    at: usize,
    stride: usize,
    rows: usize,
    edge_limit: i32,
    interior_limit: i32,
    hev: i32,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !avx2_enabled() || !matches!(rows, 8 | 16) || at < 4 {
            return false;
        }
        if buf.len() < at + (rows - 1) * stride + 4 {
            return false;
        }
        // SAFETY: `avx2_enabled()` verified AVX2 support and bounds were checked above.
        unsafe {
            avx2::sub_v_edge(buf, at, stride, rows, edge_limit, interior_limit, hev);
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (buf, at, stride, rows, edge_limit, interior_limit, hev);
        false
    }
}

// ---------------------------------------------------------------------------
// AVX2 implementations
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::SIXTAP_F;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_u8x16_i16(ptr: *const u8) -> __m256i {
        unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(ptr.cast::<__m128i>())) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_u8x8_i16(ptr: *const u8) -> __m128i {
        unsafe { _mm_cvtepu8_epi16(_mm_loadl_epi64(ptr.cast::<__m128i>())) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_u8x4_i16(ptr: *const u8) -> __m128i {
        unsafe {
            let v = ptr.cast::<u32>().read_unaligned() as i32;
            _mm_cvtepu8_epi16(_mm_cvtsi32_si128(v))
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_i16x16_u8(ptr: *mut u8, v: __m256i) {
        unsafe {
            let lo = _mm256_castsi256_si128(v);
            let hi = _mm256_extracti128_si256(v, 1);
            _mm_storeu_si128(ptr.cast::<__m128i>(), _mm_packus_epi16(lo, hi));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_i16x8_u8(ptr: *mut u8, v: __m128i) {
        unsafe {
            let packed = _mm_packus_epi16(v, v);
            _mm_storel_epi64(ptr.cast::<__m128i>(), packed);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_i16x4_u8(ptr: *mut u8, v: __m128i) {
        unsafe {
            let packed = _mm_packus_epi16(v, v);
            ptr.cast::<u32>()
                .write_unaligned(_mm_cvtsi128_si32(packed) as u32);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pair_coeff_256(a: i16, b: i16) -> __m256i {
        let packed = (u32::from(a as u16) | (u32::from(b as u16) << 16)) as i32;
        _mm256_set1_epi32(packed)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pair_coeff_128(a: i16, b: i16) -> __m128i {
        let packed = (u32::from(a as u16) | (u32::from(b as u16) << 16)) as i32;
        _mm_set1_epi32(packed)
    }

    /// Computes one 16-pixel 6-tap row in exact `i32` (never overflows `i16`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sixtap_row_16(
        s0: __m256i,
        s1: __m256i,
        s2: __m256i,
        s3: __m256i,
        s4: __m256i,
        s5: __m256i,
        f: [i16; 6],
        has_outer: bool,
    ) -> __m128i {
        unsafe {
            let c64 = _mm256_set1_epi32(64);
            let c12 = pair_coeff_256(f[1], f[2]);
            let c34 = pair_coeff_256(f[3], f[4]);
            let mut lo = _mm256_add_epi32(
                c64,
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(s1, s2), c12),
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(s3, s4), c34),
                ),
            );
            let mut hi = _mm256_add_epi32(
                c64,
                _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(s1, s2), c12),
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(s3, s4), c34),
                ),
            );
            if has_outer {
                let c05 = pair_coeff_256(f[0], f[5]);
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(s0, s5), c05));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(s0, s5), c05));
            }
            let lo = _mm256_srai_epi32(lo, 7);
            let hi = _mm256_srai_epi32(hi, 7);
            let p16 = _mm256_packs_epi32(lo, hi);
            _mm_packus_epi16(
                _mm256_castsi256_si128(p16),
                _mm256_extracti128_si256(p16, 1),
            )
        }
    }

    /// Computes one 8-pixel 6-tap row in exact `i32`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sixtap_row_8(
        s0: __m128i,
        s1: __m128i,
        s2: __m128i,
        s3: __m128i,
        s4: __m128i,
        s5: __m128i,
        f: [i16; 6],
        has_outer: bool,
    ) -> __m128i {
        unsafe {
            let c64 = _mm_set1_epi32(64);
            let c12 = pair_coeff_128(f[1], f[2]);
            let c34 = pair_coeff_128(f[3], f[4]);
            let mut lo = _mm_add_epi32(
                c64,
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi16(s1, s2), c12),
                    _mm_madd_epi16(_mm_unpacklo_epi16(s3, s4), c34),
                ),
            );
            let mut hi = _mm_add_epi32(
                c64,
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpackhi_epi16(s1, s2), c12),
                    _mm_madd_epi16(_mm_unpackhi_epi16(s3, s4), c34),
                ),
            );
            if has_outer {
                let c05 = pair_coeff_128(f[0], f[5]);
                lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(s0, s5), c05));
                hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(s0, s5), c05));
            }
            let p16 = _mm_packs_epi32(_mm_srai_epi32(lo, 7), _mm_srai_epi32(hi, 7));
            _mm_packus_epi16(p16, p16)
        }
    }

    /// Computes one 4-pixel 6-tap row in exact `i32`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sixtap_row_4(
        s0: __m128i,
        s1: __m128i,
        s2: __m128i,
        s3: __m128i,
        s4: __m128i,
        s5: __m128i,
        f: [i16; 6],
        has_outer: bool,
    ) -> u32 {
        unsafe {
            let c64 = _mm_set1_epi32(64);
            let c12 = pair_coeff_128(f[1], f[2]);
            let c34 = pair_coeff_128(f[3], f[4]);
            let mut sum = _mm_add_epi32(
                c64,
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi16(s1, s2), c12),
                    _mm_madd_epi16(_mm_unpacklo_epi16(s3, s4), c34),
                ),
            );
            if has_outer {
                let c05 = pair_coeff_128(f[0], f[5]);
                sum = _mm_add_epi32(sum, _mm_madd_epi16(_mm_unpacklo_epi16(s0, s5), c05));
            }
            let p16 = _mm_packs_epi32(_mm_srai_epi32(sum, 7), _mm_setzero_si128());
            _mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)) as u32
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sixtap_h(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        mx: usize,
    ) {
        let f = SIXTAP_F[mx];
        let has_outer = f[0] != 0 || f[5] != 0;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        unsafe {
            match w {
                16 => {
                    for r in 0..h {
                        let rp = sp.add(r * src_stride);
                        let s0 = if has_outer {
                            load_u8x16_i16(rp)
                        } else {
                            _mm256_setzero_si256()
                        };
                        let s1 = load_u8x16_i16(rp.add(1));
                        let s2 = load_u8x16_i16(rp.add(2));
                        let s3 = load_u8x16_i16(rp.add(3));
                        let s4 = load_u8x16_i16(rp.add(4));
                        let s5 = if has_outer {
                            load_u8x16_i16(rp.add(5))
                        } else {
                            _mm256_setzero_si256()
                        };
                        let out = sixtap_row_16(s0, s1, s2, s3, s4, s5, f, has_outer);
                        _mm_storeu_si128(dp.add(r * dst_stride).cast::<__m128i>(), out);
                    }
                }
                8 => {
                    for r in 0..h {
                        let rp = sp.add(r * src_stride);
                        let s0 = if has_outer {
                            load_u8x8_i16(rp)
                        } else {
                            _mm_setzero_si128()
                        };
                        let s1 = load_u8x8_i16(rp.add(1));
                        let s2 = load_u8x8_i16(rp.add(2));
                        let s3 = load_u8x8_i16(rp.add(3));
                        let s4 = load_u8x8_i16(rp.add(4));
                        let s5 = if has_outer {
                            load_u8x8_i16(rp.add(5))
                        } else {
                            _mm_setzero_si128()
                        };
                        let out = sixtap_row_8(s0, s1, s2, s3, s4, s5, f, has_outer);
                        _mm_storel_epi64(dp.add(r * dst_stride).cast::<__m128i>(), out);
                    }
                }
                _ => {
                    for r in 0..h {
                        let rp = sp.add(r * src_stride);
                        let s0 = if has_outer {
                            load_u8x4_i16(rp)
                        } else {
                            _mm_setzero_si128()
                        };
                        let s1 = load_u8x4_i16(rp.add(1));
                        let s2 = load_u8x4_i16(rp.add(2));
                        let s3 = load_u8x4_i16(rp.add(3));
                        let s4 = load_u8x4_i16(rp.add(4));
                        let s5 = if has_outer {
                            load_u8x4_i16(rp.add(5))
                        } else {
                            _mm_setzero_si128()
                        };
                        let out = sixtap_row_4(s0, s1, s2, s3, s4, s5, f, has_outer);
                        dp.add(r * dst_stride).cast::<u32>().write_unaligned(out);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sixtap_v(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        my: usize,
    ) {
        let f = SIXTAP_F[my];
        let has_outer = f[0] != 0 || f[5] != 0;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        unsafe {
            match w {
                16 => {
                    let mut s0 = load_u8x16_i16(sp);
                    let mut s1 = load_u8x16_i16(sp.add(src_stride));
                    let mut s2 = load_u8x16_i16(sp.add(2 * src_stride));
                    let mut s3 = load_u8x16_i16(sp.add(3 * src_stride));
                    let mut s4 = load_u8x16_i16(sp.add(4 * src_stride));
                    for r in 0..h {
                        let s5 = load_u8x16_i16(sp.add((r + 5) * src_stride));
                        let out = sixtap_row_16(s0, s1, s2, s3, s4, s5, f, has_outer);
                        _mm_storeu_si128(dp.add(r * dst_stride).cast::<__m128i>(), out);
                        s0 = s1;
                        s1 = s2;
                        s2 = s3;
                        s3 = s4;
                        s4 = s5;
                    }
                }
                8 => {
                    let mut s0 = load_u8x8_i16(sp);
                    let mut s1 = load_u8x8_i16(sp.add(src_stride));
                    let mut s2 = load_u8x8_i16(sp.add(2 * src_stride));
                    let mut s3 = load_u8x8_i16(sp.add(3 * src_stride));
                    let mut s4 = load_u8x8_i16(sp.add(4 * src_stride));
                    for r in 0..h {
                        let s5 = load_u8x8_i16(sp.add((r + 5) * src_stride));
                        let out = sixtap_row_8(s0, s1, s2, s3, s4, s5, f, has_outer);
                        _mm_storel_epi64(dp.add(r * dst_stride).cast::<__m128i>(), out);
                        s0 = s1;
                        s1 = s2;
                        s2 = s3;
                        s3 = s4;
                        s4 = s5;
                    }
                }
                _ => {
                    let mut s0 = load_u8x4_i16(sp);
                    let mut s1 = load_u8x4_i16(sp.add(src_stride));
                    let mut s2 = load_u8x4_i16(sp.add(2 * src_stride));
                    let mut s3 = load_u8x4_i16(sp.add(3 * src_stride));
                    let mut s4 = load_u8x4_i16(sp.add(4 * src_stride));
                    for r in 0..h {
                        let s5 = load_u8x4_i16(sp.add((r + 5) * src_stride));
                        let out = sixtap_row_4(s0, s1, s2, s3, s4, s5, f, has_outer);
                        dp.add(r * dst_stride).cast::<u32>().write_unaligned(out);
                        s0 = s1;
                        s1 = s2;
                        s2 = s3;
                        s3 = s4;
                        s4 = s5;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn bilinear_h(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        mx: usize,
    ) {
        let w0 = (8 - mx) as i16;
        let w1 = mx as i16;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        unsafe {
            match w {
                16 => {
                    let wa = _mm256_set1_epi16(w0);
                    let wb = _mm256_set1_epi16(w1);
                    let c4 = _mm256_set1_epi16(4);
                    for r in 0..h {
                        let rp = sp.add(r * src_stride);
                        let a = load_u8x16_i16(rp);
                        let b = load_u8x16_i16(rp.add(1));
                        let sum = _mm256_add_epi16(
                            c4,
                            _mm256_add_epi16(_mm256_mullo_epi16(a, wa), _mm256_mullo_epi16(b, wb)),
                        );
                        store_i16x16_u8(dp.add(r * dst_stride), _mm256_srai_epi16(sum, 3));
                    }
                }
                8 => {
                    let wa = _mm_set1_epi16(w0);
                    let wb = _mm_set1_epi16(w1);
                    let c4 = _mm_set1_epi16(4);
                    for r in 0..h {
                        let rp = sp.add(r * src_stride);
                        let a = load_u8x8_i16(rp);
                        let b = load_u8x8_i16(rp.add(1));
                        let sum = _mm_add_epi16(
                            c4,
                            _mm_add_epi16(_mm_mullo_epi16(a, wa), _mm_mullo_epi16(b, wb)),
                        );
                        store_i16x8_u8(dp.add(r * dst_stride), _mm_srai_epi16(sum, 3));
                    }
                }
                _ => {
                    let wa = _mm_set1_epi16(w0);
                    let wb = _mm_set1_epi16(w1);
                    let c4 = _mm_set1_epi16(4);
                    for r in 0..h {
                        let rp = sp.add(r * src_stride);
                        let a = load_u8x4_i16(rp);
                        let b = load_u8x4_i16(rp.add(1));
                        let sum = _mm_add_epi16(
                            c4,
                            _mm_add_epi16(_mm_mullo_epi16(a, wa), _mm_mullo_epi16(b, wb)),
                        );
                        store_i16x4_u8(dp.add(r * dst_stride), _mm_srai_epi16(sum, 3));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn bilinear_v(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        my: usize,
    ) {
        let w0 = (8 - my) as i16;
        let w1 = my as i16;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        unsafe {
            match w {
                16 => {
                    let wa = _mm256_set1_epi16(w0);
                    let wb = _mm256_set1_epi16(w1);
                    let c4 = _mm256_set1_epi16(4);
                    let mut a = load_u8x16_i16(sp);
                    for r in 0..h {
                        let b = load_u8x16_i16(sp.add((r + 1) * src_stride));
                        let sum = _mm256_add_epi16(
                            c4,
                            _mm256_add_epi16(_mm256_mullo_epi16(a, wa), _mm256_mullo_epi16(b, wb)),
                        );
                        store_i16x16_u8(dp.add(r * dst_stride), _mm256_srai_epi16(sum, 3));
                        a = b;
                    }
                }
                8 => {
                    let wa = _mm_set1_epi16(w0);
                    let wb = _mm_set1_epi16(w1);
                    let c4 = _mm_set1_epi16(4);
                    let mut a = load_u8x8_i16(sp);
                    for r in 0..h {
                        let b = load_u8x8_i16(sp.add((r + 1) * src_stride));
                        let sum = _mm_add_epi16(
                            c4,
                            _mm_add_epi16(_mm_mullo_epi16(a, wa), _mm_mullo_epi16(b, wb)),
                        );
                        store_i16x8_u8(dp.add(r * dst_stride), _mm_srai_epi16(sum, 3));
                        a = b;
                    }
                }
                _ => {
                    let wa = _mm_set1_epi16(w0);
                    let wb = _mm_set1_epi16(w1);
                    let c4 = _mm_set1_epi16(4);
                    let mut a = load_u8x4_i16(sp);
                    for r in 0..h {
                        let b = load_u8x4_i16(sp.add((r + 1) * src_stride));
                        let sum = _mm_add_epi16(
                            c4,
                            _mm_add_epi16(_mm_mullo_epi16(a, wa), _mm_mullo_epi16(b, wb)),
                        );
                        store_i16x4_u8(dp.add(r * dst_stride), _mm_srai_epi16(sum, 3));
                        a = b;
                    }
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose4_i32(r0: __m128i, r1: __m128i, r2: __m128i, r3: __m128i) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi32(r0, r1);
        let t1 = _mm_unpackhi_epi32(r0, r1);
        let t2 = _mm_unpacklo_epi32(r2, r3);
        let t3 = _mm_unpackhi_epi32(r2, r3);
        [
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn idct_mul_cos(v: __m128i) -> __m128i {
        let c = _mm_set1_epi32(20091);
        _mm_add_epi32(_mm_srai_epi32(_mm_mullo_epi32(v, c), 16), v)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn idct_mul_sin(v: __m128i) -> __m128i {
        let s = _mm_set1_epi32(35468);
        _mm_srai_epi32(_mm_mullo_epi32(v, s), 16)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn wrap_i16_in_i32(v: __m128i) -> __m128i {
        _mm_srai_epi32(_mm_slli_epi32(v, 16), 16)
    }

    /// 4x4 VP8 IDCT add-in-place using 32-bit lanes (`SIN = 35468 > i16::MAX`)
    /// and wrapping `as i16` truncation between column and row passes.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn idct_add_inplace(dst: &mut [u8], stride: usize, block: &[i16; 16]) {
        unsafe {
            let bp = block.as_ptr();
            let r0 = _mm_cvtepi16_epi32(_mm_loadl_epi64(bp.cast::<__m128i>()));
            let r1 = _mm_cvtepi16_epi32(_mm_loadl_epi64(bp.add(4).cast::<__m128i>()));
            let r2 = _mm_cvtepi16_epi32(_mm_loadl_epi64(bp.add(8).cast::<__m128i>()));
            let r3 = _mm_cvtepi16_epi32(_mm_loadl_epi64(bp.add(12).cast::<__m128i>()));

            let a1 = _mm_add_epi32(r0, r2);
            let b1 = _mm_sub_epi32(r0, r2);
            let c1 = _mm_sub_epi32(idct_mul_sin(r1), idct_mul_cos(r3));
            let d1 = _mm_add_epi32(idct_mul_cos(r1), idct_mul_sin(r3));

            let t = transpose4_i32(
                wrap_i16_in_i32(_mm_add_epi32(a1, d1)),
                wrap_i16_in_i32(_mm_add_epi32(b1, c1)),
                wrap_i16_in_i32(_mm_sub_epi32(b1, c1)),
                wrap_i16_in_i32(_mm_sub_epi32(a1, d1)),
            );

            let a2 = _mm_add_epi32(t[0], t[2]);
            let b2 = _mm_sub_epi32(t[0], t[2]);
            let c2 = _mm_sub_epi32(idct_mul_sin(t[1]), idct_mul_cos(t[3]));
            let d2 = _mm_add_epi32(idct_mul_cos(t[1]), idct_mul_sin(t[3]));
            let c4 = _mm_set1_epi32(4);

            let out = transpose4_i32(
                _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(a2, d2), c4), 3),
                _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(b2, c2), c4), 3),
                _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(b2, c2), c4), 3),
                _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(a2, d2), c4), 3),
            );

            let dp = dst.as_mut_ptr();
            for y in 0..4 {
                let rp = dp.add(y * stride);
                let pix =
                    _mm_cvtepu8_epi32(_mm_cvtsi32_si128(rp.cast::<u32>().read_unaligned() as i32));
                let sum = _mm_add_epi32(pix, out[y]);
                let p16 = _mm_packs_epi32(sum, sum);
                let p8 = _mm_packus_epi16(p16, p16);
                rp.cast::<u32>()
                    .write_unaligned(_mm_cvtsi128_si32(p8) as u32);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dc_add(dst: &mut [u8], stride: usize, block: &[i16; 16]) {
        let dc = ((i32::from(block[0]) + 4) >> 3) as i16;
        let vdc = _mm_set1_epi16(dc);
        let dp = dst.as_mut_ptr();
        unsafe {
            for y in 0..4 {
                let rp = dp.add(y * stride);
                let pix = load_u8x4_i16(rp);
                store_i16x4_u8(rp, _mm_add_epi16(pix, vdc));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn tm_n(buf: &mut [u8], stride: usize, base: usize, n: usize) {
        let ptr = buf.as_mut_ptr();
        unsafe {
            let p = i16::from(*ptr.add(base - stride - 1));
            if n == 16 {
                let above =
                    _mm256_sub_epi16(load_u8x16_i16(ptr.add(base - stride)), _mm256_set1_epi16(p));
                for y in 0..16 {
                    let row = ptr.add(base + y * stride);
                    let left = _mm256_set1_epi16(i16::from(*row.sub(1)));
                    store_i16x16_u8(row, _mm256_add_epi16(left, above));
                }
            } else {
                let above = _mm_sub_epi16(load_u8x8_i16(ptr.add(base - stride)), _mm_set1_epi16(p));
                for y in 0..8 {
                    let row = ptr.add(base + y * stride);
                    let left = _mm_set1_epi16(i16::from(*row.sub(1)));
                    store_i16x8_u8(row, _mm_add_epi16(left, above));
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Loop filters (16-lane AVX2 + 8-lane SSE2/AVX2 + 8x8 transpose for vertical)
    // -----------------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sat8_256(v: __m256i) -> __m256i {
        _mm256_max_epi16(
            _mm256_min_epi16(v, _mm256_set1_epi16(127)),
            _mm256_set1_epi16(-128),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sat8_128(v: __m128i) -> __m128i {
        _mm_max_epi16(_mm_min_epi16(v, _mm_set1_epi16(127)), _mm_set1_epi16(-128))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn le_mask_256(a: __m256i, limit: __m256i) -> __m256i {
        _mm256_xor_si256(_mm256_cmpgt_epi16(a, limit), _mm256_set1_epi16(-1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn le_mask_128(a: __m128i, limit: __m128i) -> __m128i {
        _mm_xor_si128(_mm_cmpgt_epi16(a, limit), _mm_set1_epi16(-1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mul3_256(v: __m256i) -> __m256i {
        _mm256_add_epi16(v, _mm256_add_epi16(v, v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn mul3_128(v: __m128i) -> __m128i {
        _mm_add_epi16(v, _mm_add_epi16(v, v))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn clamp_u8_256(v: __m256i) -> __m256i {
        _mm256_max_epi16(
            _mm256_min_epi16(v, _mm256_set1_epi16(255)),
            _mm256_setzero_si256(),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn clamp_u8_128(v: __m128i) -> __m128i {
        _mm_max_epi16(_mm_min_epi16(v, _mm_set1_epi16(255)), _mm_setzero_si128())
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn simple_h_edge_16(buf: &mut [u8], at: usize, stride: usize, limit: i32) {
        let base = buf.as_mut_ptr();
        unsafe {
            let p1 = load_u8x16_i16(base.add(at - 2 * stride));
            let p0 = load_u8x16_i16(base.add(at - stride));
            let q0 = load_u8x16_i16(base.add(at));
            let q1 = load_u8x16_i16(base.add(at + stride));
            let lhs = _mm256_add_epi16(
                _mm256_slli_epi16(_mm256_abs_epi16(_mm256_sub_epi16(p0, q0)), 1),
                _mm256_srai_epi16(_mm256_abs_epi16(_mm256_sub_epi16(p1, q1)), 1),
            );
            let mask = le_mask_256(lhs, _mm256_set1_epi16(limit as i16));
            if _mm256_testz_si256(mask, mask) != 0 {
                return;
            }
            let a = sat8_256(_mm256_add_epi16(
                mul3_256(_mm256_sub_epi16(q0, p0)),
                sat8_256(_mm256_sub_epi16(p1, q1)),
            ));
            let c127 = _mm256_set1_epi16(127);
            let f1 = _mm256_srai_epi16(
                _mm256_min_epi16(_mm256_add_epi16(a, _mm256_set1_epi16(4)), c127),
                3,
            );
            let f2 = _mm256_srai_epi16(
                _mm256_min_epi16(_mm256_add_epi16(a, _mm256_set1_epi16(3)), c127),
                3,
            );
            let np0 = _mm256_blendv_epi8(p0, clamp_u8_256(_mm256_add_epi16(p0, f2)), mask);
            let nq0 = _mm256_blendv_epi8(q0, clamp_u8_256(_mm256_sub_epi16(q0, f1)), mask);
            store_i16x16_u8(base.add(at - stride), np0);
            store_i16x16_u8(base.add(at), nq0);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn simple_h_edge_8(buf: &mut [u8], at: usize, stride: usize, limit: i32) {
        let base = buf.as_mut_ptr();
        unsafe {
            let p1 = load_u8x8_i16(base.add(at - 2 * stride));
            let p0 = load_u8x8_i16(base.add(at - stride));
            let q0 = load_u8x8_i16(base.add(at));
            let q1 = load_u8x8_i16(base.add(at + stride));
            let lhs = _mm_add_epi16(
                _mm_slli_epi16(_mm_abs_epi16(_mm_sub_epi16(p0, q0)), 1),
                _mm_srai_epi16(_mm_abs_epi16(_mm_sub_epi16(p1, q1)), 1),
            );
            let mask = le_mask_128(lhs, _mm_set1_epi16(limit as i16));
            if _mm_testz_si128(mask, mask) != 0 {
                return;
            }
            let a = sat8_128(_mm_add_epi16(
                mul3_128(_mm_sub_epi16(q0, p0)),
                sat8_128(_mm_sub_epi16(p1, q1)),
            ));
            let c127 = _mm_set1_epi16(127);
            let f1 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(a, _mm_set1_epi16(4)), c127), 3);
            let f2 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(a, _mm_set1_epi16(3)), c127), 3);
            let np0 = _mm_blendv_epi8(p0, clamp_u8_128(_mm_add_epi16(p0, f2)), mask);
            let nq0 = _mm_blendv_epi8(q0, clamp_u8_128(_mm_sub_epi16(q0, f1)), mask);
            store_i16x8_u8(base.add(at - stride), np0);
            store_i16x8_u8(base.add(at), nq0);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn normal_threshold_256(
        p3: __m256i,
        p2: __m256i,
        p1: __m256i,
        p0: __m256i,
        q0: __m256i,
        q1: __m256i,
        q2: __m256i,
        q3: __m256i,
        edge_limit: i32,
        interior_limit: i32,
    ) -> __m256i {
        unsafe {
            let blim = _mm256_set1_epi16((2 * edge_limit + interior_limit) as i16);
            let ilim = _mm256_set1_epi16(interior_limit as i16);
            let lhs = _mm256_add_epi16(
                _mm256_slli_epi16(_mm256_abs_epi16(_mm256_sub_epi16(p0, q0)), 1),
                _mm256_srai_epi16(_mm256_abs_epi16(_mm256_sub_epi16(p1, q1)), 1),
            );
            let mut m = le_mask_256(lhs, blim);
            m = _mm256_and_si256(
                m,
                le_mask_256(_mm256_abs_epi16(_mm256_sub_epi16(p3, p2)), ilim),
            );
            m = _mm256_and_si256(
                m,
                le_mask_256(_mm256_abs_epi16(_mm256_sub_epi16(p2, p1)), ilim),
            );
            m = _mm256_and_si256(
                m,
                le_mask_256(_mm256_abs_epi16(_mm256_sub_epi16(p1, p0)), ilim),
            );
            m = _mm256_and_si256(
                m,
                le_mask_256(_mm256_abs_epi16(_mm256_sub_epi16(q3, q2)), ilim),
            );
            m = _mm256_and_si256(
                m,
                le_mask_256(_mm256_abs_epi16(_mm256_sub_epi16(q2, q1)), ilim),
            );
            _mm256_and_si256(
                m,
                le_mask_256(_mm256_abs_epi16(_mm256_sub_epi16(q1, q0)), ilim),
            )
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn normal_threshold_128(
        p3: __m128i,
        p2: __m128i,
        p1: __m128i,
        p0: __m128i,
        q0: __m128i,
        q1: __m128i,
        q2: __m128i,
        q3: __m128i,
        edge_limit: i32,
        interior_limit: i32,
    ) -> __m128i {
        unsafe {
            let blim = _mm_set1_epi16((2 * edge_limit + interior_limit) as i16);
            let ilim = _mm_set1_epi16(interior_limit as i16);
            let lhs = _mm_add_epi16(
                _mm_slli_epi16(_mm_abs_epi16(_mm_sub_epi16(p0, q0)), 1),
                _mm_srai_epi16(_mm_abs_epi16(_mm_sub_epi16(p1, q1)), 1),
            );
            let mut m = le_mask_128(lhs, blim);
            m = _mm_and_si128(m, le_mask_128(_mm_abs_epi16(_mm_sub_epi16(p3, p2)), ilim));
            m = _mm_and_si128(m, le_mask_128(_mm_abs_epi16(_mm_sub_epi16(p2, p1)), ilim));
            m = _mm_and_si128(m, le_mask_128(_mm_abs_epi16(_mm_sub_epi16(p1, p0)), ilim));
            m = _mm_and_si128(m, le_mask_128(_mm_abs_epi16(_mm_sub_epi16(q3, q2)), ilim));
            m = _mm_and_si128(m, le_mask_128(_mm_abs_epi16(_mm_sub_epi16(q2, q1)), ilim));
            _mm_and_si128(m, le_mask_128(_mm_abs_epi16(_mm_sub_epi16(q1, q0)), ilim))
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn normal_h_edge_16(
        buf: &mut [u8],
        at: usize,
        stride: usize,
        edge_limit: i32,
        interior_limit: i32,
        hev: i32,
    ) {
        let base = buf.as_mut_ptr();
        unsafe {
            let p3 = load_u8x16_i16(base.add(at - 4 * stride));
            let p2 = load_u8x16_i16(base.add(at - 3 * stride));
            let p1 = load_u8x16_i16(base.add(at - 2 * stride));
            let p0 = load_u8x16_i16(base.add(at - stride));
            let q0 = load_u8x16_i16(base.add(at));
            let q1 = load_u8x16_i16(base.add(at + stride));
            let q2 = load_u8x16_i16(base.add(at + 2 * stride));
            let q3 = load_u8x16_i16(base.add(at + 3 * stride));
            let mask =
                normal_threshold_256(p3, p2, p1, p0, q0, q1, q2, q3, edge_limit, interior_limit);
            if _mm256_testz_si256(mask, mask) != 0 {
                return;
            }
            let vhev = _mm256_set1_epi16(hev as i16);
            let hev_mask = _mm256_or_si256(
                _mm256_cmpgt_epi16(_mm256_abs_epi16(_mm256_sub_epi16(p1, p0)), vhev),
                _mm256_cmpgt_epi16(_mm256_abs_epi16(_mm256_sub_epi16(q1, q0)), vhev),
            );
            let w = sat8_256(_mm256_add_epi16(
                sat8_256(_mm256_sub_epi16(p1, q1)),
                mul3_256(_mm256_sub_epi16(q0, p0)),
            ));
            let c127 = _mm256_set1_epi16(127);
            let f1 = _mm256_srai_epi16(
                _mm256_min_epi16(_mm256_add_epi16(w, _mm256_set1_epi16(4)), c127),
                3,
            );
            let f2 = _mm256_srai_epi16(
                _mm256_min_epi16(_mm256_add_epi16(w, _mm256_set1_epi16(3)), c127),
                3,
            );
            let hp0 = clamp_u8_256(_mm256_add_epi16(p0, f2));
            let hq0 = clamp_u8_256(_mm256_sub_epi16(q0, f1));

            let c63 = _mm256_set1_epi16(63);
            let a27 = _mm256_srai_epi16(
                _mm256_add_epi16(_mm256_mullo_epi16(w, _mm256_set1_epi16(27)), c63),
                7,
            );
            let a18 = _mm256_srai_epi16(
                _mm256_add_epi16(_mm256_mullo_epi16(w, _mm256_set1_epi16(18)), c63),
                7,
            );
            let a9 = _mm256_srai_epi16(
                _mm256_add_epi16(_mm256_mullo_epi16(w, _mm256_set1_epi16(9)), c63),
                7,
            );
            let mp0 = clamp_u8_256(_mm256_add_epi16(p0, a27));
            let mq0 = clamp_u8_256(_mm256_sub_epi16(q0, a27));
            let mp1 = clamp_u8_256(_mm256_add_epi16(p1, a18));
            let mq1 = clamp_u8_256(_mm256_sub_epi16(q1, a18));
            let mp2 = clamp_u8_256(_mm256_add_epi16(p2, a9));
            let mq2 = clamp_u8_256(_mm256_sub_epi16(q2, a9));

            let mb_mask = _mm256_andnot_si256(hev_mask, mask);
            let fp0 = _mm256_blendv_epi8(p0, _mm256_blendv_epi8(mp0, hp0, hev_mask), mask);
            let fq0 = _mm256_blendv_epi8(q0, _mm256_blendv_epi8(mq0, hq0, hev_mask), mask);
            let fp1 = _mm256_blendv_epi8(p1, mp1, mb_mask);
            let fq1 = _mm256_blendv_epi8(q1, mq1, mb_mask);
            let fp2 = _mm256_blendv_epi8(p2, mp2, mb_mask);
            let fq2 = _mm256_blendv_epi8(q2, mq2, mb_mask);

            store_i16x16_u8(base.add(at - 3 * stride), fp2);
            store_i16x16_u8(base.add(at - 2 * stride), fp1);
            store_i16x16_u8(base.add(at - stride), fp0);
            store_i16x16_u8(base.add(at), fq0);
            store_i16x16_u8(base.add(at + stride), fq1);
            store_i16x16_u8(base.add(at + 2 * stride), fq2);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn normal_h_edge_8(
        buf: &mut [u8],
        at: usize,
        stride: usize,
        edge_limit: i32,
        interior_limit: i32,
        hev: i32,
    ) {
        let base = buf.as_mut_ptr();
        unsafe {
            let p3 = load_u8x8_i16(base.add(at - 4 * stride));
            let p2 = load_u8x8_i16(base.add(at - 3 * stride));
            let p1 = load_u8x8_i16(base.add(at - 2 * stride));
            let p0 = load_u8x8_i16(base.add(at - stride));
            let q0 = load_u8x8_i16(base.add(at));
            let q1 = load_u8x8_i16(base.add(at + stride));
            let q2 = load_u8x8_i16(base.add(at + 2 * stride));
            let q3 = load_u8x8_i16(base.add(at + 3 * stride));
            let mask =
                normal_threshold_128(p3, p2, p1, p0, q0, q1, q2, q3, edge_limit, interior_limit);
            if _mm_testz_si128(mask, mask) != 0 {
                return;
            }
            let vhev = _mm_set1_epi16(hev as i16);
            let hev_mask = _mm_or_si128(
                _mm_cmpgt_epi16(_mm_abs_epi16(_mm_sub_epi16(p1, p0)), vhev),
                _mm_cmpgt_epi16(_mm_abs_epi16(_mm_sub_epi16(q1, q0)), vhev),
            );
            let w = sat8_128(_mm_add_epi16(
                sat8_128(_mm_sub_epi16(p1, q1)),
                mul3_128(_mm_sub_epi16(q0, p0)),
            ));
            let c127 = _mm_set1_epi16(127);
            let f1 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(w, _mm_set1_epi16(4)), c127), 3);
            let f2 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(w, _mm_set1_epi16(3)), c127), 3);
            let hp0 = clamp_u8_128(_mm_add_epi16(p0, f2));
            let hq0 = clamp_u8_128(_mm_sub_epi16(q0, f1));

            let c63 = _mm_set1_epi16(63);
            let a27 = _mm_srai_epi16(
                _mm_add_epi16(_mm_mullo_epi16(w, _mm_set1_epi16(27)), c63),
                7,
            );
            let a18 = _mm_srai_epi16(
                _mm_add_epi16(_mm_mullo_epi16(w, _mm_set1_epi16(18)), c63),
                7,
            );
            let a9 = _mm_srai_epi16(_mm_add_epi16(_mm_mullo_epi16(w, _mm_set1_epi16(9)), c63), 7);
            let mp0 = clamp_u8_128(_mm_add_epi16(p0, a27));
            let mq0 = clamp_u8_128(_mm_sub_epi16(q0, a27));
            let mp1 = clamp_u8_128(_mm_add_epi16(p1, a18));
            let mq1 = clamp_u8_128(_mm_sub_epi16(q1, a18));
            let mp2 = clamp_u8_128(_mm_add_epi16(p2, a9));
            let mq2 = clamp_u8_128(_mm_sub_epi16(q2, a9));

            let mb_mask = _mm_andnot_si128(hev_mask, mask);
            let fp0 = _mm_blendv_epi8(p0, _mm_blendv_epi8(mp0, hp0, hev_mask), mask);
            let fq0 = _mm_blendv_epi8(q0, _mm_blendv_epi8(mq0, hq0, hev_mask), mask);
            let fp1 = _mm_blendv_epi8(p1, mp1, mb_mask);
            let fq1 = _mm_blendv_epi8(q1, mq1, mb_mask);
            let fp2 = _mm_blendv_epi8(p2, mp2, mb_mask);
            let fq2 = _mm_blendv_epi8(q2, mq2, mb_mask);

            store_i16x8_u8(base.add(at - 3 * stride), fp2);
            store_i16x8_u8(base.add(at - 2 * stride), fp1);
            store_i16x8_u8(base.add(at - stride), fp0);
            store_i16x8_u8(base.add(at), fq0);
            store_i16x8_u8(base.add(at + stride), fq1);
            store_i16x8_u8(base.add(at + 2 * stride), fq2);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sub_h_edge_16(
        buf: &mut [u8],
        at: usize,
        stride: usize,
        edge_limit: i32,
        interior_limit: i32,
        hev: i32,
    ) {
        let base = buf.as_mut_ptr();
        unsafe {
            let p3 = load_u8x16_i16(base.add(at - 4 * stride));
            let p2 = load_u8x16_i16(base.add(at - 3 * stride));
            let p1 = load_u8x16_i16(base.add(at - 2 * stride));
            let p0 = load_u8x16_i16(base.add(at - stride));
            let q0 = load_u8x16_i16(base.add(at));
            let q1 = load_u8x16_i16(base.add(at + stride));
            let q2 = load_u8x16_i16(base.add(at + 2 * stride));
            let q3 = load_u8x16_i16(base.add(at + 3 * stride));
            let mask =
                normal_threshold_256(p3, p2, p1, p0, q0, q1, q2, q3, edge_limit, interior_limit);
            if _mm256_testz_si256(mask, mask) != 0 {
                return;
            }
            let vhev = _mm256_set1_epi16(hev as i16);
            let outer_mask = _mm256_or_si256(
                _mm256_cmpgt_epi16(_mm256_abs_epi16(_mm256_sub_epi16(p1, p0)), vhev),
                _mm256_cmpgt_epi16(_mm256_abs_epi16(_mm256_sub_epi16(q1, q0)), vhev),
            );
            let inner_mask = _mm256_andnot_si256(outer_mask, mask);
            let outer_term = _mm256_and_si256(sat8_256(_mm256_sub_epi16(p1, q1)), outer_mask);
            let a = sat8_256(_mm256_add_epi16(
                mul3_256(_mm256_sub_epi16(q0, p0)),
                outer_term,
            ));
            let c127 = _mm256_set1_epi16(127);
            let f1 = _mm256_srai_epi16(
                _mm256_min_epi16(_mm256_add_epi16(a, _mm256_set1_epi16(4)), c127),
                3,
            );
            let f2 = _mm256_srai_epi16(
                _mm256_min_epi16(_mm256_add_epi16(a, _mm256_set1_epi16(3)), c127),
                3,
            );
            let adj = _mm256_srai_epi16(_mm256_add_epi16(f1, _mm256_set1_epi16(1)), 1);

            let fp0 = _mm256_blendv_epi8(p0, clamp_u8_256(_mm256_add_epi16(p0, f2)), mask);
            let fq0 = _mm256_blendv_epi8(q0, clamp_u8_256(_mm256_sub_epi16(q0, f1)), mask);
            let fp1 = _mm256_blendv_epi8(p1, clamp_u8_256(_mm256_add_epi16(p1, adj)), inner_mask);
            let fq1 = _mm256_blendv_epi8(q1, clamp_u8_256(_mm256_sub_epi16(q1, adj)), inner_mask);

            store_i16x16_u8(base.add(at - 2 * stride), fp1);
            store_i16x16_u8(base.add(at - stride), fp0);
            store_i16x16_u8(base.add(at), fq0);
            store_i16x16_u8(base.add(at + stride), fq1);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sub_h_edge_8(
        buf: &mut [u8],
        at: usize,
        stride: usize,
        edge_limit: i32,
        interior_limit: i32,
        hev: i32,
    ) {
        let base = buf.as_mut_ptr();
        unsafe {
            let p3 = load_u8x8_i16(base.add(at - 4 * stride));
            let p2 = load_u8x8_i16(base.add(at - 3 * stride));
            let p1 = load_u8x8_i16(base.add(at - 2 * stride));
            let p0 = load_u8x8_i16(base.add(at - stride));
            let q0 = load_u8x8_i16(base.add(at));
            let q1 = load_u8x8_i16(base.add(at + stride));
            let q2 = load_u8x8_i16(base.add(at + 2 * stride));
            let q3 = load_u8x8_i16(base.add(at + 3 * stride));
            let mask =
                normal_threshold_128(p3, p2, p1, p0, q0, q1, q2, q3, edge_limit, interior_limit);
            if _mm_testz_si128(mask, mask) != 0 {
                return;
            }
            let vhev = _mm_set1_epi16(hev as i16);
            let outer_mask = _mm_or_si128(
                _mm_cmpgt_epi16(_mm_abs_epi16(_mm_sub_epi16(p1, p0)), vhev),
                _mm_cmpgt_epi16(_mm_abs_epi16(_mm_sub_epi16(q1, q0)), vhev),
            );
            let inner_mask = _mm_andnot_si128(outer_mask, mask);
            let outer_term = _mm_and_si128(sat8_128(_mm_sub_epi16(p1, q1)), outer_mask);
            let a = sat8_128(_mm_add_epi16(mul3_128(_mm_sub_epi16(q0, p0)), outer_term));
            let c127 = _mm_set1_epi16(127);
            let f1 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(a, _mm_set1_epi16(4)), c127), 3);
            let f2 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(a, _mm_set1_epi16(3)), c127), 3);
            let adj = _mm_srai_epi16(_mm_add_epi16(f1, _mm_set1_epi16(1)), 1);

            let fp0 = _mm_blendv_epi8(p0, clamp_u8_128(_mm_add_epi16(p0, f2)), mask);
            let fq0 = _mm_blendv_epi8(q0, clamp_u8_128(_mm_sub_epi16(q0, f1)), mask);
            let fp1 = _mm_blendv_epi8(p1, clamp_u8_128(_mm_add_epi16(p1, adj)), inner_mask);
            let fq1 = _mm_blendv_epi8(q1, clamp_u8_128(_mm_sub_epi16(q1, adj)), inner_mask);

            store_i16x8_u8(base.add(at - 2 * stride), fp1);
            store_i16x8_u8(base.add(at - stride), fp0);
            store_i16x8_u8(base.add(at), fq0);
            store_i16x8_u8(base.add(at + stride), fq1);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn transpose_8x8_u8(src: &[u8; 64], dst: &mut [u8; 64]) {
        unsafe {
            let sp = src.as_ptr();
            let r0 = _mm_loadl_epi64(sp.cast::<__m128i>());
            let r1 = _mm_loadl_epi64(sp.add(8).cast::<__m128i>());
            let r2 = _mm_loadl_epi64(sp.add(16).cast::<__m128i>());
            let r3 = _mm_loadl_epi64(sp.add(24).cast::<__m128i>());
            let r4 = _mm_loadl_epi64(sp.add(32).cast::<__m128i>());
            let r5 = _mm_loadl_epi64(sp.add(40).cast::<__m128i>());
            let r6 = _mm_loadl_epi64(sp.add(48).cast::<__m128i>());
            let r7 = _mm_loadl_epi64(sp.add(56).cast::<__m128i>());

            let t0 = _mm_unpacklo_epi8(r0, r1);
            let t1 = _mm_unpacklo_epi8(r2, r3);
            let t2 = _mm_unpacklo_epi8(r4, r5);
            let t3 = _mm_unpacklo_epi8(r6, r7);

            let u0 = _mm_unpacklo_epi16(t0, t1);
            let u1 = _mm_unpackhi_epi16(t0, t1);
            let u2 = _mm_unpacklo_epi16(t2, t3);
            let u3 = _mm_unpackhi_epi16(t2, t3);

            let v0 = _mm_unpacklo_epi32(u0, u2);
            let v1 = _mm_unpackhi_epi32(u0, u2);
            let v2 = _mm_unpacklo_epi32(u1, u3);
            let v3 = _mm_unpackhi_epi32(u1, u3);

            let dp = dst.as_mut_ptr();
            _mm_storel_epi64(dp.cast::<__m128i>(), v0);
            _mm_storel_epi64(dp.add(8).cast::<__m128i>(), _mm_srli_si128(v0, 8));
            _mm_storel_epi64(dp.add(16).cast::<__m128i>(), v1);
            _mm_storel_epi64(dp.add(24).cast::<__m128i>(), _mm_srli_si128(v1, 8));
            _mm_storel_epi64(dp.add(32).cast::<__m128i>(), v2);
            _mm_storel_epi64(dp.add(40).cast::<__m128i>(), _mm_srli_si128(v2, 8));
            _mm_storel_epi64(dp.add(48).cast::<__m128i>(), v3);
            _mm_storel_epi64(dp.add(56).cast::<__m128i>(), _mm_srli_si128(v3, 8));
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn simple_v_edge(
        buf: &mut [u8],
        at: usize,
        stride: usize,
        rows: usize,
        limit: i32,
    ) {
        let chunks = rows / 8;
        let base = buf.as_mut_ptr();
        unsafe {
            for c in 0..chunks {
                let row0 = at + c * 8 * stride;
                let mut src = [0u8; 64];
                let mut tr = [0u8; 64];
                // Load only [p1, p0, q0, q1] (at-2..at+2) so callers need not have p3/p2/q2/q3 in bounds.
                for r in 0..8 {
                    let p = base.add(row0 + r * stride - 2);
                    src[r * 8 + 2..r * 8 + 6].copy_from_slice(std::slice::from_raw_parts(p, 4));
                }
                transpose_8x8_u8(&src, &mut tr);
                simple_h_edge_8(&mut tr, 4 * 8, 8, limit);
                transpose_8x8_u8(&tr, &mut src);
                for r in 0..8 {
                    let p = base.add(row0 + r * stride - 1);
                    std::ptr::copy_nonoverlapping(src[r * 8 + 3..].as_ptr(), p, 2);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn normal_v_edge(
        buf: &mut [u8],
        at: usize,
        stride: usize,
        rows: usize,
        edge_limit: i32,
        interior_limit: i32,
        hev: i32,
    ) {
        let chunks = rows / 8;
        let base = buf.as_mut_ptr();
        unsafe {
            for c in 0..chunks {
                let row0 = at + c * 8 * stride;
                let mut src = [0u8; 64];
                let mut tr = [0u8; 64];
                for r in 0..8 {
                    let p = base.add(row0 + r * stride - 4);
                    src[r * 8..r * 8 + 8].copy_from_slice(std::slice::from_raw_parts(p, 8));
                }
                transpose_8x8_u8(&src, &mut tr);
                normal_h_edge_8(&mut tr, 4 * 8, 8, edge_limit, interior_limit, hev);
                transpose_8x8_u8(&tr, &mut src);
                for r in 0..8 {
                    let p = base.add(row0 + r * stride - 3);
                    std::ptr::copy_nonoverlapping(src[r * 8 + 1..].as_ptr(), p, 6);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn sub_v_edge(
        buf: &mut [u8],
        at: usize,
        stride: usize,
        rows: usize,
        edge_limit: i32,
        interior_limit: i32,
        hev: i32,
    ) {
        let chunks = rows / 8;
        let base = buf.as_mut_ptr();
        unsafe {
            for c in 0..chunks {
                let row0 = at + c * 8 * stride;
                let mut src = [0u8; 64];
                let mut tr = [0u8; 64];
                for r in 0..8 {
                    let p = base.add(row0 + r * stride - 4);
                    src[r * 8..r * 8 + 8].copy_from_slice(std::slice::from_raw_parts(p, 8));
                }
                transpose_8x8_u8(&src, &mut tr);
                sub_h_edge_8(&mut tr, 4 * 8, 8, edge_limit, interior_limit, hev);
                transpose_8x8_u8(&tr, &mut src);
                for r in 0..8 {
                    let p = base.add(row0 + r * stride - 2);
                    std::ptr::copy_nonoverlapping(src[r * 8 + 2..].as_ptr(), p, 4);
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x >> 32) as u32
        }
        fn next_u8(&mut self) -> u8 {
            self.next_u32() as u8
        }
        fn next_i16(&mut self) -> i16 {
            self.next_u32() as i16
        }
    }

    fn sixtap_scalar_h(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        mx: usize,
    ) {
        let f = SIXTAP_F[mx];
        for r in 0..h {
            for c in 0..w {
                let mut v = 64i32;
                for k in 0..6 {
                    v += i32::from(src[r * src_stride + c + k]) * i32::from(f[k]);
                }
                dst[r * dst_stride + c] = (v >> 7).clamp(0, 255) as u8;
            }
        }
    }

    fn sixtap_scalar_v(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        my: usize,
    ) {
        let f = SIXTAP_F[my];
        for r in 0..h {
            for c in 0..w {
                let mut v = 64i32;
                for k in 0..6 {
                    v += i32::from(src[(r + k) * src_stride + c]) * i32::from(f[k]);
                }
                dst[r * dst_stride + c] = (v >> 7).clamp(0, 255) as u8;
            }
        }
    }

    fn bilinear_scalar_h(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        mx: usize,
    ) {
        for r in 0..h {
            for c in 0..w {
                let a = i32::from(src[r * src_stride + c]);
                let b = i32::from(src[r * src_stride + c + 1]);
                dst[r * dst_stride + c] = (((8 - mx as i32) * a + mx as i32 * b + 4) >> 3) as u8;
            }
        }
    }

    fn bilinear_scalar_v(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        my: usize,
    ) {
        for r in 0..h {
            for c in 0..w {
                let a = i32::from(src[r * src_stride + c]);
                let b = i32::from(src[(r + 1) * src_stride + c]);
                dst[r * dst_stride + c] = (((8 - my as i32) * a + my as i32 * b + 4) >> 3) as u8;
            }
        }
    }

    #[test]
    fn sixtap_avx2_matches_scalar_all_sizes_and_extremes() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let src_stride = 48usize;
        let dst_stride = 24usize;
        let mut patterns = Vec::new();
        let mut prng = vec![0u8; 40 * src_stride];
        for b in &mut prng {
            *b = rng.next_u8();
        }
        patterns.push(("prng", prng));
        let mut checker = vec![0u8; 40 * src_stride];
        for r in 0..40 {
            for c in 0..src_stride {
                // Worst-case alternating pattern for mx=4: [0, 0, 255, 255, 0, 0] -> 40864 > i16::MAX.
                checker[r * src_stride + c] =
                    if (c % 6 == 2 || c % 6 == 3) ^ (r % 6 == 2 || r % 6 == 3) {
                        255
                    } else {
                        0
                    };
            }
        }
        patterns.push(("checker_overflow", checker));
        let mut extreme_h = vec![0u8; 40 * src_stride];
        for r in 0..40 {
            for c in 0..src_stride {
                extreme_h[r * src_stride + c] = if matches!(c % 6, 2 | 3) { 255 } else { 0 };
            }
        }
        patterns.push(("extreme_h", extreme_h));
        let mut extreme_v = vec![0u8; 40 * src_stride];
        for r in 0..40 {
            for c in 0..src_stride {
                extreme_v[r * src_stride + c] = if matches!(r % 6, 2 | 3) { 255 } else { 0 };
            }
        }
        patterns.push(("extreme_v", extreme_v));

        for (label, src) in &patterns {
            for &(w, h) in &[(4, 4), (8, 4), (4, 8), (8, 8), (16, 8), (8, 16), (16, 16)] {
                for m in 1..8 {
                    let mut got = vec![0xaa; 20 * dst_stride];
                    let mut want = vec![0xaa; 20 * dst_stride];
                    // SAFETY: feature checked at test top and buffers are oversized.
                    unsafe { avx2::sixtap_h(&mut got, dst_stride, src, src_stride, w, h, m) };
                    sixtap_scalar_h(&mut want, dst_stride, src, src_stride, w, h, m);
                    assert_eq!(got, want, "sixtap_h {label} {w}x{h} mx={m}");

                    got.fill(0xaa);
                    want.fill(0xaa);
                    unsafe { avx2::sixtap_v(&mut got, dst_stride, src, src_stride, w, h, m) };
                    sixtap_scalar_v(&mut want, dst_stride, src, src_stride, w, h, m);
                    assert_eq!(got, want, "sixtap_v {label} {w}x{h} my={m}");
                }
                for mx in 1..8 {
                    for my in 1..8 {
                        let mut got = vec![0x55; 20 * dst_stride];
                        let mut want = vec![0x55; 20 * dst_stride];
                        let mut tmp_g = [0u8; 21 * 16];
                        let mut tmp_w = [0u8; 21 * 16];
                        unsafe {
                            avx2::sixtap_h(&mut tmp_g, 16, src, src_stride, w, h + 5, mx);
                            avx2::sixtap_v(&mut got, dst_stride, &tmp_g, 16, w, h, my);
                        }
                        sixtap_scalar_h(&mut tmp_w, 16, src, src_stride, w, h + 5, mx);
                        sixtap_scalar_v(&mut want, dst_stride, &tmp_w, 16, w, h, my);
                        assert_eq!(got, want, "sixtap_hv {label} {w}x{h} mx={mx} my={my}");
                    }
                }
            }
        }
    }

    #[test]
    fn bilinear_avx2_matches_scalar_all_sizes() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Rng(0x1234_5678_9abc_def0);
        let src_stride = 40usize;
        let dst_stride = 24usize;
        let mut src = vec![0u8; 32 * src_stride];
        for b in &mut src {
            *b = rng.next_u8();
        }
        for &(w, h) in &[(4, 4), (8, 4), (4, 8), (8, 8), (16, 8), (8, 16), (16, 16)] {
            for m in 1..8 {
                let mut got = vec![0xaa; 20 * dst_stride];
                let mut want = vec![0xaa; 20 * dst_stride];
                unsafe { avx2::bilinear_h(&mut got, dst_stride, &src, src_stride, w, h, m) };
                bilinear_scalar_h(&mut want, dst_stride, &src, src_stride, w, h, m);
                assert_eq!(got, want, "bilinear_h {w}x{h} mx={m}");

                got.fill(0xaa);
                want.fill(0xaa);
                unsafe { avx2::bilinear_v(&mut got, dst_stride, &src, src_stride, w, h, m) };
                bilinear_scalar_v(&mut want, dst_stride, &src, src_stride, w, h, m);
                assert_eq!(got, want, "bilinear_v {w}x{h} my={m}");
            }
            for mx in 1..8 {
                for my in 1..8 {
                    let mut got = vec![0x55; 20 * dst_stride];
                    let mut want = vec![0x55; 20 * dst_stride];
                    let mut tmp_g = [0u8; 17 * 16];
                    let mut tmp_w = [0u8; 17 * 16];
                    unsafe {
                        avx2::bilinear_h(&mut tmp_g, 16, &src, src_stride, w, h + 1, mx);
                        avx2::bilinear_v(&mut got, dst_stride, &tmp_g, 16, w, h, my);
                    }
                    bilinear_scalar_h(&mut tmp_w, 16, &src, src_stride, w, h + 1, mx);
                    bilinear_scalar_v(&mut want, dst_stride, &tmp_w, 16, w, h, my);
                    assert_eq!(got, want, "bilinear_hv {w}x{h} mx={mx} my={my}");
                }
            }
        }
    }

    #[test]
    fn idct_and_dc_avx2_match_scalar_including_wrapping_overflow() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Rng(0xcafe_babe_dead_beef);
        let mut blocks = vec![
            [0i16; 16],
            [i16::MAX; 16],
            [i16::MIN; 16],
            [20000i16; 16],
            [-20000i16; 16],
            [
                i16::MAX,
                i16::MIN,
                i16::MAX,
                i16::MIN,
                i16::MIN,
                i16::MAX,
                i16::MIN,
                i16::MAX,
                i16::MAX,
                i16::MIN,
                i16::MAX,
                i16::MIN,
                i16::MIN,
                i16::MAX,
                i16::MIN,
                i16::MAX,
            ],
        ];
        for _ in 0..256 {
            let mut b = [0i16; 16];
            for v in &mut b {
                *v = rng.next_i16();
            }
            blocks.push(b);
        }
        let stride = 11usize;
        for (idx, block) in blocks.iter().enumerate() {
            let mut init = vec![0u8; 4 * stride];
            for x in &mut init {
                *x = rng.next_u8();
            }
            let mut got = init.clone();
            let mut want = init.clone();
            unsafe { avx2::idct_add_inplace(&mut got, stride, block) };
            crate::idct::idct_add_inplace_scalar(&mut want, stride, block);
            assert_eq!(got, want, "idct_add_inplace block {idx}: {block:?}");

            let mut got_dc = init.clone();
            let mut want_dc = init;
            unsafe { avx2::dc_add(&mut got_dc, stride, block) };
            crate::idct::dc_add_scalar(&mut want_dc, stride, block);
            assert_eq!(got_dc, want_dc, "dc_add block {idx}: {}", block[0]);
        }
    }

    #[test]
    fn tm_n_avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Rng(0x517c_c1b7_2722_0a95);
        for n in [8usize, 16] {
            let stride = 32usize;
            let base = 2 * stride + 4;
            for case in 0..32 {
                let mut init = vec![0u8; base + (n + 2) * stride];
                for x in &mut init {
                    *x = match case {
                        0 => 0,
                        1 => 255,
                        2 => {
                            if rng.next_u8() & 1 == 0 {
                                0
                            } else {
                                255
                            }
                        }
                        _ => rng.next_u8(),
                    };
                }
                let mut got = init.clone();
                let mut want = init;
                unsafe { avx2::tm_n(&mut got, stride, base, n) };
                crate::predict::tm_n_scalar(&mut want, stride, base, n);
                assert_eq!(got, want, "tm_n n={n} case={case}");
            }
        }
    }

    #[test]
    fn loop_filters_avx2_match_scalar_all_thresholds() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Rng(0xfeed_face_cafe_0001);
        let stride = 32usize;
        let at = 6 * stride + 8;
        let levels = [0, 1, 2, 15, 20, 40, 63];
        for n in [8usize, 16] {
            for case in 0..16 {
                let mut init = vec![0u8; at + (n + 6) * stride];
                for (i, x) in init.iter_mut().enumerate() {
                    *x = match case {
                        // Gentle gradients that trigger every threshold branch.
                        0 => ((i / stride) * 2 + (i % stride)) as u8,
                        1 => {
                            if (i / stride) < 6 {
                                120
                            } else {
                                130
                            }
                        }
                        2 => {
                            if (i % stride) < 8 {
                                120
                            } else {
                                130
                            }
                        }
                        _ => 100u8.wrapping_add(rng.next_u8() % 64),
                    };
                }
                for &level in &levels {
                    let interior = (level / 2).max(1);
                    let hev = i32::from(level >= 15) + i32::from(level >= 40);
                    let slim = 2 * level + interior + 4;
                    let elim = level + 2;

                    let mut g = init.clone();
                    let mut w = init.clone();
                    unsafe {
                        if n == 16 {
                            avx2::simple_h_edge_16(&mut g, at, stride, slim);
                        } else {
                            avx2::simple_h_edge_8(&mut g, at, stride, slim);
                        }
                    }
                    crate::filter::simple_h_edge_scalar(&mut w, at, stride, n, slim);
                    assert_eq!(g, w, "simple_h n={n} case={case} lvl={level}");

                    let mut g = init.clone();
                    let mut w = init.clone();
                    unsafe { avx2::simple_v_edge(&mut g, at, stride, n, slim) };
                    crate::filter::simple_v_edge_scalar(&mut w, at, stride, n, slim);
                    assert_eq!(g, w, "simple_v n={n} case={case} lvl={level}");

                    let mut g = init.clone();
                    let mut w = init.clone();
                    unsafe {
                        if n == 16 {
                            avx2::normal_h_edge_16(&mut g, at, stride, elim, interior, hev);
                        } else {
                            avx2::normal_h_edge_8(&mut g, at, stride, elim, interior, hev);
                        }
                    }
                    crate::filter::normal_h_edge_scalar(&mut w, at, stride, n, elim, interior, hev);
                    assert_eq!(g, w, "normal_h n={n} case={case} lvl={level}");

                    let mut g = init.clone();
                    let mut w = init.clone();
                    unsafe { avx2::normal_v_edge(&mut g, at, stride, n, elim, interior, hev) };
                    crate::filter::normal_v_edge_scalar(&mut w, at, stride, n, elim, interior, hev);
                    assert_eq!(g, w, "normal_v n={n} case={case} lvl={level}");

                    let mut g = init.clone();
                    let mut w = init.clone();
                    unsafe {
                        if n == 16 {
                            avx2::sub_h_edge_16(&mut g, at, stride, level, interior, hev);
                        } else {
                            avx2::sub_h_edge_8(&mut g, at, stride, level, interior, hev);
                        }
                    }
                    crate::filter::sub_h_edge_scalar(&mut w, at, stride, n, level, interior, hev);
                    assert_eq!(g, w, "sub_h n={n} case={case} lvl={level}");

                    let mut g = init.clone();
                    let mut w = init.clone();
                    unsafe { avx2::sub_v_edge(&mut g, at, stride, n, level, interior, hev) };
                    crate::filter::sub_v_edge_scalar(&mut w, at, stride, n, level, interior, hev);
                    assert_eq!(g, w, "sub_v n={n} case={case} lvl={level}");
                }
            }
        }
    }
}
