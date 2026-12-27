use rpv_image::{Target, ToneMap, tone::*};
#[test]
fn compressed_white_and_black_are_exact() {
    for map in [ToneMap::Bt2390, ToneMap::Spline] {
        for peak in [100.0, 203.0, 600.0, 1000.0] {
            let c = Curve::new(map, 4000.0, Target::sdr(peak)).unwrap();
            assert!((c.map_nits(4000.0) - peak).abs() < 1e-6);
            assert!(c.map_nits(0.0).abs() < 1e-8);
        }
    }
}
#[test]
fn independent_minimum_5190_luminances_different_zero() {
    let mut equal = 0;
    for line in include_str!("fixtures/tone.csv").lines().skip(1) {
        let p: Vec<_> = line.split(',').collect();
        let map = if p[0] == "bt2390" {
            ToneMap::Bt2390
        } else {
            assert_eq!(p[0], "spline");
            ToneMap::Spline
        };
        let v: Vec<f64> = p[1..].iter().map(|s| s.parse().unwrap()).collect();
        let mut t = Target::sdr(v[1]);
        t.black_nits = v[2];
        let c = Curve::new(map, v[0], t).unwrap();
        let actual = c.map_nits(v[3]);
        assert!(
            actual.is_finite() && (actual - v[4]).abs() <= 1e-7_f64.max(v[4].abs() * 2e-10),
            "{line}: actual={actual}"
        );
        equal += 1;
    }
    assert!(equal >= 5190);
    eprintln!("tone: equal={equal}, different=0");
}
fn histogram(bin: usize) -> Vec<u32> {
    let mut h = vec![0; 256];
    h[bin] = 1000;
    h
}
#[test]
fn peak_percentile_time_smoothing_discontinuity_and_scene_cuts() {
    let config = PeakConfig::default();
    let mut s = PeakState::new(config).unwrap();
    let first = s.update(&histogram(160), 0, false).unwrap();
    assert!(first.reset);
    let mut h = histogram(170);
    h[255] = 1;
    let next = s.update(&h, 200_000_000, false).unwrap();
    assert!(!next.reset);
    assert!(next.measured_nits < 10000.0);
    let expected = next.measured_nits + (first.nits - next.measured_nits) * (-1.0_f64).exp();
    assert!((next.nits - expected).abs() < 1e-9);
    assert_eq!(s.update(&histogram(190), 200_000_000, false).unwrap(), next);
    assert!(s.update(&h, 0, false).unwrap().reset);
    assert!(s.update(&h, 1, true).unwrap().reset);
    let cut = s.update(&histogram(255), 2, false).unwrap();
    assert!(cut.reset);
    assert_eq!(cut.nits, 10000.0);
    let cut = s.update(&histogram(20), 3, false).unwrap();
    assert!(cut.reset);
    assert_eq!(cut.nits, cut.measured_nits);
    // Equal elapsed media time, independent of refresh/update frequency.
    let mut a = PeakState::new(config).unwrap();
    let mut b = a.clone();
    a.update(&histogram(160), 0, false).unwrap();
    b.update(&histogram(160), 0, false).unwrap();
    for i in 1..=60 {
        a.update(&histogram(170), i * 1_000_000_000 / 60, false)
            .unwrap();
    }
    let a = a.update(&histogram(170), 1_000_000_000, false).unwrap();
    let b = b.update(&histogram(170), 1_000_000_000, false).unwrap();
    assert!((a.nits - b.nits).abs() < 1e-9);
}
#[test]
fn monotone_curves_hlg_pq_pipeline_and_invalid_metadata() {
    use rpv_image::{ColorSpec, Range, color::Transform};
    for map in [ToneMap::Bt2390, ToneMap::Spline] {
        for peak in [100.0, 203.0, 600.0, 1000.0] {
            let mut target = Target::sdr(peak);
            target.black_nits = 0.005;
            let c = Curve::new(map, 4000.0, target).unwrap();
            let mut previous = 0.0;
            for i in 0..=10000 {
                let v = c.map_nits(i as f64 * 0.4);
                assert!(v + 1e-8 >= previous && v <= peak && v >= 0.005);
                previous = v;
            }
            for transfer in [16, 18] {
                let src = ColorSpec {
                    matrix: 9,
                    primaries: 9,
                    transfer,
                    range: Range::Limited,
                    chroma_location: None,
                    bit_depth: 10,
                };
                let tr = Transform::new(src, target).unwrap();
                for i in 0..=100 {
                    let linear = tr.decode_rgb([i as f64 / 100.0; 3]);
                    assert!(
                        tr.encode_rgb(linear.map(|n| c.map_nits(n)))
                            .iter()
                            .all(|x| x.is_finite())
                    );
                }
            }
        }
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 10001.0] {
        assert!(Curve::from_hint(ToneMap::Bt2390, Some(bad), 1000.0, Target::sdr(203.0)).is_err());
    }
    assert!(Curve::from_hint(ToneMap::Bt2390, None, 1000.0, Target::sdr(203.0)).is_ok());
    let mut s = PeakState::new(PeakConfig::default()).unwrap();
    assert!(s.update(&[0; 256], 0, false).is_err());
    assert!(s.update(&[1; 4097], 0, false).is_err());
    assert!(s.update(&[u32::MAX; 256], 0, false).is_err());
    assert!(s.update(&histogram(160), i64::MIN, false).is_ok());
    assert!(s.update(&histogram(170), i64::MAX, false).is_ok());
    assert!(
        PeakState::new(PeakConfig {
            percentile: f64::NAN,
            ..PeakConfig::default()
        })
        .is_err()
    );
}
#[test]
fn no_expansion_and_dark_peak_remain_usable() {
    for source in [1.0, 10.0, 99.0, 100.0] {
        for map in [ToneMap::Bt2390, ToneMap::Spline] {
            let c = Curve::new(map, source, Target::sdr(203.0)).unwrap();
            assert!((c.map_nits(source) - source).abs() < 1e-8);
            assert!((c.map_nits(source / 2.0) - source / 2.0).abs() < 1e-7);
        }
    }
}
#[test]
fn limits_and_failed_updates_preserve_previous_peak() {
    for target in [
        Target::sdr(99.0),
        Target {
            black_nits: 0.101,
            ..Target::sdr(203.0)
        },
    ] {
        assert!(Curve::new(ToneMap::Bt2390, 1000.0, target).is_err());
    }
    for bad in [
        PeakConfig {
            bins: 1,
            ..PeakConfig::default()
        },
        PeakConfig {
            bins: 4097,
            ..PeakConfig::default()
        },
        PeakConfig {
            percentile: 0.49,
            ..PeakConfig::default()
        },
        PeakConfig {
            rise_seconds: 0.0,
            ..PeakConfig::default()
        },
        PeakConfig {
            fall_seconds: f64::INFINITY,
            ..PeakConfig::default()
        },
        PeakConfig {
            scene_cut_ratio: 1.0,
            ..PeakConfig::default()
        },
    ] {
        assert!(PeakState::new(bad).is_err());
    }
    let mut s = PeakState::new(PeakConfig::default()).unwrap();
    s.update(&histogram(160), 0, false).unwrap();
    let mut control = s.clone();
    assert!(s.update(&[0; 256], 123, false).is_err());
    assert_eq!(
        s.update(&histogram(170), 200_000_000, false).unwrap(),
        control.update(&histogram(170), 200_000_000, false).unwrap()
    );
}
#[test]
fn black_adaptation_is_continuous_through_dark_source_boundary() {
    for black in [0.005, 0.1] {
        let mut target = Target::sdr(203.0);
        target.black_nits = black;
        let values: [f64; 3] = [99.999, 100.0, 100.001].map(|peak| {
            Curve::new(ToneMap::Bt2390, peak, target)
                .unwrap()
                .map_nits(1.0)
        });
        assert!(
            (values[0] - values[1]).abs() < 1e-4 && (values[1] - values[2]).abs() < 1e-4,
            "{values:?}"
        );
        for peak in [1.0, 10.0, 99.0] {
            let c = Curve::new(ToneMap::Bt2390, peak, target).unwrap();
            let mut prev = black;
            for i in 0..=1000 {
                let v = c.map_nits(peak * i as f64 / 1000.0);
                assert!(v + 1e-8 >= prev);
                prev = v;
            }
            assert!((prev - peak).abs() < 1e-8);
        }
    }
}
#[test]
fn ipt_domain_matches_an_independent_libplacebo_model() {
    // Expected values from a separate numpy port of libplacebo v7's
    // pl_shader_color_map (IPT, BT.2390 on I, hull gain), clipped to [0, 203].
    let ipt = Ipt::new(1).unwrap();
    for (rgb, peak, expected) in [
        (
            [1000.0, 200.0, 50.0],
            10000.0,
            [203.0, 92.675_69, 24.253_04],
        ),
        ([5.0, 40.0, 300.0], 1000.0, [5.0, 40.0, 203.0]),
        ([80.0, 80.0, 80.0], 4000.0, [73.279_97; 3]),
        // Super-white blue: cones above 10000 nits keep the hue; clamping
        // them turned it pure cyan [0, 203, 203].
        ([0.0, 3000.0, 60000.0], 10000.0, [0.0, 109.314_37, 203.0]),
    ] {
        let c = Curve::new(ToneMap::Bt2390, peak, Target::sdr(203.0)).unwrap();
        let out = c.map_ipt(rgb, &ipt);
        for (a, b) in out.iter().zip(expected) {
            assert!(
                (a - b).abs() <= 2e-3 * b.max(1.0),
                "{rgb:?} {out:?} {expected:?}"
            );
        }
    }
}
#[test]
fn ipt_domain_is_identity_without_compression_and_bounded_and_monotonic_on_gray() {
    let ipt = Ipt::new(1).unwrap();
    let c = Curve::new(ToneMap::Bt2390, 203.0, Target::sdr(203.0)).unwrap();
    assert!(c.is_identity());
    assert_eq!(c.map_ipt([10.0, -1.0, 250.0], &ipt), [10.0, 0.0, 203.0]);
    for black in [0.0, 0.05] {
        let target = Target {
            black_nits: black,
            ..Target::sdr(203.0)
        };
        let c = Curve::new(ToneMap::Bt2390, 1000.0, target).unwrap();
        assert!(!c.is_identity());
        let mut last = 0.0;
        for i in 0..=2000 {
            let out = c.map_ipt([i as f64 * 0.6; 3], &ipt);
            assert!(out.iter().all(|&v| (black..=203.0).contains(&v)), "{out:?}");
            assert!(out[1] + 1e-9 >= last, "{i} {out:?}");
            last = out[1];
        }
        assert!(
            c.map_ipt([0.0; 3], &ipt)
                .iter()
                .all(|v| (v - black).abs() < 1e-5)
        );
        assert_eq!(c.map_ipt([f64::NAN, 1.0, 1.0], &ipt), [black; 3]);
    }
    // The hull gain never raises chroma when intensity drops.
    for (from, to) in [(0.9, 0.6), (0.5, 0.49), (0.3, 0.1)] {
        let g = hull_gain(from, to);
        assert!(g > 0.0 && g <= 1.0, "{from} {to} {g}");
    }
    assert!((hull_gain(0.5, 0.5) - 1.0).abs() < 1e-15);
}

#[test]
fn peak_for_target_suppresses_dark_scene_pumping_and_snaps_on_real_cuts() {
    let bin_for =
        |nits: f64| ((rpv_image::color::pq_encode(nits) * 256.0).floor() as usize).min(255);
    let make_hist = |bg_nits: f64, hi_nits: f64, hi_count: u32| {
        let mut h = vec![0u32; 256];
        let total = 1000u32;
        h[bin_for(bg_nits)] += total - hi_count;
        h[bin_for(hi_nits)] += hi_count;
        h
    };
    let mut s = PeakState::new(PeakConfig::for_target(203.0)).unwrap();
    let step_ns = 1_000_000_000i64 / 24;
    let base = s.update(&make_hist(15.0, 15.0, 0), 0, true).unwrap();
    assert!(base.reset);
    assert_eq!(base.nits, 203.0);
    // (a) 15-nit scene + 150-nit lamp stays pinned at target 203.0.
    let lamp = s
        .update(&make_hist(15.0, 150.0, 50), step_ns, false)
        .unwrap();
    assert!(!lamp.reset);
    assert_eq!(lamp.nits, 203.0);
    // (b) 15-nit scene + 3-frame 1.5% 1500-nit flash must NOT trigger a cut reset.
    let mut pts = step_ns;
    let mut last = lamp;
    for _ in 0..3 {
        pts += step_ns;
        let p = s.update(&make_hist(15.0, 1500.0, 15), pts, false).unwrap();
        assert!(!p.reset, "small flash must not reset peak: {p:?}");
        assert!(p.nits > last.nits && p.nits < 600.0, "bounded rise: {p:?}");
        last = p;
    }
    // (c) Full-frame dark -> bright cut snaps immediately on frame 1.
    pts += step_ns;
    let cut = s.update(&make_hist(1200.0, 1200.0, 0), pts, false).unwrap();
    assert!(cut.reset, "hard full-frame cut must snap immediately");
    assert!(cut.nits >= 1100.0);
}

#[test]
fn soft_gamut_compress_preserves_core_luma_and_is_monotonic_outside_gamut() {
    let w = [0.2126, 0.7152, 0.0722];
    let core = [100.0, 120.0, 90.0];
    assert_eq!(soft_gamut_compress(core, w, 0.0, 203.0), core);
    assert_eq!(soft_gamut_compress([0.0; 3], w, 0.0, 203.0), [0.0; 3]);
    assert_eq!(soft_gamut_compress([50.0; 3], w, 0.0, 203.0), [50.0; 3]);
    assert_eq!(soft_gamut_compress([203.0; 3], w, 0.0, 203.0), [203.0; 3]);
    assert_eq!(soft_gamut_compress([400.0; 3], w, 0.0, 203.0), [203.0; 3]);

    // BT.2020 -> BT.709 matrix for wide-gamut primary checks.
    let m2020_to_709 = [
        [1.6604910021084354, -0.5876411387885495, -0.0728498633198859],
        [-0.1245504745215907, 1.1328998971259603, -0.0083494226043695],
        [-0.0181507633549053, -0.1005788980080074, 1.1187296613629127],
    ];
    let to709 = |rgb: [f64; 3]| -> [f64; 3] { rpv_image::color::apply(m2020_to_709, rgb) };
    let luma = |rgb: [f64; 3]| rgb[0] * w[0] + rgb[1] * w[1] + rgb[2] * w[2];

    // Negative-only wide-gamut color below peak knee preserves exact luminance.
    let neg_only = to709([1.0, 100.0, 1.0]);
    assert!(neg_only[0] < 0.0 && neg_only[1] < 130.0);
    let neg_out = soft_gamut_compress(neg_only, w, 0.0, 203.0);
    assert!(
        (luma(neg_out) - luma(neg_only)).abs() < 1e-6,
        "negative-only wide-gamut luma shifted: {} -> {}",
        luma(neg_only),
        luma(neg_out)
    );

    // Vivid BT.2020 ramps remain strictly monotonic with zero white blowout.
    let ramps: [(&str, [f64; 3], f64, usize); 4] = [
        ("red", [1.0, 0.01, 0.01], 300.0, 0),
        ("green", [0.01, 1.0, 0.01], 350.0, 1),
        ("cyan", [0.01, 1.0, 0.85], 250.0, 1),
        ("yellow", [1.0, 1.0, 0.01], 350.0, 0),
    ];
    for (name, dir, max_nits, dom) in ramps {
        let mut prev = -1.0_f64;
        let mut last = [0.0; 3];
        for i in 0..=20 {
            let nit = 20.0 + (max_nits - 20.0) * (i as f64 / 20.0);
            let out = soft_gamut_compress(to709(dir.map(|c| c * nit)), w, 0.0, 203.0);
            assert!(
                out.iter()
                    .all(|v| v.is_finite() && (0.0..=203.0).contains(v)),
                "{name} nit={nit} out={out:?}"
            );
            assert!(
                out[dom] > prev,
                "{name} not monotonic at nit={nit}: {prev} -> {}",
                out[dom]
            );
            prev = out[dom];
            last = out;
        }
        match name {
            "green" => assert!(last[1] > 190.0 && last[0] < 25.0, "green blowout: {last:?}"),
            "cyan" => assert!(
                last[1] > 190.0 && last[2] > 150.0 && last[0] < 25.0,
                "cyan blowout: {last:?}"
            ),
            "yellow" => assert!(
                last[0] > 190.0 && last[1] > 180.0 && last[2] < 35.0,
                "yellow blowout: {last:?}"
            ),
            _ => assert!(last[0] > 190.0 && last[1] < 25.0, "red blowout: {last:?}"),
        }
    }

    // Pastel highlight ramp stays monotonic in luminance without darkening base channels.
    let mut prev_y = -1.0_f64;
    for g in [180, 190, 200, 210, 230, 260, 320] {
        let out = soft_gamut_compress([180.0, g as f64, 180.0], w, 0.0, 203.0);
        assert!(
            (out[0] - 180.0).abs() < 1e-9 && (out[2] - 180.0).abs() < 1e-9,
            "g={g} out={out:?}"
        );
        let y_out = luma(out);
        assert!(
            y_out >= prev_y,
            "pastel g={g} darkened: {prev_y} -> {y_out}"
        );
        prev_y = y_out;
    }

    // Continuity across y -> 0+ and non-zero black level.
    let low = soft_gamut_compress([-5.0, 1.99, -5.0], w, 0.0, 203.0);
    let above = soft_gamut_compress([-5.0, 2.0, -5.0], w, 0.0, 203.0);
    assert_eq!(low, [0.0; 3]);
    assert!(above.iter().all(|&v| (0.0..0.05).contains(&v)), "{above:?}");
    let black05 = soft_gamut_compress([0.0; 3], w, 0.05, 203.0);
    assert_eq!(black05, [0.05; 3]);
    let oob_black05 = soft_gamut_compress([-100.0, 300.0, -20.0], w, 0.05, 203.0);
    assert!(
        oob_black05
            .iter()
            .all(|v| v.is_finite() && (0.05..=203.0).contains(v))
    );

    // Finite on NaN / Inf / -Inf inputs.
    let bad = soft_gamut_compress([f64::NAN, f64::INFINITY, f64::NEG_INFINITY], w, 0.0, 203.0);
    assert!(
        bad.iter()
            .all(|v| v.is_finite() && (0.0..=203.0).contains(v))
    );
}
