mod support;
use rpv_core::{Packet, VideoDecoder};

fn packet(data: Vec<u8>) -> Packet {
    Packet {
        stream: 0,
        pts: Some(0),
        dts: None,
        duration: None,
        keyframe: true,
        data,
    }
}
fn data() -> Vec<u8> {
    include_bytes!("data/tiny.m4v").to_vec()
}

#[test]
fn flush_discards_pending_frames_and_restarts() {
    let mut decoder = rpv_mpeg4v::Decoder::new();
    decoder.send(&packet(data())).unwrap();
    decoder.flush();
    assert!(decoder.receive().unwrap().is_none());
    decoder.send(&packet(data())).unwrap();
    assert!(decoder.receive().unwrap().is_some());
}

#[test]
fn failed_packet_cannot_publish_partial_output() {
    let mut bytes = data();
    bytes.extend_from_slice(&[0, 0, 1, 0xb6, 0x10, 0x60, 0x00]);
    let mut decoder = rpv_mpeg4v::Decoder::new();
    assert!(decoder.send(&packet(bytes)).is_err());
    decoder.drain().unwrap();
    assert!(decoder.receive().unwrap().is_none());
    decoder.send(&packet(data())).unwrap();
    assert!(decoder.receive().unwrap().is_some());
}

#[test]
fn input_and_unconsumed_output_are_bounded() {
    let mut decoder = rpv_mpeg4v::Decoder::new();
    assert!(decoder.send(&packet(vec![0; (64 << 20) + 1])).is_err());
    assert!(decoder.send(&packet(data().repeat(20))).is_err());
    assert!(decoder.receive().unwrap().is_none());
}

#[test]
fn generated_mpeg4_matches_pinned_oracle() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny.m4v");
    let (frames, error) = support::decode(&path);
    assert!(error.is_none(), "{error:?}");
    let expected = [
        "8cd4f6738088d7bbfc6e6290321363fd",
        "8cd4f6738088d7bbfc6e6290321363fd",
        "8cd4f6738088d7bbfc6e6290321363fd",
        "f7e8788194a6d1b077970c05bf807209",
        "f7a24786b15130cc3a66307290670551",
    ];
    let actual: Vec<_> = frames
        .iter()
        .map(|f| {
            let meta = f.metadata();
            assert_eq!(
                meta.cleanup_codec,
                Some(rpv_core::video_metadata::CleanupCodec::Mpeg4)
            );
            assert!(meta.quantizer.is_some());
            let bqp = f.block_qp().expect("MPEG-4 block QP map");
            assert_eq!(bqp.cols, f.width.div_ceil(16));
            assert_eq!(bqp.rows, f.height.div_ceil(16));
            assert_eq!(bqp.codec, rpv_core::video_metadata::CleanupCodec::Mpeg4);
            assert_eq!(bqp.step_q2.len(), (bqp.cols * bqp.rows) as usize);
            support::md5(&support::frame_bytes(f))
        })
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn bounded_avi_oracle_returns_exactly_the_requested_prefix() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny.avi");
    let (frames, error) = support::decode_avi_limit(&path, 3);
    assert!(error.is_none(), "{error:?}");
    assert_eq!(frames.len(), 3);
}

#[test]
fn failed_packet_preserves_previously_queued_frames() {
    let mut decoder = rpv_mpeg4v::Decoder::new();
    decoder.send(&packet(data())).unwrap();
    let mut bad = data();
    bad.extend_from_slice(&[0, 0, 1, 0xb6, 0x10, 0x60, 0]);
    assert!(decoder.send(&packet(bad)).is_err());
    decoder.drain().unwrap();
    let mut count = 0;
    while decoder.receive().unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, 5);
}

#[test]
fn h263_pending_frames_obey_the_same_queue_limit_as_mpeg4() {
    let data = include_bytes!("data/h263-intra.bin").to_vec();
    let mut decoder = rpv_mpeg4v::Decoder::new();
    for pts in 0..64 {
        let packet = Packet {
            stream: 0,
            pts: Some(pts),
            dts: None,
            duration: None,
            keyframe: true,
            data: data.clone(),
        };
        decoder.send(&packet).unwrap();
    }
    assert!(
        decoder
            .send(&Packet {
                stream: 0,
                pts: Some(64),
                dts: None,
                duration: None,
                keyframe: true,
                data
            })
            .is_err()
    );
    decoder.drain().unwrap();
    let mut frames = 0;
    while decoder.receive().unwrap().is_some() {
        frames += 1;
    }
    assert_eq!(frames, 64);
}

#[test]
fn avi_pictures_without_pts_take_the_dts_like_ffmpeg() {
    // AVI stamps only B pictures; FFmpeg's best-effort stamps of tiny.avi are
    // 25, 50, 75, 100 and none for the drained I, which follows on here.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny.avi");
    let (frames, error) = support::decode_avi_limit(&path, 5);
    assert!(error.is_none(), "{error:?}");
    let pts: Vec<i64> = frames.iter().map(|f| f.pts).collect();
    assert_eq!(pts, [25, 50, 75, 100, 125]);
}

#[test]
fn spark_escape_widths_reconstruct_the_same_picture_after_flush() {
    // One 16x16 intra macroblock with a single AC coefficient of -12.
    let mut decoder = rpv_mpeg4v::Decoder::spark();
    let mut reference = None;
    for (version, escape) in [
        (0, "1000000 11110100"),
        (1, "0 1000000 1110100"),
        (1, "1 1000000 11111110100"),
    ] {
        let bits = format!(
            "00000000000000001 {version:05b} 00000000 000 00010000 00010000 00 0 00101 0 \
             1 00010 01111111 0000011 {escape} 01111111 01111111 01111111 11111111 11111111"
        );
        let mut data = vec![];
        for (i, b) in bits.bytes().filter(|&b| b != b' ').enumerate() {
            if i % 8 == 0 {
                data.push(0);
            }
            data[i / 8] |= (b - b'0') << (7 - i % 8);
        }
        decoder.flush();
        assert!(
            decoder
                .send(&packet(data[..data.len() - 1].to_vec()))
                .is_err()
        );
        decoder.send(&packet(data)).unwrap();
        decoder.drain().unwrap();
        let frame = decoder.receive().unwrap().unwrap();
        assert_eq!((frame.width, frame.height), (16, 16));
        let y = &frame.planes[0].data;
        assert_ne!(y[0], y[7]);
        assert_eq!(reference.get_or_insert_with(|| y.clone()), y);
    }
}

#[test]
fn non_advancing_vop_time_increment_does_not_deadlock_reorder_queue() {
    struct Bits(Vec<u8>, u8, usize);
    impl Bits {
        fn new() -> Self {
            Self(Vec::new(), 0, 0)
        }
        fn push(&mut self, value: u32, count: usize) {
            for i in (0..count).rev() {
                self.1 = (self.1 << 1) | (((value >> i) & 1) as u8);
                self.2 += 1;
                if self.2 == 8 {
                    self.0.push(self.1);
                    self.1 = 0;
                    self.2 = 0;
                }
            }
        }
        fn byte_align_mpeg4(&mut self) {
            self.push(0, 1);
            while self.2 != 0 {
                self.push(1, 1);
            }
        }
        fn finish(mut self) -> Vec<u8> {
            self.byte_align_mpeg4();
            self.0
        }
    }

    // Minimal 16x16 VOL with vo_type=0, vol_control_parameters=0 (low_delay=false),
    // and vop_time_increment_resolution=2 (1 bit for time_increment).
    let mut vol = Bits::new();
    vol.push(0x0000_0120, 32);
    vol.push(0, 1); // random_accessible_vol
    vol.push(0, 8); // video_object_type_indication (non-1/17 => low_delay=false)
    vol.push(0, 1); // is_object_layer_identifier
    vol.push(1, 4); // aspect_ratio_info (square)
    vol.push(0, 1); // vol_control_parameters
    vol.push(0, 2); // vol_shape (rectangular)
    vol.push(1, 1); // marker
    vol.push(2, 16); // vop_time_increment_resolution
    vol.push(1, 1); // marker
    vol.push(0, 1); // fixed_vop_rate
    vol.push(1, 1); // marker
    vol.push(16, 13); // width
    vol.push(1, 1); // marker
    vol.push(16, 13); // height
    vol.push(1, 1); // marker
    vol.push(0, 1); // interlaced
    vol.push(1, 1); // obmc_disable
    vol.push(0, 1); // sprite_enable
    vol.push(0, 1); // not_8_bit
    vol.push(0, 1); // quant_type
    vol.push(1, 1); // complexity_estimation_disable
    vol.push(1, 1); // resync_marker_disable
    vol.push(0, 1); // data_partitioned
    vol.push(0, 1); // scalability
    let vol_bytes = vol.finish();

    // Every VOP reports time_incr=0 and time_increment=1 (constant clock == 1).
    let mut i_vop = Bits::new();
    i_vop.push(0x0000_01b6, 32);
    i_vop.push(0, 2); // I-VOP
    i_vop.push(0, 1); // modulo_time_base terminator
    i_vop.push(1, 1); // marker
    i_vop.push(1, 1); // vop_time_increment = 1
    i_vop.push(1, 1); // marker
    i_vop.push(1, 1); // vop_coded = 1
    i_vop.push(0, 3); // intra_dc_vlc_thr
    i_vop.push(8, 5); // vop_quant
    // One 16x16 intra MB with CBP=0 and zero DC diffs.
    i_vop.push(0b1, 1); // mcbpc (INTRA, cbpc=0)
    i_vop.push(0, 1); // ac_pred_flag
    i_vop.push(0b0011, 4); // cbpy (0)
    for _ in 0..4 {
        i_vop.push(0b011, 3); // luma dc_size = 0
    }
    for _ in 0..2 {
        i_vop.push(0b11, 2); // chroma dc_size = 0
    }
    let i_bytes = i_vop.finish();

    let mut p_vop = Bits::new();
    p_vop.push(0x0000_01b6, 32);
    p_vop.push(1, 2); // P-VOP
    p_vop.push(0, 1); // modulo_time_base terminator
    p_vop.push(1, 1); // marker
    p_vop.push(1, 1); // vop_time_increment = 1
    p_vop.push(1, 1); // marker
    p_vop.push(1, 1); // vop_coded = 1
    p_vop.push(0, 1); // vop_rounding_type
    p_vop.push(0, 3); // intra_dc_vlc_thr
    p_vop.push(8, 5); // vop_quant
    p_vop.push(1, 3); // fcode_forward
    p_vop.push(1, 1); // not_coded = 1 (skipped MB)
    let p_bytes = p_vop.finish();

    let mut decoder = rpv_mpeg4v::Decoder::new();
    let mut emitted = 0usize;
    let mut first = vol_bytes;
    first.extend_from_slice(&i_bytes);
    decoder
        .send(&Packet {
            stream: 0,
            pts: Some(0),
            dts: Some(0),
            duration: None,
            keyframe: true,
            data: first,
        })
        .unwrap();
    while decoder.receive().unwrap().is_some() {
        emitted += 1;
    }
    assert_eq!(emitted, 0);

    for i in 1..80i64 {
        decoder
            .send(&Packet {
                stream: 0,
                pts: Some(i),
                dts: Some(i),
                duration: None,
                keyframe: false,
                data: p_bytes.clone(),
            })
            .unwrap();
        while decoder.receive().unwrap().is_some() {
            emitted += 1;
        }
    }
    assert_eq!(emitted, 79);
    decoder.drain().unwrap();
    while decoder.receive().unwrap().is_some() {
        emitted += 1;
    }
    assert_eq!(emitted, 80);
}
