use rpv_av1sw::Decoder;
use rpv_core::{Demuxer, StreamKind, VideoDecoder};

#[test]
fn quantizer_follows_every_decoded_picture() {
    for threads in [1, 2] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny.ivf");
        let mut demux = rpv_bridge::BridgeDemuxer::open(&path).unwrap();
        let info = demux
            .streams()
            .iter()
            .find(|s| s.kind == StreamKind::Video)
            .unwrap()
            .clone();
        let mut decoder = Decoder::new(&info).unwrap();
        decoder.set_threads(threads);
        let mut count = 0;
        while let Some(packet) = demux.read_packet().unwrap() {
            if packet.stream != info.index {
                continue;
            }
            decoder.send(&packet).unwrap();
            while let Some(frame) = decoder.receive().unwrap() {
                let meta = frame.metadata();
                let quantizer = meta.quantizer.expect("picture quantizer");
                assert_eq!(quantizer.codec, rpv_core::QuantizerCodec::Av1);
                assert!(quantizer.step.is_finite() && quantizer.step > 0.0);
                assert_eq!(
                    meta.cleanup_codec,
                    Some(rpv_core::video_metadata::CleanupCodec::Av1)
                );
                let bqp = frame.block_qp().expect("AV1 block QP map");
                assert_eq!(bqp.cols, frame.width.div_ceil(16));
                assert_eq!(bqp.rows, frame.height.div_ceil(16));
                assert_eq!(bqp.codec, rpv_core::video_metadata::CleanupCodec::Av1);
                assert_eq!(bqp.step_q2.len(), (bqp.cols * bqp.rows) as usize);
                count += 1;
            }
        }
        decoder.drain().unwrap();
        while let Some(frame) = decoder.receive().unwrap() {
            let meta = frame.metadata();
            assert_eq!(
                meta.quantizer.unwrap().codec,
                rpv_core::QuantizerCodec::Av1
            );
            assert_eq!(
                meta.cleanup_codec,
                Some(rpv_core::video_metadata::CleanupCodec::Av1)
            );
            let bqp = frame.block_qp().expect("AV1 block QP map");
            assert_eq!(bqp.cols, frame.width.div_ceil(16));
            assert_eq!(bqp.rows, frame.height.div_ceil(16));
            count += 1;
        }
        assert_eq!(count, 10, "all fixture pictures must carry quantizers");
    }
}
