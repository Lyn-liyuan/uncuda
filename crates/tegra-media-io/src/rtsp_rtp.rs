//! Pure Rust RTSP / RTP H.264 (RFC 6184) & H.265 (RFC 7798) Annex-B Depacketizer.
//!
//! Zero FFmpeg, zero GStreamer, zero Live555 — reassembles RTP payloads straight
//! into pre-allocated Annex-B byte rings ready for `/dev/nvhost-nvdec` or V4L2 M2M.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    H264,
    H265,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtpHeader {
    pub payload_type: u8,
    pub marker: bool,
    pub seq: u16,
    pub timestamp: u32,
    pub ssrc: u32,
    pub payload_offset: usize,
}

impl RtpHeader {
    pub fn parse(pkt: &[u8]) -> Result<Self, &'static str> {
        if pkt.len() < 12 {
            return Err("RTP packet shorter than 12-byte fixed header");
        }
        let v = pkt[0] >> 6;
        if v != 2 {
            return Err("unsupported RTP version (expected v2)");
        }
        let has_padding = (pkt[0] & 0x20) != 0;
        let has_ext = (pkt[0] & 0x10) != 0;
        let csrc_count = (pkt[0] & 0x0f) as usize;
        let marker = (pkt[1] & 0x80) != 0;
        let payload_type = pkt[1] & 0x7f;
        let seq = u16::from_be_bytes([pkt[2], pkt[3]]);
        let timestamp = u32::from_be_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]);
        let ssrc = u32::from_be_bytes([pkt[8], pkt[9], pkt[10], pkt[11]]);

        let mut off = 12 + csrc_count * 4;
        if off > pkt.len() {
            return Err("RTP CSRC list exceeds packet length");
        }
        if has_ext {
            if off + 4 > pkt.len() {
                return Err("truncated RTP header extension");
            }
            let ext_words = u16::from_be_bytes([pkt[off + 2], pkt[off + 3]]) as usize;
            off += 4 + ext_words * 4;
        }
        let end = if has_padding {
            let pad = *pkt.last().unwrap() as usize;
            if pad == 0 || pad > pkt.len().saturating_sub(off) {
                return Err("invalid RTP padding length");
            }
            pkt.len() - pad
        } else {
            pkt.len()
        };
        if off > end {
            return Err("invalid RTP payload bounds");
        }
        Ok(Self {
            payload_type,
            marker,
            seq,
            timestamp,
            ssrc,
            payload_offset: off,
        })
    }
}

/// Format minimal RTSP/1.0 TCP interleaved control requests (`OPTIONS`, `DESCRIBE`, `SETUP`, `PLAY`).
pub fn format_rtsp_request(
    method: &str,
    uri: &str,
    cseq: u32,
    session: Option<&str>,
    extra_headers: &[(&str, &str)],
) -> String {
    let mut req = format!("{method} {uri} RTSP/1.0\r\nCSeq: {cseq}\r\nUser-Agent: uncuda/0.1\r\n");
    if let Some(sess) = session {
        req.push_str(&format!("Session: {sess}\r\n"));
    }
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    req
}

/// Stateful zero-FFmpeg RTP -> Annex-B (`00 00 00 01`) Access Unit depacketizer.
pub struct AnnexBDepacketizer {
    codec: VideoCodec,
    buf: Vec<u8>,
    in_fragment: bool,
}

impl AnnexBDepacketizer {
    pub fn new(codec: VideoCodec, capacity: usize) -> Self {
        Self {
            codec,
            buf: Vec::with_capacity(capacity),
            in_fragment: false,
        }
    }

    pub fn clear(&mut self) {
        self.buf.clear();
        self.in_fragment = false;
    }

    pub fn staged_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Push a raw RTP packet. Returns `Ok(true)` when a complete NAL or Access Unit
    /// boundary (`RTP marker == 1`) is ready in `staged_bytes()`.
    pub fn push_rtp_packet(&mut self, pkt: &[u8]) -> Result<bool, &'static str> {
        let hdr = RtpHeader::parse(pkt)?;
        let payload = &pkt[hdr.payload_offset..];
        if payload.is_empty() {
            return Ok(false);
        }

        match self.codec {
            VideoCodec::H264 => self.push_h264(payload)?,
            VideoCodec::H265 => self.push_h265(payload)?,
        }

        Ok(hdr.marker && !self.in_fragment)
    }

    fn push_h264(&mut self, payload: &[u8]) -> Result<(), &'static str> {
        let nal_hdr = payload[0];
        let nal_type = nal_hdr & 0x1f;

        match nal_type {
            1..=23 => {
                // Single NAL Unit packet
                self.buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                self.buf.extend_from_slice(payload);
                self.in_fragment = false;
                Ok(())
            }
            24 => {
                // STAP-A (Single-Time Aggregation Packet)
                let mut p = 1usize;
                while p + 2 <= payload.len() {
                    let sz = u16::from_be_bytes([payload[p], payload[p + 1]]) as usize;
                    p += 2;
                    if p + sz > payload.len() {
                        return Err("truncated H.264 STAP-A NALU");
                    }
                    self.buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                    self.buf.extend_from_slice(&payload[p..p + sz]);
                    p += sz;
                }
                self.in_fragment = false;
                Ok(())
            }
            28 => {
                // FU-A (Fragmentation Unit A)
                if payload.len() < 2 {
                    return Err("truncated H.264 FU-A header");
                }
                let fu_hdr = payload[1];
                let start = (fu_hdr & 0x80) != 0;
                let end = (fu_hdr & 0x40) != 0;
                let orig_nal_hdr = (nal_hdr & 0xe0) | (fu_hdr & 0x1f);

                if start {
                    self.buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, orig_nal_hdr]);
                    self.in_fragment = true;
                }
                if self.in_fragment {
                    self.buf.extend_from_slice(&payload[2..]);
                }
                if end {
                    self.in_fragment = false;
                }
                Ok(())
            }
            _ => Err("unsupported H.264 RTP payload NALU type"),
        }
    }

    fn push_h265(&mut self, payload: &[u8]) -> Result<(), &'static str> {
        if payload.len() < 2 {
            return Err("truncated H.265 payload header");
        }
        let nal_type = (payload[0] >> 1) & 0x3f;
        match nal_type {
            0..=47 => {
                self.buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                self.buf.extend_from_slice(payload);
                self.in_fragment = false;
                Ok(())
            }
            48 => {
                // Aggregation Packet (AP)
                let mut p = 2usize;
                while p + 2 <= payload.len() {
                    let sz = u16::from_be_bytes([payload[p], payload[p + 1]]) as usize;
                    p += 2;
                    if p + sz > payload.len() {
                        return Err("truncated H.265 AP unit");
                    }
                    self.buf.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                    self.buf.extend_from_slice(&payload[p..p + sz]);
                    p += sz;
                }
                self.in_fragment = false;
                Ok(())
            }
            49 => {
                // Fragmentation Unit (FU)
                if payload.len() < 3 {
                    return Err("truncated H.265 FU header");
                }
                let fu_hdr = payload[2];
                let start = (fu_hdr & 0x80) != 0;
                let end = (fu_hdr & 0x40) != 0;
                let fu_type = fu_hdr & 0x3f;
                let reconstructed_hdr0 = (payload[0] & 0x81) | (fu_type << 1);
                let reconstructed_hdr1 = payload[1];

                if start {
                    self.buf.extend_from_slice(&[
                        0x00,
                        0x00,
                        0x00,
                        0x01,
                        reconstructed_hdr0,
                        reconstructed_hdr1,
                    ]);
                    self.in_fragment = true;
                }
                if self.in_fragment {
                    self.buf.extend_from_slice(&payload[3..]);
                }
                if end {
                    self.in_fragment = false;
                }
                Ok(())
            }
            _ => Err("unsupported H.265 RTP payload type"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reassemble_h264_stap_a_and_fu_a_to_annex_b() {
        let mut depkt = AnnexBDepacketizer::new(VideoCodec::H264, 1024);

        // 1. STAP-A containing SPS (0x67, 0x42, 0x00, 0x1e) + PPS (0x68, 0xce, 0x3c, 0x80)
        let mut rtp1 = vec![0x80, 96, 0x00, 0x01, 0, 0, 0, 100, 0, 0, 0, 1];
        rtp1.extend_from_slice(&[24, 0, 4, 0x67, 0x42, 0x00, 0x1e, 0, 4, 0x68, 0xce, 0x3c, 0x80]);
        assert!(!depkt.push_rtp_packet(&rtp1).unwrap());

        // 2. FU-A start of IDR (type 5, NRI 0x60 -> 0x65)
        let mut rtp2 = vec![0x80, 96, 0x00, 0x02, 0, 0, 0, 100, 0, 0, 0, 1];
        rtp2.extend_from_slice(&[0x60 | 28, 0x80 | 5, 0xaa, 0xbb]);
        assert!(!depkt.push_rtp_packet(&rtp2).unwrap());

        // 3. FU-A end of IDR with marker bit = 1
        let mut rtp3 = vec![0x80, 0x80 | 96, 0x00, 0x03, 0, 0, 0, 100, 0, 0, 0, 1];
        rtp3.extend_from_slice(&[0x60 | 28, 0x40 | 5, 0xcc, 0xdd]);
        assert!(depkt.push_rtp_packet(&rtp3).unwrap());

        assert_eq!(
            depkt.staged_bytes(),
            &[
                0, 0, 0, 1, 0x67, 0x42, 0x00, 0x1e,
                0, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80,
                0, 0, 0, 1, 0x65, 0xaa, 0xbb, 0xcc, 0xdd,
            ]
        );
    }
}
