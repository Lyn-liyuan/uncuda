//! `tegra-media-io` — Pure Rust Zero-FFmpeg Stream Ingestion & Tegra NVDEC `DMA-BUF` Ring.

pub mod nvdec_dmabuf;
pub mod rtsp_rtp;

pub use nvdec_dmabuf::{
    Nv12DmaBufFrameDesc, NvdecHardwareStatus, ZeroCopyNv12FrameRing, probe_nvdec_nodes,
    v4l2_export_dmabuf,
};
pub use rtsp_rtp::{AnnexBDepacketizer, RtpHeader, VideoCodec, format_rtsp_request};
