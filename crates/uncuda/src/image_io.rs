//! Zero-dependency pure-Rust RGB image loader (`PPM P6` & `24/32-bit BMP`)
//! and detection bounding-box / bitmap-text visualizer (`.bmp` / `.ppm`).

use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    /// Contiguous row-major `u8` RGB pixels (`width * height * 3` bytes).
    pub rgb: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct BoxAnnotation {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub label: String,
    pub color: [u8; 3],
    /// Optional binary instance segmentation mask (`width * height` row-major `0` / `1`).
    pub mask: Option<Vec<u8>>,
}

impl RgbImage {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        if bytes.starts_with(b"P6") {
            Self::decode_ppm_p6(&bytes)
        } else if bytes.starts_with(b"BM") {
            Self::decode_bmp(&bytes)
        } else {
            Err(format!(
                "unsupported raw image format in {} (expected binary PPM `P6` or uncompressed `BMP`)",
                path.display()
            ))
        }
    }

    fn decode_ppm_p6(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 2usize;
        let mut tokens: Vec<usize> = Vec::with_capacity(3);

        while tokens.len() < 3 {
            while pos < bytes.len() {
                let b = bytes[pos];
                if b == b'#' {
                    while pos < bytes.len() && bytes[pos] != b'\n' {
                        pos += 1;
                    }
                } else if b.is_ascii_whitespace() {
                    pos += 1;
                } else {
                    break;
                }
            }
            if pos >= bytes.len() {
                return Err("truncated PPM P6 header".into());
            }
            let start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            let val: usize = core::str::from_utf8(&bytes[start..pos])
                .map_err(|_| "invalid ASCII in PPM header")?
                .parse()
                .map_err(|_| "invalid integer in PPM header")?;
            tokens.push(val);
        }

        if tokens[2] != 255 {
            return Err(format!("unsupported PPM maxval {}, expected 255", tokens[2]));
        }
        // Single whitespace character after maxval
        if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
            return Err("malformed PPM header delimiter".into());
        }
        pos += 1;

        let width = tokens[0] as u32;
        let height = tokens[1] as u32;
        let expected = (width as usize) * (height as usize) * 3;
        if bytes.len() < pos + expected {
            return Err(format!(
                "truncated PPM pixel data: need {expected}B, got {}B",
                bytes.len().saturating_sub(pos)
            ));
        }

        Ok(Self {
            width,
            height,
            rgb: bytes[pos..pos + expected].to_vec(),
        })
    }

    fn decode_bmp(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 54 {
            return Err("BMP file shorter than 54-byte header".into());
        }
        let data_off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let width_i = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let height_i = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
        let comp = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
        if comp != 0 || (bpp != 24 && bpp != 32) || width_i <= 0 || height_i == 0 {
            return Err(format!(
                "unsupported BMP variant (bpp={bpp}, compression={comp}, w={width_i}, h={height_i})"
            ));
        }

        let top_down = height_i < 0;
        let width = width_i as u32;
        let height = height_i.unsigned_abs();
        let bytes_per_px = (bpp / 8) as usize;
        let row_stride = ((width as usize) * bytes_per_px + 3) & !3;
        if bytes.len() < data_off + row_stride * (height as usize) {
            return Err("truncated BMP pixel array".into());
        }

        let mut rgb = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            let src_y = if top_down { y } else { height - 1 - y } as usize;
            let src_row = &bytes[data_off + src_y * row_stride..];
            let dst_off = (y * width * 3) as usize;
            for x in 0..(width as usize) {
                let s = x * bytes_per_px;
                let d = dst_off + x * 3;
                rgb[d] = src_row[s + 2];     // R
                rgb[d + 1] = src_row[s + 1]; // G
                rgb[d + 2] = src_row[s];     // B
            }
        }
        Ok(Self { width, height, rgb })
    }

    pub fn save_auto(&self, path: &Path) -> Result<(), String> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "png" => self.save_png(path),
            "ppm" => self.save_ppm(path),
            _ => self.save_bmp(path),
        }
    }

    /// Zero-dependency pure-Rust lossless RGB8 `.png` encoder (IHDR + stored zlib IDAT + IEND).
    pub fn save_png(&self, path: &Path) -> Result<(), String> {
        let row_raw = (self.width as usize) * 3 + 1; // +1 filter byte (0 = None) per scanline
        let mut raw_scanlines = Vec::with_capacity(row_raw * (self.height as usize));
        for y in 0..(self.height as usize) {
            raw_scanlines.push(0u8); // PNG filter type 0 (None)
            let s = y * (self.width as usize) * 3;
            raw_scanlines.extend_from_slice(&self.rgb[s..s + (self.width as usize) * 3]);
        }

        // Build valid zlib stream using uncompressed DEFLATE blocks (RFC 1950 + RFC 1951)
        let mut zlib = Vec::with_capacity(raw_scanlines.len() + (raw_scanlines.len() / 65535 + 2) * 5 + 6);
        zlib.push(0x78); // CMF: deflate, 32K window
        zlib.push(0x01); // FLG: no preset dict, check bits ((0x78*256 + 0x01) % 31 == 0)

        let chunks_total = raw_scanlines.chunks(65535).len().max(1);
        if raw_scanlines.is_empty() {
            zlib.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
        } else {
            for (idx, blk) in raw_scanlines.chunks(65535).enumerate() {
                let bfinal = if idx + 1 == chunks_total { 0x01u8 } else { 0x00u8 };
                let len = blk.len() as u16;
                let nlen = !len;
                zlib.push(bfinal);
                zlib.extend_from_slice(&len.to_le_bytes());
                zlib.extend_from_slice(&nlen.to_le_bytes());
                zlib.extend_from_slice(blk);
            }
        }
        zlib.extend_from_slice(&adler32(&raw_scanlines).to_be_bytes());

        let mut png = Vec::with_capacity(64 + zlib.len());
        png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);

        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&self.width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&self.height.to_be_bytes());
        ihdr[8] = 8; // bit depth 8
        ihdr[9] = 2; // color type 2 = Truecolor RGB
        write_png_chunk(&mut png, *b"IHDR", &ihdr);
        write_png_chunk(&mut png, *b"IDAT", &zlib);
        write_png_chunk(&mut png, *b"IEND", &[]);

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, png).map_err(|e| format!("failed writing PNG {}: {e}", path.display()))
    }

    pub fn save_bmp(&self, path: &Path) -> Result<(), String> {
        let row_stride = ((self.width as usize) * 3 + 3) & !3;
        let pixel_bytes = row_stride * (self.height as usize);
        let file_size = 54 + pixel_bytes;
        let mut out = vec![0u8; file_size];

        // BITMAPFILEHEADER (14 bytes)
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());

        // BITMAPINFOHEADER (40 bytes)
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(self.width as i32).to_le_bytes());
        out[22..26].copy_from_slice(&(self.height as i32).to_le_bytes()); // bottom-up standard BMP
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&24u16.to_le_bytes());
        out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());

        for y in 0..self.height {
            let dst_y = (self.height - 1 - y) as usize;
            let dst_row = 54 + dst_y * row_stride;
            let src_row = (y * self.width * 3) as usize;
            for x in 0..(self.width as usize) {
                let s = src_row + x * 3;
                let d = dst_row + x * 3;
                out[d] = self.rgb[s + 2];     // B
                out[d + 1] = self.rgb[s + 1]; // G
                out[d + 2] = self.rgb[s];     // R
            }
        }

        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, out).map_err(|e| format!("failed writing BMP {}: {e}", path.display()))
    }

    pub fn save_ppm(&self, path: &Path) -> Result<(), String> {
        let hdr = format!("P6\n{} {}\n255\n", self.width, self.height);
        let mut out = Vec::with_capacity(hdr.len() + self.rgb.len());
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&self.rgb);
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, out).map_err(|e| format!("failed writing PPM {}: {e}", path.display()))
    }

    #[inline]
    fn put_px(&mut self, x: i32, y: i32, color: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as u32) < self.width && (y as u32) < self.height {
            let off = (((y as u32) * self.width + (x as u32)) * 3) as usize;
            self.rgb[off] = color[0];
            self.rgb[off + 1] = color[1];
            self.rgb[off + 2] = color[2];
        }
    }

    pub fn draw_annotations(&mut self, boxes: &[BoxAnnotation]) {
        let w = self.width as usize;
        let h = self.height as usize;
        let total_px = w * h;

        // Pass 1: Render translucent alpha-blended instance masks + crisp 2px instance contours
        // (back-to-front so higher-ranked detections sit cleanly above lower-ranked ones).
        for b in boxes.iter().rev() {
            let Some(ref mask) = b.mask else { continue };
            if mask.len() != total_px {
                continue;
            }
            let edge_color = [
                (((b.color[0] as u16) * 3 + 255) / 4) as u8,
                (((b.color[1] as u16) * 3 + 255) / 4) as u8,
                (((b.color[2] as u16) * 3 + 255) / 4) as u8,
            ];
            for y in 0..h {
                let row_off = y * w;
                for x in 0..w {
                    let idx = row_off + x;
                    if mask[idx] == 0 {
                        continue;
                    }
                    // Check 2px neighborhood for crisp instance boundary contour
                    let is_contour = x < 2
                        || y < 2
                        || x + 2 >= w
                        || y + 2 >= h
                        || mask[idx - 1] == 0
                        || mask[idx + 1] == 0
                        || mask[idx - w] == 0
                        || mask[idx + w] == 0
                        || mask[idx - 2] == 0
                        || mask[idx + 2] == 0
                        || mask[idx - 2 * w] == 0
                        || mask[idx + 2 * w] == 0;
                    let off = idx * 3;
                    if is_contour {
                        self.rgb[off] = edge_color[0];
                        self.rgb[off + 1] = edge_color[1];
                        self.rgb[off + 2] = edge_color[2];
                    } else {
                        // 45% instance color alpha blend
                        self.rgb[off] =
                            (((self.rgb[off] as u32) * 141 + (b.color[0] as u32) * 115 + 128) >> 8)
                                as u8;
                        self.rgb[off + 1] = (((self.rgb[off + 1] as u32) * 141
                            + (b.color[1] as u32) * 115
                            + 128)
                            >> 8) as u8;
                        self.rgb[off + 2] = (((self.rgb[off + 2] as u32) * 141
                            + (b.color[2] as u32) * 115
                            + 128)
                            >> 8) as u8;
                    }
                }
            }
        }

        // Pass 2: Render 3px bounding boxes and crisp 2x pixel-font label banners on top.
        for b in boxes {
            let x1 = (b.x1.round() as i32).clamp(0, (self.width as i32) - 1);
            let y1 = (b.y1.round() as i32).clamp(0, (self.height as i32) - 1);
            let x2 = (b.x2.round() as i32).clamp(0, (self.width as i32) - 1);
            let y2 = (b.y2.round() as i32).clamp(0, (self.height as i32) - 1);

            // 3px thick bounding box
            for t in 0..3 {
                for x in x1..=x2 {
                    self.put_px(x, y1 + t, b.color);
                    self.put_px(x, y2 - t, b.color);
                }
                for y in y1..=y2 {
                    self.put_px(x1 + t, y, b.color);
                    self.put_px(x2 - t, y, b.color);
                }
            }

            // Label banner (2x scaled 5x7 crisp pixel font -> 12x16 per char)
            let char_w = 12i32;
            let banner_h = 20i32;
            let banner_w = (b.label.len() as i32) * char_w + 8;
            let by1 = if y1 >= banner_h { y1 - banner_h } else { y1 };
            let by2 = (by1 + banner_h).min(self.height as i32);
            let bx2 = (x1 + banner_w).min(self.width as i32);

            for yy in by1..by2 {
                for xx in x1..bx2 {
                    self.put_px(xx, yy, b.color);
                }
            }

            let fg = [255u8, 255, 255];
            for (ci, ch) in b.label.chars().enumerate() {
                let glyph = glyph_5x7(ch);
                let gx0 = x1 + 4 + (ci as i32) * char_w;
                let gy0 = by1 + 3;
                for (row_idx, &row_bits) in glyph.iter().enumerate() {
                    for col_idx in 0..5 {
                        if (row_bits >> (4 - col_idx)) & 1 != 0 {
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    self.put_px(
                                        gx0 + (col_idx as i32) * 2 + dx,
                                        gy0 + (row_idx as i32) * 2 + dy,
                                        fg,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub fn palette_color(class_id: u32) -> [u8; 3] {
    const PALETTE: &[[u8; 3]] = &[
        [235, 52, 73],
        [16, 163, 127],
        [37, 99, 235],
        [217, 119, 6],
        [147, 51, 234],
        [8, 145, 178],
    ];
    PALETTE[(class_id as usize) % PALETTE.len()]
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        _ => [0x00; 7],
    }
}

fn write_png_chunk(out: &mut Vec<u8>, tag: [u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(&tag);
    out.extend_from_slice(payload);
    let crc = crc32_ieee(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in bytes {
        a = (a + (byte as u32)) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}
