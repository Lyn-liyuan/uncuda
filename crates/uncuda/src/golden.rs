//! Zero-dependency PyTorch Golden JSON parser & layer-by-layer / detection IoU verifier.

use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct GoldenDetection {
    pub score: f32,
    pub class_id: u32,
    pub class_name: String,
    pub query_id: u32,
    pub cxcywh: [f32; 4],
    pub xyxy_px: [f32; 4],
    pub mask_area_px: Option<usize>,
    pub mask_rle: Option<Vec<usize>>,
}

#[derive(Clone, Debug)]
pub struct PyTorchGoldenBundle {
    pub orig_width: u32,
    pub orig_height: u32,
    pub resolution: u32,
    pub has_masks: bool,
    pub mask_height: u32,
    pub mask_width: u32,
    pub layer_probes: BTreeMap<String, Vec<f32>>,
    pub top25: Vec<GoldenDetection>,
}

#[derive(Clone, Debug)]
pub struct ProbeDiffStat {
    pub name: String,
    pub count: usize,
    pub max_abs_err: f32,
    pub mean_abs_err: f32,
}

#[derive(Clone, Debug)]
pub struct DetectionMatchStat {
    pub rank: usize,
    pub class_id: u32,
    pub class_id_ref: u32,
    pub class_name: String,
    pub query_id_gpu: u32,
    pub query_id_ref: u32,
    pub score_gpu: f32,
    pub score_ref: f32,
    pub score_abs_err: f32,
    pub box_max_px_err: f32,
    pub iou: f32,
    pub mask_iou: Option<f32>,
    pub mask_pixel_acc: Option<f32>,
    pub mask_area_gpu: Option<usize>,
    pub mask_area_ref: Option<usize>,
}

pub fn decode_binary_mask_rle(rle: &[usize], total_px: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(total_px);
    let mut val = 0u8;
    for &run in rle {
        out.extend(core::iter::repeat_n(val, run));
        val ^= 1;
    }
    if out.len() != total_px {
        return Err(format!(
            "mask_rle decoded length mismatch: got {}, expected {}",
            out.len(),
            total_px
        ));
    }
    Ok(out)
}

pub fn mask_iou_and_pixel_acc(mask_a: &[u8], mask_b: &[u8]) -> (f32, f32) {
    let n = mask_a.len().min(mask_b.len());
    if n == 0 {
        return (1.0, 1.0);
    }
    let mut inter = 0usize;
    let mut union = 0usize;
    let mut eq = 0usize;
    for i in 0..n {
        let a = mask_a[i] != 0;
        let b = mask_b[i] != 0;
        if a && b {
            inter += 1;
        }
        if a || b {
            union += 1;
        }
        if a == b {
            eq += 1;
        }
    }
    let iou = if union == 0 {
        1.0
    } else {
        (inter as f32) / (union as f32)
    };
    let acc = (eq as f32) / (n as f32);
    (iou, acc)
}

pub fn box_iou_xyxy(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

impl PyTorchGoldenBundle {
    pub fn parse_json(text: &str) -> Result<Self, String> {
        let orig_width = extract_u32_field(text, "orig_width")?;
        let orig_height = extract_u32_field(text, "orig_height")?;
        let resolution = extract_u32_field(text, "resolution")?;
        let has_masks = extract_bool_field(text, "has_masks").unwrap_or(false);
        let mask_height = extract_u32_field(text, "mask_height").unwrap_or(0);
        let mask_width = extract_u32_field(text, "mask_width").unwrap_or(0);

        let mut layer_probes = BTreeMap::new();
        if let Some(lp_block) = extract_brace_block_after_key(text, "layer_probes") {
            for key in [
                "stem_embeddings",
                "backbone_concat_nhwc",
                "projector_memory_nhwc",
                "decoder_hs_final",
                "pred_logits_q0",
                "pred_boxes_q0_q3",
                "pred_masks_q0",
            ] {
                if let Some(arr) = extract_f32_array_after_key(lp_block, key) {
                    layer_probes.insert(key.to_string(), arr);
                }
            }
        }

        let top25_block = extract_bracket_block_after_key(text, "top25")
            .ok_or_else(|| "missing `top25` array in golden JSON".to_string())?;
        let mut top25 = Vec::new();
        let mut cursor = 0usize;
        let bytes = top25_block.as_bytes();
        while cursor < bytes.len() {
            if let Some(rel_open) = top25_block[cursor..].find('{') {
                let obj_start = cursor + rel_open;
                let obj_str = slice_balanced(&top25_block[obj_start..], b'{', b'}')
                    .ok_or_else(|| "unbalanced `{}` in top25 object".to_string())?;
                let score = extract_f32_field(obj_str, "score")?;
                let class_id = extract_u32_field(obj_str, "class_id")?;
                let class_name = extract_string_field(obj_str, "class_name")?;
                let query_id = extract_u32_field(obj_str, "query_id")?;
                let cxcywh_v = extract_f32_array_after_key(obj_str, "cxcywh")
                    .ok_or_else(|| "missing cxcywh".to_string())?;
                let xyxy_v = extract_f32_array_after_key(obj_str, "xyxy_px")
                    .ok_or_else(|| "missing xyxy_px".to_string())?;
                if cxcywh_v.len() != 4 || xyxy_v.len() != 4 {
                    return Err("expected 4 floats in cxcywh/xyxy_px".into());
                }
                let mask_area_px = extract_u32_field(obj_str, "mask_area_px")
                    .ok()
                    .map(|v| v as usize);
                let mask_rle = extract_usize_array_after_key(obj_str, "mask_rle");
                top25.push(GoldenDetection {
                    score,
                    class_id,
                    class_name,
                    query_id,
                    cxcywh: [cxcywh_v[0], cxcywh_v[1], cxcywh_v[2], cxcywh_v[3]],
                    xyxy_px: [xyxy_v[0], xyxy_v[1], xyxy_v[2], xyxy_v[3]],
                    mask_area_px,
                    mask_rle,
                });
                cursor = obj_start + obj_str.len();
            } else {
                break;
            }
        }

        Ok(Self {
            orig_width,
            orig_height,
            resolution,
            has_masks,
            mask_height,
            mask_width,
            layer_probes,
            top25,
        })
    }
}

fn find_key_colon<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = s.find(&needle)?;
    let after_key = &s[pos + needle.len()..];
    let colon = after_key.find(':')?;
    Some(after_key[colon + 1..].trim_start())
}

fn slice_balanced(s: &str, open_ch: u8, close_ch: u8) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.first().copied() != Some(open_ch) {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        if b == b'"' {
            in_str = true;
        } else if b == open_ch {
            depth += 1;
        } else if b == close_ch {
            depth -= 1;
            if depth == 0 {
                return Some(&s[..=i]);
            }
        }
    }
    None
}

fn extract_brace_block_after_key<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let rest = find_key_colon(s, key)?;
    slice_balanced(rest, b'{', b'}')
}

fn extract_bracket_block_after_key<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let rest = find_key_colon(s, key)?;
    slice_balanced(rest, b'[', b']')
}

fn extract_f32_array_after_key(s: &str, key: &str) -> Option<Vec<f32>> {
    let blk = extract_bracket_block_after_key(s, key)?;
    let inner = &blk[1..blk.len() - 1];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            out.push(t.parse::<f32>().ok()?);
        }
    }
    Some(out)
}

fn extract_usize_array_after_key(s: &str, key: &str) -> Option<Vec<usize>> {
    let blk = extract_bracket_block_after_key(s, key)?;
    let inner = &blk[1..blk.len() - 1];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            out.push(t.parse::<usize>().ok()?);
        }
    }
    Some(out)
}

fn extract_bool_field(s: &str, key: &str) -> Option<bool> {
    let rest = find_key_colon(s, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_u32_field(s: &str, key: &str) -> Result<u32, String> {
    let rest = find_key_colon(s, key).ok_or_else(|| format!("missing field `{key}`"))?;
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<u32>()
        .map_err(|_| format!("invalid u32 in field `{key}`"))
}

fn extract_f32_field(s: &str, key: &str) -> Result<f32, String> {
    let rest = find_key_colon(s, key).ok_or_else(|| format!("missing field `{key}`"))?;
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<f32>()
        .map_err(|_| format!("invalid f32 in field `{key}`"))
}

fn extract_string_field(s: &str, key: &str) -> Result<String, String> {
    let rest = find_key_colon(s, key).ok_or_else(|| format!("missing field `{key}`"))?;
    if !rest.starts_with('"') {
        return Err(format!("expected string value for `{key}`"));
    }
    let tail = &rest[1..];
    let end = tail
        .find('"')
        .ok_or_else(|| format!("unterminated string in `{key}`"))?;
    Ok(tail[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_rle_decode_and_mask_iou() {
        // [0, 0, 1, 1, 1, 0, 1, 1] -> runs starting with 0: [2, 3, 1, 2]
        let decoded = decode_binary_mask_rle(&[2, 3, 1, 2], 8).unwrap();
        assert_eq!(decoded, vec![0, 0, 1, 1, 1, 0, 1, 1]);

        // Starting with 1 -> [0, 4, 4]
        let decoded2 = decode_binary_mask_rle(&[0, 4, 4], 8).unwrap();
        assert_eq!(decoded2, vec![1, 1, 1, 1, 0, 0, 0, 0]);

        let (iou, acc) = mask_iou_and_pixel_acc(&decoded, &decoded);
        assert!((iou - 1.0).abs() < 1e-6);
        assert!((acc - 1.0).abs() < 1e-6);

        let (iou2, acc2) = mask_iou_and_pixel_acc(&decoded, &decoded2);
        // decoded  = [0,0,1,1,1,0,1,1] (5 ones)
        // decoded2 = [1,1,1,1,0,0,0,0] (4 ones)
        // inter = indices 2,3 = 2; union = indices 0,1,2,3,4,6,7 = 7; eq = indices 2,3,5 = 3/8
        assert!((iou2 - (2.0 / 7.0)).abs() < 1e-6);
        assert!((acc2 - (3.0 / 8.0)).abs() < 1e-6);
    }
}
