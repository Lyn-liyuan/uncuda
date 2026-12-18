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
}

#[derive(Clone, Debug)]
pub struct PyTorchGoldenBundle {
    pub orig_width: u32,
    pub orig_height: u32,
    pub resolution: u32,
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
    pub class_name: String,
    pub query_id_gpu: u32,
    pub query_id_ref: u32,
    pub score_gpu: f32,
    pub score_ref: f32,
    pub score_abs_err: f32,
    pub box_max_px_err: f32,
    pub iou: f32,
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

        let mut layer_probes = BTreeMap::new();
        if let Some(lp_block) = extract_brace_block_after_key(text, "layer_probes") {
            for key in [
                "stem_embeddings",
                "backbone_concat_nhwc",
                "projector_memory_nhwc",
                "decoder_hs_final",
                "pred_logits_q0",
                "pred_boxes_q0_q3",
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
                top25.push(GoldenDetection {
                    score,
                    class_id,
                    class_name,
                    query_id,
                    cxcywh: [cxcywh_v[0], cxcywh_v[1], cxcywh_v[2], cxcywh_v[3]],
                    xyxy_px: [xyxy_v[0], xyxy_v[1], xyxy_v[2], xyxy_v[3]],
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
