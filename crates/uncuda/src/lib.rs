//! Core modules for `uncuda` (*Un-CUDA your GPU*):
//! - `coco_labels`: Official 91-slot COCO category lookup;
//! - `image_io`: Zero-dependency PPM/BMP loader and lossless PNG/BMP/PPM bounding-box visualizer;
//! - `weights`: Zero-deserialization `.rfdw` v2 flat weights loader into unified GPU SMMU DRAM;
//! - `golden`: Zero-dependency PyTorch FP32 golden JSON parser & IoU / layer-probe comparator;
//! - `engine`: Single-kickoff static Pushbuffer compiler & runtime for official `RF-DETR`.

pub mod coco_labels;
pub mod engine;
pub mod golden;
pub mod image_io;
pub mod weights;

#[cfg(test)]
mod tests {
    use crate::coco_labels::coco_class_name;
    use crate::golden::{PyTorchGoldenBundle, box_iou_xyxy};
    use crate::image_io::{BoxAnnotation, RgbImage, palette_color};
    use std::env;
    use std::fs;

    #[test]
    fn verify_coco_91_class_lookup() {
        assert_eq!(coco_class_name(1), "person");
        assert_eq!(coco_class_name(35), "skis");
        assert_eq!(coco_class_name(90), "toothbrush");
        assert_eq!(coco_class_name(0), "background");
        assert_eq!(coco_class_name(999), "background");
    }

    #[test]
    fn verify_ppm_bmp_and_png_output() {
        let width = 17u32;
        let height = 11u32;
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.push(((x * 13 + y * 7) & 0xff) as u8);
                rgb.push(((x * 5 + y * 29) & 0xff) as u8);
                rgb.push(((x * 19 + y * 3) & 0xff) as u8);
            }
        }
        let orig = RgbImage {
            width,
            height,
            rgb: rgb.clone(),
        };

        let tmp_dir = env::temp_dir().join("uncuda_img_test");
        let _ = fs::create_dir_all(&tmp_dir);
        let ppm_path = tmp_dir.join("roundtrip.ppm");
        let bmp_path = tmp_dir.join("roundtrip.bmp");
        let png_path = tmp_dir.join("roundtrip.png");

        orig.save_ppm(&ppm_path).unwrap();
        let from_ppm = RgbImage::load(&ppm_path).unwrap();
        assert_eq!(from_ppm.width, width);
        assert_eq!(from_ppm.height, height);
        assert_eq!(from_ppm.rgb, rgb);

        let mut mask = vec![0u8; (width * height) as usize];
        for yy in 4..8 {
            for xx in 5..12 {
                mask[(yy * width + xx) as usize] = 1;
            }
        }
        let mut annotated = from_ppm;
        annotated.draw_annotations(&[BoxAnnotation {
            x1: 2.0,
            y1: 2.0,
            x2: 14.0,
            y2: 9.0,
            label: "PERSON 95.1%".to_string(),
            color: palette_color(1),
            mask: Some(mask),
        }]);
        annotated.save_bmp(&bmp_path).unwrap();
        let from_bmp = RgbImage::load(&bmp_path).unwrap();
        assert_eq!(from_bmp.rgb, annotated.rgb);

        annotated.save_png(&png_path).unwrap();
        let png_bytes = fs::read(&png_path).unwrap();
        assert_eq!(&png_bytes[0..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        assert!(png_bytes.windows(4).any(|w| w == b"IHDR"));
        assert!(png_bytes.windows(4).any(|w| w == b"IDAT"));
        assert!(png_bytes.windows(4).any(|w| w == b"IEND"));

        let _ = fs::remove_file(&ppm_path);
        let _ = fs::remove_file(&bmp_path);
        let _ = fs::remove_file(&png_path);
    }

    #[test]
    fn verify_golden_json_parser_and_iou() {
        let sample_json = r#"{
          "source_image": "outputs/test_coco.jpg",
          "orig_width": 640,
          "orig_height": 425,
          "resolution": 384,
          "layer_probes": {
            "stem_embeddings": [-0.0122, 0.0007, 0.0347],
            "pred_logits_q0": [-6.4208, 2.9627]
          },
          "top25": [
            {
              "score": 0.95086,
              "class_id": 1,
              "class_name": "person",
              "query_id": 0,
              "cxcywh": [0.6087, 0.5105, 0.3419, 0.8191],
              "xyxy_px": [280.1, 42.9, 499.0, 391.0]
            }
          ]
        }"#;
        let bundle = PyTorchGoldenBundle::parse_json(sample_json).unwrap();
        assert_eq!(bundle.orig_width, 640);
        assert_eq!(bundle.orig_height, 425);
        assert_eq!(bundle.resolution, 384);
        assert_eq!(bundle.layer_probes["stem_embeddings"].len(), 3);
        assert_eq!(bundle.top25.len(), 1);
        assert_eq!(bundle.top25[0].class_name, "person");
        let iou = box_iou_xyxy([280.1, 42.9, 499.0, 391.0], [280.1, 42.9, 499.0, 391.0]);
        assert!((iou - 1.0).abs() < 1e-6);
    }
}
