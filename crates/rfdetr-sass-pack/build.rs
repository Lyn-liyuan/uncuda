//! Automated Bare-SASS Kernel Pack Builder for `uncuda` (*Un-CUDA your GPU*).
//!
//! Pipeline:
//! 1. Compiles `crates/rfdetr-kernels` (`#![no_std]`, `nvptx64-nvidia-cuda`) with
//!    `rustc +nightly -O --emit=asm` into PTX 6.5.
//! 2. Assembles PTX -> ELF64 cubin via `ptxas -arch=<UNCUDA_SM_ARCH> -O3 -v`
//!    (supports local `PTXAS` / `ptxas`, or remote target assembler via `UNCUDA_PTXAS_SSH=user@jetson-host`,
//!    or reproducible prebuilt bare-SASS fallback under `prebuilt/<sm_arch>/`).
//! 3. Parses the ELF64 cubin in pure Rust (`src/cubin_elf.rs`), strips the ELF shell,
//!    writes pure `.sass` machine-code blobs + `.const2` literal pools, and generates
//!    the static Rust `BareKernelSpec` manifest embedded via `include_bytes!()`.

#[path = "src/cubin_elf.rs"]
mod cubin_elf;

use cubin_elf::{ExtractedKernel, extract_cubin_kernels, parse_ptxas_verbose};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const KERNEL_ORDER: &[(&str, &str)] = &[
    ("SaxpyFma", "saxpy_fma_kernel"),
    ("Nv12PatchEmbed", "nv12_patch_embed_kernel"),
    ("RgbResizeNormIm2Col", "rgb_resize_norm_im2col_kernel"),
    ("DinoV2EmbedWinAssemble", "dinov2_embed_win_assemble_kernel"),
    ("DinoV2StageUnwindowLnCat", "dinov2_stage_unwindow_ln_cat_kernel"),
    ("DinoV2LayerNorm", "dinov2_layernorm_kernel"),
    ("DinoV2GemmF32", "dinov2_gemm_f32_kernel"),
    ("Conv3x3NhwcF32", "conv3x3_nhwc_f32_kernel"),
    ("DinoV2FlashAttn", "dinov2_flash_attn_kernel"),
    ("ElementwiseAdd", "elementwise_add_kernel"),
    ("TwoStageTopKGather", "two_stage_topk_gather_kernel"),
    ("TwoStageRefpointSine", "two_stage_refpoint_sine_kernel"),
    ("MsDeformAttnSampling", "ms_deform_attn_sampling_kernel"),
    ("MsDeformCaFused", "ms_deform_ca_fused_kernel"),
    ("TopKDecodePostproc", "topk_decode_postproc_kernel"),
    ("BilinearUpsampleNhwc", "bilinear_upsample_nhwc_kernel"),
    ("DepthwiseConv3x3Nhwc", "depthwise_conv3x3_nhwc_kernel"),
    ("SegMaskLogits", "seg_mask_logits_kernel"),
];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let kernels_dir = manifest_dir.join("../rfdetr-kernels");
    let abi_dir = manifest_dir.join("../rfdetr-abi");

    println!("cargo:rerun-if-changed={}", kernels_dir.join("src/lib.rs").display());
    println!("cargo:rerun-if-changed={}", abi_dir.join("src/lib.rs").display());
    println!("cargo:rerun-if-changed=src/cubin_elf.rs");
    println!("cargo:rerun-if-env-changed=UNCUDA_SM_ARCH");
    println!("cargo:rerun-if-env-changed=JETSON_SM_ARCH");
    println!("cargo:rerun-if-env-changed=PTXAS");
    println!("cargo:rerun-if-env-changed=UNCUDA_PTXAS_SSH");
    println!("cargo:rerun-if-env-changed=JETSON_PTXAS_SSH");
    println!("cargo:rerun-if-env-changed=UNCUDA_FORCE_PREBUILT");
    println!("cargo:rerun-if-env-changed=RFDETR_FORCE_PREBUILT");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let default_sm = if target_arch == "x86_64" {
        "sm_70"
    } else {
        "sm_53"
    };
    let sm_arch = env::var("UNCUDA_SM_ARCH")
        .or_else(|_| env::var("JETSON_SM_ARCH"))
        .unwrap_or_else(|_| default_sm.to_string());
    let prebuilt_dir = manifest_dir.join("prebuilt").join(&sm_arch);
    let force_prebuilt = env::var("UNCUDA_FORCE_PREBUILT")
        .or_else(|_| env::var("RFDETR_FORCE_PREBUILT"))
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let extracted = if !force_prebuilt {
        match try_compile_and_assemble(&kernels_dir, &abi_dir, &out_dir, &sm_arch) {
            Ok(kernels) => {
                // Persist stripped bare SASS + metadata cache into `prebuilt/<sm_arch>/`
                // so offline / air-gapped builds work deterministically without SSH.
                let _ = write_prebuilt_cache(&prebuilt_dir, &kernels);
                kernels
            }
            Err(live_err) => {
                let explicit_live = env::var("UNCUDA_PTXAS_SSH")
                    .or_else(|_| env::var("JETSON_PTXAS_SSH"))
                    .map(|v| !v.trim().is_empty())
                    .unwrap_or(false)
                    || env::var("PTXAS")
                        .map(|v| !v.trim().is_empty())
                        .unwrap_or(false);
                if explicit_live {
                    panic!("Live rustc+ptxas SASS build failed: {live_err}");
                }
                match load_prebuilt_cache(&prebuilt_dir) {
                    Ok(cached) if KERNEL_ORDER.iter().all(|(_, k)| cached.contains_key(*k)) => cached,
                    Ok(_) => panic!(
                        "Stale prebuilt SASS cache in {} and live build failed: {live_err}",
                        prebuilt_dir.display()
                    ),
                    Err(cache_err) => panic!(
                        "Failed to build bare SASS via live rustc+ptxas ({live_err}) \
                         and no prebuilt cache found in {} ({cache_err}). \
                         Hint: set PTXAS=/path/to/ptxas or UNCUDA_PTXAS_SSH=user@jetson-host",
                        prebuilt_dir.display()
                    ),
                }
            }
        }
    } else {
        load_prebuilt_cache(&prebuilt_dir).expect("failed to load forced prebuilt SASS cache")
    };

    emit_rust_manifest(&out_dir, &extracted);
}

fn try_compile_and_assemble(
    kernels_dir: &Path,
    abi_dir: &Path,
    out_dir: &Path,
    sm_arch: &str,
) -> Result<BTreeMap<String, ExtractedKernel>, String> {
    let ptx_text = compile_rust_kernels_to_ptx(kernels_dir, abi_dir, out_dir, sm_arch)?;
    let (cubin_bytes, ptxas_stderr) = assemble_ptx_to_cubin(&ptx_text, out_dir, sm_arch)?;
    let vstats = parse_ptxas_verbose(&ptxas_stderr);
    extract_cubin_kernels(&cubin_bytes, Some(&vstats))
}

fn compile_rust_kernels_to_ptx(
    kernels_dir: &Path,
    abi_dir: &Path,
    out_dir: &Path,
    sm_arch: &str,
) -> Result<String, String> {
    let abi_rlib = out_dir.join("librfdetr_abi.rlib");
    let ptx_path = out_dir.join(format!("rfdetr_kernels_{sm_arch}.ptx"));
    let sm_num: u32 = sm_arch
        .strip_prefix("sm_")
        .and_then(|s| s.parse().ok())
        .unwrap_or(53);

    // Select PTX ISA version compatible with both `rustc +nightly` LLVM and target `ptxas`:
    // - `sm_53..sm_75` (Maxwell/Pascal/Volta/Turing, compatible with CUDA 10.2..12.x `ptxas`): `.version 6.5`
    // - `sm_80+` (Ampere/Hopper CUDA 11.8+/12.x `ptxas`): `+ptx78`
    let candidate_ptx_feats: &[&str] = if sm_num >= 80 {
        &["+ptx78", "+ptx70"]
    } else {
        &["+ptx65", "+ptx70", "+ptx78"]
    };

    let mut chosen_ptx_feat: Option<&str> = None;
    let mut last_abi_err = String::new();
    for &feat in candidate_ptx_feats {
        let status_abi = Command::new("rustup")
            .args([
                "run",
                "nightly",
                "rustc",
                "--edition=2024",
                "--crate-name=rfdetr_abi",
                "--crate-type=rlib",
                "--target=nvptx64-nvidia-cuda",
                "-O",
                "-C",
                &format!("target-cpu={sm_arch}"),
                "-C",
                &format!("target-feature={feat}"),
                "-o",
            ])
            .arg(&abi_rlib)
            .arg(abi_dir.join("src/lib.rs"))
            .output()
            .map_err(|e| format!("failed to invoke rustup nightly rustc for rfdetr-abi: {e}"))?;

        if status_abi.status.success() {
            chosen_ptx_feat = Some(feat);
            break;
        } else {
            last_abi_err = String::from_utf8_lossy(&status_abi.stderr).into_owned();
        }
    }
    let ptx_feat = chosen_ptx_feat
        .ok_or_else(|| format!("rustc nvptx64 failed on rfdetr-abi: {last_abi_err}"))?;

    // Step 2: Compile `#![no_std]` `rfdetr-kernels` to pure PTX assembly
    let extern_arg = format!("rfdetr_abi={}", abi_rlib.display());
    let status_kern = Command::new("rustup")
        .args([
            "run",
            "nightly",
            "rustc",
            "--edition=2024",
            "--crate-name=rfdetr_kernels",
            "--crate-type=rlib",
            "--target=nvptx64-nvidia-cuda",
            "-O",
            "-C",
            "lto=fat",
            "-C",
            "codegen-units=1",
            "-C",
            "panic=abort",
            "-C",
            &format!("target-cpu={sm_arch}"),
            "-C",
            &format!("target-feature={ptx_feat}"),
            "--emit=asm",
            "--extern",
            &extern_arg,
            "-o",
        ])
        .arg(&ptx_path)
        .arg(kernels_dir.join("src/lib.rs"))
        .output()
        .map_err(|e| format!("failed to invoke rustup nightly rustc for rfdetr-kernels: {e}"))?;

    if !status_kern.status.success() {
        return Err(format!(
            "rustc nvptx64 failed on rfdetr-kernels: {}",
            String::from_utf8_lossy(&status_kern.stderr)
        ));
    }

    let mut ptx = fs::read_to_string(&ptx_path).map_err(|e| format!("failed reading emitted PTX: {e}"))?;
    if sm_num <= 75 && ptx_feat != "+ptx65" {
        ptx = ptx
            .replacen(".version 7.0", ".version 6.5", 1)
            .replacen(".version 7.8", ".version 6.5", 1);
    }
    Ok(ptx)
}

fn assemble_ptx_to_cubin(
    ptx_text: &str,
    out_dir: &Path,
    sm_arch: &str,
) -> Result<(Vec<u8>, String), String> {
    // Option 1: Local `PTXAS` or `ptxas` in PATH
    let ptxas_bin = env::var("PTXAS").unwrap_or_else(|_| "ptxas".to_string());
    let local_cubin = out_dir.join(format!("rfdetr_kernels_{sm_arch}.cubin"));
    let local_ptx = out_dir.join(format!("rfdetr_kernels_{sm_arch}_in.ptx"));
    fs::write(&local_ptx, ptx_text).map_err(|e| format!("write temp PTX failed: {e}"))?;

    if let Ok(output) = Command::new(&ptxas_bin)
        .args(["-arch", sm_arch, "-O3", "-v"])
        .arg(&local_ptx)
        .arg("-o")
        .arg(&local_cubin)
        .output()
        && output.status.success()
    {
        let cubin = fs::read(&local_cubin).map_err(|e| format!("read local cubin: {e}"))?;
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        return Ok((cubin, stderr));
    }

    // Option 2: Remote target `ptxas` over SSH (`UNCUDA_PTXAS_SSH=user@jetson-host`)
    if let Ok(ssh_host) = env::var("UNCUDA_PTXAS_SSH").or_else(|_| env::var("JETSON_PTXAS_SSH"))
        && !ssh_host.trim().is_empty()
    {
        let remote_cmd = format!(
            "TMP_CUBIN=/tmp/rfdetr_cubin_$$.elf; \
             /usr/local/cuda/bin/ptxas -arch={sm_arch} -O3 -v - -o \"$TMP_CUBIN\" && \
             cat \"$TMP_CUBIN\"; \
             STATUS=$?; rm -f \"$TMP_CUBIN\"; exit $STATUS"
        );
        let mut child = Command::new("ssh")
            .args(["-o", "ConnectTimeout=8", ssh_host.trim(), &remote_cmd])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed spawning ssh to {ssh_host}: {e}"))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(ptx_text.as_bytes())
                .map_err(|e| format!("failed piping PTX to remote ptxas: {e}"))?;
        }

        let out = child
            .wait_with_output()
            .map_err(|e| format!("failed waiting on remote ptxas: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "remote ptxas on {ssh_host} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        return Ok((out.stdout, stderr));
    }

    Err("neither local `ptxas` nor `UNCUDA_PTXAS_SSH` available".into())
}

fn write_prebuilt_cache(
    dir: &Path,
    kernels: &BTreeMap<String, ExtractedKernel>,
) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut manifest_lines = Vec::new();
    manifest_lines.push("# Auto-generated stripped bare SASS manifest (version 1)".to_string());
    for (_, fn_name) in KERNEL_ORDER {
        let k = kernels
            .get(*fn_name)
            .ok_or_else(|| format!("missing expected kernel `{fn_name}` in cubin"))?;
        fs::write(dir.join(format!("{fn_name}.sass")), &k.sass).map_err(|e| e.to_string())?;
        fs::write(dir.join(format!("{fn_name}.const2")), &k.const2).map_err(|e| e.to_string())?;
        manifest_lines.push(format!(
            "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
            k.name,
            k.sm_arch,
            k.reg_count,
            k.shared_mem_bytes,
            k.barrier_count,
            k.cbank0_bytes,
            k.param_cbank_offset,
            k.param_cbank_size,
            k.stack_frame_bytes,
            k.sass_sha256
        ));
    }
    fs::write(dir.join("manifest.tsv"), manifest_lines.join("\n") + "\n")
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn load_prebuilt_cache(dir: &Path) -> Result<BTreeMap<String, ExtractedKernel>, String> {
    let text = fs::read_to_string(dir.join("manifest.tsv"))
        .map_err(|e| format!("read {}: {e}", dir.join("manifest.tsv").display()))?;
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() != 10 {
            return Err(format!("malformed manifest.tsv line: {line}"));
        }
        let name = parts[0].to_string();
        let sass = fs::read(dir.join(format!("{name}.sass"))).map_err(|e| e.to_string())?;
        let const2 = fs::read(dir.join(format!("{name}.const2"))).unwrap_or_default();
        let actual_sha = cubin_elf::sha256_hex(&sass);
        if actual_sha != parts[9] {
            return Err(format!(
                "SHA-256 mismatch on prebuilt {name}.sass: expected {}, got {actual_sha}",
                parts[9]
            ));
        }
        map.insert(
            name.clone(),
            ExtractedKernel {
                name,
                sm_arch: parts[1].parse().map_err(|_| "bad sm_arch")?,
                sass,
                const2,
                reg_count: parts[2].parse().map_err(|_| "bad reg_count")?,
                shared_mem_bytes: parts[3].parse().map_err(|_| "bad smem")?,
                barrier_count: parts[4].parse().map_err(|_| "bad bar")?,
                cbank0_bytes: parts[5].parse().map_err(|_| "bad cbank0")?,
                param_cbank_offset: parts[6].parse().map_err(|_| "bad param_off")?,
                param_cbank_size: parts[7].parse().map_err(|_| "bad param_sz")?,
                stack_frame_bytes: parts[8].parse().map_err(|_| "bad stack")?,
                sass_sha256: actual_sha,
            },
        );
    }
    Ok(map)
}

fn emit_rust_manifest(out_dir: &Path, kernels: &BTreeMap<String, ExtractedKernel>) {
    let mut code = String::new();
    code.push_str("// @generated by crates/rfdetr-sass-pack/build.rs — DO NOT EDIT.\n\n");
    code.push_str(&format!("pub const KERNEL_COUNT: usize = {};\n\n", KERNEL_ORDER.len()));
    code.push_str("pub static ALL_KERNELS: [BareKernelSpec; KERNEL_COUNT] = [\n");

    for (variant, fn_name) in KERNEL_ORDER {
        let k = kernels
            .get(*fn_name)
            .unwrap_or_else(|| panic!("missing kernel `{fn_name}`"));
        let sass_file = out_dir.join(format!("{fn_name}.sass"));
        let const2_file = out_dir.join(format!("{fn_name}.const2"));
        fs::write(&sass_file, &k.sass).expect("write out .sass");
        fs::write(&const2_file, &k.const2).expect("write out .const2");

        code.push_str(&format!(
            "    BareKernelSpec {{\n\
             \x20       id: KernelId::{variant},\n\
             \x20       name: \"{name}\",\n\
             \x20       sm_arch: {sm},\n\
             \x20       sass: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.sass\")),\n\
             \x20       const2: include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.const2\")),\n\
             \x20       reg_count: {reg},\n\
             \x20       shared_mem_bytes: {smem},\n\
             \x20       barrier_count: {bar},\n\
             \x20       cbank0_bytes: {cb0},\n\
             \x20       param_cbank_offset: {poff},\n\
             \x20       param_cbank_size: {psz},\n\
             \x20       stack_frame_bytes: {stk},\n\
             \x20       sass_sha256: \"{sha}\",\n\
             \x20   }},\n",
            name = k.name,
            sm = k.sm_arch,
            reg = k.reg_count,
            smem = k.shared_mem_bytes,
            bar = k.barrier_count,
            cb0 = k.cbank0_bytes,
            poff = k.param_cbank_offset,
            psz = k.param_cbank_size,
            stk = k.stack_frame_bytes,
            sha = k.sass_sha256,
        ));
    }

    code.push_str("];\n");
    fs::write(out_dir.join("generated_manifest.rs"), code).expect("write generated_manifest.rs");
}
