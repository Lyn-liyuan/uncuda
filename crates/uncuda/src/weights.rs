//! Streaming Single-Slab `.rfdw` v2 Weights Loader & `HFMA2` `FP16` Tile Packer.
//!
//! Streams tensors directly from disk through a tiny (`~2 MiB`) reusable host scratch buffer
//! into **one compact GPU L2-cacheable `nvmap` slab**:
//! - Fuses `enc.{i}.{q,k,v}` on the fly (eliminating duplicate `20.25 MiB` QKV buffers);
//! - Packs eligible 2D Linear & `3x3` Conv weights into `[ceil(N/64), ceil(K/16), 16, 64]`
//!   IEEE-754 `binary16` tiles (`2048` B/tile) for 100%-coalesced `LDG.128 -> STS.128 -> HFMA2`;
//! - Preserves LayerNorm parameters, biases, positional/query embeddings, and final class/box
//!   output heads in native IEEE-754 `FP32`.

use rfdetr_abi::{FLAT_WEIGHTS_MAGIC, FLAT_WEIGHTS_VERSION, FlatTensorEntry, FlatWeightsHeader};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use tegra_nvgpu_hal::{CpuCachePolicy, MappedGpuBuffer, TegraGpuContext};

#[inline]
const fn align256(v: usize) -> usize {
    (v + 255) & !255
}

/// Pure-Rust IEEE-754 round-to-nearest-even `f32 -> binary16` converter.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let odd_bit = (full_mant >> shift) & 1;
        let rounded = (full_mant + half_bit - 1 + odd_bit) >> shift;
        return sign | (rounded as u16);
    }
    let odd_bit = (mant >> 13) & 1;
    let rounded = mant + 0x0fff + odd_bit;
    if rounded >= 0x0080_0000 {
        let next_exp = new_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
pub const fn packed_f16_tile_bytes(n: usize, k: usize) -> usize {
    n.div_ceil(64) * k.div_ceil(16) * 2048
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f32x4_to_f16x4_neon(src4: *const u8) -> [u16; 4] {
    use core::arch::aarch64::{vcvt_f16_f32, vld1q_f32, vreinterpret_u16_f16, vst1_u16};
    let mut out = [0u16; 4];
    unsafe {
        let v = vld1q_f32(src4 as *const f32);
        let h = vcvt_f16_f32(v);
        vst1_u16(out.as_mut_ptr(), vreinterpret_u16_f16(h));
    }
    out
}

#[cfg(all(target_arch = "x86_64", target_feature = "f16c", target_feature = "avx"))]
#[inline]
unsafe fn f32x8_to_f16x8_f16c(src8: *const u8) -> [u16; 8] {
    use core::arch::x86_64::{_MM_FROUND_TO_NEAREST_INT, _mm_storeu_si128, _mm256_cvtps_ph, _mm256_loadu_ps};
    let mut out = [0u16; 8];
    unsafe {
        let v = _mm256_loadu_ps(src8 as *const f32);
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        _mm_storeu_si128(out.as_mut_ptr() as *mut _, h);
    }
    out
}

/// Pack a row-major FP32 matrix `B [n, k]` directly into a destination slice of size
/// `packed_f16_tile_bytes(n, k)` (`[n_tiles, k_tiles, 16, 64]` little-endian `f16`).
pub fn pack_weight_f16_tiles_into(src_bytes: &[u8], n: usize, k: usize, dst: &mut [u8]) {
    let n_tiles = n.div_ceil(64);
    let k_tiles = k.div_ceil(16);
    debug_assert_eq!(dst.len(), n_tiles * k_tiles * 2048);
    let mut tile = [0u16; 1024];
    let mut out_off = 0usize;
    for nt in 0..n_tiles {
        for kt in 0..k_tiles {
            tile.fill(0);
            let gn_end = (nt * 64 + 64).min(n);
            let gk_base = kt * 16;
            let bk_max = 16.min(k.saturating_sub(gk_base));
            #[cfg(target_arch = "aarch64")]
            if bk_max == 16 {
                for gn in (nt * 64)..gn_end {
                    let bc = gn - nt * 64;
                    let row_off = (gn * k + gk_base) * 4;
                    unsafe {
                        let p = src_bytes.as_ptr().add(row_off);
                        let h0 = f32x4_to_f16x4_neon(p);
                        let h1 = f32x4_to_f16x4_neon(p.add(16));
                        let h2 = f32x4_to_f16x4_neon(p.add(32));
                        let h3 = f32x4_to_f16x4_neon(p.add(48));
                        tile[bc] = h0[0];
                        tile[64 + bc] = h0[1];
                        tile[128 + bc] = h0[2];
                        tile[192 + bc] = h0[3];
                        tile[256 + bc] = h1[0];
                        tile[320 + bc] = h1[1];
                        tile[384 + bc] = h1[2];
                        tile[448 + bc] = h1[3];
                        tile[512 + bc] = h2[0];
                        tile[576 + bc] = h2[1];
                        tile[640 + bc] = h2[2];
                        tile[704 + bc] = h2[3];
                        tile[768 + bc] = h3[0];
                        tile[832 + bc] = h3[1];
                        tile[896 + bc] = h3[2];
                        tile[960 + bc] = h3[3];
                    }
                }
                let tile_bytes =
                    unsafe { core::slice::from_raw_parts(tile.as_ptr() as *const u8, 2048) };
                dst[out_off..out_off + 2048].copy_from_slice(tile_bytes);
                out_off += 2048;
                continue;
            }

            #[cfg(all(target_arch = "x86_64", target_feature = "f16c", target_feature = "avx"))]
            if bk_max == 16 {
                for gn in (nt * 64)..gn_end {
                    let bc = gn - nt * 64;
                    let row_off = (gn * k + gk_base) * 4;
                    unsafe {
                        let p = src_bytes.as_ptr().add(row_off);
                        let h0 = f32x8_to_f16x8_f16c(p);
                        let h1 = f32x8_to_f16x8_f16c(p.add(32));
                        tile[bc] = h0[0];
                        tile[64 + bc] = h0[1];
                        tile[128 + bc] = h0[2];
                        tile[192 + bc] = h0[3];
                        tile[256 + bc] = h0[4];
                        tile[320 + bc] = h0[5];
                        tile[384 + bc] = h0[6];
                        tile[448 + bc] = h0[7];
                        tile[512 + bc] = h1[0];
                        tile[576 + bc] = h1[1];
                        tile[640 + bc] = h1[2];
                        tile[704 + bc] = h1[3];
                        tile[768 + bc] = h1[4];
                        tile[832 + bc] = h1[5];
                        tile[896 + bc] = h1[6];
                        tile[960 + bc] = h1[7];
                    }
                }
                let tile_bytes =
                    unsafe { core::slice::from_raw_parts(tile.as_ptr() as *const u8, 2048) };
                dst[out_off..out_off + 2048].copy_from_slice(tile_bytes);
                out_off += 2048;
                continue;
            }

            for gn in (nt * 64)..gn_end {
                let bc = gn - nt * 64;
                let row_off = (gn * k + gk_base) * 4;
                for bk in 0..bk_max {
                    let off = row_off + bk * 4;
                    let f = f32::from_le_bytes([
                        src_bytes[off],
                        src_bytes[off + 1],
                        src_bytes[off + 2],
                        src_bytes[off + 3],
                    ]);
                    tile[bk * 64 + bc] = f32_to_f16_bits(f);
                }
            }
            let tile_bytes =
                unsafe { core::slice::from_raw_parts(tile.as_ptr() as *const u8, 2048) };
            dst[out_off..out_off + 2048].copy_from_slice(tile_bytes);
            out_off += 2048;
        }
    }
}

pub fn pack_weight_f16_tiles(src_bytes: &[u8], n: usize, k: usize, dst: &mut Vec<u8>) {
    let needed = packed_f16_tile_bytes(n, k);
    let start = dst.len();
    dst.resize(start + needed, 0);
    pack_weight_f16_tiles_into(src_bytes, n, k, &mut dst[start..start + needed]);
}

#[derive(Clone, Copy, Debug)]
pub struct TensorGpuSlice {
    pub gpu_va: u64,
    pub byte_len: u64,
    pub ndim: u32,
    pub dims: [u32; 4],
    pub reserved: [u32; 2],
    pub packed_f16: bool,
}

pub struct LoadedFlatWeights {
    pub header: FlatWeightsHeader,
    pub gpu_slab: MappedGpuBuffer,
    pub packed_bytes: usize,
    tensors: BTreeMap<String, TensorGpuSlice>,
}

enum SlabPlanOp {
    FusedQkvWeight {
        q: FlatTensorEntry,
        k: FlatTensorEntry,
        v: FlatTensorEntry,
        n: usize,
        k_dim: usize,
        pack_f16: bool,
    },
    FusedQkvBias {
        q: FlatTensorEntry,
        k: FlatTensorEntry,
        v: FlatTensorEntry,
    },
    Single {
        entry: FlatTensorEntry,
        pack_2d: Option<(usize, usize)>,
    },
}

struct PlannedTensor {
    name: String,
    dst_offset: usize,
    dst_byte_len: usize,
    ndim: u32,
    dims: [u32; 4],
    reserved: [u32; 2],
    packed_f16: bool,
    op: SlabPlanOp,
}

impl LoadedFlatWeights {
    pub fn load_into_gpu(ctx: &mut TegraGpuContext, path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("failed opening weights {}: {e}", path.display()))?;

        let mut hdr_bytes = [0u8; 64];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("failed reading .rfdw header: {e}"))?;
        let header: FlatWeightsHeader =
            unsafe { core::ptr::read_unaligned(hdr_bytes.as_ptr() as *const FlatWeightsHeader) };

        if header.magic != FLAT_WEIGHTS_MAGIC {
            return Err(format!(
                "invalid .rfdw magic 0x{:08x} (expected 0x{:08x})",
                header.magic, FLAT_WEIGHTS_MAGIC
            ));
        }
        if header.version != FLAT_WEIGHTS_VERSION {
            return Err(format!(
                "unsupported .rfdw version {} (expected {})",
                header.version, FLAT_WEIGHTS_VERSION
            ));
        }
        if header.payload_bytes == 0 {
            return Err(".rfdw payload_bytes is zero".into());
        }

        let dir_bytes_len = (header.tensor_count as usize) * core::mem::size_of::<FlatTensorEntry>();
        let mut dir_bytes = vec![0u8; dir_bytes_len];
        file.read_exact(&mut dir_bytes)
            .map_err(|e| format!("failed reading .rfdw tensor directory: {e}"))?;
        let payload_file_base = align256(64 + dir_bytes_len) as u64;

        let mut raw_entries: Vec<(String, FlatTensorEntry)> =
            Vec::with_capacity(header.tensor_count as usize);
        let mut by_name: BTreeMap<String, FlatTensorEntry> = BTreeMap::new();
        for i in 0..(header.tensor_count as usize) {
            let off = i * 128;
            let entry: FlatTensorEntry = unsafe {
                core::ptr::read_unaligned(dir_bytes[off..].as_ptr() as *const FlatTensorEntry)
            };
            let end = entry
                .name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(entry.name.len());
            let name = core::str::from_utf8(&entry.name[..end])
                .map_err(|_| format!("non-ASCII tensor name at index {i}"))?
                .to_string();
            by_name.insert(name.clone(), entry);
            raw_entries.push((name, entry));
        }

        let mut consumed: BTreeSet<String> = BTreeSet::new();
        let mut plans: Vec<PlannedTensor> = Vec::with_capacity(raw_entries.len());
        let mut slab_cursor = 0usize;
        let mut max_scratch_bytes = 65536usize;

        let enc_d = header.d_model as usize;
        for i in 0..(header.encoder_layers as usize) {
            let qw_k = format!("enc.{i}.q.weight");
            let kw_k = format!("enc.{i}.k.weight");
            let vw_k = format!("enc.{i}.v.weight");
            let qb_k = format!("enc.{i}.q.bias");
            let kb_k = format!("enc.{i}.k.bias");
            let vb_k = format!("enc.{i}.v.bias");

            if let (Some(&qw), Some(&kw), Some(&vw), Some(&qb), Some(&kb), Some(&vb)) = (
                by_name.get(&qw_k),
                by_name.get(&kw_k),
                by_name.get(&vw_k),
                by_name.get(&qb_k),
                by_name.get(&kb_k),
                by_name.get(&vb_k),
            ) {
                consumed.insert(qw_k);
                consumed.insert(kw_k);
                consumed.insert(vw_k);
                consumed.insert(qb_k);
                consumed.insert(kb_k);
                consumed.insert(vb_k);

                let n_qkv = 3 * enc_d;
                let k_qkv = enc_d;
                let raw_qkv_w = (qw.byte_len + kw.byte_len + vw.byte_len) as usize;
                max_scratch_bytes = max_scratch_bytes.max(raw_qkv_w);
                let can_pack = n_qkv >= 32 && (n_qkv % 32 == 0) && (k_qkv % 16 == 0);
                let w_dst_len = if can_pack {
                    packed_f16_tile_bytes(n_qkv, k_qkv)
                } else {
                    raw_qkv_w
                };
                plans.push(PlannedTensor {
                    name: format!("enc.{i}.qkv.weight"),
                    dst_offset: slab_cursor,
                    dst_byte_len: w_dst_len,
                    ndim: 2,
                    dims: [n_qkv as u32, k_qkv as u32, 0, 0],
                    reserved: [0, 0],
                    packed_f16: can_pack,
                    op: SlabPlanOp::FusedQkvWeight {
                        q: qw,
                        k: kw,
                        v: vw,
                        n: n_qkv,
                        k_dim: k_qkv,
                        pack_f16: can_pack,
                    },
                });
                slab_cursor = align256(slab_cursor + w_dst_len);

                let raw_qkv_b = (qb.byte_len + kb.byte_len + vb.byte_len) as usize;
                plans.push(PlannedTensor {
                    name: format!("enc.{i}.qkv.bias"),
                    dst_offset: slab_cursor,
                    dst_byte_len: raw_qkv_b,
                    ndim: 1,
                    dims: [n_qkv as u32, 0, 0, 0],
                    reserved: [0, 0],
                    packed_f16: false,
                    op: SlabPlanOp::FusedQkvBias {
                        q: qb,
                        k: kb,
                        v: vb,
                    },
                });
                slab_cursor = align256(slab_cursor + raw_qkv_b);
            }
        }

        for (name, entry) in raw_entries {
            if consumed.contains(&name) {
                continue;
            }
            let raw_len = entry.byte_len as usize;
            let pack_2d = if name.starts_with("proj.m.")
                && name.ends_with(".weight")
                && entry.ndim == 4
                && entry.dims[2] == 3
                && entry.dims[3] == 3
            {
                let n = entry.dims[0] as usize;
                let k = (entry.dims[1] as usize) * 9;
                if n >= 32 && (n % 32 == 0) && (k % 16 == 0) {
                    Some((n, k))
                } else {
                    None
                }
            } else if name.ends_with(".weight") && !name.ends_with(".dwconv.weight") && entry.ndim == 2 {
                let n = entry.dims[0] as usize;
                let k = entry.dims[1] as usize;
                if n >= 32 && (n % 32 == 0) && (k % 16 == 0) {
                    Some((n, k))
                } else {
                    None
                }
            } else {
                None
            };

            let dst_len = if let Some((n, k)) = pack_2d {
                max_scratch_bytes = max_scratch_bytes.max(raw_len);
                packed_f16_tile_bytes(n, k)
            } else {
                raw_len
            };

            plans.push(PlannedTensor {
                name,
                dst_offset: slab_cursor,
                dst_byte_len: dst_len,
                ndim: entry.ndim,
                dims: entry.dims,
                reserved: entry.reserved,
                packed_f16: pack_2d.is_some(),
                op: SlabPlanOp::Single { entry, pack_2d },
            });
            slab_cursor = align256(slab_cursor + dst_len);
        }

        let alloc_bytes = slab_cursor.max(65536);
        let mut gpu_slab = ctx
            .alloc_data_buffer(alloc_bytes, CpuCachePolicy::WriteCombine, true)
            .map_err(|e| {
                format!(
                    "nvmap alloc for packed weights ({} MiB) failed: {e}",
                    alloc_bytes / (1024 * 1024)
                )
            })?;

        let mut scratch = vec![0u8; max_scratch_bytes];
        let base_va = gpu_slab.gpu_va;
        let mut tensors = BTreeMap::new();

        {
            let slab_dst = gpu_slab.buf.as_mut_slice();
            let mut read_at = |entry: &FlatTensorEntry, out: &mut [u8]| -> Result<(), String> {
                let len = entry.byte_len as usize;
                file.seek(SeekFrom::Start(payload_file_base + entry.payload_offset))
                    .map_err(|e| format!("seek error in .rfdw: {e}"))?;
                file.read_exact(&mut out[..len])
                    .map_err(|e| format!("read error in .rfdw: {e}"))
            };

            for p in &plans {
                let dst_slice = &mut slab_dst[p.dst_offset..p.dst_offset + p.dst_byte_len];
                match p.op {
                    SlabPlanOp::FusedQkvWeight {
                        ref q,
                        ref k,
                        ref v,
                        n,
                        k_dim,
                        pack_f16,
                    } => {
                        let ql = q.byte_len as usize;
                        let kl = k.byte_len as usize;
                        let vl = v.byte_len as usize;
                        if pack_f16 {
                            read_at(q, &mut scratch[0..ql])?;
                            read_at(k, &mut scratch[ql..ql + kl])?;
                            read_at(v, &mut scratch[ql + kl..ql + kl + vl])?;
                            pack_weight_f16_tiles_into(
                                &scratch[..ql + kl + vl],
                                n,
                                k_dim,
                                dst_slice,
                            );
                        } else {
                            read_at(q, &mut dst_slice[0..ql])?;
                            read_at(k, &mut dst_slice[ql..ql + kl])?;
                            read_at(v, &mut dst_slice[ql + kl..ql + kl + vl])?;
                        }
                    }
                    SlabPlanOp::FusedQkvBias {
                        ref q,
                        ref k,
                        ref v,
                    } => {
                        let ql = q.byte_len as usize;
                        let kl = k.byte_len as usize;
                        let vl = v.byte_len as usize;
                        read_at(q, &mut dst_slice[0..ql])?;
                        read_at(k, &mut dst_slice[ql..ql + kl])?;
                        read_at(v, &mut dst_slice[ql + kl..ql + kl + vl])?;
                    }
                    SlabPlanOp::Single { ref entry, pack_2d } => {
                        let rl = entry.byte_len as usize;
                        if let Some((n, k_dim)) = pack_2d {
                            read_at(entry, &mut scratch[..rl])?;
                            pack_weight_f16_tiles_into(&scratch[..rl], n, k_dim, dst_slice);
                        } else {
                            read_at(entry, dst_slice)?;
                        }
                    }
                }

                tensors.insert(
                    p.name.clone(),
                    TensorGpuSlice {
                        gpu_va: base_va + (p.dst_offset as u64),
                        byte_len: p.dst_byte_len as u64,
                        ndim: p.ndim,
                        dims: p.dims,
                        reserved: p.reserved,
                        packed_f16: p.packed_f16,
                    },
                );
            }
        }
        drop(scratch);
        gpu_slab.buf.flush_cpu_writes();

        Ok(Self {
            header,
            gpu_slab,
            packed_bytes: slab_cursor,
            tensors,
        })
    }

    pub fn va(&self, name: &str) -> Result<u64, String> {
        self.tensors
            .get(name)
            .map(|t| t.gpu_va)
            .ok_or_else(|| format!("missing required weight tensor `{name}` in .rfdw"))
    }

    pub fn slice(&self, name: &str) -> Result<TensorGpuSlice, String> {
        self.tensors
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing required weight tensor `{name}` in .rfdw"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}
