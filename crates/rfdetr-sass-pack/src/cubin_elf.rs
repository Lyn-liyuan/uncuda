//! Pure-Rust ELF64 NVIDIA Cubin parser, `.nv.info` attribute decoder, `ptxas -v`
//! parser, and SHA-256 fingerprinter.
//!
//! Strips all ELF headers, symbol tables, and debug sections, extracting only:
//! 1. Bare `.text.<kernel>` hardware SASS machine-code bytes;
//! 2. Optional `.nv.constant2.<kernel>` literal pool bytes (`c[0x2]`);
//! 3. Exact register count, barrier count, static shared memory bytes, and
//!    constant bank `c[0x0]` parameter offset & size.

use std::collections::BTreeMap;

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EM_CUDA: u16 = 190;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedKernel {
    pub name: String,
    pub sm_arch: u32,
    pub sass: Vec<u8>,
    pub const2: Vec<u8>,
    pub reg_count: u32,
    pub shared_mem_bytes: u32,
    pub barrier_count: u32,
    pub cbank0_bytes: u32,
    pub param_cbank_offset: u32,
    pub param_cbank_size: u32,
    pub stack_frame_bytes: u32,
    pub sass_sha256: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PtxasVerboseStats {
    pub reg_count: Option<u32>,
    pub smem_bytes: Option<u32>,
    pub cmem0_bytes: Option<u32>,
    pub cmem2_bytes: Option<u32>,
    pub stack_frame_bytes: Option<u32>,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let slice = buf
        .get(off..off + 2)
        .ok_or_else(|| format!("unexpected EOF reading u16 at 0x{off:x}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("unexpected EOF reading u32 at 0x{off:x}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, String> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("unexpected EOF reading u64 at 0x{off:x}"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_cstr(strtab: &[u8], off: usize) -> String {
    if off >= strtab.len() {
        return String::new();
    }
    let tail = &strtab[off..];
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    String::from_utf8_lossy(&tail[..end]).into_owned()
}

/// Parse `ptxas -v` stderr diagnostics per entry function.
pub fn parse_ptxas_verbose(stderr_text: &str) -> BTreeMap<String, PtxasVerboseStats> {
    let mut map = BTreeMap::new();
    let mut current_fn: Option<String> = None;

    for raw_line in stderr_text.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("ptxas info    : Compiling entry function '")
            && let Some(end_q) = rest.find('\'')
        {
            let fn_name = rest[..end_q].to_string();
            map.entry(fn_name.clone()).or_insert_with(PtxasVerboseStats::default);
            current_fn = Some(fn_name);
            continue;
        }
        if let Some(ref fn_name) = current_fn {
            if line.contains("bytes stack frame")
                && let Some(first_num) = line.split_whitespace().next()
                && let Ok(stack_b) = first_num.parse::<u32>()
                && let Some(entry) = map.get_mut(fn_name)
            {
                entry.stack_frame_bytes = Some(stack_b);
            } else if let Some(used_rest) = line.strip_prefix("ptxas info    : Used ")
                && let Some(entry) = map.get_mut(fn_name)
            {
                for part in used_rest.split(',') {
                    let tokens: Vec<&str> = part.split_whitespace().collect();
                    if tokens.len() >= 2
                        && let Ok(val) = tokens[0].parse::<u32>()
                    {
                        if tokens[1].starts_with("register") {
                            entry.reg_count = Some(val);
                        } else if tokens.len() >= 3 && tokens[1] == "bytes" {
                            match tokens[2] {
                                "smem" => entry.smem_bytes = Some(val),
                                "cmem[0]" => entry.cmem0_bytes = Some(val),
                                "cmem[2]" => entry.cmem2_bytes = Some(val),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    map
}

/// Extract all `.text.<kernel>` bare SASS blobs and hardware metadata from an ELF64 cubin.
pub fn extract_cubin_kernels(
    cubin: &[u8],
    verbose_stats: Option<&BTreeMap<String, PtxasVerboseStats>>,
) -> Result<BTreeMap<String, ExtractedKernel>, String> {
    if cubin.len() < 64 {
        return Err("cubin buffer smaller than 64-byte ELF64 header".into());
    }
    if cubin[0..4] != ELF_MAGIC {
        return Err("invalid ELF magic in cubin".into());
    }
    if cubin[4] != ELFCLASS64 || cubin[5] != ELFDATA2LSB {
        return Err("cubin is not 64-bit little-endian ELF".into());
    }
    let e_machine = read_u16_le(cubin, 18)?;
    if e_machine != EM_CUDA {
        return Err(format!("unexpected ELF e_machine={e_machine}, expected EM_CUDA (190)"));
    }

    let e_flags = read_u32_le(cubin, 48)?;
    let sm_arch = e_flags & 0xff;
    let e_shoff = read_u64_le(cubin, 40)? as usize;
    let e_shentsize = read_u16_le(cubin, 58)? as usize;
    let e_shnum = read_u16_le(cubin, 60)? as usize;
    let e_shstrndx = read_u16_le(cubin, 62)? as usize;

    if e_shnum == 0 || e_shstrndx >= e_shnum {
        return Err("invalid ELF section header table in cubin".into());
    }

    #[derive(Clone)]
    struct SecHdr {
        name: String,
        sh_flags: u64,
        sh_offset: usize,
        sh_size: usize,
        sh_info: u32,
    }

    let shstr_hdr_off = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = read_u64_le(cubin, shstr_hdr_off + 24)? as usize;
    let shstr_sz = read_u64_le(cubin, shstr_hdr_off + 32)? as usize;
    let shstrtab = cubin
        .get(shstr_off..shstr_off + shstr_sz)
        .ok_or_else(|| "out-of-bounds .shstrtab in cubin".to_string())?;

    let mut sections = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        let name_off = read_u32_le(cubin, off)? as usize;
        let sh_flags = read_u64_le(cubin, off + 8)?;
        let sh_offset = read_u64_le(cubin, off + 24)? as usize;
        let sh_size = read_u64_le(cubin, off + 32)? as usize;
        let sh_info = read_u32_le(cubin, off + 44)?;
        sections.push(SecHdr {
            name: read_cstr(shstrtab, name_off),
            sh_flags,
            sh_offset,
            sh_size,
            sh_info,
        });
    }

    let default_param_off: u32 = if sm_arch >= 70 { 0x160 } else { 0x140 };
    let mut kernels = BTreeMap::new();

    for sec in &sections {
        let Some(kname) = sec.name.strip_prefix(".text.") else {
            continue;
        };
        let sass_slice = cubin
            .get(sec.sh_offset..sec.sh_offset + sec.sh_size)
            .ok_or_else(|| format!("out-of-bounds .text.{kname} section"))?;

        // NVIDIA cubin ELF64 encodes register count in `sh_info[31:24]` and barrier count in `sh_flags[26:20]`.
        let elf_reg_count = (sec.sh_info >> 24) & 0xff;
        let barrier_count = ((sec.sh_flags >> 20) & 0x7f) as u32;

        let const2_name = format!(".nv.constant2.{kname}");
        let const2 = sections
            .iter()
            .find(|s| s.name == const2_name)
            .and_then(|s| cubin.get(s.sh_offset..s.sh_offset + s.sh_size))
            .map(|b| b.to_vec())
            .unwrap_or_default();

        let const0_name = format!(".nv.constant0.{kname}");
        let elf_cbank0_bytes = sections
            .iter()
            .find(|s| s.name == const0_name)
            .map(|s| s.sh_size as u32)
            .unwrap_or(default_param_off);

        let shared_name = format!(".nv.shared.{kname}");
        let elf_smem_bytes = sections
            .iter()
            .find(|s| s.name == shared_name)
            .map(|s| s.sh_size as u32)
            .unwrap_or(0);

        // Parse `.nv.info.<kname>` for EIATTR_PARAM_CBANK (0x0a) and EIATTR_CBANK_PARAM_SIZE (0x19)
        let info_name = format!(".nv.info.{kname}");
        let mut param_off = default_param_off;
        let mut param_sz = elf_cbank0_bytes.saturating_sub(default_param_off);
        if let Some(info_sec) = sections.iter().find(|s| s.name == info_name)
            && let Some(info_bytes) =
                cubin.get(info_sec.sh_offset..info_sec.sh_offset + info_sec.sh_size)
        {
            let mut p = 0usize;
            while p + 4 <= info_bytes.len() {
                let fmt = info_bytes[p];
                let attr = info_bytes[p + 1];
                let val_u16 = u16::from_le_bytes([info_bytes[p + 2], info_bytes[p + 3]]);
                p += 4;
                match fmt {
                    0x01 => {} // EIFMT_NVAL
                    0x02 => {} // EIFMT_BVAL
                    0x03 => {
                        // EIFMT_HVAL: EIATTR_CBANK_PARAM_SIZE == 0x19
                        if attr == 0x19 {
                            param_sz = val_u16 as u32;
                        }
                    }
                    0x04 => {
                        // EIFMT_SVAL: `val_u16` bytes follow
                        let payload_len = val_u16 as usize;
                        if attr == 0x0a && p + 8 <= info_bytes.len() && payload_len >= 8 {
                            // EIATTR_PARAM_CBANK: word0 = sec_idx, word1 = (size << 16) | offset
                            let packed = read_u32_le(info_bytes, p + 4)?;
                            param_off = packed & 0xffff;
                            let sz_hi = (packed >> 16) & 0xffff;
                            if sz_hi > 0 {
                                param_sz = sz_hi;
                            }
                        }
                        p += payload_len;
                    }
                    _ => break,
                }
            }
        }

        let vstat = verbose_stats.and_then(|m| m.get(kname)).copied().unwrap_or_default();
        let reg_count = vstat.reg_count.unwrap_or(elf_reg_count).max(elf_reg_count);
        let shared_mem_bytes = vstat.smem_bytes.unwrap_or(elf_smem_bytes);
        let cbank0_bytes = vstat.cmem0_bytes.unwrap_or(elf_cbank0_bytes);
        let stack_frame_bytes = vstat.stack_frame_bytes.unwrap_or(0);

        let sha = sha256_hex(sass_slice);

        kernels.insert(
            kname.to_string(),
            ExtractedKernel {
                name: kname.to_string(),
                sm_arch,
                sass: sass_slice.to_vec(),
                const2,
                reg_count,
                shared_mem_bytes,
                barrier_count,
                cbank0_bytes,
                param_cbank_offset: param_off,
                param_cbank_size: param_sz,
                stack_frame_bytes,
                sass_sha256: sha,
            },
        );
    }

    if kernels.is_empty() {
        return Err("no .text.<kernel> sections found in cubin".into());
    }
    Ok(kernels)
}

/// Compact pure-Rust FIPS 180-4 SHA-256 implementation (zero external dependencies).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([chunk[j], chunk[j + 1], chunk[j + 2], chunk[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}
