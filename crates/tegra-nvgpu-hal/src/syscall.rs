//! Zero-`libc` Raw Linux Syscall Layer for `aarch64-unknown-linux-musl`.
//!
//! Invokes the ARM64 Linux kernel directly via `svc #0` inline assembly so that
//! `tegra-nvgpu-hal` has **zero dependency on `libc`** or any C wrapper library.
//! On non-Linux development hosts (e.g. macOS during `cargo test`), stubs return
//! `ENOSYS` so all pure-Rust QMD, Pushbuffer, and SMMU layout unit tests run natively.

use core::fmt;

pub const AT_FDCWD: i32 = -100;
pub const O_RDWR: u32 = 0o2;
pub const O_CLOEXEC: u32 = 0o2000000;
pub const O_NONBLOCK: u32 = 0o4000;

pub const PROT_READ: u32 = 0x1;
pub const PROT_WRITE: u32 = 0x2;
pub const MAP_SHARED: u32 = 0x01;

pub const POLLIN: i16 = 0x0001;
pub const EINTR: i32 = 4;
pub const EAGAIN: i32 = 11;
pub const ENOSYS: i32 = 38;

/// Construct a Linux `_IOC(dir, ty, nr, size)` command number (`asm-generic/ioctl.h`).
#[inline]
pub const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> u64 {
    (((dir & 0x3) << 30) | (((size as u32) & 0x3fff) << 16) | ((ty as u32) << 8) | (nr as u32))
        as u64
}

#[inline]
pub const fn io(ty: u8, nr: u8) -> u64 {
    ioc(0, ty, nr, 0)
}

#[inline]
pub const fn iow<T>(ty: u8, nr: u8) -> u64 {
    ioc(1, ty, nr, core::mem::size_of::<T>())
}

#[inline]
pub const fn ior<T>(ty: u8, nr: u8) -> u64 {
    ioc(2, ty, nr, core::mem::size_of::<T>())
}

#[inline]
pub const fn iowr<T>(ty: u8, nr: u8) -> u64 {
    ioc(3, ty, nr, core::mem::size_of::<T>())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SysError {
    pub errno: i32,
    pub context: &'static str,
}

impl SysError {
    pub const fn new(errno: i32, context: &'static str) -> Self {
        Self { errno, context }
    }
}

impl fmt::Display for SysError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed with Linux errno -{}", self.context, self.errno)
    }
}

#[repr(C)]
pub struct PollFd {
    pub fd: i32,
    pub events: i16,
    pub revents: i16,
}

#[repr(C)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod imp {
    use super::*;
    use core::arch::asm;

    const SYS_IOCTL: usize = 29;
    const SYS_OPENAT: usize = 56;
    const SYS_CLOSE: usize = 57;
    const SYS_PPOLL: usize = 73;
    const SYS_CLOCK_GETTIME: usize = 113;
    const SYS_MUNMAP: usize = 215;
    const SYS_MMAP: usize = 222;
    const CLOCK_MONOTONIC: usize = 1;

    #[inline(always)]
    fn decode_ret(ret: isize, ctx: &'static str) -> Result<usize, SysError> {
        if (-4095..0).contains(&ret) {
            Err(SysError::new((-ret) as i32, ctx))
        } else {
            Ok(ret as usize)
        }
    }

    pub fn sys_open(c_path: &[u8], flags: u32) -> Result<i32, SysError> {
        debug_assert!(c_path.last() == Some(&0), "path must be NUL-terminated");
        let ret: isize;
        unsafe {
            asm!(
                "svc #0",
                in("x8") SYS_OPENAT,
                inlateout("x0") AT_FDCWD as isize => ret,
                in("x1") c_path.as_ptr() as usize,
                in("x2") flags as usize,
                in("x3") 0usize,
                lateout("x4") _,
                lateout("x5") _,
                options(nostack)
            );
        }
        decode_ret(ret, "openat").map(|v| v as i32)
    }

    pub fn sys_close(fd: i32) -> Result<(), SysError> {
        if fd < 0 {
            return Ok(());
        }
        let ret: isize;
        unsafe {
            asm!(
                "svc #0",
                in("x8") SYS_CLOSE,
                inlateout("x0") fd as isize => ret,
                options(nostack)
            );
        }
        decode_ret(ret, "close").map(|_| ())
    }

    pub unsafe fn sys_ioctl(fd: i32, req: u64, arg_ptr: usize, ctx: &'static str) -> Result<usize, SysError> {
        loop {
            let ret: isize;
            unsafe {
                asm!(
                    "svc #0",
                    in("x8") SYS_IOCTL,
                    inlateout("x0") fd as isize => ret,
                    in("x1") req as usize,
                    in("x2") arg_ptr,
                    options(nostack)
                );
            }
            match decode_ret(ret, ctx) {
                Err(e) if e.errno == EINTR => continue,
                other => return other,
            }
        }
    }

    pub unsafe fn sys_mmap(
        len: usize,
        prot: u32,
        flags: u32,
        fd: i32,
        offset: u64,
    ) -> Result<*mut u8, SysError> {
        let ret: isize;
        unsafe {
            asm!(
                "svc #0",
                in("x8") SYS_MMAP,
                inlateout("x0") 0isize => ret,
                in("x1") len,
                in("x2") prot as usize,
                in("x3") flags as usize,
                in("x4") fd as isize,
                in("x5") offset as usize,
                options(nostack)
            );
        }
        decode_ret(ret, "mmap").map(|addr| addr as *mut u8)
    }

    pub unsafe fn sys_munmap(addr: *mut u8, len: usize) -> Result<(), SysError> {
        if addr.is_null() || len == 0 {
            return Ok(());
        }
        let ret: isize;
        unsafe {
            asm!(
                "svc #0",
                in("x8") SYS_MUNMAP,
                inlateout("x0") addr as isize => ret,
                in("x1") len,
                options(nostack)
            );
        }
        decode_ret(ret, "munmap").map(|_| ())
    }

    pub fn sys_poll_in(fd: i32, timeout_ms: u64) -> Result<(), SysError> {
        let mut pfd = PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        };
        let ts = Timespec {
            tv_sec: (timeout_ms / 1000) as i64,
            tv_nsec: ((timeout_ms % 1000) * 1_000_000) as i64,
        };
        loop {
            let ret: isize;
            unsafe {
                asm!(
                    "svc #0",
                    in("x8") SYS_PPOLL,
                    inlateout("x0") (&mut pfd as *mut PollFd) as isize => ret,
                    in("x1") 1usize,
                    in("x2") (&ts as *const Timespec) as usize,
                    in("x3") 0usize,
                    in("x4") 8usize,
                    options(nostack)
                );
            }
            match decode_ret(ret, "ppoll(sync_fence)") {
                Ok(0) => return Err(SysError::new(110, "ppoll(sync_fence) timed out")),
                Ok(_) => return Ok(()),
                Err(e) if e.errno == EINTR => continue,
                Err(e) => return Err(e),
            }
        }
    }

    pub fn monotonic_ns() -> u64 {
        let mut ts = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe {
            let _: isize;
            asm!(
                "svc #0",
                in("x8") SYS_CLOCK_GETTIME,
                inlateout("x0") CLOCK_MONOTONIC as isize => _,
                in("x1") (&mut ts as *mut Timespec) as usize,
                options(nostack)
            );
        }
        (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
    }

    /// ARM64 full system data synchronization barrier (`dsb sy`) before GPU kickoff.
    #[inline(always)]
    pub fn memory_barrier_sy() {
        unsafe {
            asm!("dsb sy", options(nostack, preserves_flags));
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
mod imp {
    use super::*;

    pub fn sys_open(_c_path: &[u8], _flags: u32) -> Result<i32, SysError> {
        Err(SysError::new(ENOSYS, "openat (requires aarch64-linux target)"))
    }

    pub fn sys_close(_fd: i32) -> Result<(), SysError> {
        Ok(())
    }

    pub unsafe fn sys_ioctl(_fd: i32, _req: u64, _arg_ptr: usize, ctx: &'static str) -> Result<usize, SysError> {
        Err(SysError::new(ENOSYS, ctx))
    }

    pub unsafe fn sys_mmap(
        _len: usize,
        _prot: u32,
        _flags: u32,
        _fd: i32,
        _offset: u64,
    ) -> Result<*mut u8, SysError> {
        Err(SysError::new(ENOSYS, "mmap (requires aarch64-linux target)"))
    }

    pub unsafe fn sys_munmap(_addr: *mut u8, _len: usize) -> Result<(), SysError> {
        Ok(())
    }

    pub fn sys_poll_in(_fd: i32, _timeout_ms: u64) -> Result<(), SysError> {
        Err(SysError::new(ENOSYS, "ppoll (requires aarch64-linux target)"))
    }

    pub fn monotonic_ns() -> u64 {
        0
    }

    #[inline(always)]
    pub fn memory_barrier_sy() {
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
}

pub use imp::*;
