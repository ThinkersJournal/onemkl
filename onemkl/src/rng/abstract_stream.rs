// SPDX-License-Identifier: MIT OR Apache-2.0
//! Abstract streams: VSL distributions driven by numbers the caller
//! supplies (`vsldNewAbstractStream`).

use core::cell::Cell;
use core::ffi::c_int;
use core::ptr;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use onemkl_sys::{self as sys, VSLStreamStatePtr};

use super::{Stream, check_vsl};
use crate::error::{Error, Result};
use crate::util::dim_to_mkl_int;

type Refill = Box<dyn FnMut(&mut [f64]) + Send>;

struct Source {
    refill: Refill,
    len: usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

// oneMKL gives the update call-back no user-data argument, so the source
// of the sampling call in progress on this thread is published here.
thread_local! {
    static ACTIVE: Cell<*mut Source> = const { Cell::new(ptr::null_mut()) };
}

/// The buffer oneMKL reads; it keeps the pointer for the life of the stream.
struct Buffer(*mut [f64]);

// SAFETY: the pointer is uniquely owned, like the `Box` it came from.
unsafe impl Send for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: from `Box::into_raw`, freed once, after the stream
        // (declared earlier in `AbstractStream`) has been deleted.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

/// A VSL stream whose underlying numbers come from a caller-supplied
/// closure, for feeding an external generator into oneMKL's
/// distributions.
///
/// The closure must fill the whole slice it is given with numbers
/// uniformly distributed on the `[a, b)` passed to [`Self::new`].
/// Values it leaves unwritten are stale ones from an earlier call.
///
/// ```no_run
/// use onemkl::rng::AbstractStream;
///
/// let mut x = 0.0_f64;
/// let mut s = AbstractStream::new(1024, 0.0, 1.0, move |out| {
///     for v in out {
///         x = (x + 0.618_033_988_749_895) % 1.0;
///         *v = x;
///     }
/// })
/// .unwrap();
/// let mut samples = [0.0; 100];
/// s.uniform(&mut samples, -1.0, 1.0).unwrap();
/// ```
pub struct AbstractStream {
    // Field order is drop order: stream, then buffer.
    stream: Stream,
    _buffer: Buffer,
    source: Source,
}

unsafe extern "C" fn update(
    _stream: VSLStreamStatePtr,
    _n: *mut c_int,
    dbuf: *mut f64,
    _nmin: *mut c_int,
    nmax: *mut c_int,
    idx: *mut c_int,
) -> c_int {
    let source = ACTIVE.get();
    if source.is_null() {
        return 0;
    }
    // SAFETY: `ACTIVE` points at the `Source` borrowed mutably by the
    // sampling call running on this thread; oneMKL passes valid scalars.
    let (source, start, want) = unsafe { (&mut *source, *idx, *nmax) };
    let len = source.len;
    let (Ok(start), Ok(want)) = (usize::try_from(start), usize::try_from(want)) else {
        return 0;
    };
    let (start, want) = (start % len, want.min(len));
    let first = want.min(len - start);
    let result = catch_unwind(AssertUnwindSafe(|| {
        // The buffer is cyclic: the request may wrap to its start.
        // SAFETY: both ranges lie inside the `len`-element buffer and
        // oneMKL does not read it while the call-back runs.
        (source.refill)(unsafe { core::slice::from_raw_parts_mut(dbuf.add(start), first) });
        if want > first {
            (source.refill)(unsafe { core::slice::from_raw_parts_mut(dbuf, want - first) });
        }
    }));
    match result {
        Ok(()) => want as c_int,
        Err(payload) => {
            source.panic = Some(payload);
            0
        }
    }
}

impl AbstractStream {
    /// Create an abstract stream with a buffer of `buffer_len` numbers,
    /// filled on demand by `refill` with values uniform on `[a, b)`.
    pub fn new(
        buffer_len: usize,
        a: f64,
        b: f64,
        refill: impl FnMut(&mut [f64]) + Send + 'static,
    ) -> Result<Self> {
        if buffer_len == 0 {
            return Err(Error::InvalidArgument("buffer_len must be >= 1"));
        }
        if a.partial_cmp(&b) != Some(core::cmp::Ordering::Less) {
            return Err(Error::InvalidArgument("require a < b"));
        }
        let n = dim_to_mkl_int(buffer_len)?;
        let buffer = Buffer(Box::into_raw(vec![0.0_f64; buffer_len].into_boxed_slice()));
        let mut handle: VSLStreamStatePtr = ptr::null_mut();
        // SAFETY: the buffer holds `n` values and outlives the stream.
        let status = unsafe {
            sys::vsldNewAbstractStream(&mut handle, n, buffer.0.cast(), a, b, Some(update))
        };
        check_vsl(status)?;
        Ok(Self {
            stream: Stream { handle },
            _buffer: buffer,
            source: Source {
                refill: Box::new(refill),
                len: buffer_len,
                panic: None,
            },
        })
    }

    fn sample(&mut self, call: impl FnOnce(&mut Stream) -> Result<()>) -> Result<()> {
        let previous = ACTIVE.replace(&mut self.source);
        let result = call(&mut self.stream);
        ACTIVE.set(previous);
        if let Some(payload) = self.source.panic.take() {
            resume_unwind(payload);
        }
        result
    }

    /// [`Stream::uniform`] from the supplied numbers.
    pub fn uniform(&mut self, out: &mut [f64], a: f64, b: f64) -> Result<()> {
        self.sample(|s| s.uniform(out, a, b))
    }

    /// [`Stream::gaussian`] from the supplied numbers.
    pub fn gaussian(&mut self, out: &mut [f64], mean: f64, sigma: f64) -> Result<()> {
        self.sample(|s| s.gaussian(out, mean, sigma))
    }

    /// [`Stream::exponential`] from the supplied numbers.
    pub fn exponential(&mut self, out: &mut [f64], displacement: f64, beta: f64) -> Result<()> {
        self.sample(|s| s.exponential(out, displacement, beta))
    }
}
