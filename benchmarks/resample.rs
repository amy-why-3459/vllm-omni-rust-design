//! Isolated PCM16/FIR timing probe for fixed 20 ms chunks.
//! The caller precomputes each output's first input index and FIR weights.
//! No streaming state is carried between chunks.
use std::slice;

/// # Safety
/// The caller supplies 2*n input bytes, m starts, m*width weights and
/// 2*m writable output bytes. Buffers must be live and non-overlapping.
#[no_mangle]
pub unsafe extern "C" fn process_pcm(
    raw: *const u8, n: usize, starts: *const i32, weights: *const f32,
    width: usize, output: *mut u8, m: usize,
) -> i32 {
    if n > 8192 || m > 8192 || width > 1024 || width == 0 || raw.is_null()
        || starts.is_null() || weights.is_null() || output.is_null() {
        return -1;
    }
    let x = slice::from_raw_parts(raw, n * 2);
    let starts = slice::from_raw_parts(starts, m);
    let weights = slice::from_raw_parts(weights, m * width);
    let dst = slice::from_raw_parts_mut(output, m * 2);
    for (j, &start) in starts.iter().enumerate() {
        let mut y = 0.0_f32;
        let coeffs = &weights[j * width..(j + 1) * width];
        for (k, &c) in coeffs.iter().enumerate() {
            let i = (start as i64 + k as i64) as usize;
            if i < n {
                let sample = i16::from_le_bytes([x[2 * i], x[2 * i + 1]]);
                y += (sample as f32) * c;
            }
        }
        // Round to nearest with ties to even, matching NumPy rint.
        let base = y.floor() as i32;
        let frac = y - base as f32;
        let inc = (frac > 0.5 || (frac == 0.5 && base & 1 == 1)) as i32;
        let value = (base + inc).clamp(-32768, 32767) as i16;
        dst[2 * j..2 * j + 2].copy_from_slice(&value.to_le_bytes());
    }
    0
}
