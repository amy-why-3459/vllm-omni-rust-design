use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Precompute G.711 u-law 256-entry decode LUT to i16 (ITU-T G.711 / audioop compatible).
const fn build_ulaw_lut() -> [i16; 256] {
    let mut lut = [0i16; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = (!i as u8) as i32;
        let sign = v & 0x80;
        let exponent = (v >> 4) & 0x07;
        let mantissa = v & 0x0f;
        let sample = ((mantissa << 3) + 0x84) << exponent;
        let decoded = if sign != 0 { -(sample - 0x84) } else { sample - 0x84 };
        lut[i] = decoded as i16;
        i += 1;
    }
    lut
}

static ULAW_LUT: [i16; 256] = build_ulaw_lut();

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let chunks = n / 4;
    let mut idx = 0;
    for _ in 0..chunks {
        s0 += a[idx] * b[idx];
        s1 += a[idx + 1] * b[idx + 1];
        s2 += a[idx + 2] * b[idx + 2];
        s3 += a[idx + 3] * b[idx + 3];
        idx += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while idx < n {
        sum += a[idx] * b[idx];
        idx += 1;
    }
    sum
}

#[inline(always)]
fn rint_clamp_i16(y: f32) -> i16 {
    y.round_ties_even().clamp(-32768.0, 32767.0) as i16
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn ceil_div(num: i64, den: i64) -> i64 {
    if num >= 0 {
        (num + den - 1) / den
    } else {
        num / den
    }
}

/// Fixed-plan branchless SIMD resampler (apples-to-apples with B2 NumPy einsum, using PyO3 + AVX2/AVX-512).
#[pyclass]
struct FixedPlanResampler {
    n: usize,
    m: usize,
    width: usize,
    offsets: Vec<usize>,
    weights: Vec<f32>, // flat m * width
    padded: Vec<f32>,  // n + 2 * width, zero padded on both ends
}

#[pymethods]
impl FixedPlanResampler {
    #[new]
    fn new(n: usize, starts: Vec<i32>, weights: Vec<f32>, width: usize, m: usize) -> PyResult<Self> {
        if width == 0 || starts.len() != m || weights.len() != m * width {
            return Err(PyValueError::new_err("invalid fixed plan dimensions"));
        }
        let mut offsets = Vec::with_capacity(m);
        for &s in &starts {
            let off = s as isize + width as isize;
            if off < 0 || (off as usize) + width > n + 2 * width {
                return Err(PyValueError::new_err("offset out of padded bounds"));
            }
            offsets.push(off as usize);
        }
        Ok(Self {
            n,
            m,
            width,
            offsets,
            weights,
            padded: vec![0.0f32; n + 2 * width],
        })
    }

    fn process<'py>(&mut self, py: Python<'py>, raw: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        if raw.len() != self.n * 2 {
            return Err(PyValueError::new_err("unexpected chunk byte length"));
        }
        let n = self.n;
        let m = self.m;
        let width = self.width;
        let offsets = &self.offsets;
        let weights = &self.weights;
        let padded = &mut self.padded;
        let mut out_bytes = vec![0u8; m * 2];

        py.allow_threads(|| {
            // Convert PCM16 LE -> f32 into padded[width..width+n]
            let dst = &mut padded[width..width + n];
            for (d, pair) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                *d = i16::from_le_bytes([pair[0], pair[1]]) as f32;
            }
            // Branchless dot product per output sample
            for (j, (&off, out_pair)) in offsets.iter().zip(out_bytes.chunks_exact_mut(2)).enumerate() {
                let win = &padded[off..off + width];
                let w = &weights[j * width..(j + 1) * width];
                let val = rint_clamp_i16(dot_f32(win, w));
                let le = val.to_le_bytes();
                out_pair[0] = le[0];
                out_pair[1] = le[1];
            }
        });

        Ok(PyBytes::new(py, &out_bytes))
    }
}

/// Stateful continuous-stream polyphase resampler + fused Base64 / G.711 ingress.
/// Exact mathematical match to vllm_omni.utils.audio_resample.StreamingAudioResampler.
#[pyclass]
struct FusedAudioStream {
    up: usize,
    down: usize,
    half_len: usize,
    width: usize,
    phase_kernels: Vec<f32>, // flat up * width
    history: Vec<f32>,       // width - 1
    combined: Vec<f32>,      // reusable scratch
    decode_buf: Vec<u8>,     // reusable base64 scratch
    input_samples: i64,
    output_samples: i64,
}

#[pymethods]
impl FusedAudioStream {
    #[new]
    fn new(
        source_rate: usize,
        target_rate: usize,
        half_len: usize,
        phase_kernels: Vec<f32>,
        width: usize,
    ) -> PyResult<Self> {
        let g = gcd(source_rate, target_rate);
        let up = target_rate / g;
        let down = source_rate / g;
        if width == 0 || phase_kernels.len() != up * width {
            return Err(PyValueError::new_err("invalid phase_kernels size"));
        }
        let history_len = width - 1;
        Ok(Self {
            up,
            down,
            half_len,
            width,
            phase_kernels,
            history: vec![0.0f32; history_len],
            combined: Vec::with_capacity(history_len + 2048),
            decode_buf: Vec::with_capacity(4096),
            input_samples: 0,
            output_samples: 0,
        })
    }

    fn reset(&mut self) {
        self.history.fill(0.0);
        self.input_samples = 0;
        self.output_samples = 0;
    }

    /// Raw PCM16 LE -> continuous stream resampled PCM16 LE (GIL released).
    fn process_pcm16<'py>(&mut self, py: Python<'py>, raw: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
        if raw.len() % 2 != 0 {
            return Err(PyValueError::new_err("odd byte length for pcm16"));
        }
        let out_bytes = py.allow_threads(|| {
            let chunk_len = raw.len() / 2;
            self.push_i16_iter(
                chunk_len,
                raw.chunks_exact(2).map(|p| i16::from_le_bytes([p[0], p[1]]) as f32 * (1.0 / 32768.0)),
                false,
            )
        });
        Ok(PyBytes::new(py, &out_bytes))
    }

    /// Fused Base64 PCM16 -> continuous stream resampled f32le bytes (matches convert_input_audio_to_pcm_f32le).
    fn process_b64_pcm16_to_f32<'py>(&mut self, py: Python<'py>, b64_input: &str) -> PyResult<Bound<'py, PyBytes>> {
        let trimmed = b64_input.trim().as_bytes();
        let res: Result<Vec<u8>, String> = py.allow_threads(|| {
            self.decode_buf.clear();
            B64.decode_vec(trimmed, &mut self.decode_buf)
                .map_err(|e| e.to_string())?;
            if self.decode_buf.len() % 2 != 0 {
                return Err("odd pcm16 byte length".to_string());
            }
            let chunk_len = self.decode_buf.len() / 2;
            let raw_ptr = self.decode_buf.as_ptr();
            let raw_len = self.decode_buf.len();
            // Safety: decode_buf is not mutated while reading into combined.
            let raw_slice = unsafe { std::slice::from_raw_parts(raw_ptr, raw_len) };
            Ok(self.push_samples_to_f32(
                chunk_len,
                raw_slice.chunks_exact(2).map(|p| i16::from_le_bytes([p[0], p[1]]) as f32 * (1.0 / 32768.0)),
            ))
        });
        let out_bytes = res.map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &out_bytes))
    }

    /// Fused Base64 G.711 u-law -> LUT decode -> continuous stream resampled f32le bytes.
    fn process_b64_ulaw_to_f32<'py>(&mut self, py: Python<'py>, b64_input: &str) -> PyResult<Bound<'py, PyBytes>> {
        let trimmed = b64_input.trim().as_bytes();
        let res: Result<Vec<u8>, String> = py.allow_threads(|| {
            self.decode_buf.clear();
            B64.decode_vec(trimmed, &mut self.decode_buf)
                .map_err(|e| e.to_string())?;
            let chunk_len = self.decode_buf.len();
            let raw_ptr = self.decode_buf.as_ptr();
            let raw_slice = unsafe { std::slice::from_raw_parts(raw_ptr, chunk_len) };
            Ok(self.push_samples_to_f32(
                chunk_len,
                raw_slice.iter().map(|&b| ULAW_LUT[b as usize] as f32 * (1.0 / 32768.0)),
            ))
        });
        let out_bytes = res.map_err(PyValueError::new_err)?;
        Ok(PyBytes::new(py, &out_bytes))
    }
}

impl FusedAudioStream {
    fn push_i16_iter<I: Iterator<Item = f32>>(&mut self, chunk_len: usize, iter: I, _as_f32: bool) -> Vec<u8> {
        if chunk_len == 0 {
            return Vec::new();
        }
        let hist_len = self.history.len();
        self.combined.clear();
        self.combined.extend_from_slice(&self.history);
        self.combined.extend(iter);

        let next_input = self.input_samples + chunk_len as i64;
        let stable_out = ceil_div(
            next_input * (self.up as i64) - (self.half_len as i64),
            self.down as i64,
        )
        .max(0);
        let out_count = (stable_out - self.output_samples).max(0) as usize;

        let mut out_bytes = vec![0u8; out_count * 2];
        let width = self.width;
        let up = self.up as i64;
        let down = self.down as i64;
        let half_len = self.half_len as i64;
        let input_start = self.input_samples;
        let first_out = self.output_samples;

        for (j, out_pair) in out_bytes.chunks_exact_mut(2).enumerate() {
            let out_idx = first_out + j as i64;
            let filt_idx = out_idx * down + half_len;
            let src_idx = (filt_idx / up - input_start) as usize;
            let phase = (filt_idx % up) as usize;
            let win = &self.combined[src_idx..src_idx + width];
            let k = &self.phase_kernels[phase * width..(phase + 1) * width];
            let y = dot_f32(win, k) * 32768.0;
            let le = rint_clamp_i16(y).to_le_bytes();
            out_pair[0] = le[0];
            out_pair[1] = le[1];
        }

        if hist_len > 0 {
            let start = self.combined.len() - hist_len;
            self.history.copy_from_slice(&self.combined[start..]);
        }
        self.input_samples = next_input;
        self.output_samples += out_count as i64;
        out_bytes
    }

    fn push_samples_to_f32<I: Iterator<Item = f32>>(&mut self, chunk_len: usize, iter: I) -> Vec<u8> {
        if chunk_len == 0 {
            return Vec::new();
        }
        let hist_len = self.history.len();
        self.combined.clear();
        self.combined.extend_from_slice(&self.history);
        self.combined.extend(iter);

        let next_input = self.input_samples + chunk_len as i64;
        let stable_out = ceil_div(
            next_input * (self.up as i64) - (self.half_len as i64),
            self.down as i64,
        )
        .max(0);
        let out_count = (stable_out - self.output_samples).max(0) as usize;

        let mut out_bytes = vec![0u8; out_count * 4];
        let width = self.width;
        let up = self.up as i64;
        let down = self.down as i64;
        let half_len = self.half_len as i64;
        let input_start = self.input_samples;
        let first_out = self.output_samples;

        for (j, out_quad) in out_bytes.chunks_exact_mut(4).enumerate() {
            let out_idx = first_out + j as i64;
            let filt_idx = out_idx * down + half_len;
            let src_idx = (filt_idx / up - input_start) as usize;
            let phase = (filt_idx % up) as usize;
            let win = &self.combined[src_idx..src_idx + width];
            let k = &self.phase_kernels[phase * width..(phase + 1) * width];
            let y = dot_f32(win, k);
            out_quad.copy_from_slice(&y.to_le_bytes());
        }

        if hist_len > 0 {
            let start = self.combined.len() - hist_len;
            self.history.copy_from_slice(&self.combined[start..]);
        }
        self.input_samples = next_input;
        self.output_samples += out_count as i64;
        out_bytes
    }
}

/// Offline Diffusion media kernel (Scenario 3):
/// Zero-copy PyBuffer<u8> single-pass SIMD quantize RGB float32 [0,1] HWC directly into 3 PyAV gbrp planes.
#[pyfunction]
fn quantize_rgb_f32_into_gbrp(
    py: Python<'_>,
    src_buf: pyo3::buffer::PyBuffer<u8>,
    g_buf: pyo3::buffer::PyBuffer<u8>,
    b_buf: pyo3::buffer::PyBuffer<u8>,
    r_buf: pyo3::buffer::PyBuffer<u8>,
    height: usize,
    width: usize,
    g_stride: usize,
    b_stride: usize,
    r_stride: usize,
) -> PyResult<()> {
    let pixels = height * width;
    if !src_buf.is_c_contiguous() || src_buf.len_bytes() < pixels * 12 {
        return Err(PyValueError::new_err("src_buf must be contiguous float32 HWC"));
    }
    if g_buf.readonly() || b_buf.readonly() || r_buf.readonly() {
        return Err(PyValueError::new_err("plane buffers must be writable"));
    }
    if g_buf.len_bytes() < height * g_stride
        || b_buf.len_bytes() < height * b_stride
        || r_buf.len_bytes() < height * r_stride
    {
        return Err(PyValueError::new_err("plane buffer smaller than height * stride"));
    }
    let src_ptr = src_buf.buf_ptr() as *const f32;
    let g_ptr = g_buf.buf_ptr() as *mut u8;
    let b_ptr = b_buf.buf_ptr() as *mut u8;
    let r_ptr = r_buf.buf_ptr() as *mut u8;
    let src_addr = src_ptr as usize;
    let g_addr = g_ptr as usize;
    let b_addr = b_ptr as usize;
    let r_addr = r_ptr as usize;

    py.allow_threads(move || unsafe {
        let sp = src_addr as *const f32;
        let gp = g_addr as *mut u8;
        let bp = b_addr as *mut u8;
        let rp = r_addr as *mut u8;
        for y in 0..height {
            let row_src = std::slice::from_raw_parts(sp.add(y * width * 3), width * 3);
            let row_g = std::slice::from_raw_parts_mut(gp.add(y * g_stride), width);
            let row_b = std::slice::from_raw_parts_mut(bp.add(y * b_stride), width);
            let row_r = std::slice::from_raw_parts_mut(rp.add(y * r_stride), width);
            for x in 0..width {
                let r = row_src[x * 3];
                let g = row_src[x * 3 + 1];
                let b = row_src[x * 3 + 2];
                row_r[x] = (r.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
                row_g[x] = (g.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
                row_b[x] = (b.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8;
            }
        }
    });
    Ok(())
}

#[pymodule]
fn omni_bench_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FixedPlanResampler>()?;
    m.add_class::<FusedAudioStream>()?;
    m.add_function(wrap_pyfunction!(quantize_rgb_f32_into_gbrp, m)?)?;
    Ok(())
}
