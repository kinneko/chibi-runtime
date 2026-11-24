//! The log-mel features of model.py's Fbank. The FFT and the mel sums run in float64 where PyTorch uses float32; both stay
//! close to the exact values.
use std::f64::consts::PI;

pub const SAMPLE_RATE: usize = 16000;
pub const N_FFT: usize = 512;
pub const HOP: usize = 160;
pub const WIN: usize = 400;
pub const N_MELS: usize = 80;

pub struct Fbank {
    window: Vec<f64>,
    cos: Vec<f64>,
    sin: Vec<f64>,
    reversed: Vec<usize>,
    /// For each mel filter, the first frequency it covers and its weights from there, rounded to float32 as PyTorch's are.
    filters: Vec<(usize, Vec<f64>)>,
    mean: Vec<f32>,
    std: Vec<f32>,
}

/// numpy.linspace's values, whose last one is the stop itself.
fn linspace(start: f64, stop: f64, count: usize) -> Vec<f64> {
    let step = (stop - start) / (count - 1) as f64;
    let mut out: Vec<f64> = (0..count).map(|i| start + i as f64 * step).collect();
    out[count - 1] = stop;
    out
}

impl Fbank {
    pub fn new(mean: &[f32], std: &[f32]) -> Fbank {
        let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
        let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
        let freqs = linspace(0.0, SAMPLE_RATE as f64 / 2.0, N_FFT / 2 + 1);
        let points: Vec<f64> = linspace(hz_to_mel(20.0), hz_to_mel(SAMPLE_RATE as f64 / 2.0), N_MELS + 2)
            .into_iter().map(mel_to_hz).collect();
        let filters = (0..N_MELS).map(|m| {
            let (lo, mid, hi) = (points[m], points[m + 1], points[m + 2]);
            let weights: Vec<f64> = freqs.iter()
                .map(|&f| ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid)).max(0.0) as f32 as f64).collect();
            let first = weights.iter().position(|&w| w > 0.0).unwrap_or(0);
            let last = weights.iter().rposition(|&w| w > 0.0).map_or(first, |l| l + 1);
            (first, weights[first..last].to_vec())
        }).collect();
        let bits = N_FFT.trailing_zeros();
        Fbank {
            // Periodic, as torch.hann_window.
            window: (0..WIN).map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / WIN as f64).cos()).collect(),
            cos: (0..N_FFT / 2).map(|k| (-2.0 * PI * k as f64 / N_FFT as f64).cos()).collect(),
            sin: (0..N_FFT / 2).map(|k| (-2.0 * PI * k as f64 / N_FFT as f64).sin()).collect(),
            reversed: (0..N_FFT as u32).map(|i| (i.reverse_bits() >> (32 - bits)) as usize).collect(),
            filters,
            mean: mean.to_vec(),
            std: std.to_vec(),
        }
    }

    fn fft(&self, re: &mut [f64], im: &mut [f64]) {
        let n = N_FFT;
        for i in 0..n {
            let j = self.reversed[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut span = 2;
        while span <= n {
            let half = span / 2;
            let step = n / span;
            for start in (0..n).step_by(span) {
                for k in 0..half {
                    let (c, s) = (self.cos[k * step], self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let x = re[b] * c - im[b] * s;
                    let y = re[b] * s + im[b] * c;
                    re[b] = re[a] - x;
                    im[b] = im[a] - y;
                    re[a] += x;
                    im[a] += y;
                }
            }
            span *= 2;
        }
    }

    /// Audio in -1..1 -> the normalized log-mel [frames, 80] and the number of frames. Audio shorter than a window is padded
    /// with zeros to one frame, as model.py pads it.
    pub fn features(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        let padded;
        let wav = if samples.len() < WIN {
            padded = [samples, &vec![0.0; WIN - samples.len()]].concat();
            &padded[..]
        } else {
            samples
        };
        let frames = (wav.len() - WIN) / HOP + 1;
        let mut out = vec![0f32; frames * N_MELS];
        let (mut re, mut im) = (vec![0f64; N_FFT], vec![0f64; N_FFT]);
        let mut power = vec![0f64; N_FFT / 2 + 1];
        for t in 0..frames {
            for n in 0..N_FFT {
                re[n] = if n < WIN { f64::from(wav[t * HOP + n]) * self.window[n] } else { 0.0 };
            }
            im.fill(0.0);
            self.fft(&mut re, &mut im);
            for (k, p) in power.iter_mut().enumerate() {
                *p = re[k] * re[k] + im[k] * im[k];
            }
            for (m, (first, weights)) in self.filters.iter().enumerate() {
                let sum: f64 = weights.iter().zip(&power[*first..]).map(|(w, p)| w * p).sum();
                let log = (sum + 1e-6).ln() as f32;
                out[t * N_MELS + m] = (log - self.mean[m]) / self.std[m];
            }
        }
        (out, frames)
    }
}
