// Exact Librosa-compatible 16 kHz audio conditioning & (148, 94, 1) feature extractor
// Matches train_model.py / app.py:
//   - Silence trim (top_db=25)
//   - Peak amplitude normalization
//   - Pre-emphasis (coef=0.97)
//   - Fixed 3.0s window (48,000 samples)
//   - 20 MFCCs (z-score) + 128 Log-Mel Spectrogram (z-score), stacked -> (148, 94, 1)

export const SAMPLE_RATE = 16000;
export const TARGET_SAMPLES = 48000;
export const N_FFT = 1024;
export const HOP_LENGTH = 512;
export const N_MELS = 128;
export const N_MFCC = 20;
export const TARGET_FRAMES = 94;

// Precompute periodic Hann window (matches scipy.signal.get_window('hann', 1024, fftbins=True))
const HANN = new Float64Array(N_FFT);
for (let n = 0; n < N_FFT; n++) {
  HANN[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / N_FFT));
}

// Precompute radix-2 FFT twiddle factors for N_FFT = 1024
const BIT_REV = new Uint16Array(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  let x = i;
  let r = 0;
  for (let b = 0; b < 10; b++) {
    r = (r << 1) | (x & 1);
    x >>= 1;
  }
  BIT_REV[i] = r;
}

function fftPower513(frame) {
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    re[BIT_REV[i]] = frame[i];
  }
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    for (let i = 0; i < N_FFT; i += size) {
      for (let j = 0; j < half; j++) {
        const angle = step * j;
        const wr = Math.cos(angle);
        const wi = Math.sin(angle);
        const k = i + j;
        const l = k + half;
        const tr = wr * re[l] - wi * im[l];
        const ti = wr * im[l] + wi * re[l];
        re[l] = re[k] - tr;
        im[l] = im[k] - ti;
        re[k] += tr;
        im[k] += ti;
      }
    }
  }
  const power = new Float64Array(N_FFT / 2 + 1);
  for (let k = 0; k <= N_FFT / 2; k++) {
    power[k] = re[k] * re[k] + im[k] * im[k];
  }
  return power;
}

// Slaney mel scale (librosa default htk=False)
function hzToMel(f) {
  const fMin = 0.0;
  const fSp = 200.0 / 3;
  let mel = (f - fMin) / fSp;
  const minLogHz = 1000.0;
  const minLogMel = (minLogHz - fMin) / fSp;
  const logstep = Math.log(6.4) / 27.0;
  if (f >= minLogHz) {
    mel = minLogMel + Math.log(f / minLogHz) / logstep;
  }
  return mel;
}

function melToHz(mel) {
  const fMin = 0.0;
  const fSp = 200.0 / 3;
  let freqs = fMin + fSp * mel;
  const minLogHz = 1000.0;
  const minLogMel = (minLogHz - fMin) / fSp;
  const logstep = Math.log(6.4) / 27.0;
  if (mel >= minLogMel) {
    freqs = minLogHz * Math.exp(logstep * (mel - minLogMel));
  }
  return freqs;
}

const MEL_FB = (() => {
  const nBins = N_FFT / 2 + 1;
  const fftFreqs = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    fftFreqs[k] = (k * SAMPLE_RATE) / N_FFT;
  }
  const minMel = hzToMel(0.0);
  const maxMel = hzToMel(SAMPLE_RATE / 2.0);
  const melPoints = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    melPoints[i] = melToHz(minMel + ((maxMel - minMel) * i) / (N_MELS + 1));
  }
  const weights = Array.from({ length: N_MELS }, () => new Float64Array(nBins));
  for (let m = 0; m < N_MELS; m++) {
    const fLeft = melPoints[m];
    const fCenter = melPoints[m + 1];
    const fRight = melPoints[m + 2];
    const enorm = 2.0 / Math.max(1e-12, fRight - fLeft);
    for (let k = 0; k < nBins; k++) {
      const f = fftFreqs[k];
      const lower = (f - fLeft) / Math.max(1e-12, fCenter - fLeft);
      const upper = (fRight - f) / Math.max(1e-12, fRight - fCenter);
      const val = Math.max(0, Math.min(lower, upper)) * enorm;
      weights[m][k] = val;
    }
  }
  return weights;
})();

// Precompute Type-II orthonormal DCT matrix (20 x 128)
const DCT_MAT = (() => {
  const scale0 = Math.sqrt(1.0 / N_MELS);
  const scaleK = Math.sqrt(2.0 / N_MELS);
  const mat = Array.from({ length: N_MFCC }, () => new Float64Array(N_MELS));
  for (let k = 0; k < N_MFCC; k++) {
    const s = k === 0 ? scale0 : scaleK;
    for (let n = 0; n < N_MELS; n++) {
      mat[k][n] = s * Math.cos((Math.PI * k * (2 * n + 1)) / (2 * N_MELS));
    }
  }
  return mat;
})();

export function trimSilence(samples, topDb = 25) {
  const frameLen = 2048;
  const hop = 512;
  const half = frameLen >> 1;
  const nFrames = Math.floor(samples.length / hop) + 1;
  const rms = new Float64Array(nFrames);
  let maxRms = 1e-10;

  for (let f = 0; f < nFrames; f++) {
    const center = f * hop;
    const start = center - half;
    let sumSq = 0;
    for (let j = 0; j < frameLen; j++) {
      const idx = start + j;
      const v = idx >= 0 && idx < samples.length ? samples[idx] : 0;
      sumSq += v * v;
    }
    const r = Math.sqrt(sumSq / frameLen);
    rms[f] = r;
    if (r > maxRms) maxRms = r;
  }

  const ref = maxRms;
  let first = -1;
  let last = -1;
  for (let f = 0; f < nFrames; f++) {
    const db = 20 * Math.log10(Math.max(1e-10, rms[f]) / ref);
    if (db > -topDb) {
      if (first === -1) first = f;
      last = f;
    }
  }
  if (first === -1) return samples;
  const startSample = Math.max(0, first * hop);
  const endSample = Math.min(samples.length, (last + 1) * hop);
  return samples.slice(startSample, endSample);
}

export function extractDualFeatureTensor(rawSamples, { topDb = 25, doPeakNormalize = true } = {}) {
  let y = trimSilence(rawSamples, topDb);
  if (y.length < 8000) {
    throw new Error('Clip too short after silence trimming (< 0.5s).');
  }

  if (doPeakNormalize) {
    let peak = 0;
    for (let i = 0; i < y.length; i++) {
      const a = Math.abs(y[i]);
      if (a > peak) peak = a;
    }
    if (peak > 1e-8) {
      const norm = new Float32Array(y.length);
      for (let i = 0; i < y.length; i++) norm[i] = y[i] / peak;
      y = norm;
    }
  }

  // Pre-emphasis (coef = 0.97)
  const pre = new Float32Array(y.length);
  pre[0] = y[0];
  for (let i = 1; i < y.length; i++) {
    pre[i] = y[i] - 0.97 * y[i - 1];
  }

  // Fixed 3.0s window (48,000 samples)
  const win = new Float32Array(TARGET_SAMPLES);
  const copyLen = Math.min(pre.length, TARGET_SAMPLES);
  for (let i = 0; i < copyLen; i++) win[i] = pre[i];

  // Center-padded STFT (reflect pad = N_FFT / 2 = 512)
  const pad = N_FFT >> 1;
  const padded = new Float64Array(TARGET_SAMPLES + 2 * pad);
  for (let i = 0; i < pad; i++) {
    padded[pad - 1 - i] = win[Math.min(i + 1, TARGET_SAMPLES - 1)];
  }
  for (let i = 0; i < TARGET_SAMPLES; i++) {
    padded[pad + i] = win[i];
  }
  for (let i = 0; i < pad; i++) {
    padded[pad + TARGET_SAMPLES + i] = win[Math.max(0, TARGET_SAMPLES - 2 - i)];
  }

  // Compute Mel power spectrogram (N_MELS x TARGET_FRAMES)
  const melPower = new Float64Array(N_MELS * TARGET_FRAMES);
  let maxMelPower = 1e-10;
  const frameBuf = new Float64Array(N_FFT);

  for (let t = 0; t < TARGET_FRAMES; t++) {
    const off = t * HOP_LENGTH;
    for (let n = 0; n < N_FFT; n++) {
      frameBuf[n] = padded[off + n] * HANN[n];
    }
    const power = fftPower513(frameBuf);
    for (let m = 0; m < N_MELS; m++) {
      const fb = MEL_FB[m];
      let sum = 0;
      for (let k = 0; k < 513; k++) {
        sum += fb[k] * power[k];
      }
      melPower[m * TARGET_FRAMES + t] = sum;
      if (sum > maxMelPower) maxMelPower = sum;
    }
  }

  // Convert to dB (ref = maxMelPower, top_db = 80.0)
  const refDb = 10 * Math.log10(Math.max(1e-10, maxMelPower));
  const logMel = new Float64Array(N_MELS * TARGET_FRAMES);
  for (let i = 0; i < logMel.length; i++) {
    const db = 10 * Math.log10(Math.max(1e-10, melPower[i])) - refDb;
    logMel[i] = Math.max(-80.0, db);
  }

  // Compute 20 MFCCs via Type-II DCT of logMel
  const mfcc = new Float64Array(N_MFCC * TARGET_FRAMES);
  for (let k = 0; k < N_MFCC; k++) {
    const row = DCT_MAT[k];
    for (let t = 0; t < TARGET_FRAMES; t++) {
      let acc = 0;
      for (let m = 0; m < N_MELS; m++) {
        acc += row[m] * logMel[m * TARGET_FRAMES + t];
      }
      mfcc[k * TARGET_FRAMES + t] = acc;
    }
  }

  // Z-score normalize mfcc (20 x 94) and logMel (128 x 94) independently
  const zscore = (arr) => {
    let sum = 0;
    for (let i = 0; i < arr.length; i++) sum += arr[i];
    const mean = sum / arr.length;
    let varSum = 0;
    for (let i = 0; i < arr.length; i++) {
      const d = arr[i] - mean;
      varSum += d * d;
    }
    const std = Math.sqrt(varSum / arr.length) + 1e-6;
    const out = new Float32Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = (arr[i] - mean) / std;
    return out;
  };

  const mfccNorm = zscore(mfcc);
  const melNorm = zscore(logMel);

  // Stack vertically -> (148, 94, 1)
  const tensor = new Float32Array((N_MFCC + N_MELS) * TARGET_FRAMES);
  tensor.set(mfccNorm, 0);
  tensor.set(melNorm, mfccNorm.length);

  return {
    tensor,
    trimmedDurationSec: Number((y.length / SAMPLE_RATE).toFixed(2)),
    logMel
  };
}
