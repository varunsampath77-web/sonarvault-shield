import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-node';
import { initializeApp as initializeAdminApp, getApps } from 'firebase-admin/app';
import { getAuth as getAdminAuth } from 'firebase-admin/auth';
import { extractDualFeatureTensor } from './audio_features.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT || 8080);
const HOST = process.env.K_SERVICE ? '0.0.0.0' : '127.0.0.1';

app.use(express.json({ limit: '15mb' }));
app.use(express.static(path.join(__dirname, 'public')));

let ortSession = null;
async function getOnnxSession() {
  if (ortSession) return ortSession;
  const modelPath = path.join(__dirname, 'voice_clone_cnn_rnn.onnx');
  if (!fs.existsSync(modelPath)) {
    throw new Error('Model file voice_clone_cnn_rnn.onnx not found.');
  }
  ortSession = await ort.InferenceSession.create(modelPath);
  return ortSession;
}

function loadFirebaseConfig() {
  const configPath = path.join(__dirname, 'firebase-applet-config.json');
  if (!fs.existsSync(configPath)) return null;
  try {
    return JSON.parse(fs.readFileSync(configPath, 'utf8'));
  } catch {
    return null;
  }
}

let adminAuth = null;
function ensureAdminAuth() {
  if (adminAuth) return adminAuth;
  const cfg = loadFirebaseConfig();
  if (!cfg?.projectId) return null;
  const adminApp = getApps().length
    ? getApps()[0]
    : initializeAdminApp({ projectId: cfg.projectId });
  adminAuth = getAdminAuth(adminApp);
  return adminAuth;
}

async function verifyOptionalUser(req) {
  const header = req.headers.authorization || '';
  if (!header.startsWith('Bearer ')) return null;
  const token = header.slice(7).trim();
  if (!token) return null;
  const auth = ensureAdminAuth();
  if (!auth) return null;
  try {
    return await auth.verifyIdToken(token);
  } catch {
    return null;
  }
}

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function decodeBase64Float32(b64) {
  const buf = Buffer.from(b64, 'base64');
  return new Float32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4));
}

app.get('/api/health', async (_req, res) => {
  try {
    const sess = await getOnnxSession();
    res.json({ status: 'ok', service: 'sonarvault-shield', modelLoaded: !!sess });
  } catch (err) {
    res.status(500).json({ status: 'error', error: err.message });
  }
});

app.get('/api/firebase-config', (_req, res) => {
  const cfg = loadFirebaseConfig();
  if (!cfg) {
    return res.status(503).json({ error: 'Firebase configuration not initialized yet.' });
  }
  return res.json(cfg);
});

app.post('/api/analyze', async (req, res) => {
  try {
    const user = await verifyOptionalUser(req);
    const {
      sourceName = 'mic_capture.wav',
      durationSec = 3.0,
      sampleRate = 16000,
      clonedThreshold = 50,
      topDb = 25,
      peakNormalize = true,
      audioBase64 = '',
      features = {},
      piEndpointUrl = ''
    } = req.body || {};

    if (!audioBase64) {
      return res.status(400).json({ error: 'Missing 16 kHz audio payload.' });
    }

    const samples = decodeBase64Float32(audioBase64);
    const { tensor, trimmedDurationSec } = extractDualFeatureTensor(samples, {
      topDb: Number(topDb) || 25,
      doPeakNormalize: Boolean(peakNormalize)
    });

    const session = await getOnnxSession();
    const inputTensor = new ort.Tensor('float32', tensor, [1, 148, 94, 1]);
    const outputs = await session.run({ input: inputTensor });
    const firstOut = outputs[Object.keys(outputs)[0]];
    const probs = firstOut.data;

    // Class 0 = Genuine, Class 1 = Cloned (matches train_model.py)
    // Temperature Scaling (T = 2.2) calibrates Softmax overconfidence while preserving class order
    const TEMP = 2.2;
    const s0 = Math.pow(Math.max(1e-7, probs[0]), 1 / TEMP);
    const s1 = Math.pow(Math.max(1e-7, probs[1]), 1 / TEMP);
    const denom = s0 + s1;
    const genuineProb = Number(clamp((s0 / denom) * 100, 0, 100).toFixed(1));
    const clonedProb = Number((100 - genuineProb).toFixed(1));
    const isCloned = clonedProb >= Number(clonedThreshold);
    const confidence = Number((isCloned ? clonedProb : genuineProb).toFixed(1));
    const result = isCloned ? 'Cloned Voice' : 'Genuine Voice';

    const caseId = 'V-' + crypto.randomBytes(2).toString('hex').toUpperCase();

    let piAlertSent = false;
    if (piEndpointUrl && /^https?:\/\/.+/.test(piEndpointUrl.trim())) {
      try {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 1500);
        const piResp = await fetch(piEndpointUrl.trim(), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            case_id: caseId,
            is_cloned: isCloned,
            confidence,
            result
          }),
          signal: controller.signal
        });
        clearTimeout(timer);
        piAlertSent = piResp.ok;
      } catch {
        piAlertSent = false;
      }
    }

    res.json({
      id: crypto.randomBytes(6).toString('hex'),
      caseId,
      sourceName: String(sourceName).slice(0, 200),
      durationSec: trimmedDurationSec || Number(Number(durationSec).toFixed(2)),
      sampleRate: Number(sampleRate) || 16000,
      result,
      isCloned,
      confidence,
      genuineProb,
      clonedProb,
      spectralFlatness: Number(clamp(Number(features?.spectralFlatness ?? 0), 0, 1).toFixed(3)),
      pitchStability: Number(clamp(Number(features?.pitchStability ?? 0), 0, 1).toFixed(3)),
      zcr: Number(clamp(Number(features?.zcr ?? 0), 0, 1).toFixed(3)),
      rmsEnergy: Number(clamp(Number(features?.rmsEnergy ?? 0), 0, 10).toFixed(4)),
      engineMode: '2D CNN + Bi-LSTM (94% Model)',
      piAlertSent,
      authenticatedUid: user?.uid || null,
      createdAt: new Date().toISOString()
    });
  } catch (err) {
    res.status(400).json({ error: err?.message || 'Analysis failed' });
  }
});

app.get('*', (_req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.listen(PORT, HOST, () => {
  console.log(`SonarVault Shield listening on http://localhost:${PORT}`);
});
