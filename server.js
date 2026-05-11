import express from 'express';
import dotenv from 'dotenv';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

dotenv.config();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();
const PORT = process.env.PORT || 3000;
const AAI_API_KEY = process.env.ASSEMBLYAI_API_KEY;

if (!AAI_API_KEY) {
  console.error('Missing ASSEMBLYAI_API_KEY in environment. Copy .env.example to .env and set the key.');
  process.exit(1);
}

app.use(express.static(path.join(__dirname, 'public')));

// Serve Silero VAD assets (worklet bundle, ONNX model) and onnxruntime-web wasm files
// directly out of node_modules. The UMD bundles (loaded via <script>) expect their
// sibling assets to be reachable on the same path.
app.use('/vendor/vad', express.static(path.join(__dirname, 'node_modules/@ricky0123/vad-web/dist')));
app.use('/vendor/ort', express.static(path.join(__dirname, 'node_modules/onnxruntime-web/dist')));

// Issue a single-use AssemblyAI streaming temp token so the browser never sees the API key.
// Reference: https://www.assemblyai.com/docs (Streaming v3 — Temporary Token Authentication)
app.get('/api/token', async (req, res) => {
  const expiresIn = Math.min(Math.max(parseInt(req.query.expires_in_seconds, 10) || 600, 60), 600);
  const maxSession = Math.min(Math.max(parseInt(req.query.max_session_duration_seconds, 10) || 10800, 60), 10800);
  const url = `https://streaming.assemblyai.com/v3/token?expires_in_seconds=${expiresIn}&max_session_duration_seconds=${maxSession}`;
  try {
    const r = await fetch(url, { headers: { Authorization: AAI_API_KEY } });
    if (!r.ok) {
      const body = await r.text();
      return res.status(r.status).json({ error: 'token request failed', body });
    }
    const data = await r.json();
    res.json(data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.listen(PORT, () => {
  console.log(`Dual-channel single-session streaming PoC running at http://localhost:${PORT}`);
});
