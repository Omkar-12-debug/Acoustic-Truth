import type {
  AnalyzeChunkResponse,
  HealthResponse,
  LogsResponse,
  TamperResponse,
  VerifyResponse,
} from '../types';

function cleanBaseUrl(serverUrl: string): string {
  return serverUrl.trim().replace(/\/+$/, '');
}

async function fetchJson<T>(url: string, init?: RequestInit, timeoutMs = 12000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers || {}),
      },
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`HTTP ${res.status}: ${txt}`);
    }
    return (await res.json()) as T;
  } finally {
    clearTimeout(timer);
  }
}

export async function checkHealth(serverUrl: string): Promise<{ health: HealthResponse; latencyMs: number }> {
  const t0 = Date.now();
  const health = await fetchJson<HealthResponse>(`${cleanBaseUrl(serverUrl)}/health`, { method: 'GET' }, 6000);
  return { health, latencyMs: Date.now() - t0 };
}

export interface AnalyzeChunkPayload {
  audio_b64: string;
  sample_rate: number;
  user_id: string;
  latitude: number | null;
  longitude: number | null;
  location_accuracy_m: number | null;
  force_sos: boolean;
  ambient_gain_db: number;
  speech_suppression: number;
  always_enhance_bg?: boolean;
}

export async function analyzeAudioChunk(
  serverUrl: string,
  payload: AnalyzeChunkPayload
): Promise<AnalyzeChunkResponse> {
  return fetchJson<AnalyzeChunkResponse>(`${cleanBaseUrl(serverUrl)}/api/analyze-chunk`, {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 15000);
}

export async function fetchUserLogs(serverUrl: string, userId: string): Promise<LogsResponse> {
  return fetchJson<LogsResponse>(
    `${cleanBaseUrl(serverUrl)}/api/logs/${encodeURIComponent(userId)}`,
    { method: 'GET' },
    8000
  );
}

export async function verifyUserChain(serverUrl: string, userId: string): Promise<VerifyResponse> {
  return fetchJson<VerifyResponse>(
    `${cleanBaseUrl(serverUrl)}/api/logs/${encodeURIComponent(userId)}/verify`,
    { method: 'POST' },
    8000
  );
}

export async function simulateGpsTamper(
  serverUrl: string,
  userId: string,
  field = 'latitude'
): Promise<TamperResponse> {
  return fetchJson<TamperResponse>(
    `${cleanBaseUrl(serverUrl)}/api/logs/${encodeURIComponent(userId)}/simulate-tamper`,
    {
      method: 'POST',
      body: JSON.stringify({ field }),
    },
    8000
  );
}
