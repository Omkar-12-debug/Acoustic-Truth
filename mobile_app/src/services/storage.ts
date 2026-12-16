import AsyncStorage from '@react-native-async-storage/async-storage';
import Constants from 'expo-constants';
import type { AppSettings } from '../types';

const KEYS = {
  SERVER_URL: '@acoustic_truth_server_url',
  USER_ID: '@acoustic_truth_user_id',
  AMBIENT_GAIN: '@acoustic_truth_ambient_gain',
  SPEECH_SUPP: '@acoustic_truth_speech_supp',
};

export const LEGACY_PLACEHOLDER_URL = 'http://192.168.1.100:8000';

/**
 * Extracts the laptop's LAN IP from Expo Metro's hostUri / debuggerHost
 * (e.g. "10.69.114.235:8081" -> "10.69.114.235") so FastAPI (:8000) works automatically.
 */
export function detectExpoHostIp(): string | null {
  const c = Constants as unknown as {
    expoConfig?: { hostUri?: string };
    manifest2?: { extra?: { expoGo?: { debuggerHost?: string } } };
    manifest?: { debuggerHost?: string };
  };
  const candidates = [
    c.expoConfig?.hostUri,
    c.manifest2?.extra?.expoGo?.debuggerHost,
    c.manifest?.debuggerHost,
  ];
  for (const raw of candidates) {
    if (!raw || typeof raw !== 'string') continue;
    const withoutScheme = raw.replace(/^[a-z]+:\/\//i, '').split('/')[0];
    const host = withoutScheme.split(':')[0]?.trim();
    if (
      host &&
      host !== 'localhost' &&
      host !== '127.0.0.1' &&
      !host.endsWith('.exp.direct')
    ) {
      return host;
    }
  }
  return null;
}

export function getDefaultBackendUrl(): string {
  const host = detectExpoHostIp();
  return host ? `http://${host}:8000` : LEGACY_PLACEHOLDER_URL;
}

export const DEFAULT_SETTINGS: AppSettings = {
  serverUrl: getDefaultBackendUrl(),
  userId: 'omkar_phone_demo',
  ambientGainDb: 12,
  speechSuppression: 0.85,
};

export async function loadSettings(): Promise<AppSettings> {
  const detectedDefault = getDefaultBackendUrl();
  try {
    const [url, uid, gain, supp] = await Promise.all([
      AsyncStorage.getItem(KEYS.SERVER_URL),
      AsyncStorage.getItem(KEYS.USER_ID),
      AsyncStorage.getItem(KEYS.AMBIENT_GAIN),
      AsyncStorage.getItem(KEYS.SPEECH_SUPP),
    ]);
    const shouldMigrate =
      !url || (url === LEGACY_PLACEHOLDER_URL && detectedDefault !== LEGACY_PLACEHOLDER_URL);
    const resolvedUrl = shouldMigrate ? detectedDefault : url;
    if (url === LEGACY_PLACEHOLDER_URL && detectedDefault !== LEGACY_PLACEHOLDER_URL) {
      AsyncStorage.setItem(KEYS.SERVER_URL, resolvedUrl).catch(() => {});
    }
    return {
      serverUrl: resolvedUrl,
      userId: uid || DEFAULT_SETTINGS.userId,
      ambientGainDb: gain !== null ? Number(gain) : DEFAULT_SETTINGS.ambientGainDb,
      speechSuppression: supp !== null ? Number(supp) : DEFAULT_SETTINGS.speechSuppression,
    };
  } catch {
    return { ...DEFAULT_SETTINGS, serverUrl: detectedDefault };
  }
}

export async function saveSettings(partial: Partial<AppSettings>): Promise<void> {
  const ops: Promise<void>[] = [];
  if (partial.serverUrl !== undefined) {
    ops.push(AsyncStorage.setItem(KEYS.SERVER_URL, partial.serverUrl.trim().replace(/\/+$/, '')));
  }
  if (partial.userId !== undefined) {
    ops.push(AsyncStorage.setItem(KEYS.USER_ID, partial.userId.trim() || DEFAULT_SETTINGS.userId));
  }
  if (partial.ambientGainDb !== undefined) {
    ops.push(AsyncStorage.setItem(KEYS.AMBIENT_GAIN, String(partial.ambientGainDb)));
  }
  if (partial.speechSuppression !== undefined) {
    ops.push(AsyncStorage.setItem(KEYS.SPEECH_SUPP, String(partial.speechSuppression)));
  }
  await Promise.all(ops);
}
