import AsyncStorage from '@react-native-async-storage/async-storage';
import type { AppSettings } from '../types';

const KEYS = {
  SERVER_URL: '@acoustic_truth_server_url',
  USER_ID: '@acoustic_truth_user_id',
  AMBIENT_GAIN: '@acoustic_truth_ambient_gain',
  SPEECH_SUPP: '@acoustic_truth_speech_supp',
};

export const DEFAULT_SETTINGS: AppSettings = {
  serverUrl: 'http://192.168.1.100:8000',
  userId: 'omkar_phone_demo',
  ambientGainDb: 12,
  speechSuppression: 0.85,
};

export async function loadSettings(): Promise<AppSettings> {
  try {
    const [url, uid, gain, supp] = await Promise.all([
      AsyncStorage.getItem(KEYS.SERVER_URL),
      AsyncStorage.getItem(KEYS.USER_ID),
      AsyncStorage.getItem(KEYS.AMBIENT_GAIN),
      AsyncStorage.getItem(KEYS.SPEECH_SUPP),
    ]);
    return {
      serverUrl: url || DEFAULT_SETTINGS.serverUrl,
      userId: uid || DEFAULT_SETTINGS.userId,
      ambientGainDb: gain !== null ? Number(gain) : DEFAULT_SETTINGS.ambientGainDb,
      speechSuppression: supp !== null ? Number(supp) : DEFAULT_SETTINGS.speechSuppression,
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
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
