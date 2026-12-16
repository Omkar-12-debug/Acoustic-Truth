import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Animated,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import {
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
  useAudioRecorderState,
} from 'expo-audio';
import { File } from 'expo-file-system';
import * as Haptics from 'expo-haptics';
import * as Location from 'expo-location';
import { Accelerometer } from 'expo-sensors';
import { Ionicons } from '@expo/vector-icons';

import { LeafletMapCard } from '../components/LeafletMapCard';
import { analyzeAudioChunk, checkHealth } from '../services/api';
import { COLORS, getRiskBg, getRiskColor } from '../theme';
import type { AnalyzeChunkResponse, AppSettings, IncidentPin } from '../types';

interface Props {
  settings: AppSettings;
  latestResponse: AnalyzeChunkResponse | null;
  incidentPins: IncidentPin[];
  onAnalysisResult: (res: AnalyzeChunkResponse) => void;
}

export const LiveMonitorScreen: React.FC<Props> = ({
  settings,
  latestResponse,
  incidentPins,
  onAnalysisResult,
}) => {
  const [connected, setConnected] = useState(false);
  const [isProtecting, setIsProtecting] = useState(false);
  const [shakeSosEnabled, setShakeSosEnabled] = useState(true);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [chunksSent, setChunksSent] = useState(0);
  const [captureStage, setCaptureStage] = useState<'IDLE' | 'RECORDING' | 'UPLOADING'>('IDLE');
  const [gps, setGps] = useState<{
    lat: number | null;
    lon: number | null;
    acc: number | null;
    ts: string;
  }>({ lat: null, lon: null, acc: null, ts: '--:--:--' });

  const isProtectingRef = useRef(false);
  const isCapturingRef = useRef(false);
  const activeSessionRef = useRef(0);
  const pendingSosRef = useRef(false);
  const loopActiveRef = useRef(false);
  const sleepTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const sleepResolveRef = useRef<(() => void) | null>(null);
  const settingsRef = useRef(settings);
  const gpsRef = useRef(gps);
  const shakeTimestampsRef = useRef<number[]>([]);
  const pulseAnim = useRef(new Animated.Value(1)).current;

  settingsRef.current = settings;
  gpsRef.current = gps;

  const recorder = useAudioRecorder({
    ...RecordingPresets.HIGH_QUALITY,
    isMeteringEnabled: true,
  });
  const recorderState = useAudioRecorderState(recorder, 200);

  // Check backend connectivity on mount and serverUrl change
  const refreshHealth = useCallback(async () => {
    try {
      const { health } = await checkHealth(settingsRef.current.serverUrl);
      setConnected(health.status === 'online');
      setStatusError(null);
    } catch {
      setConnected(false);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    const timer = setInterval(refreshHealth, 10000);
    return () => clearInterval(timer);
  }, [refreshHealth, settings.serverUrl]);

  // Pulse animation while monitoring is active
  useEffect(() => {
    if (isProtecting) {
      const anim = Animated.loop(
        Animated.sequence([
          Animated.timing(pulseAnim, { toValue: 1.05, duration: 750, useNativeDriver: true }),
          Animated.timing(pulseAnim, { toValue: 1.0, duration: 750, useNativeDriver: true }),
        ])
      );
      anim.start();
      return () => anim.stop();
    } else {
      pulseAnim.setValue(1);
    }
  }, [isProtecting, pulseAnim]);

  const updateCurrentGps = useCallback(async () => {
    try {
      const loc = await Location.getCurrentPositionAsync({
        accuracy: Location.Accuracy.High,
      });
      const next = {
        lat: loc.coords.latitude,
        lon: loc.coords.longitude,
        acc: loc.coords.accuracy ?? null,
        ts: new Date().toLocaleTimeString(),
      };
      setGps(next);
      gpsRef.current = next;
      return next;
    } catch {
      return gpsRef.current;
    }
  }, []);

  const cancelPendingSleep = useCallback(() => {
    if (sleepTimerRef.current) {
      clearTimeout(sleepTimerRef.current);
      sleepTimerRef.current = null;
    }
    if (sleepResolveRef.current) {
      const res = sleepResolveRef.current;
      sleepResolveRef.current = null;
      res();
    }
  }, []);

  const waitMs = useCallback(
    (ms: number) =>
      new Promise<void>((resolve) => {
        cancelPendingSleep();
        sleepResolveRef.current = resolve;
        sleepTimerRef.current = setTimeout(() => {
          sleepTimerRef.current = null;
          sleepResolveRef.current = null;
          resolve();
        }, ms);
      }),
    [cancelPendingSleep]
  );

  // Always reset native MediaRecorder if it is prepared, paused, or actively recording
  const ensureRecorderClean = useCallback(async () => {
    try {
      const st = recorder.getStatus();
      if (st.isRecording || st.canRecord || recorder.isRecording) {
        await recorder.stop();
      }
    } catch {
      // Ignore native stop errors when recorder is already released
    }
  }, [recorder]);

  // Capture one short snippet and dispatch to FastAPI (strictly serialized via isCapturingRef)
  const captureAndSendSnippet = useCallback(
    async (durationMs: number, forceSos: boolean, sessionId: number | null = null) => {
      if (isCapturingRef.current) {
        return;
      }
      isCapturingRef.current = true;
      let uri: string | null = null;
      let audioB64 = '';

      try {
        setCaptureStage('RECORDING');
        await ensureRecorderClean();

        if (sessionId !== null && (!isProtectingRef.current || activeSessionRef.current !== sessionId)) {
          return;
        }

        await recorder.prepareToRecordAsync();

        if (sessionId !== null && (!isProtectingRef.current || activeSessionRef.current !== sessionId)) {
          await ensureRecorderClean();
          return;
        }

        recorder.record();
        await waitMs(durationMs);

        try {
          await recorder.stop();
        } catch {
          await ensureRecorderClean();
        }

        uri = recorder.uri;
        if (!uri) {
          throw new Error('Microphone produced no recording URI. Verify Expo Go audio permissions.');
        }

        const tempFile = new File(uri);
        try {
          audioB64 = await tempFile.base64();
        } finally {
          try {
            if (tempFile.exists) {
              tempFile.delete();
            }
          } catch {
            // Non-fatal temp cache cleanup
          }
        }

        if (!audioB64) {
          throw new Error('Captured audio buffer is empty. Check microphone access on device.');
        }

        if (
          !forceSos &&
          sessionId !== null &&
          (!isProtectingRef.current || activeSessionRef.current !== sessionId)
        ) {
          return;
        }

        // Upload only AFTER AudioRecorder has stopped cleanly and temp file has been wiped
        setCaptureStage('UPLOADING');
        const curGps = await updateCurrentGps();
        const s = settingsRef.current;
        const filename = uri.split('/').pop() || 'chunk.m4a';
        const res = await analyzeAudioChunk(s.serverUrl, {
          audio_b64: audioB64,
          filename,
          sample_rate: 44100,
          user_id: s.userId,
          latitude: curGps.lat,
          longitude: curGps.lon,
          location_accuracy_m: curGps.acc,
          force_sos: forceSos,
          ambient_gain_db: s.ambientGainDb,
          speech_suppression: s.speechSuppression,
          always_enhance_bg: true,
        });
        setChunksSent((count) => count + 1);
        setConnected(true);
        setStatusError(null);
        onAnalysisResult(res);
      } finally {
        await ensureRecorderClean();
        isCapturingRef.current = false;
        setCaptureStage('IDLE');
      }
    },
    [ensureRecorderClean, onAnalysisResult, recorder, updateCurrentGps, waitMs]
  );

  const runRollingLoop = useCallback(
    async (sessionId: number) => {
      if (loopActiveRef.current) return;
      loopActiveRef.current = true;
      try {
        while (isProtectingRef.current && activeSessionRef.current === sessionId) {
          if (isCapturingRef.current) {
            await new Promise((resolve) => setTimeout(resolve, 150));
            continue;
          }
          const sosNow = pendingSosRef.current;
          pendingSosRef.current = false;
          try {
            await captureAndSendSnippet(2000, sosNow, sessionId);
          } catch (err) {
            const msg = err instanceof Error ? err.message : 'Chunk upload error';
            setStatusError(msg);
            if (isProtectingRef.current && activeSessionRef.current === sessionId) {
              await waitMs(1000);
            }
          }
        }
      } finally {
        loopActiveRef.current = false;
        setCaptureStage('IDLE');
      }
    },
    [captureAndSendSnippet, waitMs]
  );

  const startProtection = useCallback(async () => {
    if (isProtectingRef.current) return;
    setStatusError(null);
    const micPerm = await requestRecordingPermissionsAsync();
    if (!micPerm.granted) {
      setStatusError('Microphone permission denied — enable Mic access for Expo Go in phone Settings');
      return;
    }
    const locPerm = await Location.requestForegroundPermissionsAsync();
    if (locPerm.granted) {
      await updateCurrentGps();
    }
    try {
      await setAudioModeAsync({
        allowsRecording: true,
        playsInSilentMode: true,
      });
    } catch (err) {
      setStatusError(
        `Audio session init failed: ${err instanceof Error ? err.message : 'Unknown error'}`
      );
      return;
    }
    await ensureRecorderClean();
    const sessionId = activeSessionRef.current + 1;
    activeSessionRef.current = sessionId;
    setChunksSent(0);
    isProtectingRef.current = true;
    setIsProtecting(true);
    runRollingLoop(sessionId);
  }, [ensureRecorderClean, runRollingLoop, updateCurrentGps]);

  const stopProtection = useCallback(async () => {
    activeSessionRef.current += 1;
    isProtectingRef.current = false;
    setIsProtecting(false);
    setCaptureStage('IDLE');
    cancelPendingSleep();
    await ensureRecorderClean();
  }, [cancelPendingSleep, ensureRecorderClean]);

  // Clean up recorder & loop cleanly on component unmount
  useEffect(() => {
    return () => {
      activeSessionRef.current += 1;
      isProtectingRef.current = false;
      cancelPendingSleep();
      ensureRecorderClean();
    };
  }, [cancelPendingSleep, ensureRecorderClean]);

  const triggerManualSos = useCallback(async () => {
    await Haptics.notificationAsync(Haptics.NotificationFeedbackType.Warning);
    if (isProtectingRef.current) {
      pendingSosRef.current = true;
      return;
    }
    if (isCapturingRef.current) {
      return;
    }
    try {
      const micPerm = await requestRecordingPermissionsAsync();
      if (!micPerm.granted) {
        setStatusError('Microphone permission denied — enable Mic access for Expo Go in phone Settings');
        return;
      }
      const locPerm = await Location.requestForegroundPermissionsAsync();
      if (locPerm.granted) {
        await updateCurrentGps();
      }
      await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true });
      await captureAndSendSnippet(1200, true, null);
    } catch (err) {
      setCaptureStage('IDLE');
      setStatusError(err instanceof Error ? err.message : 'Manual SOS failed');
    }
  }, [captureAndSendSnippet, updateCurrentGps]);

  // Shake-to-SOS Accelerometer listener (3 rapid shakes > 2.2G within 1.6s)
  useEffect(() => {
    if (!shakeSosEnabled) return;
    Accelerometer.setUpdateInterval(120);
    const sub = Accelerometer.addListener(({ x, y, z }) => {
      const magG = Math.sqrt(x * x + y * y + z * z);
      if (magG > 2.2) {
        const now = Date.now();
        const recent = shakeTimestampsRef.current.filter((ts) => now - ts < 1600);
        recent.push(now);
        shakeTimestampsRef.current = recent;
        if (recent.length >= 3) {
          shakeTimestampsRef.current = [];
          triggerManualSos();
        }
      }
    });
    return () => sub.remove();
  }, [shakeSosEnabled, triggerManualSos]);

  const envLabel = latestResponse?.environment || 'STANDBY';
  const confPct = latestResponse ? Math.round(latestResponse.confidence * 100) : 0;
  const risk = latestResponse?.risk_level || 'LOW';
  const triggerType = latestResponse?.trigger_type || 'PERIODIC';
  const vadActive = latestResponse?.vad_active ?? false;
  const splVal = latestResponse?.ambient_spl_db?.toFixed(1) ?? '--';
  const snrVal = latestResponse?.snr_db?.toFixed(1) ?? '--';
  const varVal = latestResponse ? (latestResponse.vocal_activity_ratio * 100).toFixed(1) : '--';
  const dispLat = latestResponse?.latitude ?? gps.lat;
  const dispLon = latestResponse?.longitude ?? gps.lon;
  const dispAcc = latestResponse?.location_accuracy_m ?? gps.acc;
  const meterDb = recorderState.metering;
  const micLevelPct = isProtecting
    ? meterDb !== undefined
      ? Math.max(8, Math.min(100, Math.round(((meterDb + 60) / 60) * 100)))
      : captureStage === 'RECORDING'
        ? 45
        : 20
    : 0;

  return (
    <ScrollView style={styles.screen} contentContainerStyle={styles.content}>
      {/* Top Status Strip */}
      <View style={styles.statusStrip}>
        <View style={[styles.connBadge, { borderColor: connected ? COLORS.emerald : COLORS.crimson }]}>
          <View style={[styles.dot, { backgroundColor: connected ? COLORS.emerald : COLORS.crimson }]} />
          <Text style={[styles.connText, { color: connected ? COLORS.emerald : COLORS.crimson }]}>
            {connected ? 'CONNECTED' : 'OFFLINE'}
          </Text>
        </View>
        <Text style={styles.userTag} numberOfLines={1}>
          ID: {settings.userId}
        </Text>
        <View style={styles.ramChip}>
          <Text style={styles.ramText}>10s RAM • ~640 KB • Zero Disk</Text>
        </View>
      </View>

      {statusError && (
        <View style={styles.errorBanner}>
          <Text style={styles.errorText}>{statusError}</Text>
        </View>
      )}

      {/* Central Pulsing Protection Toggle */}
      <View style={styles.heroWrap}>
        <Animated.View style={{ transform: [{ scale: pulseAnim }], width: '100%' }}>
          <TouchableOpacity
            style={[
              styles.protectBtn,
              {
                backgroundColor: isProtecting ? COLORS.crimsonDim : COLORS.cyanDim,
                borderColor: isProtecting ? COLORS.crimson : COLORS.cyan,
              },
            ]}
            onPress={isProtecting ? stopProtection : startProtection}
            activeOpacity={0.85}
          >
            <Ionicons
              name={isProtecting ? 'stop-circle' : 'shield-checkmark'}
              size={28}
              color={isProtecting ? COLORS.crimson : COLORS.cyan}
            />
            <View style={{ flex: 1, marginLeft: 12 }}>
              <Text
                style={[
                  styles.protectTitle,
                  { color: isProtecting ? COLORS.crimson : COLORS.cyan },
                ]}
              >
                {isProtecting ? 'PROTECTION ARMED • STOP' : 'START PROTECTION'}
              </Text>
              <Text style={styles.protectSub}>
                {isProtecting
                  ? `Chunks Sent: ${chunksSent} | Mic ${recorderState.isRecording || captureStage === 'RECORDING' ? 'Active' : captureStage === 'UPLOADING' ? 'Syncing' : 'Ready'}`
                  : 'Tap to arm continuous smartphone safety monitoring'}
              </Text>
              {isProtecting && (
                <View style={styles.micMeterWrap}>
                  <View style={styles.micMeterTrack}>
                    <View style={[styles.micMeterFill, { width: `${micLevelPct}%` }]} />
                  </View>
                  <Text style={styles.micMeterText}>
                    {meterDb !== undefined ? `${meterDb.toFixed(0)} dBFS` : captureStage}
                  </Text>
                </View>
              )}
            </View>
          </TouchableOpacity>
        </Animated.View>
      </View>

      {/* Instant Telemetry 2x2 Grid */}
      <View style={styles.gridRow}>
        {/* Card 1: Environment Scene */}
        <View style={styles.card}>
          <Text style={styles.cardLabel}>ENVIRONMENT SCENE</Text>
          <Text style={[styles.cardVal, { color: COLORS.cyan }]}>{envLabel}</Text>
          <View style={styles.confBarBg}>
            <View style={[styles.confBarFill, { width: `${confPct}%` }]} />
          </View>
          <Text style={styles.cardSub}>Confidence: {confPct}%</Text>
        </View>

        {/* Card 2: Trigger & Risk Status */}
        <View style={styles.card}>
          <Text style={styles.cardLabel}>TRIGGER & RISK STATUS</Text>
          <View style={styles.riskRow}>
            <View style={[styles.riskPill, { backgroundColor: getRiskBg(risk), borderColor: getRiskColor(risk) }]}>
              <Text style={[styles.riskText, { color: getRiskColor(risk) }]}>{risk}</Text>
            </View>
            <Text style={styles.vadLabel}>{vadActive ? 'SPEECH DETECTED' : 'LISTENING'}</Text>
          </View>
          <Text style={styles.triggerText} numberOfLines={1}>
            {triggerType}
          </Text>
        </View>
      </View>

      <View style={styles.gridRow}>
        {/* Card 3: Ambient Acoustic Telemetry */}
        <View style={styles.card}>
          <Text style={styles.cardLabel}>AMBIENT ACOUSTICS</Text>
          <Text style={styles.cardVal}>{splVal} dBA</Text>
          <Text style={styles.cardSub}>
            SNR: {snrVal} dB • VAR: {varVal}%
          </Text>
        </View>

        {/* Card 4: Live GPS Coordinates */}
        <View style={styles.card}>
          <Text style={styles.cardLabel}>LIVE GPS LOCK</Text>
          <Text style={styles.gpsCoord} numberOfLines={1}>
            {dispLat !== null ? dispLat.toFixed(6) : '--.------'},{' '}
            {dispLon !== null ? dispLon.toFixed(6) : '--.------'}
          </Text>
          <Text style={styles.cardSub}>
            Acc: {dispAcc !== null ? `${dispAcc.toFixed(1)}m` : '--'} • {gps.ts}
          </Text>
        </View>
      </View>

      {/* Embedded Dark OpenStreetMap Leaflet Card */}
      <LeafletMapCard latitude={dispLat} longitude={dispLon} pins={incidentPins} />

      {/* Silent SOS & Shake-to-SOS Controls */}
      <View style={styles.sosCard}>
        <TouchableOpacity style={styles.sosBtn} onPress={triggerManualSos} activeOpacity={0.8}>
          <Ionicons name="alert-circle" size={22} color="#FFFFFF" />
          <Text style={styles.sosBtnText}>SILENT SOS (CAPTURE SURROUNDINGS)</Text>
        </TouchableOpacity>

        <View style={styles.shakeRow}>
          <View style={{ flex: 1 }}>
            <Text style={styles.shakeTitle}>Shake-to-SOS (3x &gt; 2.2G)</Text>
            <Text style={styles.shakeSub}>
              Fires silent SOS snapshot cleanly without unlocking or speaking
            </Text>
          </View>
          <Switch
            value={shakeSosEnabled}
            onValueChange={setShakeSosEnabled}
            trackColor={{ false: COLORS.border, true: COLORS.cyanDim }}
            thumbColor={shakeSosEnabled ? COLORS.cyan : COLORS.muted}
          />
        </View>
      </View>
    </ScrollView>
  );
};

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: COLORS.obsidian },
  content: { padding: 14, paddingBottom: 28 },
  statusStrip: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: COLORS.card,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 10,
    paddingHorizontal: 10,
    paddingVertical: 8,
    gap: 6,
  },
  connBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    borderWidth: 1,
    borderRadius: 999,
    paddingHorizontal: 8,
    paddingVertical: 3,
  },
  dot: { width: 7, height: 7, borderRadius: 4, marginRight: 5 },
  connText: { fontSize: 10, fontWeight: '800' },
  userTag: { color: COLORS.textSecondary, fontSize: 11, fontWeight: '600', flex: 1 },
  ramChip: {
    backgroundColor: COLORS.cyanDim,
    borderRadius: 6,
    paddingHorizontal: 7,
    paddingVertical: 3,
  },
  ramText: { color: COLORS.cyan, fontSize: 9.5, fontWeight: '700' },
  errorBanner: {
    backgroundColor: COLORS.crimsonDim,
    borderColor: COLORS.crimson,
    borderWidth: 1,
    borderRadius: 8,
    padding: 8,
    marginTop: 8,
  },
  errorText: { color: COLORS.crimson, fontSize: 12, fontWeight: '600' },
  heroWrap: { marginTop: 12 },
  protectBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    borderWidth: 1.5,
    borderRadius: 14,
    padding: 15,
  },
  protectTitle: { fontSize: 16, fontWeight: '800', letterSpacing: 0.4 },
  protectSub: { color: COLORS.muted, fontSize: 11.5, marginTop: 2 },
  micMeterWrap: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginTop: 7,
  },
  micMeterTrack: {
    flex: 1,
    height: 5,
    borderRadius: 3,
    backgroundColor: COLORS.obsidian,
    overflow: 'hidden',
  },
  micMeterFill: {
    height: '100%',
    backgroundColor: COLORS.emerald,
  },
  micMeterText: {
    color: COLORS.textSecondary,
    fontSize: 10,
    fontWeight: '700',
  },
  gridRow: { flexDirection: 'row', gap: 10, marginTop: 10 },
  card: {
    flex: 1,
    backgroundColor: COLORS.card,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 12,
    padding: 12,
  },
  cardLabel: { color: COLORS.muted, fontSize: 10, fontWeight: '700', letterSpacing: 0.5 },
  cardVal: { color: COLORS.text, fontSize: 17, fontWeight: '800', marginTop: 5 },
  cardSub: { color: COLORS.muted, fontSize: 11, marginTop: 5 },
  confBarBg: {
    height: 5,
    backgroundColor: COLORS.obsidian,
    borderRadius: 3,
    marginTop: 7,
    overflow: 'hidden',
  },
  confBarFill: { height: '100%', backgroundColor: COLORS.cyan },
  riskRow: { flexDirection: 'row', alignItems: 'center', gap: 6, marginTop: 6 },
  riskPill: { borderWidth: 1, borderRadius: 6, paddingHorizontal: 7, paddingVertical: 2 },
  riskText: { fontSize: 11, fontWeight: '800' },
  vadLabel: { color: COLORS.textSecondary, fontSize: 10, fontWeight: '700', flex: 1 },
  triggerText: { color: COLORS.cyan, fontSize: 12, fontWeight: '700', marginTop: 6 },
  gpsCoord: { color: COLORS.emerald, fontSize: 12.5, fontWeight: '700', marginTop: 6 },
  sosCard: {
    backgroundColor: COLORS.card,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 12,
    padding: 12,
    marginTop: 12,
  },
  sosBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: COLORS.crimson,
    borderRadius: 10,
    paddingVertical: 13,
    gap: 8,
  },
  sosBtnText: { color: '#FFFFFF', fontSize: 13.5, fontWeight: '800', letterSpacing: 0.4 },
  shakeRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginTop: 12,
    paddingTop: 10,
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
    gap: 10,
  },
  shakeTitle: { color: COLORS.text, fontSize: 13, fontWeight: '700' },
  shakeSub: { color: COLORS.muted, fontSize: 11, marginTop: 2 },
});
