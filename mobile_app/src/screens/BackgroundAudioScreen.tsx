import React, { useEffect, useRef } from 'react';
import { ScrollView, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { useAudioPlayer, useAudioPlayerStatus } from 'expo-audio';
import { File, Paths } from 'expo-file-system';
import { Ionicons } from '@expo/vector-icons';

import { GainStepperSlider } from '../components/GainStepperSlider';
import { COLORS, getRiskBg, getRiskColor } from '../theme';
import type { AppSettings, IncidentSnapshot } from '../types';

interface Props {
  snapshot: IncidentSnapshot | null;
  settings: AppSettings;
  onUpdateSettings: (partial: Partial<AppSettings>) => void;
}

export const BackgroundAudioScreen: React.FC<Props> = ({
  snapshot,
  settings,
  onUpdateSettings,
}) => {
  const bgPlayer = useAudioPlayer(null);
  const rawPlayer = useAudioPlayer(null);
  const bgStatus = useAudioPlayerStatus(bgPlayer);
  const rawStatus = useAudioPlayerStatus(rawPlayer);

  const bgCacheFileRef = useRef<File | null>(null);
  const rawCacheFileRef = useRef<File | null>(null);

  const cleanupTempFiles = () => {
    try {
      if (bgCacheFileRef.current?.exists) bgCacheFileRef.current.delete();
    } catch {
      // ignore cleanup errors
    }
    try {
      if (rawCacheFileRef.current?.exists) rawCacheFileRef.current.delete();
    } catch {
      // ignore cleanup errors
    }
    bgCacheFileRef.current = null;
    rawCacheFileRef.current = null;
  };

  // Write transient cache playback WAVs whenever a new snapshot arrives, wiping previous cache
  useEffect(() => {
    let active = true;
    const loadBuffers = async () => {
      cleanupTempFiles();
      if (!snapshot) return;

      const { enhanced_background_wav_b64, raw_snippet_wav_b64 } = snapshot.response;
      if (enhanced_background_wav_b64) {
        const bgFile = new File(Paths.cache, `bnem_bg_${Date.now()}.wav`);
        bgFile.create({ overwrite: true });
        await bgFile.write(enhanced_background_wav_b64, { encoding: 'base64' });
        if (!active) {
          if (bgFile.exists) bgFile.delete();
          return;
        }
        bgCacheFileRef.current = bgFile;
        bgPlayer.replace({ uri: bgFile.uri });
      }
      if (raw_snippet_wav_b64) {
        const rawFile = new File(Paths.cache, `bnem_raw_${Date.now()}.wav`);
        rawFile.create({ overwrite: true });
        await rawFile.write(raw_snippet_wav_b64, { encoding: 'base64' });
        if (!active) {
          if (rawFile.exists) rawFile.delete();
          return;
        }
        rawCacheFileRef.current = rawFile;
        rawPlayer.replace({ uri: rawFile.uri });
      }
    };
    loadBuffers();

    return () => {
      active = false;
      cleanupTempFiles();
    };
  }, [snapshot, bgPlayer, rawPlayer]);

  const togglePlay = async (which: 'bg' | 'raw') => {
    const target = which === 'bg' ? bgPlayer : rawPlayer;
    const other = which === 'bg' ? rawPlayer : bgPlayer;
    const st = which === 'bg' ? bgStatus : rawStatus;
    if (other.playing) {
      other.pause();
    }
    if (st.playing) {
      target.pause();
    } else {
      if (st.didJustFinish) {
        await target.seekTo(0);
      }
      target.play();
    }
  };

  const res = snapshot?.response;
  const risk = res?.risk_level || 'LOW';
  const agcGain = res?.bnem_telemetry?.agc_applied_gain_db;
  const speechSuppDb = res?.bnem_telemetry?.speech_attenuation_db;

  return (
    <ScrollView style={styles.screen} contentContainerStyle={styles.content}>
      <Text style={styles.headerTitle}>Forensic Background Audio Inspector</Text>
      <Text style={styles.headerSub}>
        Priority Ambient Isolation (Complementary DC-CRN + Forward Spatial Null + Adaptive AGC)
      </Text>

      {/* Latest Incident Metadata Card */}
      <View style={styles.metaCard}>
        {res ? (
          <>
            <View style={styles.metaTopRow}>
              <Text style={styles.metaEnv}>{res.environment}</Text>
              <View style={[styles.riskBadge, { backgroundColor: getRiskBg(risk), borderColor: getRiskColor(risk) }]}>
                <Text style={[styles.riskText, { color: getRiskColor(risk) }]}>
                  {res.trigger_type} • {risk}
                </Text>
              </View>
            </View>
            <Text style={styles.metaDetail}>
              Captured: {new Date(snapshot.capturedAtIso).toLocaleTimeString()} • Ambient SPL:{' '}
              {res.ambient_spl_db.toFixed(1)} dBA
            </Text>
            <Text style={styles.metaDetail}>
              GPS Pin:{' '}
              {res.latitude !== null && res.longitude !== null
                ? `${res.latitude.toFixed(6)}, ${res.longitude.toFixed(6)}`
                : 'No GPS Fix'}
            </Text>
          </>
        ) : (
          <Text style={styles.emptyMeta}>
            No audio snapshot captured yet. Start Protection or press Silent SOS in the Monitor tab.
          </Text>
        )}
      </View>

      {/* PRIMARY HIGHLIGHTED CARD (TOP): ENHANCED BACKGROUND NOISE */}
      <View style={styles.primaryCard}>
        <View style={styles.badgeHeader}>
          <Text style={styles.primaryBadge}>PRIORITY #1 • ISOLATED SURROUNDINGS</Text>
          {agcGain !== undefined && (
            <Text style={styles.telemetryChip}>+{agcGain.toFixed(1)} dB AGC</Text>
          )}
        </View>
        <Text style={styles.playerTitle}>Enhanced Background Noise</Text>
        <Text style={styles.playerDesc}>
          Foreground voice attenuated ({speechSuppDb !== undefined ? `-${speechSuppDb.toFixed(1)} dB` : 'active'}) while low-level sirens, footsteps, vehicles &amp; alarms are boosted.
        </Text>

        <TouchableOpacity
          style={[styles.playBtnPrimary, !res?.enhanced_background_wav_b64 && styles.disabledBtn]}
          disabled={!res?.enhanced_background_wav_b64}
          onPress={() => togglePlay('bg')}
          activeOpacity={0.8}
        >
          <Ionicons
            name={bgStatus.playing ? 'pause-circle' : 'play-circle'}
            size={28}
            color="#0B0F19"
          />
          <Text style={styles.playBtnPrimaryText}>
            {bgStatus.playing ? 'Pause Enhanced Background' : 'Play Enhanced Background'}
          </Text>
        </TouchableOpacity>

        {/* Interactive BNEM Gain & Suppression Controls */}
        <GainStepperSlider
          label="Ambient Gain Boost"
          value={settings.ambientGainDb}
          min={0}
          max={18}
          step={2}
          unit=" dB"
          precision={0}
          accentColor={COLORS.cyan}
          onChange={(v) => onUpdateSettings({ ambientGainDb: v })}
        />
        <GainStepperSlider
          label="Foreground Speech Suppression"
          value={settings.speechSuppression}
          min={0.5}
          max={1.0}
          step={0.05}
          precision={2}
          accentColor={COLORS.emerald}
          onChange={(v) => onUpdateSettings({ speechSuppression: v })}
        />
      </View>

      {/* SECONDARY COMPARISON CARD (BELOW): RAW CAPTURE SNIPPET */}
      <View style={styles.secondaryCard}>
        <Text style={styles.secondaryBadge}>A/B REFERENCE • ORIGINAL RAW CAPTURE</Text>
        <Text style={styles.secondaryTitle}>Original Raw Snippet</Text>
        <Text style={styles.playerDesc}>
          Unprocessed smartphone microphone capture from the 10s transient ring buffer for direct A/B comparison.
        </Text>

        <TouchableOpacity
          style={[styles.playBtnSecondary, !res?.raw_snippet_wav_b64 && styles.disabledBtn]}
          disabled={!res?.raw_snippet_wav_b64}
          onPress={() => togglePlay('raw')}
          activeOpacity={0.8}
        >
          <Ionicons
            name={rawStatus.playing ? 'pause-circle' : 'play-circle'}
            size={24}
            color={COLORS.text}
          />
          <Text style={styles.playBtnSecondaryText}>
            {rawStatus.playing ? 'Pause Raw Capture' : 'Play Raw Capture'}
          </Text>
        </TouchableOpacity>
      </View>
    </ScrollView>
  );
};

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: COLORS.obsidian },
  content: { padding: 14, paddingBottom: 28 },
  headerTitle: { color: COLORS.text, fontSize: 18, fontWeight: '800' },
  headerSub: { color: COLORS.muted, fontSize: 12, marginTop: 3 },
  metaCard: {
    backgroundColor: COLORS.card,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 12,
    padding: 12,
    marginTop: 12,
  },
  metaTopRow: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  metaEnv: { color: COLORS.cyan, fontSize: 15, fontWeight: '800' },
  riskBadge: { borderWidth: 1, borderRadius: 6, paddingHorizontal: 8, paddingVertical: 3 },
  riskText: { fontSize: 10.5, fontWeight: '800' },
  metaDetail: { color: COLORS.textSecondary, fontSize: 11.5, marginTop: 5 },
  emptyMeta: { color: COLORS.muted, fontSize: 12, fontStyle: 'italic' },
  primaryCard: {
    backgroundColor: COLORS.cardElevated,
    borderWidth: 1.5,
    borderColor: COLORS.cyan,
    borderRadius: 14,
    padding: 14,
    marginTop: 14,
  },
  badgeHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  primaryBadge: { color: COLORS.cyan, fontSize: 10.5, fontWeight: '800', letterSpacing: 0.5 },
  telemetryChip: { color: COLORS.emerald, fontSize: 11, fontWeight: '800' },
  playerTitle: { color: COLORS.text, fontSize: 16, fontWeight: '800', marginTop: 6 },
  playerDesc: { color: COLORS.muted, fontSize: 11.5, marginTop: 4, lineHeight: 16 },
  playBtnPrimary: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: COLORS.cyan,
    borderRadius: 10,
    paddingVertical: 11,
    marginTop: 12,
    gap: 8,
  },
  playBtnPrimaryText: { color: '#0B0F19', fontSize: 14, fontWeight: '800' },
  secondaryCard: {
    backgroundColor: COLORS.card,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 12,
    padding: 14,
    marginTop: 14,
  },
  secondaryBadge: { color: COLORS.muted, fontSize: 10, fontWeight: '700', letterSpacing: 0.5 },
  secondaryTitle: { color: COLORS.text, fontSize: 15, fontWeight: '700', marginTop: 4 },
  playBtnSecondary: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: COLORS.cardElevated,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 10,
    paddingVertical: 10,
    marginTop: 10,
    gap: 8,
  },
  playBtnSecondaryText: { color: COLORS.text, fontSize: 13.5, fontWeight: '700' },
  disabledBtn: { opacity: 0.45 },
});
