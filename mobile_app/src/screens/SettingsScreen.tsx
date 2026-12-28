import React, { useEffect, useState } from 'react';
import { ScrollView, StyleSheet, Text, TextInput, TouchableOpacity, View } from 'react-native';
import * as Clipboard from 'expo-clipboard';
import { Ionicons } from '@expo/vector-icons';

import { checkHealth, simulateGpsTamper } from '../services/api';
import { detectExpoHostIp } from '../services/storage';
import { COLORS } from '../theme';
import type { AppSettings, HealthResponse } from '../types';

interface Props {
  settings: AppSettings;
  onUpdateSettings: (partial: Partial<AppSettings>) => void;
  onTamperSimulated: () => void;
}

const HOTSPOT_PREFIXES = ['10.x.x.x', '192.168.43.x', '192.168.137.x', '172.20.10.x'];

export const SettingsScreen: React.FC<Props> = ({
  settings,
  onUpdateSettings,
  onTamperSimulated,
}) => {
  const [urlInput, setUrlInput] = useState(settings.serverUrl);
  const [userInput, setUserInput] = useState(settings.userId);
  const [healthInfo, setHealthInfo] = useState<{ data: HealthResponse; latencyMs: number } | null>(
    null
  );
  const [connMsg, setConnMsg] = useState<string | null>(null);
  const [demoExpanded, setDemoExpanded] = useState(false);
  const [tamperStatus, setTamperStatus] = useState<string | null>(null);

  useEffect(() => {
    setUrlInput(settings.serverUrl);
  }, [settings.serverUrl]);

  useEffect(() => {
    setUserInput(settings.userId);
  }, [settings.userId]);

  const handleAutoDetect = () => {
    const host = detectExpoHostIp();
    if (host) {
      const detectedUrl = `http://${host}:8000`;
      setUrlInput(detectedUrl);
      onUpdateSettings({ serverUrl: detectedUrl });
      setConnMsg(`Auto-detected from Expo Metro: ${detectedUrl}`);
    } else {
      setConnMsg(
        "Expo Metro host not available as a LAN IP (using Tunnel?). Run 'ipconfig' on laptop and enter IPv4 manually."
      );
    }
  };

  const handlePasteFromClipboard = async () => {
    try {
      const raw = await Clipboard.getStringAsync();
      const cleaned = raw.trim().replace(/\/+$/, '');
      if (!cleaned) {
        setConnMsg('Clipboard is empty. Copy your FastAPI LAN or Cloudflare URL first.');
        return;
      }
      if (cleaned.includes('*')) {
        setConnMsg(
          'Clipboard contains a wildcard (*) placeholder (e.g., https://*.trycloudflare.com). Copy the exact active tunnel URL instead.'
        );
        return;
      }
      if (!/^https?:\/\//i.test(cleaned)) {
        setConnMsg(`Invalid URL in clipboard: "${cleaned}". Expected http:// or https://`);
        return;
      }
      setUrlInput(cleaned);
      onUpdateSettings({ serverUrl: cleaned });
      setConnMsg(`Pasted & saved: ${cleaned}`);
    } catch (err) {
      setConnMsg(
        `Clipboard read failed: ${err instanceof Error ? err.message : 'Permission denied'}`
      );
    }
  };

  const handleSave = () => {
    onUpdateSettings({
      serverUrl: urlInput.trim().replace(/\/+$/, ''),
      userId: userInput.trim() || 'omkar_phone_demo',
    });
    setConnMsg('Saved locally in AsyncStorage.');
  };

  const handleTestConnection = async () => {
    const cleanUrl = urlInput.trim().replace(/\/+$/, '');
    if (cleanUrl.includes('.x')) {
      setHealthInfo(null);
      setConnMsg("Replace '.x' with your laptop's actual Wi-Fi IPv4 last octet from 'ipconfig'.");
      return;
    }
    onUpdateSettings({ serverUrl: cleanUrl, userId: userInput.trim() || 'omkar_phone_demo' });
    setConnMsg('Testing /health (8s timeout)...');
    try {
      const { health, latencyMs } = await checkHealth(cleanUrl);
      setHealthInfo({ data: health, latencyMs });
      setConnMsg(`Connected in ${latencyMs} ms • WAL: ${health.wal_mode.toUpperCase()}`);
    } catch (err) {
      setHealthInfo(null);
      setConnMsg(`Connection failed: ${err instanceof Error ? err.message : 'Unreachable'}`);
    }
  };

  const handleSimulateTamper = async () => {
    setTamperStatus('Mutating SQLite GPS latitude...');
    try {
      const res = await simulateGpsTamper(urlInput.trim(), userInput.trim(), 'latitude');
      setTamperStatus(
        res.chain_valid
          ? 'Chain still valid'
          : `TAMPER CAUGHT on record #${res.mutated_record_id}: ${res.error}`
      );
      onTamperSimulated();
    } catch (err) {
      setTamperStatus(err instanceof Error ? err.message : 'Tamper simulation failed');
    }
  };

  return (
    <ScrollView style={styles.screen} contentContainerStyle={styles.content}>
      <Text style={styles.title}>Connection &amp; Demo Settings</Text>
      <Text style={styles.sub}>
        Connect to local LAN FastAPI server or Cloudflare Quick Tunnel (persisted cleanly offline).
      </Text>

      <View style={styles.card}>
        <View style={styles.labelRow}>
          <Text style={styles.label}>BACKEND SERVER URL</Text>
          <TouchableOpacity
            style={styles.pasteBtn}
            onPress={handlePasteFromClipboard}
            activeOpacity={0.75}
          >
            <Ionicons name="clipboard-outline" size={12} color={COLORS.cyan} />
            <Text style={styles.pasteBtnText}>Paste from Clipboard</Text>
          </TouchableOpacity>
        </View>
        <TextInput
          style={styles.input}
          value={urlInput}
          onChangeText={setUrlInput}
          placeholder="http://192.168.1.100:8000 or https://xxxx.trycloudflare.com"
          placeholderTextColor={COLORS.muted}
          autoCapitalize="none"
          autoCorrect={false}
        />

        <View style={styles.hintBox}>
          <Ionicons name="information-circle-outline" size={14} color={COLORS.cyan} />
          <Text style={styles.hintText}>
            Tip: Run &apos;ipconfig&apos; on your laptop and enter your Wi-Fi IPv4 (e.g.,
            http://192.168.43.x:8000 or http://192.168.137.x:8000).
          </Text>
        </View>

        <View style={styles.chipRow}>
          <TouchableOpacity style={styles.autoDetectBtn} onPress={handleAutoDetect} activeOpacity={0.75}>
            <Ionicons name="flash-outline" size={12} color={COLORS.emerald} />
            <Text style={styles.autoDetectText}>Auto-Detect from Expo</Text>
          </TouchableOpacity>
          {HOTSPOT_PREFIXES.map((prefix) => {
            const presetUrl = `http://${prefix}:8000`;
            const isSelected = urlInput.trim() === presetUrl;
            return (
              <TouchableOpacity
                key={prefix}
                style={[styles.prefixChip, isSelected && styles.prefixChipActive]}
                onPress={() => setUrlInput(presetUrl)}
                activeOpacity={0.75}
              >
                <Text style={[styles.prefixChipText, isSelected && styles.prefixChipTextActive]}>
                  {prefix}
                </Text>
              </TouchableOpacity>
            );
          })}
        </View>

        <Text style={[styles.label, { marginTop: 12 }]}>USER ID (MULTI-USER SQLITE WAL)</Text>
        <TextInput
          style={styles.input}
          value={userInput}
          onChangeText={setUserInput}
          placeholder="omkar_phone_demo"
          placeholderTextColor={COLORS.muted}
          autoCapitalize="none"
          autoCorrect={false}
        />

        <View style={styles.btnRow}>
          <TouchableOpacity style={styles.saveBtn} onPress={handleSave} activeOpacity={0.8}>
            <Text style={styles.saveBtnText}>Save Config</Text>
          </TouchableOpacity>
          <TouchableOpacity style={styles.testBtn} onPress={handleTestConnection} activeOpacity={0.8}>
            <Text style={styles.testBtnText}>Test Connection</Text>
          </TouchableOpacity>
        </View>

        {connMsg && (
          <View style={styles.statusBox}>
            <Text style={styles.statusText}>{connMsg}</Text>
            {healthInfo && (
              <Text style={styles.detailText}>
                Engine v{healthInfo.data.version} • Active Users: {healthInfo.data.active_engine_count} •
                Models: {Object.keys(healthInfo.data.model_sizes_kb).join(', ') || 'Loaded'}
              </Text>
            )}
          </View>
        )}
      </View>

      {/* Collapsible Demo Simulation Panel */}
      <View style={styles.card}>
        <TouchableOpacity
          style={styles.collapseHeader}
          onPress={() => setDemoExpanded((v) => !v)}
          activeOpacity={0.8}
        >
          <Text style={styles.collapseTitle}>Demo Simulation Tools (Classroom Tamper Proof)</Text>
          <Ionicons
            name={demoExpanded ? 'chevron-up' : 'chevron-down'}
            size={18}
            color={COLORS.cyan}
          />
        </TouchableOpacity>

        {demoExpanded && (
          <View style={{ marginTop: 10 }}>
            <Text style={styles.helperText}>
              Mutates the latest GPS latitude directly inside SQLite without re-signing HMAC-SHA256,
              turning the Timeline integrity banner crimson.
            </Text>
            <TouchableOpacity style={styles.tamperBtn} onPress={handleSimulateTamper} activeOpacity={0.8}>
              <Ionicons name="skull-outline" size={18} color={COLORS.crimson} />
              <Text style={styles.tamperBtnText}>Simulate GPS Tamper Check</Text>
            </TouchableOpacity>
            {tamperStatus && <Text style={styles.tamperMsg}>{tamperStatus}</Text>}
          </View>
        )}
      </View>
    </ScrollView>
  );
};

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: COLORS.obsidian },
  content: { padding: 14, paddingBottom: 28 },
  title: { color: COLORS.text, fontSize: 18, fontWeight: '800' },
  sub: { color: COLORS.muted, fontSize: 12, marginTop: 3 },
  card: {
    backgroundColor: COLORS.card,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 12,
    padding: 14,
    marginTop: 14,
  },
  label: { color: COLORS.muted, fontSize: 10.5, fontWeight: '700', letterSpacing: 0.5 },
  labelRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  pasteBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: COLORS.cyanDim,
    borderWidth: 1,
    borderColor: COLORS.cyan,
    borderRadius: 6,
    paddingHorizontal: 8,
    paddingVertical: 3,
  },
  pasteBtnText: {
    color: COLORS.cyan,
    fontSize: 10.5,
    fontWeight: '700',
  },
  input: {
    backgroundColor: COLORS.obsidian,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 8,
    color: COLORS.text,
    paddingHorizontal: 11,
    paddingVertical: 9,
    marginTop: 6,
    fontSize: 13,
  },
  hintBox: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 6,
    backgroundColor: COLORS.obsidian,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 8,
    paddingHorizontal: 9,
    paddingVertical: 7,
    marginTop: 8,
  },
  hintText: {
    flex: 1,
    color: COLORS.textSecondary,
    fontSize: 11,
    lineHeight: 15,
  },
  chipRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 7,
    marginTop: 8,
  },
  autoDetectBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: COLORS.emeraldDim,
    borderWidth: 1,
    borderColor: COLORS.emerald,
    borderRadius: 999,
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  autoDetectText: {
    color: COLORS.emerald,
    fontSize: 11,
    fontWeight: '800',
  },
  prefixChip: {
    backgroundColor: COLORS.obsidian,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 999,
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  prefixChipActive: {
    backgroundColor: COLORS.cyanDim,
    borderColor: COLORS.cyan,
  },
  prefixChipText: {
    color: COLORS.muted,
    fontSize: 11,
    fontWeight: '700',
  },
  prefixChipTextActive: {
    color: COLORS.cyan,
  },
  btnRow: { flexDirection: 'row', gap: 10, marginTop: 14 },
  saveBtn: {
    flex: 1,
    backgroundColor: COLORS.cardElevated,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 9,
    paddingVertical: 11,
    alignItems: 'center',
  },
  saveBtnText: { color: COLORS.text, fontSize: 13, fontWeight: '700' },
  testBtn: {
    flex: 1,
    backgroundColor: COLORS.cyan,
    borderRadius: 9,
    paddingVertical: 11,
    alignItems: 'center',
  },
  testBtnText: { color: '#0B0F19', fontSize: 13, fontWeight: '800' },
  statusBox: {
    backgroundColor: COLORS.obsidian,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 8,
    padding: 10,
    marginTop: 12,
  },
  statusText: { color: COLORS.cyan, fontSize: 12, fontWeight: '700' },
  detailText: { color: COLORS.muted, fontSize: 11, marginTop: 4 },
  collapseHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  collapseTitle: { color: COLORS.text, fontSize: 13.5, fontWeight: '700' },
  helperText: { color: COLORS.muted, fontSize: 11.5, lineHeight: 16 },
  tamperBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: COLORS.crimsonDim,
    borderWidth: 1,
    borderColor: COLORS.crimson,
    borderRadius: 9,
    paddingVertical: 11,
    marginTop: 10,
    gap: 8,
  },
  tamperBtnText: { color: COLORS.crimson, fontSize: 13, fontWeight: '800' },
  tamperMsg: { color: COLORS.amber, fontSize: 11.5, marginTop: 8, fontWeight: '600' },
});
