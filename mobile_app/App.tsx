import React, { useCallback, useEffect, useState } from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { StatusBar as ExpoStatusBar } from 'expo-status-bar';
import { Ionicons } from '@expo/vector-icons';

import { BackgroundAudioScreen } from './src/screens/BackgroundAudioScreen';
import { LiveMonitorScreen } from './src/screens/LiveMonitorScreen';
import { SettingsScreen } from './src/screens/SettingsScreen';
import { TimelineScreen } from './src/screens/TimelineScreen';
import { DEFAULT_SETTINGS, loadSettings, saveSettings } from './src/services/storage';
import { COLORS } from './src/theme';
import type { AnalyzeChunkResponse, AppSettings, IncidentPin, IncidentSnapshot, TabKey } from './src/types';

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('monitor');
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [latestResponse, setLatestResponse] = useState<AnalyzeChunkResponse | null>(null);
  const [latestSnapshot, setLatestSnapshot] = useState<IncidentSnapshot | null>(null);
  const [incidentPins, setIncidentPins] = useState<IncidentPin[]>([]);
  const [timelineRefresh, setTimelineRefresh] = useState(0);

  useEffect(() => {
    loadSettings().then(setSettings);
  }, []);

  const handleUpdateSettings = useCallback((partial: Partial<AppSettings>) => {
    setSettings((prev) => {
      const next = { ...prev, ...partial };
      saveSettings(partial);
      return next;
    });
  }, []);

  const handleAnalysisResult = useCallback((res: AnalyzeChunkResponse) => {
    setLatestResponse(res);
    const nowIso = new Date().toISOString();

    if (res.enhanced_background_wav_b64 || res.raw_snippet_wav_b64) {
      setLatestSnapshot({ capturedAtIso: nowIso, response: res });
    }

    if (res.triggered && res.latitude !== null && res.longitude !== null) {
      setIncidentPins((prev) => [
        ...prev.slice(-29),
        {
          id: `${nowIso}_${res.ledger_entry_id ?? prev.length}`,
          latitude: res.latitude!,
          longitude: res.longitude!,
          triggerType: res.trigger_type,
          riskLevel: res.risk_level,
          environment: res.environment,
          timestamp: nowIso,
        },
      ]);
      setTimelineRefresh((n) => n + 1);
    }
  }, []);

  const tabs: { key: TabKey; label: string; icon: keyof typeof Ionicons.glyphMap }[] = [
    { key: 'monitor', label: 'Monitor', icon: 'shield-checkmark-outline' },
    { key: 'background', label: 'Bg Audio', icon: 'ear-outline' },
    { key: 'timeline', label: 'Timeline', icon: 'list-outline' },
    { key: 'settings', label: 'Settings', icon: 'settings-outline' },
  ];

  return (
    <SafeAreaProvider>
      <SafeAreaView style={styles.safeArea} edges={['top', 'left', 'right', 'bottom']}>
        <ExpoStatusBar style="light" />
      {/* Executive Header */}
      <View style={styles.header}>
        <View style={styles.brandCol}>
          <Text style={styles.brandTitle} numberOfLines={1}>
            SANATAN KALKI - Acoustic Truth
          </Text>
          <Text style={styles.brandSub} numberOfLines={1}>
            Mobile Forensic Ambient &amp; Safety Engine
          </Text>
        </View>
        <View style={styles.zeroVoiceBadge}>
          <Text style={styles.zeroVoiceText}>Zero-Voice</Text>
        </View>
      </View>

      {/* Active Screen Viewport */}
      <View style={styles.body}>
        {activeTab === 'monitor' && (
          <LiveMonitorScreen
            settings={settings}
            latestResponse={latestResponse}
            incidentPins={incidentPins}
            onAnalysisResult={handleAnalysisResult}
          />
        )}
        {activeTab === 'background' && (
          <BackgroundAudioScreen
            snapshot={latestSnapshot}
            settings={settings}
            onUpdateSettings={handleUpdateSettings}
          />
        )}
        {activeTab === 'timeline' && (
          <TimelineScreen settings={settings} refreshSignal={timelineRefresh} />
        )}
        {activeTab === 'settings' && (
          <SettingsScreen
            settings={settings}
            onUpdateSettings={handleUpdateSettings}
            onTamperSimulated={() => setTimelineRefresh((n) => n + 1)}
          />
        )}
      </View>

      {/* Bottom 4-Tab Navigation Bar */}
      <View style={styles.tabBar}>
        {tabs.map((tab) => {
          const isActive = activeTab === tab.key;
          return (
            <TouchableOpacity
              key={tab.key}
              style={[styles.tabItem, isActive && styles.tabItemActive]}
              onPress={() => setActiveTab(tab.key)}
              activeOpacity={0.75}
            >
              <Ionicons
                name={tab.icon}
                size={21}
                color={isActive ? COLORS.cyan : COLORS.muted}
              />
              <Text style={[styles.tabLabel, isActive && styles.tabLabelActive]}>
                {tab.label}
              </Text>
            </TouchableOpacity>
          );
        })}
      </View>
      </SafeAreaView>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: COLORS.obsidian,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: COLORS.card,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.border,
    paddingHorizontal: 14,
    paddingVertical: 10,
    gap: 10,
  },
  brandCol: {
    flex: 1,
    minWidth: 0,
  },
  brandTitle: { color: COLORS.text, fontSize: 15, fontWeight: '800', letterSpacing: 0.3 },
  brandSub: { color: COLORS.muted, fontSize: 10.5, marginTop: 1 },
  zeroVoiceBadge: {
    flexShrink: 0,
    backgroundColor: COLORS.emeraldDim,
    borderWidth: 1,
    borderColor: COLORS.emerald,
    borderRadius: 999,
    paddingHorizontal: 9,
    paddingVertical: 3,
  },
  zeroVoiceText: { color: COLORS.emerald, fontSize: 10, fontWeight: '800' },
  body: { flex: 1 },
  tabBar: {
    flexDirection: 'row',
    backgroundColor: COLORS.card,
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
    paddingBottom: 8,
    paddingTop: 6,
    paddingHorizontal: 6,
  },
  tabItem: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 5,
    borderRadius: 10,
  },
  tabItemActive: {
    backgroundColor: COLORS.cyanDim,
  },
  tabLabel: {
    color: COLORS.muted,
    fontSize: 10.5,
    fontWeight: '700',
    marginTop: 2,
  },
  tabLabelActive: {
    color: COLORS.cyan,
  },
});
