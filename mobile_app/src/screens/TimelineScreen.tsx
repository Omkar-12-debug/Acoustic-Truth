import React, { useCallback, useEffect, useState } from 'react';
import {
  FlatList,
  Linking,
  RefreshControl,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';

import { fetchUserLogs, verifyUserChain } from '../services/api';
import { COLORS, getRiskBg, getRiskColor } from '../theme';
import type { AppSettings, AuditRecord } from '../types';

interface Props {
  settings: AppSettings;
  refreshSignal: number;
}

export const TimelineScreen: React.FC<Props> = ({ settings, refreshSignal }) => {
  const [records, setRecords] = useState<AuditRecord[]>([]);
  const [chainValid, setChainValid] = useState<boolean>(true);
  const [chainError, setChainError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const loadLogs = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchUserLogs(settings.serverUrl, settings.userId);
      setRecords([...data.records].reverse());
      setChainValid(data.chain_valid);
      setChainError(data.error);
    } catch (err) {
      setChainError(err instanceof Error ? err.message : 'Failed to load logs');
    } finally {
      setLoading(false);
    }
  }, [settings.serverUrl, settings.userId]);

  useEffect(() => {
    loadLogs();
  }, [loadLogs, refreshSignal]);

  const handleVerify = async () => {
    setLoading(true);
    try {
      const res = await verifyUserChain(settings.serverUrl, settings.userId);
      setChainValid(res.chain_valid);
      setChainError(res.error);
    } catch (err) {
      setChainError(err instanceof Error ? err.message : 'Verification request failed');
    } finally {
      setLoading(false);
    }
  };

  const openOsmMap = (lat: number, lon: number) => {
    const url = `https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=17/${lat}/${lon}`;
    Linking.openURL(url).catch(() => {});
  };

  return (
    <View style={styles.screen}>
      {/* Top Integrity Banner */}
      <View
        style={[
          styles.banner,
          {
            backgroundColor: chainValid ? COLORS.emeraldDim : COLORS.crimsonDim,
            borderColor: chainValid ? COLORS.emerald : COLORS.crimson,
          },
        ]}
      >
        <View style={{ flex: 1 }}>
          <View style={styles.bannerHeader}>
            <Ionicons
              name={chainValid ? 'shield-checkmark' : 'warning'}
              size={18}
              color={chainValid ? COLORS.emerald : COLORS.crimson}
            />
            <Text
              style={[
                styles.bannerTitle,
                { color: chainValid ? COLORS.emerald : COLORS.crimson },
              ]}
            >
              {chainValid
                ? `HMAC-SHA256 CHAIN VERIFIED (${records.length} records)`
                : 'TAMPERING DETECTED IN AUDIT LEDGER'}
            </Text>
          </View>
          {chainError && <Text style={styles.bannerError}>{chainError}</Text>}
        </View>

        <TouchableOpacity style={styles.verifyBtn} onPress={handleVerify} activeOpacity={0.8}>
          <Text style={styles.verifyBtnText}>Verify Chain</Text>
        </TouchableOpacity>
      </View>

      <FlatList
        data={records}
        keyExtractor={(item) => String(item.id)}
        contentContainerStyle={styles.listContent}
        refreshControl={
          <RefreshControl refreshing={loading} onRefresh={loadLogs} tintColor={COLORS.cyan} />
        }
        ListEmptyComponent={
          <Text style={styles.emptyText}>
            No cryptographic incident records yet for user "{settings.userId}". Pull to refresh.
          </Text>
        }
        renderItem={({ item }) => (
          <View style={styles.card}>
            <View style={styles.cardTop}>
              <Text style={styles.envTitle}>
                {item.environment} ({Math.round(item.confidence * 100)}%)
              </Text>
              <View
                style={[
                  styles.riskPill,
                  { backgroundColor: getRiskBg(item.risk_level), borderColor: getRiskColor(item.risk_level) },
                ]}
              >
                <Text style={[styles.riskText, { color: getRiskColor(item.risk_level) }]}>
                  {item.trigger_type} • {item.risk_level}
                </Text>
              </View>
            </View>

            <Text style={styles.metaText}>
              {item.timestamp} • SPL: {item.ambient_spl_db.toFixed(1)} dBA • VAR:{' '}
              {(item.vocal_activity_ratio * 100).toFixed(1)}%
            </Text>

            <View style={styles.gpsRow}>
              <Text style={styles.gpsText}>
                {item.latitude !== null && item.longitude !== null
                  ? `GPS: ${item.latitude.toFixed(6)}, ${item.longitude.toFixed(6)}`
                  : 'GPS: Not Attached'}
              </Text>
              {item.latitude !== null && item.longitude !== null && (
                <TouchableOpacity
                  style={styles.mapBtn}
                  onPress={() => openOsmMap(item.latitude!, item.longitude!)}
                >
                  <Ionicons name="map-outline" size={13} color={COLORS.cyan} />
                  <Text style={styles.mapBtnText}>View on Map</Text>
                </TouchableOpacity>
              )}
            </View>

            <View style={styles.hmacRow}>
              <Text style={styles.zeroVoice}>Zero Raw Voice Stored</Text>
              <Text style={styles.hmacText}>HMAC: {item.hmac_signature.slice(0, 18)}...</Text>
            </View>
          </View>
        )}
      />
    </View>
  );
};

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: COLORS.obsidian },
  banner: {
    flexDirection: 'row',
    alignItems: 'center',
    borderWidth: 1,
    borderRadius: 12,
    margin: 14,
    marginBottom: 6,
    padding: 12,
    gap: 10,
  },
  bannerHeader: { flexDirection: 'row', alignItems: 'center', gap: 6 },
  bannerTitle: { fontSize: 12.5, fontWeight: '800', flexShrink: 1 },
  bannerError: { color: COLORS.textSecondary, fontSize: 11, marginTop: 4 },
  verifyBtn: {
    backgroundColor: COLORS.card,
    borderWidth: 1,
    borderColor: COLORS.cyan,
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 7,
  },
  verifyBtnText: { color: COLORS.cyan, fontSize: 11.5, fontWeight: '800' },
  listContent: { padding: 14, paddingTop: 6, paddingBottom: 28 },
  emptyText: { color: COLORS.muted, fontSize: 12.5, textAlign: 'center', marginTop: 36 },
  card: {
    backgroundColor: COLORS.card,
    borderWidth: 1,
    borderColor: COLORS.border,
    borderRadius: 12,
    padding: 12,
    marginBottom: 10,
  },
  cardTop: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', gap: 6 },
  envTitle: { color: COLORS.cyan, fontSize: 14, fontWeight: '800' },
  riskPill: { borderWidth: 1, borderRadius: 6, paddingHorizontal: 7, paddingVertical: 2 },
  riskText: { fontSize: 10, fontWeight: '800' },
  metaText: { color: COLORS.textSecondary, fontSize: 11.5, marginTop: 6 },
  gpsRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginTop: 7,
  },
  gpsText: { color: COLORS.emerald, fontSize: 11.5, fontWeight: '600' },
  mapBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: COLORS.cyanDim,
    borderRadius: 6,
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  mapBtnText: { color: COLORS.cyan, fontSize: 11, fontWeight: '700' },
  hmacRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginTop: 8,
    paddingTop: 7,
    borderTopWidth: 1,
    borderTopColor: COLORS.border,
  },
  zeroVoice: { color: COLORS.emerald, fontSize: 10.5, fontWeight: '700' },
  hmacText: { color: COLORS.muted, fontSize: 10.5, fontFamily: 'monospace' },
});
