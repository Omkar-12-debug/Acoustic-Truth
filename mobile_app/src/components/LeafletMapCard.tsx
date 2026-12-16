import React, { useCallback, useEffect, useMemo, useRef } from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { WebView, type WebViewProps } from 'react-native-webview';
import { Ionicons } from '@expo/vector-icons';
import { COLORS } from '../theme';
import type { IncidentPin } from '../types';

interface WebViewHandle {
  injectJavaScript: (script: string) => void;
}

const TypedWebView = WebView as unknown as React.ComponentType<
  WebViewProps & { ref?: React.Ref<WebViewHandle> }
>;

interface Props {
  latitude: number | null;
  longitude: number | null;
  pins: IncidentPin[];
}

export const LeafletMapCard: React.FC<Props> = ({ latitude, longitude, pins }) => {
  const webViewRef = useRef<WebViewHandle>(null);

  const initialLat = latitude ?? 18.4575;
  const initialLon = longitude ?? 73.8508;

  // Render static dark Leaflet shell once; incremental updates flow cleanly via injectJavaScript
  const htmlContent = useMemo(
    () => `<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    html, body, #map { margin: 0; padding: 0; width: 100%; height: 100%; background: #0B0F19; }
    .leaflet-tile-pane {
      filter: invert(100%) hue-rotate(180deg) brightness(95%) contrast(90%);
    }
    .pulse-dot {
      width: 16px; height: 16px; border-radius: 50%;
      background: #06B6D4; border: 2px solid #F9FAFB;
      box-shadow: 0 0 0 rgba(6,182,212,0.7);
      animation: pulse 1.8s infinite;
    }
    @keyframes pulse {
      0% { box-shadow: 0 0 0 0 rgba(6, 182, 212, 0.75); }
      70% { box-shadow: 0 0 0 14px rgba(6, 182, 212, 0); }
      100% { box-shadow: 0 0 0 0 rgba(6, 182, 212, 0); }
    }
    .leaflet-control-attribution { font-size: 9px !important; background: rgba(11,15,25,0.78) !important; color: #9CA3AF !important; }
    .leaflet-control-attribution a { color: #06B6D4 !important; }
  </style>
</head>
<body>
  <div id="map"></div>
  <script>
    var currentLat = ${initialLat};
    var currentLon = ${initialLon};
    var map = L.map('map', { zoomControl: false }).setView([currentLat, currentLon], 16);

    var osmLayer = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; OpenStreetMap contributors'
    }).addTo(map);

    var userIcon = L.divIcon({ className: '', html: '<div class="pulse-dot"></div>', iconSize: [16, 16], iconAnchor: [8, 8] });
    var userMarker = L.marker([currentLat, currentLon], { icon: userIcon }).addTo(map);
    var pinsLayer = L.layerGroup().addTo(map);

    window.recenterMap = function(lat, lon) {
      var targetLat = (lat !== null && lat !== undefined && !isNaN(lat)) ? lat : currentLat;
      var targetLon = (lon !== null && lon !== undefined && !isNaN(lon)) ? lon : currentLon;
      map.setView([targetLat, targetLon], 16, { animate: true });
    };

    window.updateLiveMap = function(lat, lon, pins) {
      if (lat !== null && lon !== null && !isNaN(lat) && !isNaN(lon)) {
        currentLat = lat;
        currentLon = lon;
        userMarker.setLatLng([lat, lon]);
        map.setView([lat, lon], 16, { animate: true });
      }
      pinsLayer.clearLayers();
      if (Array.isArray(pins)) {
        pins.forEach(function(p) {
          var color = p.riskLevel === 'HIGH' ? '#EF4444' : '#F59E0B';
          var m = L.circleMarker([p.latitude, p.longitude], {
            radius: 7, fillColor: color, color: '#F9FAFB', weight: 1.5, opacity: 1, fillOpacity: 0.9
          });
          m.bindPopup('<b>' + p.triggerType + '</b><br/>' + p.environment + ' (' + p.riskLevel + ')');
          pinsLayer.addLayer(m);
        });
      }
    };
  </script>
</body>
</html>`,
    []
  );

  useEffect(() => {
    const payload = JSON.stringify(pins.slice(-20));
    const latArg = latitude !== null ? String(latitude) : 'null';
    const lonArg = longitude !== null ? String(longitude) : 'null';
    webViewRef.current?.injectJavaScript(
      `window.updateLiveMap && window.updateLiveMap(${latArg}, ${lonArg}, ${payload}); true;`
    );
  }, [latitude, longitude, pins]);

  const handleRecenter = useCallback(() => {
    const latArg = latitude !== null ? String(latitude) : 'null';
    const lonArg = longitude !== null ? String(longitude) : 'null';
    webViewRef.current?.injectJavaScript(
      `window.recenterMap && window.recenterMap(${latArg}, ${lonArg}); true;`
    );
  }, [latitude, longitude]);

  return (
    <View style={styles.container}>
      <View style={styles.headerRow}>
        <Text style={styles.title}>LIVE GEOSPATIAL SAFETY MAP</Text>
        <View style={styles.headerActions}>
          <Text style={styles.pinCount}>{pins.length} pins</Text>
          <TouchableOpacity style={styles.recenterBtn} onPress={handleRecenter} activeOpacity={0.75}>
            <Ionicons name="locate-outline" size={12} color={COLORS.cyan} />
            <Text style={styles.recenterText}>Recenter</Text>
          </TouchableOpacity>
        </View>
      </View>
      <View style={styles.webWrap}>
        <TypedWebView
          ref={webViewRef}
          source={{ html: htmlContent }}
          style={styles.webview}
          javaScriptEnabled={true}
          domStorageEnabled={true}
          originWhitelist={['*']}
          mixedContentMode="always"
          userAgent="SanatanKalkiAcousticTruth/3.0"
          scrollEnabled={false}
        />
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    backgroundColor: COLORS.card,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: COLORS.border,
    overflow: 'hidden',
    marginTop: 12,
  },
  headerRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.border,
  },
  title: {
    color: COLORS.muted,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.5,
  },
  headerActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  pinCount: {
    color: COLORS.cyan,
    fontSize: 11,
    fontWeight: '700',
  },
  recenterBtn: {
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
  recenterText: {
    color: COLORS.cyan,
    fontSize: 10.5,
    fontWeight: '700',
  },
  webWrap: {
    height: 195,
    width: '100%',
    backgroundColor: COLORS.obsidian,
  },
  webview: {
    flex: 1,
    backgroundColor: COLORS.obsidian,
  },
});
