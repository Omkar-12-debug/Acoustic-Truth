import React from 'react';
import { StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import { COLORS } from '../theme';

interface Props {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  unit?: string;
  precision?: number;
  accentColor?: string;
  onChange: (nextVal: number) => void;
}

export const GainStepperSlider: React.FC<Props> = ({
  label,
  value,
  min,
  max,
  step,
  unit = '',
  precision = 0,
  accentColor = COLORS.cyan,
  onChange,
}) => {
  const ratio = Math.max(0, Math.min(1, (value - min) / (max - min || 1)));

  const update = (next: number) => {
    const clamped = Math.max(min, Math.min(max, next));
    onChange(Number(clamped.toFixed(precision)));
  };

  return (
    <View style={styles.wrap}>
      <View style={styles.topRow}>
        <Text style={styles.label}>{label}</Text>
        <Text style={[styles.valueText, { color: accentColor }]}>
          {value.toFixed(precision)}
          {unit}
        </Text>
      </View>

      <View style={styles.controlRow}>
        <TouchableOpacity
          style={styles.stepBtn}
          onPress={() => update(value - step)}
          activeOpacity={0.75}
        >
          <Text style={styles.stepText}>−</Text>
        </TouchableOpacity>

        <View style={styles.trackBg}>
          <View style={[styles.trackFill, { width: `${ratio * 100}%`, backgroundColor: accentColor }]} />
        </View>

        <TouchableOpacity
          style={styles.stepBtn}
          onPress={() => update(value + step)}
          activeOpacity={0.75}
        >
          <Text style={styles.stepText}>+</Text>
        </TouchableOpacity>
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  wrap: {
    marginTop: 10,
  },
  topRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 6,
  },
  label: {
    color: COLORS.textSecondary,
    fontSize: 12,
    fontWeight: '600',
  },
  valueText: {
    fontSize: 13,
    fontWeight: '700',
  },
  controlRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  stepBtn: {
    width: 34,
    height: 30,
    borderRadius: 8,
    backgroundColor: COLORS.cardElevated,
    borderWidth: 1,
    borderColor: COLORS.border,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stepText: {
    color: COLORS.text,
    fontSize: 16,
    fontWeight: '700',
  },
  trackBg: {
    flex: 1,
    height: 8,
    borderRadius: 4,
    backgroundColor: COLORS.obsidian,
    borderWidth: 1,
    borderColor: COLORS.border,
    overflow: 'hidden',
  },
  trackFill: {
    height: '100%',
    borderRadius: 4,
  },
});
