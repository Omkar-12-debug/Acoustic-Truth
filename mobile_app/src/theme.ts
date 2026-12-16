export const COLORS = {
  obsidian: '#0B0F19',
  card: '#111827',
  cardElevated: '#161F31',
  border: '#1F2937',
  cyan: '#06B6D4',
  cyanDim: 'rgba(6, 182, 212, 0.14)',
  emerald: '#10B981',
  emeraldDim: 'rgba(16, 185, 129, 0.14)',
  amber: '#F59E0B',
  amberDim: 'rgba(245, 158, 11, 0.14)',
  crimson: '#EF4444',
  crimsonDim: 'rgba(239, 68, 68, 0.16)',
  text: '#F9FAFB',
  textSecondary: '#D1D5DB',
  muted: '#9CA3AF',
} as const;

export function getRiskColor(risk: string): string {
  switch (risk?.toUpperCase()) {
    case 'HIGH':
      return COLORS.crimson;
    case 'MEDIUM':
      return COLORS.amber;
    default:
      return COLORS.emerald;
  }
}

export function getRiskBg(risk: string): string {
  switch (risk?.toUpperCase()) {
    case 'HIGH':
      return COLORS.crimsonDim;
    case 'MEDIUM':
      return COLORS.amberDim;
    default:
      return COLORS.emeraldDim;
  }
}
