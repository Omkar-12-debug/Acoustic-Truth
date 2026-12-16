export type TabKey = 'monitor' | 'background' | 'timeline' | 'settings';

export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH';

export interface AnalyzeChunkResponse {
  triggered: boolean;
  trigger_type: string;
  risk_level: RiskLevel;
  environment: string;
  confidence: number;
  class_probabilities: Record<string, number>;
  vad_active: boolean;
  ambient_spl_db: number;
  peak_spl_db?: number;
  snr_db: number;
  vocal_activity_ratio: number;
  latitude: number | null;
  longitude: number | null;
  location_accuracy_m: number | null;
  gps_displacement_m?: number;
  ledger_entry_id: number | null;
  hmac_signature: string | null;
  buffer_kb: number;
  buffer_valid_seconds?: number;
  bnem_telemetry?: {
    agc_applied_gain_db?: number;
    speech_attenuation_db?: number;
    background_spl_db?: number;
    bg_peak_dbfs?: number;
    mode?: string;
    spatial_null_active?: boolean;
  } | null;
  enhanced_background_wav_b64: string | null;
  raw_snippet_wav_b64: string | null;
}

export interface IncidentSnapshot {
  capturedAtIso: string;
  response: AnalyzeChunkResponse;
}

export interface IncidentPin {
  id: string;
  latitude: number;
  longitude: number;
  triggerType: string;
  riskLevel: RiskLevel;
  environment: string;
  timestamp: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  model_sizes_kb: Record<string, number>;
  active_users: string[];
  active_engine_count: number;
  buffer_capacity_per_user_kb: number;
  total_buffer_kb: number;
  wal_mode: string;
}

export interface AuditRecord {
  id: number;
  user_id: string;
  timestamp: string;
  environment: string;
  confidence: number;
  ambient_spl_db: number;
  snr_db: number;
  vocal_activity_ratio: number;
  latitude: number | null;
  longitude: number | null;
  location_accuracy_m: number | null;
  trigger_type: string;
  risk_level: RiskLevel;
  status_flag: string;
  previous_hash: string;
  hmac_signature: string;
}

export interface LogsResponse {
  user_id: string;
  count: number;
  chain_valid: boolean;
  error: string | null;
  records: AuditRecord[];
}

export interface VerifyResponse {
  user_id: string;
  chain_valid: boolean;
  error: string | null;
  total_records: number;
}

export interface TamperResponse {
  user_id: string;
  mutated_record_id: number;
  mutated_field: string;
  new_value: unknown;
  chain_valid: boolean;
  error: string | null;
}

export interface AppSettings {
  serverUrl: string;
  userId: string;
  ambientGainDb: number;
  speechSuppression: number;
}
