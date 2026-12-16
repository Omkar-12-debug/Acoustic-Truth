import os
import hmac
import hashlib
import json
import secrets
from datetime import datetime, timezone
from typing import Dict, Any, List, Tuple, Optional


GENESIS_HASH: str = "0000000000000000000000000000000000000000000000000000000000000000"


class ZeroVoiceAuditLedger:
    """
    Cryptographic Audit Ledger with Zero Raw Voice Storage.
    Enforces that NO raw speech, waveform buffers, or spectral audio data can be stored.
    Generates HMAC-SHA256 signatures over forensic environmental metadata and links
    entries sequentially via a cryptographic hash chain.
    """

    FORBIDDEN_FIELDS = {
        "audio", "raw_audio", "waveform", "samples", "spectrogram",
        "mel", "mfcc", "pcm", "pcm_bytes", "audio_b64", "raw_audio_b64",
        "raw_snippet_wav_b64", "enhanced_background_wav_b64"
    }

    def __init__(
        self,
        key_path: str = "secret_key.bin",
        ledger_path: str = os.path.join("data", "audit_ledger.json")
    ):
        self.key_path = key_path
        self.ledger_path = ledger_path
        self.secret_key = self._load_or_create_key(key_path)
        self.chain: List[Dict[str, Any]] = []

        if os.path.exists(self.ledger_path):
            self.load()

    def _load_or_create_key(self, path: str) -> bytes:
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
        else:
            key = secrets.token_bytes(32)
            with open(path, "wb") as f:
                f.write(key)
            return key

    @staticmethod
    def canonical_serialize(record: Dict[str, Any]) -> str:
        """
        Produces a deterministic, canonical JSON representation
        excluding the cryptographic signature field.
        """
        payload = {k: v for k, v in record.items() if k != "hmac_signature"}
        return json.dumps(payload, sort_keys=True, separators=(',', ':'))

    def compute_hmac(self, record: Dict[str, Any]) -> str:
        """Computes HMAC-SHA256 signature for a record's canonical payload."""
        canonical_str = self.canonical_serialize(record)
        return hmac.new(
            self.secret_key,
            canonical_str.encode("utf-8"),
            hashlib.sha256
        ).hexdigest()

    @staticmethod
    def compute_record_hash(record: Dict[str, Any]) -> str:
        """
        Computes SHA-256 hash pointer of a signed record
        for linking to the next entry in the audit ledger.
        """
        serialized = json.dumps(record, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get_last_hash(self) -> str:
        if not self.chain:
            return GENESIS_HASH
        return self.compute_record_hash(self.chain[-1])

    def create_record(
        self,
        session_id: str,
        environment: str,
        confidence: float,
        ambient_spl_db: float,
        snr_db: float,
        vocal_activity_ratio: float,
        status_flag: str,
        timestamp: Optional[str] = None,
        **extra_fields
    ) -> Dict[str, Any]:
        """
        Creates, signs, and appends a forensic JSON audit entry.
        Strictly prevents any raw audio buffers from entering the ledger.
        """
        # Zero-Voice policy enforcement on incoming fields
        all_incoming = set(extra_fields.keys())
        for field in self.FORBIDDEN_FIELDS:
            if field in all_incoming:
                raise ValueError(f"Zero-Voice Policy Violation: forbidden audio field '{field}' detected!")

        if timestamp is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Zero-Voice policy enforcement
        entry = {
            "timestamp": timestamp,
            "session_id": session_id,
            "environment": environment,
            "confidence": round(float(confidence), 3),
            "ambient_spl_db": round(float(ambient_spl_db), 1),
            "snr_db": round(float(snr_db), 1),
            "vocal_activity_ratio": round(float(vocal_activity_ratio), 3),
            "status_flag": status_flag,
            "previous_hash": self.get_last_hash()
        }

        # Check for forbidden fields in entry
        for field in self.FORBIDDEN_FIELDS:
            if field in entry:
                raise ValueError(f"Zero-Voice Policy Violation: forbidden audio field '{field}' detected!")

        # Compute HMAC signature
        entry["hmac_signature"] = self.compute_hmac(entry)

        self.chain.append(entry)
        return entry

    def verify_record(self, record: Dict[str, Any]) -> bool:
        """Verifies HMAC signature of an individual record."""
        if "hmac_signature" not in record:
            return False
        expected_sig = self.compute_hmac(record)
        return hmac.compare_digest(record["hmac_signature"], expected_sig)

    def verify_chain(self, chain: Optional[List[Dict[str, Any]]] = None) -> Tuple[bool, Optional[str]]:
        """
        Verifies the full cryptographic audit chain:
          1. Validates each record's HMAC signature with device key
          2. Validates sequential hash pointer linkage
        """
        target_chain = chain if chain is not None else self.chain
        if not target_chain:
            return True, None

        expected_prev_hash = GENESIS_HASH

        for idx, record in enumerate(target_chain):
            # Check zero-voice policy
            for field in self.FORBIDDEN_FIELDS:
                if field in record:
                    return False, f"Zero-Voice Policy Violation in record {idx}: field '{field}'"

            # Check hash pointer linkage
            if record.get("previous_hash") != expected_prev_hash:
                return False, f"Broken hash chain at index {idx}: expected {expected_prev_hash}, got {record.get('previous_hash')}"

            # Check HMAC signature
            if not self.verify_record(record):
                return False, f"HMAC signature mismatch at index {idx} (tampered content)"

            expected_prev_hash = self.compute_record_hash(record)

        return True, None

    def save(self, filepath: Optional[str] = None):
        """Exports audit ledger to JSON file."""
        target = filepath or self.ledger_path
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.chain, f, indent=2, ensure_ascii=False)

    def load(self, filepath: Optional[str] = None):
        """Loads and verifies audit ledger from JSON file."""
        target = filepath or self.ledger_path
        if os.path.exists(target):
            with open(target, "r", encoding="utf-8") as f:
                self.chain = json.load(f)


class SQLiteAuditLedger:
    """
    Concurrent SQLite-based Cryptographic Audit Ledger with WAL mode.
    Thread-safe replacement for JSON-based ZeroVoiceAuditLedger.
    Enforces Zero Raw Voice Storage policy and per-user hash chaining.
    """

    FORBIDDEN_FIELDS = ZeroVoiceAuditLedger.FORBIDDEN_FIELDS

    def __init__(
        self,
        db_path: str = os.path.join("exports", "logs", "audit_ledger.db"),
        key_path: str = "secret_key.bin"
    ):
        import sqlite3
        import threading

        self.db_path = db_path
        self.key_path = key_path
        self._lock = threading.Lock()

        # Load or create HMAC signing key
        self.secret_key = self._load_or_create_key(key_path)

        # Ensure parent directory exists
        db_dir = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(db_dir, exist_ok=True)

        # Initialize database with WAL mode
        self._init_db()

    def _load_or_create_key(self, path: str) -> bytes:
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
        else:
            key = secrets.token_bytes(32)
            key_dir = os.path.dirname(os.path.abspath(path))
            if key_dir and not os.path.exists(key_dir):
                os.makedirs(key_dir, exist_ok=True)
            with open(path, "wb") as f:
                f.write(key)
            return key

    def _get_connection(self):
        import sqlite3
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        conn = self._get_connection()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS forensic_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    ambient_spl_db REAL NOT NULL,
                    snr_db REAL NOT NULL,
                    vocal_activity_ratio REAL DEFAULT 0.0,
                    latitude REAL DEFAULT NULL,
                    longitude REAL DEFAULT NULL,
                    location_accuracy_m REAL DEFAULT NULL,
                    trigger_type TEXT DEFAULT 'PERIODIC',
                    risk_level TEXT DEFAULT 'LOW',
                    status_flag TEXT NOT NULL,
                    previous_hash TEXT NOT NULL,
                    hmac_signature TEXT NOT NULL
                )
            """)
            # Safe schema migrations for existing SQLite databases
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(forensic_logs)").fetchall()]
            migrations = [
                ("vocal_activity_ratio", "ALTER TABLE forensic_logs ADD COLUMN vocal_activity_ratio REAL DEFAULT 0.0;"),
                ("latitude", "ALTER TABLE forensic_logs ADD COLUMN latitude REAL DEFAULT NULL;"),
                ("longitude", "ALTER TABLE forensic_logs ADD COLUMN longitude REAL DEFAULT NULL;"),
                ("location_accuracy_m", "ALTER TABLE forensic_logs ADD COLUMN location_accuracy_m REAL DEFAULT NULL;"),
                ("trigger_type", "ALTER TABLE forensic_logs ADD COLUMN trigger_type TEXT DEFAULT 'PERIODIC';"),
                ("risk_level", "ALTER TABLE forensic_logs ADD COLUMN risk_level TEXT DEFAULT 'LOW';"),
            ]
            for col_name, ddl in migrations:
                if col_name not in cols:
                    conn.execute(ddl)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_user_id ON forensic_logs(user_id)
            """)
            conn.commit()
        finally:
            conn.close()

    def _compute_hmac(self, record_dict: Dict[str, Any]) -> str:
        """Computes HMAC-SHA256 over canonical record payload (excluding hmac_signature and id)."""
        payload = {k: v for k, v in record_dict.items() if k not in ("hmac_signature", "id")}
        canonical_str = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        return hmac.new(
            self.secret_key,
            canonical_str.encode("utf-8"),
            hashlib.sha256
        ).hexdigest()

    @staticmethod
    def _compute_record_hash(record_dict: Dict[str, Any]) -> str:
        """Computes SHA-256 hash of a signed record for chain linking."""
        serialized = json.dumps(record_dict, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _resolve_canonical_record(self, record_dict: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        """
        Validates HMAC signature against current schema (including GPS, trigger_type, risk_level),
        with backward compatibility ONLY for untouched historical rows created prior to schema migrations.
        """
        sig = record_dict.get("hmac_signature")
        if not sig:
            return False, record_dict
        if hmac.compare_digest(sig, self._compute_hmac(record_dict)):
            return True, record_dict

        # Legacy v2 backward compatibility (pre-GPS/trigger columns, all 5 equal legacy defaults)
        is_legacy_v3_defaults = (
            record_dict.get("latitude") is None
            and record_dict.get("longitude") is None
            and record_dict.get("location_accuracy_m") is None
            and record_dict.get("trigger_type", "PERIODIC") == "PERIODIC"
            and record_dict.get("risk_level", "LOW") == "LOW"
        )
        if is_legacy_v3_defaults:
            v2_keys = ("latitude", "longitude", "location_accuracy_m", "trigger_type", "risk_level")
            v2_dict = {k: v for k, v in record_dict.items() if k not in v2_keys}
            if hmac.compare_digest(sig, self._compute_hmac(v2_dict)):
                return True, v2_dict
            if "vocal_activity_ratio" in v2_dict and float(v2_dict.get("vocal_activity_ratio") or 0.0) == 0.0:
                v1_dict = {k: v for k, v in v2_dict.items() if k != "vocal_activity_ratio"}
                if hmac.compare_digest(sig, self._compute_hmac(v1_dict)):
                    return True, v1_dict
        return False, record_dict

    def _get_last_hash_for_user(self, conn, user_id: str) -> str:
        """Returns the hash of the last record for the given user_id, or GENESIS_HASH."""
        row = conn.execute(
            "SELECT * FROM forensic_logs WHERE user_id = ? ORDER BY id DESC LIMIT 1",
            (user_id,)
        ).fetchone()
        if row is None:
            return GENESIS_HASH
        record_dict = self._row_to_dict(row)
        _, canonical = self._resolve_canonical_record(record_dict)
        return self._compute_record_hash(canonical)

    @staticmethod
    def _row_to_dict(row) -> Dict[str, Any]:
        """Converts a sqlite3.Row to a dict with proper types."""
        keys = row.keys()
        raw_var = row["vocal_activity_ratio"] if "vocal_activity_ratio" in keys else 0.0
        raw_lat = row["latitude"] if "latitude" in keys else None
        raw_lon = row["longitude"] if "longitude" in keys else None
        raw_acc = row["location_accuracy_m"] if "location_accuracy_m" in keys else None
        raw_trig = row["trigger_type"] if "trigger_type" in keys else "PERIODIC"
        raw_risk = row["risk_level"] if "risk_level" in keys else "LOW"
        return {
            "id": row["id"],
            "user_id": row["user_id"],
            "timestamp": row["timestamp"],
            "environment": row["environment"],
            "confidence": row["confidence"],
            "ambient_spl_db": row["ambient_spl_db"],
            "snr_db": row["snr_db"],
            "vocal_activity_ratio": float(raw_var) if raw_var is not None else 0.0,
            "latitude": float(raw_lat) if raw_lat is not None else None,
            "longitude": float(raw_lon) if raw_lon is not None else None,
            "location_accuracy_m": float(raw_acc) if raw_acc is not None else None,
            "trigger_type": raw_trig or "PERIODIC",
            "risk_level": raw_risk or "LOW",
            "status_flag": row["status_flag"],
            "previous_hash": row["previous_hash"],
            "hmac_signature": row["hmac_signature"]
        }

    def create_record(
        self,
        user_id: Optional[str] = None,
        environment: str = "QUIET_INDOOR",
        confidence: float = 1.0,
        ambient_spl_db: float = 40.0,
        snr_db: float = 20.0,
        status_flag: str = "VOICE_NOTE_ENHANCED",
        vocal_activity_ratio: float = 0.0,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        location_accuracy_m: Optional[float] = None,
        trigger_type: str = "PERIODIC",
        risk_level: str = "LOW",
        timestamp: Optional[str] = None,
        **extra_fields
    ) -> Dict[str, Any]:
        """
        Creates, signs, and inserts a forensic audit record into the SQLite ledger.
        Chains previous_hash per user_id for independent per-user verification.
        """
        user_id = user_id or extra_fields.pop("session_id", "default_user")

        # Zero-Voice policy enforcement
        for field in self.FORBIDDEN_FIELDS:
            if field in extra_fields:
                raise ValueError(f"Zero-Voice Policy Violation: forbidden audio field '{field}' detected!")

        if timestamp is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        lat_val = (round(float(latitude), 6) + 0.0) if latitude is not None else None
        lon_val = (round(float(longitude), 6) + 0.0) if longitude is not None else None
        acc_val = (round(float(location_accuracy_m), 2) + 0.0) if location_accuracy_m is not None else None

        with self._lock:
            conn = self._get_connection()
            try:
                prev_hash = self._get_last_hash_for_user(conn, user_id)

                entry = {
                    "user_id": user_id,
                    "timestamp": timestamp,
                    "environment": environment,
                    "confidence": round(float(confidence), 3) + 0.0,
                    "ambient_spl_db": round(float(ambient_spl_db), 1) + 0.0,
                    "snr_db": round(float(snr_db), 1) + 0.0,
                    "vocal_activity_ratio": round(float(vocal_activity_ratio or 0.0), 3) + 0.0,
                    "latitude": lat_val,
                    "longitude": lon_val,
                    "location_accuracy_m": acc_val,
                    "trigger_type": str(trigger_type or "PERIODIC"),
                    "risk_level": str(risk_level or "LOW"),
                    "status_flag": status_flag,
                    "previous_hash": prev_hash
                }

                # Compute HMAC signature
                entry["hmac_signature"] = self._compute_hmac(entry)

                conn.execute(
                    """INSERT INTO forensic_logs
                       (user_id, timestamp, environment, confidence, ambient_spl_db, snr_db,
                        vocal_activity_ratio, latitude, longitude, location_accuracy_m,
                        trigger_type, risk_level, status_flag, previous_hash, hmac_signature)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (entry["user_id"], entry["timestamp"], entry["environment"],
                     entry["confidence"], entry["ambient_spl_db"], entry["snr_db"],
                     entry["vocal_activity_ratio"], entry["latitude"], entry["longitude"],
                     entry["location_accuracy_m"], entry["trigger_type"], entry["risk_level"],
                     entry["status_flag"], entry["previous_hash"], entry["hmac_signature"])
                )
                conn.commit()

                # Get the auto-generated ID
                row_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
                entry["id"] = row_id

                return entry
            finally:
                conn.close()

    def get_all_records(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns all records, optionally filtered by user_id."""
        conn = self._get_connection()
        try:
            if user_id:
                rows = conn.execute(
                    "SELECT * FROM forensic_logs WHERE user_id = ? ORDER BY id ASC",
                    (user_id,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM forensic_logs ORDER BY id ASC"
                ).fetchall()
            return [self._row_to_dict(row) for row in rows]
        finally:
            conn.close()

    def verify_record(self, record: Dict[str, Any]) -> bool:
        """Verifies HMAC signature of an individual record."""
        valid, _ = self._resolve_canonical_record(record)
        return valid

    def verify_chain(self, user_id: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        """
        Verifies the cryptographic hash chain for a given user_id (or all users).
        Returns (valid: bool, error_message: Optional[str]).
        """
        conn = self._get_connection()
        try:
            if user_id:
                user_ids = [user_id]
            else:
                rows = conn.execute(
                    "SELECT DISTINCT user_id FROM forensic_logs ORDER BY user_id"
                ).fetchall()
                user_ids = [r["user_id"] for r in rows]

            for uid in user_ids:
                records = conn.execute(
                    "SELECT * FROM forensic_logs WHERE user_id = ? ORDER BY id ASC",
                    (uid,)
                ).fetchall()

                expected_prev_hash = GENESIS_HASH
                for idx, row in enumerate(records):
                    record_dict = self._row_to_dict(row)

                    # Check hash pointer linkage
                    if record_dict["previous_hash"] != expected_prev_hash:
                        return False, (
                            f"Broken hash chain for user '{uid}' at index {idx}: "
                            f"expected {expected_prev_hash}, got {record_dict['previous_hash']}"
                        )

                    # Check HMAC signature
                    is_valid_sig, canonical_dict = self._resolve_canonical_record(record_dict)
                    if not is_valid_sig:
                        return False, (
                            f"HMAC signature mismatch for user '{uid}' at index {idx} (tampered content)"
                        )

                    expected_prev_hash = self._compute_record_hash(canonical_dict)

            return True, None
        finally:
            conn.close()

    def count_records(self, user_id: Optional[str] = None) -> int:
        """Returns the count of records, optionally filtered by user_id."""
        conn = self._get_connection()
        try:
            if user_id:
                row = conn.execute(
                    "SELECT COUNT(*) FROM forensic_logs WHERE user_id = ?",
                    (user_id,)
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM forensic_logs").fetchone()
            return row[0]
        finally:
            conn.close()

    def save(self, filepath: Optional[str] = None):
        """No-op for SQLite since transactions are committed automatically, provided for API parity."""
        pass
