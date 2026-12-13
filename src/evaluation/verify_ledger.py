import os
import sys
import json
import argparse
from typing import Dict, Any, List, Optional, Tuple
import copy

# Ensure UTF-8 output on Windows consoles
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.efm.ledger import ZeroVoiceAuditLedger, SQLiteAuditLedger, GENESIS_HASH


class AuditLedgerVerifier:
    """
    Forensic Cryptographic Audit Ledger Verifier for Project SANATAN KALKI - Phase 6.
    Iteratively verifies HMAC-SHA256 signatures and cryptographic SHA-256 chain continuity.
    Detects any manipulation of environmental SPL, SNR, timestamps, or session IDs.
    """

    def __init__(self, key_path: str = "secret_key.bin"):
        self.key_path = key_path
        if not os.path.exists(key_path):
            raise FileNotFoundError(f"Cryptographic key file not found at: {key_path}")
        self.ledger_engine = ZeroVoiceAuditLedger(key_path=key_path, ledger_path="temp_unused.json")

    def verify_ledger(self, ledger_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validates an entire cryptographic audit trail.
        Returns detailed forensics including tampering location if corrupted.
        """
        if not ledger_records:
            return {
                "valid": True,
                "total_records": 0,
                "verified_records": 0,
                "tampered_index": None,
                "error_type": None,
                "message": "Audit ledger is empty (valid initial state)."
            }

        prev_hash = GENESIS_HASH

        for idx, record in enumerate(ledger_records):
            # 1. Zero-Voice policy check
            for forbidden in ZeroVoiceAuditLedger.FORBIDDEN_FIELDS:
                if forbidden in record:
                    return {
                        "valid": False,
                        "total_records": len(ledger_records),
                        "verified_records": idx,
                        "tampered_index": idx,
                        "error_type": "ZERO_VOICE_VIOLATION",
                        "message": f"Zero-Voice Policy Violation at record {idx}: forbidden field '{forbidden}' found!"
                    }

            # 2. Check previous hash pointer continuity
            recorded_prev_hash = record.get("previous_hash")
            if recorded_prev_hash != prev_hash:
                return {
                    "valid": False,
                    "total_records": len(ledger_records),
                    "verified_records": idx,
                    "tampered_index": idx,
                    "error_type": "CHAIN_HASH_MISMATCH",
                    "message": f"Hash Chain broken at record {idx}! Expected previous_hash '{prev_hash}', got '{recorded_prev_hash}'."
                }

            # 3. Verify HMAC-SHA256 cryptographic signature
            if not self.ledger_engine.verify_record(record):
                return {
                    "valid": False,
                    "total_records": len(ledger_records),
                    "verified_records": idx,
                    "tampered_index": idx,
                    "error_type": "SIGNATURE_VERIFICATION_FAILED",
                    "message": f"Cryptographic HMAC signature verification FAILED at record {idx}! Content was tampered."
                }

            # Advance expected hash pointer
            prev_hash = self.ledger_engine.compute_record_hash(record)

        return {
            "valid": True,
            "total_records": len(ledger_records),
            "verified_records": len(ledger_records),
            "tampered_index": None,
            "error_type": None,
            "message": f"ALL {len(ledger_records)} records cryptographically verified. Hash chain and signatures intact."
        }

    def verify_sqlite(self, db_path: str, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Verifies an SQLite audit ledger on disk."""
        if not os.path.exists(db_path):
            return {
                "valid": False,
                "total_records": 0,
                "verified_records": 0,
                "tampered_index": None,
                "error_type": "FILE_NOT_FOUND",
                "message": f"SQLite audit file not found: {db_path}"
            }
        try:
            sqlite_ledger = SQLiteAuditLedger(db_path=db_path, key_path=self.key_path)
            records = sqlite_ledger.get_all_records(user_id=user_id)
            valid, err = sqlite_ledger.verify_chain(user_id=user_id)
            if valid:
                return {
                    "valid": True,
                    "total_records": len(records),
                    "verified_records": len(records),
                    "tampered_index": None,
                    "error_type": None,
                    "message": f"ALL {len(records)} SQLite records cryptographically verified. Per-user hash chains and HMAC intact."
                }
            else:
                return {
                    "valid": False,
                    "total_records": len(records),
                    "verified_records": 0,
                    "tampered_index": 0,
                    "error_type": "CHAIN_OR_SIGNATURE_TAMPERED",
                    "message": err or "SQLite chain verification failed."
                }
        except Exception as e:
            return {
                "valid": False,
                "total_records": 0,
                "verified_records": 0,
                "tampered_index": None,
                "error_type": "SQLITE_ERROR",
                "message": f"Failed to verify SQLite audit ledger: {str(e)}"
            }

    def verify_file(self, file_path: str) -> Dict[str, Any]:
        """Verifies an audit ledger JSON or SQLite DB file on disk."""
        if not os.path.exists(file_path):
            return {
                "valid": False,
                "total_records": 0,
                "verified_records": 0,
                "tampered_index": None,
                "error_type": "FILE_NOT_FOUND",
                "message": f"Audit file not found: {file_path}"
            }

        if file_path.endswith(".db"):
            return self.verify_sqlite(file_path)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            records = data if isinstance(data, list) else data.get("records", [])
            return self.verify_ledger(records)
        except Exception as e:
            return {
                "valid": False,
                "total_records": 0,
                "verified_records": 0,
                "tampered_index": None,
                "error_type": "INVALID_JSON",
                "message": f"Failed to parse audit ledger JSON: {str(e)}"
            }

    def run_simulated_attack_test(
        self,
        base_records: List[Dict[str, Any]],
        target_index: int = 0,
        delta_db: float = 0.5
    ) -> Dict[str, Any]:
        """
        Simulates an unauthorized metadata tampering attack by subtly shifting
        ambient_spl_db by +0.5 dB and verifies that the verification engine
        pinpoints the corrupted record.
        """
        if not base_records:
            raise ValueError("Cannot run attack test on empty records.")

        idx = min(target_index, len(base_records) - 1)
        tampered_records = copy.deepcopy(base_records)

        orig_spl = tampered_records[idx].get("ambient_spl_db", 70.0)
        tampered_records[idx]["ambient_spl_db"] = round(orig_spl + delta_db, 2)

        verif_result = self.verify_ledger(tampered_records)

        detected = (not verif_result["valid"]) and (verif_result["tampered_index"] == idx)
        return {
            "attack_type": f"Subtle Decibel Tampering (+{delta_db} dB at record {idx})",
            "tampered_record_index": idx,
            "original_ambient_spl_db": orig_spl,
            "tampered_ambient_spl_db": tampered_records[idx]["ambient_spl_db"],
            "tamper_detected": detected,
            "verification_output": verif_result
        }


def main():
    parser = argparse.ArgumentParser(description="Cryptographic Audit Ledger Verification Tool")
    parser.add_argument("--log_file", type=str, default=os.path.join("exports", "logs", "audit_trail.json"), help="Path to audit ledger JSON file")
    parser.add_argument("--key_file", type=str, default="secret_key.bin", help="Path to secret HMAC key binary")
    parser.add_argument("--test_attack", action="store_true", help="Run simulated tampering attack test (+0.5 dB injection)")
    args = parser.parse_args()

    print("==================================================================")
    print("  SANATAN KALKI - AUDIT LEDGER CRYPTOGRAPHIC VERIFIER")
    print("==================================================================")
    print(f"Log File: {args.log_file}")
    print(f"Key File: {args.key_file}\n")

    verifier = AuditLedgerVerifier(key_path=args.key_file)
    result = verifier.verify_file(args.log_file)

    if result["valid"]:
        print(f"[STATUS: VERIFIED] {result['message']}")
    else:
        print(f"[STATUS: TAMPERED / INVALID] {result['message']}")
        print(f"  Error Type:     {result['error_type']}")
        print(f"  Tampered Index: {result['tampered_index']}")

    if args.test_attack:
        print("\n--- Running Simulated Tampering Attack Test ---")
        try:
            with open(args.log_file, "r", encoding="utf-8") as f:
                records = json.load(f)
            records = records if isinstance(records, list) else records.get("records", [])
            attack_res = verifier.run_simulated_attack_test(records, target_index=0, delta_db=0.5)
            print(f"Tamper Injection: {attack_res['attack_type']}")
            print(f"Tamper Detected:  {attack_res['tamper_detected']} (Expected: True)")
            print(f"Identified Index: {attack_res['verification_output']['tampered_index']}")
        except Exception as e:
            print(f"Attack test failed: {e}")


if __name__ == "__main__":
    main()
