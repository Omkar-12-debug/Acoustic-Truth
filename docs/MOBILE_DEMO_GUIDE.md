# SANATAN KALKI – Acoustic Truth: Mobile Deployment & Demo Playbook

This guide explains how to launch the complete mobile-to-backend safety pipeline over college Wi-Fi, hotspot, or mobile data using free, open-source tools (**FastAPI**, **Cloudflare Quick Tunnel**, and **Expo Go**).

---

## 1. Pre-Demo Startup Checklist (3 Terminals)

Open 3 separate PowerShell terminals inside the project root (`Acoustic Truth/`):

1. **Terminal 1 — FastAPI + WebSocket Backend Engine:**
   ```powershell
   .\scripts\start_backend.ps1
   ```
   - Prints your local LAN URL (`http://<LOCAL_IP>:8000`) and Swagger docs (`http://127.0.0.1:8000/docs`).
   - Verify `/health` responds `{"status": "online"}`.

2. **Terminal 2 — Cloudflare Quick Tunnel (Zero Login / Zero Domain):**
   ```powershell
   .\scripts\start_tunnel.ps1
   ```
   - Copies a public HTTPS endpoint (`https://<random>.trycloudflare.com`) directly to `http://127.0.0.1:8000`.
   - *(If `cloudflared` is missing, install once via `winget install --id Cloudflare.cloudflared`.)*

3. **Terminal 3 — Expo React Native Mobile Client:**
   ```powershell
   .\scripts\start_mobile.ps1
   ```
   - Launches `npx expo start --tunnel` (pass `-LanOnly` if phone & PC are on the same unrestricted Wi-Fi).
   - Scan the QR code with the free **Expo Go** app on Android or iOS.
   - Open the **Settings** tab -> paste the `https://*.trycloudflare.com` URL -> tap **Test Connection** (`CONNECTED` + latency ms).

---

## 2. 5-Minute Live Professor Walkthrough

1. **Live Telemetry & Circular RAM Privacy Proof (`Monitor` Tab):**
   - Show the live pulsing cyan marker on the dark **OpenStreetMap + Leaflet** map and the top status pill (`10s RAM • ~640 KB • Zero Disk`).
   - Tap **START PROTECTION** to begin streaming continuous `2.0 s` microphone windows + live GPS locks.

2. **Instant Speech-Onset Mid-Meeting Classification (`Monitor` Tab):**
   - Stay quiet for 3–4 seconds (`QUIET_INDOOR`, ~35–45 dBA), then play street/transit audio from another device (or step into a noisy corridor) and speak one short sentence.
   - Demonstrate that `SPEECH_ONSET` triggers **immediately** on the first spoken words, logging `(latitude, longitude)` and classifying the noisy environment without waiting for recording stop.

3. **Priority Background Noise Enhancement (`Bg Audio` Tab):**
   - Switch to **Bg Audio** (positioned as Priority #1).
   - Tap **Play Enhanced Background** vs. **Play Raw Capture** so evaluators immediately hear foreground speech suppressed while distant ambient surroundings (vehicles, alerts, chatter) are amplified clearly.
   - Adjust **Ambient Gain Boost (`+0..+18 dB`)** and **Speech Suppression (`0.50..1.00`)** live.

4. **Silent Panic / Acoustic Distress Detection (`Monitor` Tab):**
   - Clap sharply or trigger a loud impulse **without speaking** (`VAD == False`), OR tap **SILENT SOS (CAPTURE SURROUNDINGS)** / shake the phone 3× (`Shake-to-SOS`).
   - Show `ACOUSTIC_DISTRESS` / `MANUAL_SOS` with `HIGH` risk pill capturing the `5.0 s` pre-event lookback slice from the circular ring buffer.

5. **Tamper-Evident GPS Forensic Timeline (`Timeline` & `Settings` Tabs):**
   - Open **Timeline** -> pull to refresh -> show `HMAC-SHA256 CHAIN VERIFIED`, exact `Lat, Lon`, **View on Map**, and `Zero Raw Voice Stored`.
   - Optionally open **Settings -> Demo Simulation Tools -> Simulate GPS Tamper Check** to mutate a SQLite row in place and prove **Timeline** immediately flags `TAMPERING DETECTED`.

---

## 3. Standalone Installable Android APK (Optional Preview Build)

When moving from **Expo Go** to a standalone `.apk` installer for phones without Expo Go:
```powershell
cd mobile_app
npx eas-cli login
npx eas-cli build -p android --profile preview
```
