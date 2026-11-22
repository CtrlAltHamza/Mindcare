# Android app (N1) — Capacitor wrapper around the React app

**Prerequisites:** Node 18/20, JDK 17, Android Studio (SDK 34), a phone with USB debugging (or an emulator).

```powershell
cd web
python ..\scripts\apply_web_patches.py --src src      # API base URL + honest privacy copy (once)
npm install @capacitor/core @capacitor/cli @capacitor/android
copy ..\android\capacitor.config.ts .                  # edit webDir if you use Vite (dist)
npm run build
npx cap add android
npx cap sync android
npx cap open android                                   # Android Studio: Run > Run 'app'
```

**AndroidManifest.xml** (`android/app/src/main/AndroidManifest.xml`) must contain:
```xml
<uses-permission android:name="android.permission.INTERNET" />
<uses-permission android:name="android.permission.CAMERA" />
<uses-permission android:name="android.permission.RECORD_AUDIO" />
<uses-permission android:name="android.permission.MODIFY_AUDIO_SETTINGS" />
```

**Point the app at your laptop (same Wi-Fi / phone hotspot):**
1. Find the laptop IP (`ipconfig` -> IPv4, e.g. 192.168.43.10). Start the backend (`python backend/app.py` listens on 0.0.0.0:5000).
2. Windows firewall: allow inbound TCP 5000 for Python.
3. In the app Settings (task N2) call `setApiBase('http://192.168.43.10:5000/api')` — or build with `REACT_APP_API_BASE=http://192.168.43.10:5000/api`.
4. Test from the phone browser first: `http://192.168.43.10:5000/api/health` must return JSON.

**Acceptance for N1:** debug APK installs; app opens; Settings shows backend `/health` = healthy.
Camera/microphone prompts must appear on first use (verify on a real device — WebView behaviour differs per Android version).
Plan B if the build blocks you for more than a day: deploy the web app and use Chrome -> "Add to Home screen" (PWA).
