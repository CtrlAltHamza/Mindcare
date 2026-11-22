import type { CapacitorConfig } from '@capacitor/cli';

// Copy to web/capacitor.config.ts.  cleartext:true allows http:// to your laptop on the demo hotspot;
// use HTTPS for anything beyond a LAN demo.
const config: CapacitorConfig = {
  appId: 'pk.edu.mindcare.app',
  appName: 'MindCare',
  webDir: 'build',            // use 'dist' if the web app is built with Vite
  server: { androidScheme: 'https', cleartext: true },
};
export default config;
