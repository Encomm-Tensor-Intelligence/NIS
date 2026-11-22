import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const CONTROL = process.env.NIS_CONTROL_URL || "http://127.0.0.1:7331";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": { target: CONTROL, changeOrigin: true, ws: true },
      "/v1": { target: CONTROL, changeOrigin: true },
    },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 1200 },
  base: "/ui/",
});
