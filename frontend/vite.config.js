import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dev server proxies /api and /static to the Flask backend so the
// frontend can call relative URLs (e.g. fetch("/api/analyze")) both in
// dev and once built/served behind the same origin as the backend.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.VITE_BACKEND_URL || "http://localhost:5000",
        changeOrigin: true,
      },
      "/static": {
        target: process.env.VITE_BACKEND_URL || "http://localhost:5000",
        changeOrigin: true,
      },
    },
  },
});
