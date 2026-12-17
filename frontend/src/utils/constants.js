// Both the Vite dev server (via server.proxy) and a production build
// served behind the same origin as the Flask backend can use relative
// paths, so no absolute base URL is needed by default. Override with
// VITE_API_BASE_URL if the frontend and backend are deployed separately.
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "";

export const DEFAULT_TOP_K = 5;
export const MAX_UPLOAD_MB = 16;
