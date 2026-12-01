/// <reference types="vite/client" />
export const API_BASE = (import.meta.env.VITE_API_BASE_URL ||
  (import.meta.env.DEV && !import.meta.env.TEST ? 'http://localhost:8000' : '/api')).replace(/\/$/, '')
