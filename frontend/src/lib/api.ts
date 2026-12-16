import axios, { AxiosError, InternalAxiosRequestConfig } from 'axios';
import { useAuthStore } from '@/stores/auth-store';

interface CustomAxiosRequestConfig extends InternalAxiosRequestConfig {
  _retry?: boolean;
}

export const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1';

const LOGOUT_PATH = '/auth/logout';
const REFRESH_PATH = '/auth/refresh';
const SESSION_CALL_TIMEOUT_MS = 3000;

export const apiClient = axios.create({
  baseURL: API_BASE,
  headers: {
    'Content-Type': 'application/json',
  },
  withCredentials: true,
});

apiClient.interceptors.request.use(
  (config: InternalAxiosRequestConfig) => {
    const token = useAuthStore.getState().accessToken;
    if (token && config.headers) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

let refreshInFlight: Promise<string> | null = null;

/**
 * Rotate the session via the HttpOnly refresh cookie and store the new access token.
 * Single-flight: concurrent callers (parallel 401s, chat stream + API) share one request.
 * Rejects when no valid session exists; callers decide whether to log out.
 */
export function refreshSession(): Promise<string> {
  refreshInFlight ??= axios
    .post<{ access_token: string }>(`${API_BASE}${REFRESH_PATH}`, null, {
      withCredentials: true,
      timeout: SESSION_CALL_TIMEOUT_MS,
    })
    .then(({ data }) => {
      useAuthStore.getState().setAccessToken(data.access_token);
      return data.access_token;
    })
    .finally(() => {
      refreshInFlight = null;
    });
  return refreshInFlight;
}

apiClient.interceptors.response.use(
  (response) => response,
  async (error: AxiosError) => {
    const originalRequest = error.config as CustomAxiosRequestConfig | undefined;

    // Logout must never trigger a refresh (avoids recursion); the caller handles failure.
    if (!originalRequest || originalRequest.url === LOGOUT_PATH) return Promise.reject(error);

    if (error.response?.status === 401 && !originalRequest._retry) {
      originalRequest._retry = true;
      try {
        const token = await refreshSession();
        if (originalRequest.headers) originalRequest.headers.Authorization = `Bearer ${token}`;
        return apiClient(originalRequest);
      } catch {
        useAuthStore.getState().logout();
      }
    }

    return Promise.reject(error);
  }
);

const isUnauthorized = (error: unknown): boolean =>
  axios.isAxiosError(error) && error.response?.status === 401;

/**
 * User-initiated sign-out. Revokes ALL of the user's refresh tokens server-side
 * (POST /auth/logout), which also clears the refresh cookie. Best-effort: never throws;
 * callers clear local state regardless. If the access token has expired, the session is
 * refreshed once and logout is retried.
 */
export async function signOutEverywhere(): Promise<void> {
  try {
    await apiClient.post(LOGOUT_PATH, undefined, { timeout: SESSION_CALL_TIMEOUT_MS });
  } catch (error) {
    if (!isUnauthorized(error)) return;
    try {
      await refreshSession();
      await apiClient.post(LOGOUT_PATH, undefined, { timeout: SESSION_CALL_TIMEOUT_MS });
    } catch {
      // Best-effort: network/401 failures must not block local sign-out.
    }
  }
}
