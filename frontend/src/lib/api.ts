import axios, { AxiosError, InternalAxiosRequestConfig } from 'axios';
import { useAuthStore } from '@/stores/auth-store';

interface CustomAxiosRequestConfig extends InternalAxiosRequestConfig {
  _retry?: boolean;
}

export const apiClient = axios.create({
  baseURL: process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1',
  headers: {
    'Content-Type': 'application/json',
  },
  withCredentials: true,
});

apiClient.interceptors.request.use(
  (config: InternalAxiosRequestConfig) => {
    // Get token directly from the Zustand store
    const token = useAuthStore.getState().accessToken;
    if (token && config.headers) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

const LOGOUT_PATH = '/auth/logout';
const SESSION_CALL_TIMEOUT_MS = 3000;

// Interceptor for 401 token refresh
apiClient.interceptors.response.use(
  (response) => response,
  async (error: AxiosError) => {
    const originalRequest = error.config;

    // Logout must never trigger a refresh (avoids recursion); the caller handles failure.
    if (originalRequest?.url === LOGOUT_PATH) return Promise.reject(error);

    if (error.response?.status === 401 && originalRequest && !(originalRequest as CustomAxiosRequestConfig)._retry) {
      // Prevent infinite loops if the refresh call itself fails with 401
      if (originalRequest.url === '/auth/refresh') {
        useAuthStore.getState().logout();
        return Promise.reject(error);
      }

      (originalRequest as CustomAxiosRequestConfig)._retry = true;
      const refreshToken = useAuthStore.getState().refreshToken;
      
      if (refreshToken) {
        try {
          const response = await axios.post(
            `${apiClient.defaults.baseURL}/auth/refresh`, 
            { refresh_token: refreshToken },
            { headers: { 'Content-Type': 'application/json' } }
          );
          
          const newTokens = response.data;
          useAuthStore.getState().setTokens(newTokens.access_token, newTokens.refresh_token);
          
          if (originalRequest.headers) {
            originalRequest.headers.Authorization = `Bearer ${newTokens.access_token}`;
          }
          
          return apiClient(originalRequest);
        } catch {
          // Refresh failed (e.g. token expired), log out the user
          useAuthStore.getState().logout();
        }
      } else {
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
 * (POST /auth/logout). Best-effort: never throws; callers clear local state regardless.
 * If the access token has expired, it is refreshed once and logout is retried.
 * Does not use the interceptor's auto-logout path, so it cannot recurse.
 */
export async function signOutEverywhere(): Promise<void> {
  const { accessToken, refreshToken } = useAuthStore.getState();
  if (!accessToken && !refreshToken) return;
  try {
    await apiClient.post(LOGOUT_PATH, undefined, { timeout: SESSION_CALL_TIMEOUT_MS });
  } catch (error) {
    if (!refreshToken || !isUnauthorized(error)) return;
    try {
      const { data } = await axios.post<{ access_token: string; refresh_token: string }>(
        `${apiClient.defaults.baseURL}/auth/refresh`,
        { refresh_token: refreshToken },
        { headers: { 'Content-Type': 'application/json' }, timeout: SESSION_CALL_TIMEOUT_MS },
      );
      useAuthStore.getState().setTokens(data.access_token, data.refresh_token);
      await apiClient.post(LOGOUT_PATH, undefined, { timeout: SESSION_CALL_TIMEOUT_MS });
    } catch {
      // Best-effort: network/401 failures must not block local sign-out.
    }
  }
}
