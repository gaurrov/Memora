import { create } from 'zustand';
import { User } from '@/types';

/**
 * Session state lives in memory only. The refresh token is an HttpOnly cookie that
 * JavaScript cannot read, and nothing is persisted, so a page reload restores the
 * session through a silent refreshSession() call (see components/auth-guard.tsx).
 */
interface AuthState {
  user: User | null;
  accessToken: string | null;

  setAccessToken: (accessToken: string) => void;
  setUser: (user: User) => void;
  logout: () => void;
}

export const useAuthStore = create<AuthState>()((set) => ({
  user: null,
  accessToken: null,

  setAccessToken: (accessToken) => set({ accessToken }),
  setUser: (user) => set({ user }),
  logout: () => set({ user: null, accessToken: null }),
}));
