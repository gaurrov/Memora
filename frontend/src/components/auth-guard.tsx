"use client"

import { useEffect, useSyncExternalStore } from 'react';
import { useRouter, usePathname } from 'next/navigation';
import { useAuthStore } from '@/stores/auth-store';
import { apiClient, refreshSession } from '@/lib/api';
import type { User } from '@/types';

const emptySubscribe = () => () => {};

/** True once the component has hydrated on the client, false during SSR/hydration. */
function useHydrated() {
  return useSyncExternalStore(
    emptySubscribe,
    () => true,
    () => false
  );
}

/** Restore the session from the HttpOnly refresh cookie after a page load. */
async function restoreSession(): Promise<void> {
  await refreshSession();
  if (!useAuthStore.getState().user) {
    const { data } = await apiClient.get<User>('/users/profile');
    useAuthStore.getState().setUser(data);
  }
}

export function AuthGuard({ children }: { children: React.ReactNode }) {
  const { accessToken } = useAuthStore();
  const router = useRouter();
  const pathname = usePathname();
  const isMounted = useHydrated();

  const isAuthRoute = pathname.startsWith('/login') || pathname.startsWith('/signup');
  const isPublicRoute = pathname === '/';
  const isProtected = !isAuthRoute && !isPublicRoute;

  useEffect(() => {
    if (!isMounted) return;

    if (accessToken) {
      if (isAuthRoute) router.push('/dashboard'); // Main application entry after login
      return;
    }
    // Protected route without an in-memory token: try the cookie-backed session first.
    if (isProtected) {
      restoreSession().catch(() => router.push('/login'));
    }
  }, [accessToken, isAuthRoute, isProtected, router, isMounted]);

  // Hold protected content until a session exists; a failed restore lands on /login.
  if (!isMounted || (isProtected && !accessToken)) {
    return null;
  }

  return <>{children}</>;
}
