import { useEffect, useState } from 'react';
import { BrowserRouter } from 'react-router-dom';

import { ReactQueryProvider } from './providers/react-query';
import { AppRouter } from './routing/routes';

export function App() {
  const [isDark, setIsDark] = useState(() => {
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
  });

  useEffect(() => {
    const media = window.matchMedia?.('(prefers-color-scheme: dark)');

    if (!media) return undefined;

    const handleChange = (event: MediaQueryListEvent) => {
      setIsDark(event.matches);
    };

    media.addEventListener('change', handleChange);
    return () => media.removeEventListener('change', handleChange);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.themeMode = isDark ? 'dark' : 'light';
  }, [isDark]);

  return (
    <BrowserRouter>
      <ReactQueryProvider>
        <AppRouter />
      </ReactQueryProvider>
    </BrowserRouter>
  );
}
