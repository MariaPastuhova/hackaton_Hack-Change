import type { ReactNode } from 'react';
import styled from 'styled-components';

export function Page({ children }: { children: ReactNode }) {
  return <Root>{children}</Root>;
}

const Root = styled.div`
  min-height: 100vh;
  background: var(--ds-color-bg-primary);
  color: var(--ds-color-text-primary);
`;
