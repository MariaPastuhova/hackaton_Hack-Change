import { Link } from 'react-router-dom';
import styled from 'styled-components';

import { Button } from '@/shared/ui/Button';
import { Page } from '@/shared/ui/Page';
import { Text } from '@/shared/ui/Typography';

export function NotFoundPage() {
  return (
    <Page>
      <Center>
        <Title>404</Title>
        <Text tone="secondary">Страница не найдена</Text>
        <Button as={Link} to="/">
          На главную
        </Button>
      </Center>
    </Page>
  );
}

const Center = styled.main`
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 100vh;
  flex-direction: column;
  gap: 16px;
  padding: 24px;
  text-align: center;
`;

const Title = styled.h1`
  margin: 0;
  font-family: var(--app-font-family-bold);
  font-size: 64px;
  line-height: 1;
`;
