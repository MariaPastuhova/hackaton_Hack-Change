import styled from 'styled-components';

import { Button } from '@/shared/ui/Button';
import { Page } from '@/shared/ui/Page';
import { Text } from '@/shared/ui/Typography';

export function HomePage() {
  return (
    <Page>
      <Hero>
        <Content>
          <Eyebrow>Frontend template</Eyebrow>
          <Title>Готовый старт для нового проекта</Title>
          <Text tone="secondary">
            Базовая структура, роутинг, React Query, styled-components и дизайн-токены уже
            подключены.
          </Text>
          <Actions>
            <Button>Начать</Button>
            <Button variant="secondary">Документация</Button>
          </Actions>
        </Content>
      </Hero>
    </Page>
  );
}

const Hero = styled.section`
  display: flex;
  align-items: center;
  min-height: 100vh;
  padding: 32px 20px;
`;

const Content = styled.div`
  display: flex;
  flex-direction: column;
  gap: 20px;
  width: 100%;
  max-width: 560px;
  margin: 0 auto;
`;

const Eyebrow = styled(Text)`
  color: var(--ds-color-text-brand);
  font-weight: 700;
`;

const Title = styled.h1`
  margin: 0;
  color: var(--ds-color-text-primary);
  font-family: var(--app-font-family-bold);
  font-size: clamp(32px, 8vw, 56px);
  line-height: 1.05;
`;

const Actions = styled.div`
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
`;
