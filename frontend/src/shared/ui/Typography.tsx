import type { ComponentPropsWithoutRef, CSSProperties, ElementType, ReactNode } from 'react';
import styled, { css } from 'styled-components';

type TextTone = 'primary' | 'secondary' | 'brand' | 'critical' | 'success';
type TextVariant = 'body' | 'caption';

type TextProps = Omit<ComponentPropsWithoutRef<'span'>, 'color'> & {
  as?: ElementType;
  align?: CSSProperties['textAlign'];
  children?: ReactNode;
  tone?: TextTone;
  variant?: TextVariant;
};

const toneCss = {
  brand: 'var(--ds-color-text-brand)',
  critical: 'var(--ds-color-text-status-critical)',
  primary: 'var(--ds-color-text-primary)',
  secondary: 'var(--ds-color-text-secondary)',
  success: 'var(--ds-color-text-status-success)',
} satisfies Record<TextTone, string>;

const variantCss = {
  body: css`
    font-size: 16px;
    line-height: 1.5;
  `,
  caption: css`
    font-size: 13px;
    line-height: 1.4;
  `,
} satisfies Record<TextVariant, ReturnType<typeof css>>;

export function Text({
  align,
  as,
  children,
  tone = 'primary',
  variant = 'body',
  ...props
}: TextProps) {
  return (
    <Root {...props} as={as} $align={align} $tone={tone} $variant={variant}>
      {children}
    </Root>
  );
}

const Root = styled.span<{
  $align?: CSSProperties['textAlign'];
  $tone: TextTone;
  $variant: TextVariant;
}>`
  margin: 0;
  color: ${({ $tone }) => toneCss[$tone]};
  text-align: ${({ $align }) => $align};

  ${({ $variant }) => variantCss[$variant]}
`;
