import type { ButtonHTMLAttributes, ElementType, MouseEventHandler } from 'react';
import { forwardRef } from 'react';
import styled, { css } from 'styled-components';

type ButtonSize = 'm' | 'l';
type ButtonVariant = 'primary' | 'secondary' | 'ghost';

type ButtonProps = Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'disabled' | 'onClick'> & {
  as?: ElementType;
  disabled?: boolean;
  fullWidth?: boolean;
  href?: string;
  loading?: boolean;
  onClick?: MouseEventHandler<HTMLElement>;
  rel?: string;
  size?: ButtonSize;
  target?: string;
  to?: string;
  variant?: ButtonVariant;
};

const sizeStyles = {
  l: css`
    height: 56px;
    border-radius: var(--ds-primitive-radius-500);
    padding: 0 24px;
    font-size: 16px;
  `,
  m: css`
    height: 48px;
    border-radius: var(--ds-primitive-radius-400);
    padding: 0 20px;
    font-size: 15px;
  `,
} satisfies Record<ButtonSize, ReturnType<typeof css>>;

const variantStyles = {
  ghost: css`
    border-color: transparent;
    background: transparent;
    color: var(--ds-color-text-primary);
  `,
  primary: css`
    border-color: transparent;
    background: var(--ds-color-controls-buttons-primary-bg);
    color: var(--ds-color-controls-buttons-primary-content);
  `,
  secondary: css`
    border-color: transparent;
    background: var(--ds-color-controls-buttons-secondary-bg);
    color: var(--ds-color-controls-buttons-secondary-content);
  `,
} satisfies Record<ButtonVariant, ReturnType<typeof css>>;

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  (
    {
      children,
      as: asComponent,
      disabled = false,
      fullWidth = false,
      loading = false,
      size = 'm',
      type = 'button',
      variant = 'primary',
      ...props
    },
    ref,
  ) => {
    const isDisabled = disabled || loading;
    const isNativeButton = !asComponent || asComponent === 'button';

    return (
      <Root
        {...props}
        as={asComponent}
        ref={ref}
        aria-disabled={!isNativeButton && isDisabled ? true : undefined}
        disabled={isNativeButton ? isDisabled : undefined}
        type={isNativeButton ? type : undefined}
        $disabled={isDisabled}
        $fullWidth={fullWidth}
        $size={size}
        $variant={variant}
      >
        {loading ? 'Загрузка...' : children}
      </Root>
    );
  },
);

Button.displayName = 'Button';

const Root = styled.button<{
  $disabled: boolean;
  $fullWidth: boolean;
  $size: ButtonSize;
  $variant: ButtonVariant;
}>`
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: ${({ $fullWidth }) => ($fullWidth ? '100%' : 'auto')};
  border: 1px solid;
  font-family: var(--app-font-family-text);
  font-weight: 700;
  line-height: 1;
  cursor: pointer;
  outline: 0;
  text-decoration: none;
  transition:
    background-color 160ms ease,
    border-color 160ms ease,
    color 160ms ease,
    opacity 160ms ease;
  user-select: none;
  -webkit-tap-highlight-color: transparent;

  ${({ $size }) => sizeStyles[$size]}
  ${({ $variant }) => variantStyles[$variant]}

  &:disabled,
  &[aria-disabled='true'] {
    cursor: default;
    opacity: ${({ $disabled }) => ($disabled ? 0.56 : 1)};
    pointer-events: ${({ $disabled }) => ($disabled ? 'none' : 'auto')};
  }
`;
