import eslint from '@eslint/js';
import react from 'eslint-plugin-react';
import reactHooks from 'eslint-plugin-react-hooks';
import globals from 'globals';
import tseslint from 'typescript-eslint';

const sharedUiBarrelImportRestrictions = [
  {
    name: '@/shared/ui',
    message: 'Import shared UI components directly, for example "@/shared/ui/Button".',
  },
  {
    name: '@/shared/ui/',
    message: 'Import shared UI components directly, for example "@/shared/ui/Button".',
  },
];

function restrictLayerImports(layer, restrictedLayers) {
  return {
    files: [`src/${layer}/**/*.{ts,tsx}`],
    rules: {
      'no-restricted-imports': [
        'error',
        {
          paths: sharedUiBarrelImportRestrictions,
          patterns: restrictedLayers.map(restrictedLayer => ({
            group: [`@/${restrictedLayer}`, `@/${restrictedLayer}/**`],
            message: `${layer} layer must not import from ${restrictedLayer}. Keep imports directed from higher layers to lower layers.`,
          })),
        },
      ],
    },
  };
}

export default tseslint.config(
  {
    files: ['src/**/*.{js,jsx,mjs,cjs,ts,tsx}'],

    extends: [eslint.configs.recommended, ...tseslint.configs.recommended],

    plugins: {
      react,
      'react-hooks': reactHooks,
    },

    languageOptions: {
      parser: tseslint.parser,
      parserOptions: {
        ecmaFeatures: {
          jsx: true,
        },
        ecmaVersion: 'latest',
        sourceType: 'module',
      },
      globals: {
        ...globals.browser,
      },
    },

    rules: {
      'no-console': ['error', { allow: ['warn', 'error'] }],
      'no-debugger': 'error',
      'no-restricted-imports': [
        'error',
        {
          paths: sharedUiBarrelImportRestrictions,
        },
      ],
      '@typescript-eslint/await-thenable': 'off',
      '@typescript-eslint/no-unused-expressions': 'off',
      'react/react-in-jsx-scope': 'off',
    },
  },
  restrictLayerImports('shared', ['entities', 'features', 'widgets', 'pages', 'app']),
  restrictLayerImports('entities', ['features', 'widgets', 'pages', 'app']),
  restrictLayerImports('features', ['widgets', 'pages', 'app']),
  restrictLayerImports('widgets', ['pages', 'app']),
  restrictLayerImports('pages', ['app']),
);
