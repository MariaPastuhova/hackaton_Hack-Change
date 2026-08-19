import './styles/fonts.css';
import './styles/tokens.css';
import './styles/index.css';
import './styles/reset.css';

import { StrictMode } from 'react';
import ReactDOM from 'react-dom/client';

import { App } from './App';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
