/**
 * ForensiVision V5 React Uygulama Giriş Noktası.
 *
 * Kök DOM düğümünü (`#root`) bulur, global stilleri yükler ve
 * ana `App` bileşenini `StrictMode` altında bağlar.
 */
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import './index.css';

// Uygulamayı kök DOM öğesine monte et
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
