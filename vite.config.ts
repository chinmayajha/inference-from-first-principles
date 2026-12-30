import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 1400,
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: 'three-vendor',
              test: /node_modules\/three/,
            },
            {
              name: 'react-vendor',
              test: /node_modules\/(react|react-dom|lucide-react)/,
            },
          ],
        },
      },
    },
  },
  server: {
    host: '0.0.0.0',
    port: 8000,
    allowedHosts: true,
  },
  preview: {
    host: '0.0.0.0',
    port: 8000,
    allowedHosts: true,
  },
});
