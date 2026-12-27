import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: '../webapp',
    emptyOutDir: true,
    chunkSizeWarningLimit: 800,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules')) {
            if (id.includes('react')) return 'vendor'
            if (id.includes('jspdf') || id.includes('html2canvas') || id.includes('canvg') || id.includes('purify')) {
              return 'pdf'
            }
          }
        },
      },
    },
  },
  server: {
    middlewareMode: false,
  },
})
