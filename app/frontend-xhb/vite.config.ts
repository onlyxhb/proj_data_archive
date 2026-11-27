import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => ({
  define: { __ONLINE_EDITION__: JSON.stringify(mode === 'online') },
  plugins: [react(), {
    name: 'inline-startup-styles',
    apply: 'build',
    transformIndexHtml: {
      order: 'post',
      handler(html, { bundle }) {
        // Keep the first screen styled even when a separate CSS request fails.
        return html.replace(/<link\b[^>]*\brel="stylesheet"[^>]*>/g, (tag) => {
          const href = /\bhref="([^"]+)"/.exec(tag)?.[1]
          const asset = href && bundle?.[href.replace(/^\//, '')]
          if (!asset || asset.type !== 'asset' || typeof asset.source !== 'string') {
            throw new Error(`Startup stylesheet missing from build: ${href}`)
          }
          return `<style data-startup-styles>${asset.source.replace(/<\/style/gi, '<\\/style')}</style>`
        })
      },
    },
  }],
  server: {
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8765' },
  },
}))

