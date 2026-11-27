// 静态托管前端构建产物（默认 <本目录>/app/frontend-xhb/dist），并把 /api/* 代理到 8765 后端。
// 零依赖，用法：
//   node serve_frontend.mjs [--dist <frontend-xhb\dist 路径>]
//   也可用环境变量 SZY_DIST 指定 dist 路径（bat 里 set 后直接 node 即可）。
//   PORT（默认 5173）/ NO_BROWSER=1（不自动开浏览器）仍可配。
import http from 'node:http'
import { readFile, stat } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const argvDist = (() => {
  const i = process.argv.indexOf('--dist')
  return i >= 0 ? process.argv[i + 1] : undefined
})()
const DIST = path.resolve(
  argvDist || process.env.SZY_DIST || path.join(HERE, 'app', 'frontend-xhb', 'dist'),
)
const PORT = Number(process.env.PORT) || 5173
const HOST = '127.0.0.1'
const API_PORT = 8765
const PAGE_URL = `http://${HOST}:${PORT}/`

function openBrowser() {
  if (process.env.NO_BROWSER) return
  try {
    import('node:child_process').then(({ exec }) => {
      if (process.platform === 'win32') exec(`start "" "${PAGE_URL}"`)
      else if (process.platform === 'darwin') exec(`open "${PAGE_URL}"`)
      else exec(`xdg-open "${PAGE_URL}"`)
    })
  } catch {
    /* 打不开浏览器不影响服务本身 */
  }
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.woff2': 'font/woff2',
}

function proxyApi(req, res) {
  const upstream = http.request(
    {
      host: HOST,
      port: API_PORT,
      path: req.url,
      method: req.method,
      headers: { ...req.headers, host: `${HOST}:${API_PORT}` },
    },
    (up) => {
      res.writeHead(up.statusCode ?? 502, up.headers)
      up.pipe(res)
    },
  )
  upstream.on('error', (e) => {
    if (!res.headersSent) {
      res.writeHead(502, { 'content-type': 'text/plain; charset=utf-8' })
    }
    res.end(`bad gateway: ${e.message}（8765 后端未启动？）`)
  })
  req.pipe(upstream)
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url ?? '/', 'http://localhost')
    if (url.pathname.startsWith('/api/')) {
      return proxyApi(req, res)
    }
    let target = path.normalize(path.join(DIST, decodeURIComponent(url.pathname)))
    if (!target.startsWith(DIST + path.sep) && target !== DIST) {
      res.writeHead(403)
      return res.end('forbidden')
    }
    let served = target
    try {
      const st = await stat(served)
      if (st.isDirectory()) served = path.join(served, 'index.html')
    } catch {
      // 静态资源（/assets/...）缺失就是 404；其余路径按 SPA 回落到 index.html
      if (url.pathname.startsWith('/assets/')) throw new Error('asset-not-found')
      served = path.join(DIST, 'index.html')
    }
    const data = await readFile(served)
    res.writeHead(200, { 'content-type': MIME[path.extname(served)] ?? 'application/octet-stream' })
    res.end(data)
  } catch (e) {
    if (e?.message === 'asset-not-found') {
      res.writeHead(404)
      return res.end('not found')
    }
    res.writeHead(500)
    res.end(String(e?.message ?? e))
  }
})

server.on('error', (e) => {
  if (e?.code === 'EADDRINUSE') {
    console.log(`[提示] 端口 ${PORT} 已被占用——前端服务多半已经在跑，直接刷新 ${PAGE_URL} 即可。`)
    console.log('[提示] 若页面不对，说明 5173 被别的程序占了：先关掉占用者，再双击一次本脚本。')
    openBrowser()
    process.exit(0)
  }
  console.error('[错误] 静态服务器启动失败：', e)
  process.exit(1)
})

server.listen(PORT, HOST, () => {
  console.log(`[dist] ${PAGE_URL}   <-   ${DIST}`)
  console.log(`[api ] /api/*   ->   http://${HOST}:${API_PORT}（后端没起时接口会 502，属正常）`)
  console.log('[提示] 关闭本窗口（或按 Ctrl+C）即停止服务。')
  openBrowser()
})
