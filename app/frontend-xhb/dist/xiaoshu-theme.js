// 只把当前日夜主题告知独立桌面助手，不参与任何创作模块的数据流。
(() => {
  const send = () => {
    const theme = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'
    fetch('/api/xiaoshu/theme', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ theme }),
    }).catch(() => undefined)
  }
  const start = () => {
    send()
    new MutationObserver(send).observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    })
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start, { once: true })
  } else {
    start()
  }
})()
