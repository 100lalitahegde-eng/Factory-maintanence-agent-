import { useEffect, useState } from 'react'
import { API_BASE } from './api'

export default function Manual({ filename }: { filename: string }) {
  const [content, setContent] = useState('')
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    async function load() {
      try {
        const response = await fetch(API_BASE + '/manuals/' + encodeURIComponent(filename), { signal: controller.signal })
        if (!response.ok) throw new Error('Manual unavailable (HTTP ' + response.status + ').')
        const manual = await response.json()
        setContent(manual.content)
      } catch (cause) {
        if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Could not load manual.')
      }
    }
    void load()
    return () => controller.abort()
  }, [filename])
  return <main><h1>Source manual</h1><section><h2>{filename}</h2>
    {error ? <p role="alert">{error}</p> : content ? <div className="plan">{content}</div> : <p role="status">Loading manual…</p>}
  </section></main>
}
