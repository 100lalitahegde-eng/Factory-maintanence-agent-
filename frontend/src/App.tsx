import { API_BASE } from './api'
import { useState, type FormEvent } from 'react'

type Review = {
  machine_id: string
  prediction: { probability: number; likely_failure_type: string | null }
  draft_plan: string
  recommended_action: string
  retrieved_sources: string[]
}
type Incident = { incident_id: string; status: string; review?: Review; work_order?: {order_id: number} | null }
const labels: Record<string, string> = {
  PENDING_REVIEW: 'Awaiting review', WORK_ORDER_CREATED: 'Work order created',
  REJECTED_BY_HUMAN: 'Rejected', INVALID_MACHINE_ID: 'Invalid machine ID',
  INSUFFICIENT_EVIDENCE: 'Insufficient evidence'
}

async function post(path: string, body: object): Promise<Incident> {
  const response = await fetch(API_BASE + '/' + path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
  })
  if (!response.ok) {
    const problem = await response.json().catch(() => null)
    throw new Error(typeof problem?.detail === 'string' ? problem.detail : 'Request failed (HTTP ' + response.status + ').')
  }
  return response.json()
}

function CitedText({ text, sources }: { text: string; sources: string[] }) {
  return <>{text.split(/(\[[^\]\n]+\.md\])/g).map((part, i) => {
    const file = part.slice(1, -1)
    return part.startsWith('[') && sources.includes(file) && /^[\w-]+\.md$/.test(file)
      ? <a key={i} href={'/?manual=' + encodeURIComponent(file)} target="_blank" rel="noreferrer">{part}</a> : part
  })}</>
}

function Result({ review }: { review: Review }) {
  return <>
    <div className="metrics"><div>Failure risk<strong>{(review.prediction.probability * 100).toFixed(1)}%</strong></div>
    <div>Machine<strong>{review.machine_id}</strong></div></div>
    {review.prediction.likely_failure_type && <p>Predicted failure type: {review.prediction.likely_failure_type}</p>}
    <h3>Diagnosis and repair steps</h3>
    <div className="plan"><CitedText text={review.draft_plan.replace(/^ACTION:.*$/m, '').trim()} sources={review.retrieved_sources} /></div>
    <h3>Proposed action</h3><p><CitedText text={review.recommended_action} sources={review.retrieved_sources} /></p>
  </>
}

export default function App() {
  const [machine, setMachine] = useState('')
  const [problem, setProblem] = useState('')
  const [incident, setIncident] = useState<Incident | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  async function submit(event: FormEvent) {
    event.preventDefault()
    if (busy || !problem.trim()) return
    setIncident(null); setError(''); setBusy('Analysing incident…')
    try { setIncident(await post('diagnose', { request: machine.trim().toUpperCase() + ': ' + problem.trim() })) }
    catch (e) { setError(e instanceof Error ? e.message : 'Diagnosis failed.') }
    finally { setBusy('') }
  }
  async function decide(approved: boolean) {
    if (!incident || busy) return
    setError(''); setBusy('Saving decision…')
    try {
      const result = await post('approve', { incident_id: incident.incident_id, approved })
      setIncident({ ...incident, status: result.status, work_order: result.work_order })
    } catch (e) { setError(e instanceof Error ? e.message : 'Decision failed.') }
    finally { setBusy('') }
  }
  return <><header><span className="mark" aria-hidden="true">▥</span> Factory maintenance</header>
    <main><h1>Incident console</h1><div className="grid">
      <form onSubmit={submit}><h2>Technician report</h2>
        <label htmlFor="machine">Machine ID</label>
        <input id="machine" required pattern="[Cc][Nn][Cc]-[0-9]{2}" placeholder="CNC-02" value={machine} onChange={e => setMachine(e.target.value)} />
        <label htmlFor="problem">Problem description</label>
        <textarea id="problem" required maxLength={1992} rows={6} value={problem} onChange={e => setProblem(e.target.value)} />
        <button disabled={!!busy || !problem.trim() || incident?.status === 'PENDING_REVIEW'}>Run diagnosis</button>
      </form><section aria-label="Incident review"><h2>Incident review</h2>
        <p role="status">{busy || (incident ? labels[incident.status] || incident.status : 'Waiting for a technician report.')}</p>
        {error && <p role="alert">{error}</p>}
        {incident?.work_order && <p>Work order #{incident.work_order.order_id}</p>}
        {incident?.review && <Result review={incident.review} />}
        {incident?.status === 'PENDING_REVIEW' && <div className="actions">
          <button disabled={!!busy} onClick={() => decide(true)}>Approve</button>
          <button className="secondary" disabled={!!busy} onClick={() => decide(false)}>Reject</button></div>}
      </section></div></main></>
}
