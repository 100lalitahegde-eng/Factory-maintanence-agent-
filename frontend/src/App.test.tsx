import { afterEach, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import App from './App'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

for (const approved of [true, false]) {
  it('submits the technician decision: ' + approved, async () => {
    const source = '02_spindle_overheating.md'
    const status = approved ? 'WORK_ORDER_CREATED' : 'REJECTED_BY_HUMAN'
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ incident_id: 'incident-1', status: 'PENDING_REVIEW',
        review: { machine_id: 'CNC-02', prediction: { probability: 0.42 },
          draft_plan: 'Inspect temperature [' + source + ']', recommended_action: 'Review trend',
          retrieved_sources: [source] } }))
      .mockResolvedValueOnce(Response.json({ detail: 'Decision unavailable' }, {status: 503}))
      .mockResolvedValueOnce(Response.json({status}))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    fireEvent.change(screen.getByLabelText('Machine ID'), {target: {value: 'cnc-02'}})
    fireEvent.change(screen.getByLabelText('Problem description'), {target: {value: 'Spindle hot'}})
    fireEvent.click(screen.getByRole('button', {name: 'Run diagnosis'}))
    expect(screen.getByRole('status').textContent).toContain('Analysing')
    expect(await screen.findByText('42.0%')).toBeTruthy()
    expect(screen.getByRole('link').getAttribute('href')).toBe('/?manual=' + source)
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({request: 'CNC-02: Spindle hot'})
    const button = screen.getByRole('button', {name: approved ? 'Approve' : 'Reject'})
    fireEvent.click(button)
    expect((await screen.findByRole('alert')).textContent).toBe('Decision unavailable')
    fireEvent.click(button)
    await screen.findByText(approved ? 'Work order created' : 'Rejected')
    expect(fetchMock.mock.calls[2][0]).toBe('/api/approve')
    expect(JSON.parse(fetchMock.mock.calls[2][1].body)).toEqual({incident_id: 'incident-1', approved})
    expect(screen.queryByRole('button', {name:'Approve'})).toBeNull()
  })
}
