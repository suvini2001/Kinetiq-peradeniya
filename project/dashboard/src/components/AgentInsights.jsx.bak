import { useEffect, useState } from 'react'
import { api } from '../api'

// Physiotherapist panel: shows the multi-agent analysis for one session and
// lets the clinician approve / edit / reject the coaching message.
export default function AgentInsights({ sessionId }) {
  const [data, setData] = useState(null)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    if (!sessionId) return
    let active = true
    setData(null); setMessage(''); setError('')
    api.getInsights(sessionId)
      .then(({ data }) => {
        if (!active) return
        setData(data)
        setMessage(data.insights?.coaching?.patient_message || '')
      })
      .catch(err => {
        if (!active) return
        setError(err.response?.status === 404
          ? 'AI insights are not available yet.'
          : 'Could not retrieve AI insights.')
      })
    return () => { active = false }
  }, [sessionId, revision])

  async function review(status) {
    if (!data?.id || busy) return
    setBusy(true); setError('')
    try {
      await api.reviewCoaching(data.id, {
        status,
        ...(status === 'approved' ? { edited_message: message } : {}),
      })
      setRevision(v => v + 1)
    } catch (err) {
      setError(typeof err.response?.data?.detail === 'string'
        ? err.response.data.detail : 'Could not save review.')
    } finally {
      setBusy(false)
    }
  }

  const insights = data?.insights
  const pending = data?.coaching_status === 'pending_review'

  return (
    <section className="mt-6 rounded-xl border border-slate-800 bg-slate-900 p-6">
      <div className="flex justify-between mb-4">
        <h2 className="font-semibold text-white">Multi-Agent AI Insights</h2>
        <button onClick={() => setRevision(v => v + 1)} className="text-sm text-blue-400">Refresh</button>
      </div>

      {error && <p className="text-amber-400 text-sm mb-3">{error}</p>}
      {!data && !error && <p className="text-slate-400">Loading analysis…</p>}

      {data && (
        <div className="space-y-5">
          <p className="text-xs text-slate-400">AI-generated research analysis. Requires clinician interpretation.</p>

          {data.needs_attention && (
            <div className="rounded-lg border border-amber-700 bg-amber-950 p-3 text-amber-300">
              This session requires clinician attention.
            </div>
          )}

          <div>
            <h3 className="text-blue-400 font-medium">Assessment Agent</h3>
            <p className="text-slate-300 mt-1">Quality: {insights?.assessment?.quality_band}</p>
            <p className="text-slate-300">{insights?.assessment?.summary_for_physio}</p>
          </div>

          <div>
            <h3 className="text-blue-400 font-medium">Progress Agent</h3>
            <p className="text-slate-300 mt-1">Trend: {insights?.progress?.trend}</p>
            <p className="text-slate-300">{insights?.progress?.summary_for_physio}</p>
          </div>

          <div>
            <h3 className="text-amber-400 font-medium">Safety Flags</h3>
            {(insights?.review?.flags || []).map((flag, i) => (
              <p key={i} className="text-sm text-slate-300">
                {flag.code} — {flag.severity}{flag.evidence ? `: ${flag.evidence}` : ''}
              </p>
            ))}
          </div>

          <div>
            <h3 className="text-emerald-400 font-medium">Coaching Draft</h3>
            <textarea
              value={message}
              onChange={e => setMessage(e.target.value)}
              disabled={!pending || busy}
              rows={4}
              className="w-full mt-2 rounded-lg border border-slate-700 bg-slate-950 p-3 text-slate-200"
            />
            <p className="mt-2 text-sm text-slate-400">Status: {data.coaching_status}</p>
          </div>

          {pending && (
            <div className="flex gap-3">
              <button onClick={() => review('approved')} disabled={busy || !message.trim()}
                className="rounded-lg bg-emerald-700 px-4 py-2 text-sm text-white disabled:opacity-50">
                Approve &amp; Send
              </button>
              <button onClick={() => review('rejected')} disabled={busy}
                className="rounded-lg bg-red-900 px-4 py-2 text-sm text-white">
                Reject
              </button>
            </div>
          )}

          <details>
            <summary className="cursor-pointer text-slate-400">View Agent Communication Trace</summary>
            <pre className="mt-3 overflow-auto whitespace-pre-wrap text-xs text-slate-400">
              {JSON.stringify(insights?.agent_trace || [], null, 2)}
            </pre>
          </details>
        </div>
      )}
    </section>
  )
}
