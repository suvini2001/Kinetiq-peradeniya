import { useEffect, useState } from 'react'
import { api } from '../api'

// Clinician-side panel: shows the AI insights for one session and lets the
// physio approve / reject the coaching draft before the patient can see it.
export default function AgentInsights({ sessionId }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)

  function load() {
    return api.getInsights(sessionId)
      .then(({ data }) => {
        setData(data)
        const c = data.coaching || {}
        setDraft(c.approved_message || c.patient_message || c.draft || c.message || '')
        setError('')
      })
      .catch(err => {
        if (err.response?.status === 404) setError('pending')
        else setError('Could not load AI insights.')
      })
  }

  useEffect(() => {
    let active = true
    let timer
    setData(null); setError(''); setDraft('')
    function poll() {
      api.getInsights(sessionId)
        .then(({ data }) => {
          if (!active) return
          const c = data.coaching || {}
          setData(data)
          setDraft(c.approved_message || c.patient_message || c.draft || c.message || '')
          setError('')
        })
        .catch(err => {
          if (!active) return
          if (err.response?.status === 404) { setError('pending'); timer = setTimeout(poll, 3000) }
          else setError('Could not load AI insights.')
        })
    }
    poll()
    return () => { active = false; clearTimeout(timer) }
  }, [sessionId])

  function review(status) {
    setBusy(true)
    api.reviewCoaching(data.id, { status, edited_message: draft })
      .then(() => load())
      .catch(() => setError('Review failed — try again.'))
      .finally(() => setBusy(false))
  }

  if (error === 'pending')
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 text-sm text-slate-500">
        AI insights not generated yet for this session.
      </div>
    )
  if (error)
    return (
      <div className="bg-slate-900 border border-rose-900 rounded-xl p-5 text-sm text-rose-400">{error}</div>
    )
  if (!data)
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 text-sm text-slate-500">Loading AI insights…</div>
    )

  const assessment = data.assessment || {}
  const progress = data.progress || {}
  const review_ = data.review || {}
  const coaching = data.coaching || {}
  const flags = review_.safety_flags || review_.flags || []
  const status = data.coaching_status || coaching.status || 'pending_review'
  const pending = status === 'pending_review' || status === 'needs_physio_rewrite'

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-5">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-white">AI Insights</h2>
        <span className={`text-xs px-2 py-1 rounded-full ${
          status === 'approved' ? 'bg-emerald-900 text-emerald-300'
            : data.needs_attention ? 'bg-rose-900 text-rose-300'
            : 'bg-slate-800 text-slate-400'}`}>
          {status.replace(/_/g, ' ')}
        </span>
      </div>

      {(assessment.summary_for_physio || assessment.summary) && (
        <section>
          <p className="text-xs text-slate-500 mb-1">Assessment</p>
          <p className="text-sm text-slate-200">{assessment.summary_for_physio || assessment.summary}</p>
        </section>
      )}

      {(progress.summary_for_physio || progress.summary) && (
        <section>
          <p className="text-xs text-slate-500 mb-1">Progress {progress.trend ? `(${progress.trend})` : ''}</p>
          <p className="text-sm text-slate-200">{progress.summary_for_physio || progress.summary}</p>
        </section>
      )}

      {flags.length > 0 && (
        <section>
          <p className="text-xs text-rose-400 mb-1">Safety flags</p>
          <ul className="list-disc list-inside text-sm text-rose-300">
            {flags.map((f, i) => <li key={i}>{typeof f === 'string' ? f : (f.message || f.code)}</li>)}
          </ul>
        </section>
      )}

      {data.meta?.validation_errors?.length > 0 && (
        <section className="border border-amber-800 rounded-lg p-3">
          <h3 className="text-sm text-amber-400 mb-1">Validation warnings</h3>
          <ul className="list-disc list-inside text-sm text-amber-300">
            {data.meta.validation_errors.map((m, i) => <li key={i}>{m}</li>)}
          </ul>
        </section>
      )}

      <section>
        <p className="text-xs text-slate-500 mb-1">Coaching draft {pending ? '(review before sending to patient)' : ''}</p>
        <textarea
          value={draft}
          onChange={e => setDraft(e.target.value)}
          disabled={!pending || busy}
          rows={3}
          className="w-full bg-slate-950 border border-slate-700 text-sm text-slate-100 rounded-lg px-3 py-2 focus:outline-none focus:border-blue-500 disabled:opacity-60"
        />
        {pending && (
          <div className="flex gap-3 mt-3">
            <button onClick={() => review('approve')} disabled={busy || !draft.trim()}
              className="text-sm font-medium px-4 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-40">
              Approve &amp; Send
            </button>
            <button onClick={() => review('reject')} disabled={busy}
              className="text-sm font-medium px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300">
              Reject
            </button>
          </div>
        )}
        {status === 'approved' && (
          <p className="text-xs text-emerald-500 mt-2">Approved{data.reviewed_by ? ` by ${data.reviewed_by}` : ''} — visible to patient.</p>
        )}
      </section>

      {data.agent_trace && (
        <details className="text-xs text-slate-500">
          <summary className="cursor-pointer">Agent trace</summary>
          <pre className="mt-2 whitespace-pre-wrap text-slate-600">{JSON.stringify(data.agent_trace, null, 2)}</pre>
        </details>
      )}
    </div>
  )
}
