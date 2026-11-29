import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { BASE, patientClient, clearPatientSession } from '../api'
import { usePatient } from '../context/PatientContext'

const terminal = new Set(['COMPLETE', 'CALIBRATION_FAILED', 'TRACKING_LOST'])
const errorMessage = error => typeof error.response?.data?.detail === 'string'
  ? error.response.data.detail : error.message || 'The AI connection failed. Stop and restart.'

const LINKS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [24, 26], [26, 28]]
const clip = text => (text || '').split('—').pop().trim()

export default function RealExerciseSession() {
  const patient = usePatient()
  const navigate = useNavigate()
  const [params] = useSearchParams()
  // Self-selected practice comes from the dashboard buttons; otherwise use the prescription.
  const chosenExercise = ['elbow_flexion', 'shoulder_abduction'].includes(params.get('exercise')) ? params.get('exercise') : null
  const video = useRef(null)
  const stream = useRef(null)
  const sessionId = useRef(null)
  const generation = useRef(0)
  const timer = useRef(null)
  const token = useRef(sessionStorage.getItem('patient_token'))
  const [side, setSide] = useState(params.get('side') === 'left' ? 'left' : 'right')
  const [targetReps, setTargetReps] = useState(5)
  const [consent, setConsent] = useState(false)
  const [status, setStatus] = useState('idle')
  const [measurement, setMeasurement] = useState(null)
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(null)
  const [prescription, setPrescription] = useState(null)
  const finishRef = useRef(null)
  const overlay = useRef(null)
  const heard = useRef({ phase: null, reps: 0, attempt: 0, warnAt: 0 })
  const [voice, setVoice] = useState(true)
  const voiceRef = useRef(true)

  function speak(text, priority = false) {
    if (!voiceRef.current || !text || !('speechSynthesis' in window)) return
    // Optional speech must not interrupt the frame loop on unsupported browsers.
    try {
      const synth = window.speechSynthesis
      if (priority) synth.cancel()
      else if (synth.speaking) return
      const utterance = new SpeechSynthesisUtterance(text)
      utterance.rate = 0.95
      synth.speak(utterance)
    } catch { /* camera analysis remains usable without speech */ }
  }

  // Same spoken cues as demo_cv.py: phase prompts, rep count, quality and fault hints.
  function announce(data) {
    const h = heard.current
    if (data.phase !== h.phase) {
      h.phase = data.phase
      if (data.phase === 'READY') speak(chosenExercise === 'shoulder_abduction'
        ? 'Get ready. Stand still, facing the camera, with your whole upper body in view.'
        : 'Get ready. Stand still with your whole upper body in view.', true)
      else if (data.phase === 'CALIB') speak('Move slowly through your comfortable range. Stop if you feel pain.', true)
      else if (data.phase === 'COUNT') speak('Good. Begin your exercise now.', true)
      else if (data.phase === 'CALIBRATION_FAILED') speak('Calibration failed. Please restart.', true)
      else if (data.phase === 'TRACKING_LOST') speak('Tracking lost. Please restart.', true)
      else if (data.phase === 'COMPLETE') speak('Well done. Session complete.', true)
    }
    if (data.rep_count > h.reps) {
      h.reps = data.rep_count
      const rep = data.last_rep
      const cue = rep && rep.quality_score < 70 && rep.faults?.length ? clip(rep.faults[0])
        : rep && rep.quality_score >= 85 ? 'Good' : ''
      speak(`Rep ${data.rep_count}. ${cue}`, true)
    }
    if (data.attempt_seq > h.attempt) {
      h.attempt = data.attempt_seq
      speak(clip(data.attempt_msg), true)
    }
    if (!data.tracking && data.phase !== 'READY' && Date.now() - h.warnAt > 6000 && /face|visible/i.test(data.feedback || '')) {
      h.warnAt = Date.now()
      speak(clip(data.feedback))
    }
  }

  function releaseCamera() {
    stream.current?.getTracks().forEach(track => track.stop())
    stream.current = null
    if (video.current) video.current.srcObject = null
  }

  function discardId(id) {
    // Capture credentials before logout clears browser storage. No image in cleanup requests.
    return fetch(`${BASE}/patient/me/ai-sessions/${id}`, {
      method: 'DELETE', headers: { Authorization: `Bearer ${token.current}` }, keepalive: true,
    }).catch(() => {})
  }

  function cleanup() {
    generation.current += 1
    try { window.speechSynthesis?.cancel() } catch { /* optional speech */ }
    clearTimeout(timer.current)
    releaseCamera()
    const id = sessionId.current
    sessionId.current = null
    if (id) discardId(id)
  }

  useEffect(() => {
    function leave() { cleanup() }
    window.addEventListener('pagehide', leave)
    return () => { window.removeEventListener('pagehide', leave); cleanup() }
    // Refs hold resources; cleanup must not restart when measurements change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  async function start() {
    if (status === 'starting' || status === 'running' || !consent) return
    const run = ++generation.current
    heard.current = { phase: null, reps: 0, attempt: 0, warnAt: 0 }
    setStatus('starting'); setError(''); setSaved(null); setMeasurement(null)
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera access requires localhost or HTTPS.')
      const media = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false })
      if (run !== generation.current) { media.getTracks().forEach(track => track.stop()); return }
      stream.current = media
      video.current.srcObject = media
      await video.current.play()
      if (run !== generation.current) return
      const { data } = await patientClient.post('/patient/me/ai-sessions',
        chosenExercise ? { side, exercise: chosenExercise, target_reps: targetReps } : { side }, { timeout: 200000 })
      if (run !== generation.current) { discardId(data.session_id); return }
      sessionId.current = data.session_id
      setPrescription(data.prescription)
      setStatus('running')
      const canvas = document.createElement('canvas')
      canvas.width = 640; canvas.height = 480
      const ctx = canvas.getContext('2d')
      async function nextFrame() {
        const frameStart = performance.now()
        if (run !== generation.current) return
        try {
          const element = video.current
          if (!element?.videoWidth || !stream.current?.active) throw new Error('Camera stopped. Restart the session.')
          // Preserve aspect ratio; do not mirror frames sent to the research pipeline.
          const scale = Math.min(640 / element.videoWidth, 480 / element.videoHeight)
          const w = element.videoWidth * scale, h = element.videoHeight * scale
          ctx.fillStyle = 'black'; ctx.fillRect(0, 0, 640, 480)
          ctx.drawImage(element, (640 - w) / 2, (480 - h) / 2, w, h)
          let jpeg = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.7))
          if (jpeg && jpeg.size > 256 * 1024) jpeg = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.4))
          if (run !== generation.current) return
          if (!jpeg || jpeg.size > 256 * 1024) throw new Error('Could not capture a camera frame within the 256 KiB limit.')
          const response = await patientClient.post(`/patient/me/ai-sessions/${data.session_id}/frame`, jpeg, {
            headers: { 'Content-Type': 'image/jpeg' }, timeout: 25000,
          })
          if (run !== generation.current) return
          setMeasurement(response.data)
          announce(response.data)
          if (terminal.has(response.data.phase)) {
            setStatus('finished'); releaseCamera()
            // Target reached: show the summary straight away.
            if (response.data.phase === 'COMPLETE') finishRef.current?.()
            return
          }
          // One outstanding frame only: slow inference cannot build a frame queue.
          timer.current = setTimeout(nextFrame, Math.max(10, 60 - (performance.now() - frameStart)))
        } catch (err) {
          if (run !== generation.current) return
          if (err.response?.status === 429) { timer.current = setTimeout(nextFrame, 500); return }
          cleanup(); setStatus('idle'); setError(errorMessage(err))
        }
      }
      nextFrame()
    } catch (err) {
      if (run !== generation.current) return
      cleanup(); setStatus('idle'); setError(errorMessage(err))
    }
  }

  function stop() {
    cleanup(); setStatus('idle'); setMeasurement(null); setError(''); setSaved(null)
  }

  async function save() {
    const id = sessionId.current
    if (!id) return
    const run = ++generation.current
    clearTimeout(timer.current); releaseCamera(); setStatus('saving'); setError('')
    try {
      const { data } = await patientClient.post(`/patient/me/ai-sessions/${id}/finish`, null, { timeout: 30000 })
      if (run !== generation.current) return
      setSaved(data); setStatus('saved')
      sessionId.current = null
      discardId(id)
    } catch (err) {
      if (run !== generation.current) return
      if ([404, 410].includes(err.response?.status)) {
        // The server says this session is gone. Do not retry or DELETE the stale ID.
        sessionId.current = null
        cleanup()
        setStatus('idle')
        setMeasurement(null)
        setSaved(null)
        setError('Your exercise session has expired or is unavailable. Check your session history and start a new session.')
        return
      }
      setError(errorMessage(err)); setStatus('finished')
    }
  }

  finishRef.current = save
  voiceRef.current = voice
  useEffect(() => {
    const canvas = overlay.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    const points = measurement?.landmarks
    if (!points?.length || status !== 'running') return
    const at = {}
    points.forEach(([i, x, y]) => { at[i] = [x * canvas.width, y * canvas.height] })
    ctx.lineWidth = 4; ctx.strokeStyle = '#22c55e'; ctx.lineCap = 'round'
    LINKS.forEach(([a, b]) => {
      if (at[a] && at[b]) { ctx.beginPath(); ctx.moveTo(...at[a]); ctx.lineTo(...at[b]); ctx.stroke() }
    })
    const joint = measurement.joint_ids || []
    Object.entries(at).forEach(([i, [x, y]]) => {
      ctx.beginPath(); ctx.arc(x, y, joint.includes(Number(i)) ? 9 : 6, 0, 7)
      ctx.fillStyle = joint.includes(Number(i)) ? '#fb923c' : '#ffffff'; ctx.fill()
    })
    if (measurement.joint_angle != null && joint[1] != null && at[joint[1]]) {
      const [x, y] = at[joint[1]]
      ctx.font = 'bold 30px sans-serif'; ctx.lineWidth = 6; ctx.strokeStyle = '#000'; ctx.fillStyle = '#facc15'
      const label = `${measurement.joint_angle.toFixed(0)}°`
      ctx.strokeText(label, x + 14, y - 8); ctx.fillText(label, x + 14, y - 8)
    }
  }, [measurement, status])
  const busy = status === 'starting' || status === 'running' || status === 'saving'
  const reps = measurement?.rep_count || 0
  const target = chosenExercise ? targetReps : (prescription?.target_reps || patient?.target_reps)
  const exerciseName = (chosenExercise || prescription?.exercise || patient?.exercise || 'No prescription').replaceAll('_', ' ')
  const summary = saved?.summary
  return (
    <div className="min-h-screen bg-slate-950 p-6 text-white">
      <main className="mx-auto max-w-4xl space-y-5">
        <nav className="flex justify-between">
          <Link to="/patient/session" onClick={cleanup}>← Patient dashboard</Link>
          <button onClick={() => { cleanup(); clearPatientSession(); navigate('/patient', { replace: true }) }}>Sign Out</button>
        </nav>
        <h1 className="text-3xl font-bold">Camera exercise analysis</h1>
        <p className="capitalize">{exerciseName}{chosenExercise ? ` · ${side} side` : ''} · Target: {target ?? '—'} repetitions</p>
        <div className="rounded-xl border border-amber-700 bg-amber-950 p-4 text-amber-200">
          Real pose-based research measurements, not a simulation. This prototype is not clinically validated.
          Frames are sent to your configured AI server for processing and are not stored as video.
          Saved results include angles, repetitions, faults and model provenance. Use fictional accounts only.
        </div>
        {chosenExercise && <p className="rounded bg-amber-950 p-3 text-amber-200">Fictional-account practice only. Use an exercise approved by your clinician; stop if you feel pain. Practice results are not saved to clinician history or sent to AI agents.</p>}
        <label className="block">
          <input type="checkbox" checked={consent} disabled={busy} onChange={e => setConsent(e.target.checked)} className="mr-2" />
          I agree to send camera frames to the AI server for this research session.
        </label>
        <label className="block">
          <input type="checkbox" checked={voice} onChange={e => { setVoice(e.target.checked); if (!e.target.checked) { try { window.speechSynthesis?.cancel() } catch { /* optional speech */ } } }} className="mr-2" />
          Spoken guidance (voice instructions and rep count)
        </label>
        {chosenExercise ? (
          <label className="block">Repetitions to do{' '}
            <select value={targetReps} disabled={busy || status === 'finished'} onChange={e => setTargetReps(Number(e.target.value))} className="rounded bg-slate-800 p-2">
              {[3, 5, 8, 10].map(n => <option key={n} value={n}>{n}</option>)}
            </select>
          </label>
        ) : (
          <label className="block">Arm to analyse{' '}
            <select value={side} disabled={busy || status === 'finished'} onChange={e => setSide(e.target.value)} className="rounded bg-slate-800 p-2">
              <option value="right">Right</option><option value="left">Left</option>
            </select>
          </label>
        )}
        {chosenExercise === 'shoulder_abduction'
          ? <p className="text-sm text-slate-300">Stand facing the camera, 2–3 m away, both shoulders and hips in view. Raise your {side} arm out to the side.</p>
          : chosenExercise === 'elbow_flexion'
            ? <p className="text-sm text-slate-300">Turn side-on to the camera with your {side} side nearest it, 2–3 m away, upper body in view. Bend and straighten your {side} elbow.</p> : null}
        <div className="relative mx-auto aspect-[4/3] w-full max-w-3xl overflow-hidden rounded-xl bg-black">
          <video ref={video} autoPlay playsInline muted className="absolute inset-0 h-full w-full object-contain" />
          <canvas ref={overlay} width={640} height={480} className="pointer-events-none absolute inset-0 h-full w-full" />
        </div>
        <div className="grid grid-cols-3 gap-3 rounded-xl bg-slate-900 p-5">
          <div>Repetitions<p className="text-2xl">{reps} / {target ?? '—'}</p></div>
          <div>Measured angle<p className="text-2xl">{measurement?.joint_angle == null ? '—' : `${measurement.joint_angle.toFixed(1)}°`}</p></div>
          <div>Phase<p className="text-lg">{measurement?.phase || status}</p></div>
        </div>
        <p role="status">{measurement?.feedback || 'Tick the consent box, then press Start. Your camera opens and feedback appears here.'}</p>
        {measurement && <p className="text-sm text-slate-400">Tracking: {measurement.tracking ? 'visible' : 'unavailable'} · Angle source: {measurement.angle_source || 'none'} · Movement: {measurement.state}</p>}
        <p className="text-sm text-slate-400">Calibration uses your observed range. {chosenExercise ? 'Practice has no clinician-prescribed ROM target.' : 'The prescribed ROM is recorded for clinician review; it does not override the research algorithm’s thresholds.'}</p>
        {error && <p role="alert" className="rounded bg-red-950 p-4 text-red-300">{error}</p>}
        {saved && (
          <section role="status" className="space-y-3 rounded-xl border border-emerald-700 bg-emerald-950 p-5">
            <h2 className="text-xl font-bold">Session summary</h2>
            <p>{saved.saved ? `Saved ${saved.total_reps} repetitions. Your clinician can review this session.` : saved.reason}</p>
            {summary && (
              <>
                <div className="grid grid-cols-3 gap-3">
                  <div>Repetitions<p className="text-2xl">{summary.total_reps}</p></div>
                  <div>Mean range of motion<p className="text-2xl">{summary.mean_rom == null ? '—' : `${summary.mean_rom.toFixed(1)}°`}</p></div>
                  <div>Mean quality<p className="text-2xl">{summary.mean_quality == null ? '—' : summary.mean_quality.toFixed(0)}</p></div>
                </div>
                {summary.reps.length > 0 && (
                  <table className="w-full text-left text-sm">
                    <thead><tr className="text-slate-300"><th>Rep</th><th>ROM</th><th>Time</th><th>Quality</th><th>Feedback</th></tr></thead>
                    <tbody>
                      {summary.reps.map(rep => (
                        <tr key={rep.rep_number} className="border-t border-emerald-900">
                          <td>{rep.rep_number}</td>
                          <td>{rep.rom?.toFixed(0)}°</td>
                          <td>{rep.duration_s?.toFixed(1)} s</td>
                          <td>{rep.quality_score?.toFixed?.(0) ?? '—'}</td>
                          <td>{rep.faults?.length ? rep.faults.join('; ') : 'Good form'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </>
            )}
            <button onClick={() => { cleanup(); setStatus('idle'); setMeasurement(null); setSaved(null) }}
              className="rounded-lg bg-blue-600 px-5 py-3">Do another set</button>
            <Link className="ml-4 text-blue-300" to="/patient/session">Back to dashboard</Link>
          </section>
        )}
        <div className="flex flex-wrap gap-3">
          <button onClick={start} disabled={busy || status === 'finished' || !consent || (!chosenExercise && !patient?.has_prescription)}
            className="rounded-lg bg-blue-600 px-5 py-3 disabled:opacity-50">{status === 'starting' ? 'Starting AI…' : 'Start real analysis'}</button>
          <button onClick={stop} disabled={status === 'idle' || status === 'saving'} className="rounded-lg bg-slate-700 px-5 py-3 disabled:opacity-50">Stop and discard / Reset</button>
          <button onClick={save} disabled={!sessionId.current || reps < 1 || status === 'saving'}
            className="rounded-lg bg-emerald-700 px-5 py-3 disabled:opacity-50">{status === 'saving' ? 'Saving…' : 'End session & show summary'}</button>
        </div>
        <Link className="block text-blue-300" to="/patient/exercise-demo" onClick={cleanup}>Use the separate simulation instead</Link>
      </main>
    </div>
  )
}
