import React, { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-dist-min'
import {
  Activity, AlertTriangle, BarChart3, Box, CheckCircle2, Clock,
  Database, FlaskConical, GitBranch, ShieldCheck, Sliders, Wrench
} from 'lucide-react'

const VIEWS = [
  { id: 'overview', label: '1. Laboratory Overview', icon: FlaskConical },
  { id: 'sim', label: '2. 3D Simulation', icon: Box },
  { id: 'sensors', label: '3. Live Sensor Monitoring', icon: Activity },
  { id: 'intelligence', label: '4. Failure Intelligence', icon: AlertTriangle },
  { id: 'causal', label: '5. Causal Evidence Graph', icon: GitBranch },
  { id: 'safety', label: '6. Safety Supervisor', icon: ShieldCheck },
  { id: 'recovery', label: '7. Recovery Operations', icon: Wrench },
  { id: 'integrity', label: '8. Sample Integrity', icon: CheckCircle2 },
  { id: 'timeline', label: '9. Experiment Timeline', icon: Clock },
  { id: 'dataset', label: '10. Dataset Management', icon: Database },
  { id: 'benchmark', label: '11. Benchmark Evaluation', icon: Sliders },
  { id: 'analytics', label: '12. Research Analytics', icon: BarChart3 },
]

function PlotlyChart({ data, layout, style }) {
  const ref = useRef(null)
  useEffect(() => {
    if (!ref.current) return
    Plotly.newPlot(ref.current, data, {
      paper_bgcolor: '#121826',
      plot_bgcolor: '#121826',
      font: { color: '#e6edf7', size: 12 },
      margin: { t: 36, r: 20, b: 42, l: 48 },
      ...layout,
    }, { responsive: true, displayModeBar: false })
  }, [data, layout])
  return <div ref={ref} style={{ width: '100%', height: 300, ...style }} />
}

export default function App() {
  const [view, setView] = useState('overview')
  const [state, setState] = useState(null)
  const [catalog, setCatalog] = useState([])
  const [faultCode, setFaultCode] = useState('NONE')
  const [severity, setSeverity] = useState('MEDIUM')
  const [seed, setSeed] = useState(42)
  const [busy, setBusy] = useState(false)
  const [liveTwin, setLiveTwin] = useState(null)
  const [camPreset, setCamPreset] = useState('lab_overview')
  const [camImg, setCamImg] = useState(null)
  const [selectedObj, setSelectedObj] = useState('VIAL_01')
  const [autoSync, setAutoSync] = useState(true)

  const refreshTwin = async (preset = camPreset) => {
    try {
      const [lt, cf] = await Promise.all([
        fetch('/api/live-twin').then(r => r.json()),
        fetch(`/api/camera-feed/${preset}`).then(r => r.json()),
      ])
      setLiveTwin(lt)
      if (cf?.image_b64) setCamImg(cf.image_b64)
    } catch (_) {}
  }

  const refresh = async () => {
    const [st, cat] = await Promise.all([
      fetch('/api/state').then(r => r.json()),
      fetch('/api/fault-catalog').then(r => r.json()),
    ])
    setState(st)
    setCatalog(cat)
  }

  useEffect(() => {
    refresh()
    refreshTwin()
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/live`)
    ws.onmessage = () => refresh()
    return () => ws.close()
  }, [])

  useEffect(() => {
    if (view !== 'sim' || !autoSync) return
    const id = setInterval(() => refreshTwin(camPreset), 1200)
    return () => clearInterval(id)
  }, [view, autoSync, camPreset])

  const runEpisode = async () => {
    setBusy(true)
    try {
      await fetch('/api/episode/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          fault_code: faultCode === 'NONE' ? null : faultCode,
          severity,
          trigger_step: 2,
          seed: Number(seed),
        }),
      })
      await refresh()
    } finally {
      setBusy(false)
    }
  }

  const runBenchmark = async () => {
    setBusy(true)
    try {
      await fetch('/api/benchmark/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ trajectories_per_fault_severity: 50, nominal_count: 540, log_mlflow: true }),
      })
      await refresh()
    } finally {
      setBusy(false)
    }
  }

  const exportJson = () => {
    if (!state) return
    const blob = new Blob([JSON.stringify(state, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `labsentinel_export_${Date.now()}.json`
    a.click()
  }

  const ep = state?.latest_episode
  const diag = ep?.diagnosis
  const safety = ep?.safety_evaluation
  const rec = ep?.recovery_outcome
  const ver = ep?.verification_result
  const bench = state?.benchmark

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">LabSentinel AI</div>
        <div className="subbrand">Evidence-Grounded Self-Healing Lab</div>
        {VIEWS.map(v => {
          const Icon = v.icon
          return (
            <button key={v.id} className={`nav-btn ${view === v.id ? 'active' : ''}`} onClick={() => setView(v.id)}>
              <Icon size={15} /> {v.label}
            </button>
          )
        })}
      </aside>

      <main className="main">
        <div className="topbar">
          <div>
            <h2 style={{ margin: 0, fontSize: 19 }}>{VIEWS.find(v => v.id === view)?.label}</h2>
            <span style={{ fontSize: 12, color: 'var(--muted)' }}>
              Active Run: {ep?.run_id || 'None yet — click Run Episode'}
            </span>
          </div>
          <div className="controls">
            <select value={faultCode} onChange={e => setFaultCode(e.target.value)}>
              <option value="NONE">Nominal (No Fault)</option>
              {catalog.map(f => <option key={f.code} value={f.code}>{f.code}: {f.name}</option>)}
            </select>
            <select value={severity} onChange={e => setSeverity(e.target.value)}>
              <option value="LOW">LOW</option>
              <option value="MEDIUM">MEDIUM</option>
              <option value="HIGH">HIGH</option>
            </select>
            <input type="number" value={seed} onChange={e => setSeed(e.target.value)} style={{ width: 80 }} title="Seed" />
            <button className="primary" onClick={runEpisode} disabled={busy}>{busy ? 'Running...' : 'Run Episode'}</button>
            <button className="secondary" onClick={runBenchmark} disabled={busy}>Run Benchmark</button>
            <button className="secondary" onClick={exportJson}>Export JSON</button>
          </div>
        </div>

        <div className="banner">
          <strong>Simulation & Measurement Notice:</strong> MuJoCo simulates rigid-body mechanics & contacts; liquid volume, mixing, and analytical instruments are simulated by <code>ProcessStateEngine</code>. Benchmark metrics in Views 11–12 are actual measured outputs from <code>TraceSafe-Lab</code>.
        </div>

        {view === 'overview' && (
          <>
            <div className="grid">
              <div className="card"><h3>Failure Detected</h3><div className="metric">{diag ? (diag.failure_detected ? diag.fault_code : 'NOMINAL') : '—'}</div></div>
              <div className="card"><h3>Safety Decision</h3><div className="metric" style={{ fontSize: 18 }}>{safety?.decision || 'NOMINAL_PASS'}</div></div>
              <div className="card"><h3>Verification</h3><div className="metric">{ver ? (ver.verified ? 'VERIFIED' : 'FAILED') : '—'}</div></div>
              <div className="card"><h3>Sample State</h3><div className="metric">{ver?.final_sample_state || '—'}</div></div>
            </div>
            <div className="card">
              <h3>Recent Episodes</h3>
              <table>
                <thead><tr><th>Run ID</th><th>Fault</th><th>Severity</th><th>Verified</th><th>Exp Valid</th><th>Sample State</th></tr></thead>
                <tbody>
                  {(state?.recent_episodes || []).map(r => (
                    <tr key={r.run_id}>
                      <td>{r.run_id}</td><td>{r.fault_code || 'NOMINAL'}</td><td>{r.severity || '—'}</td>
                      <td>{String(r.verified)}</td><td>{String(r.experiment_valid)}</td><td><span className="badge info">{r.final_sample_state}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {view === 'sim' && (
          <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 14 }}>
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
                <h3 style={{ margin: 0 }}>Photorealistic MuJoCo Digital Twin ({camPreset})</h3>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button className="secondary" onClick={() => setAutoSync(a => !a)}>{autoSync ? 'Auto-Sync: ON' : 'Auto-Sync: OFF'}</button>
                  <button className="secondary" onClick={() => refreshTwin(camPreset)}>Refresh</button>
                  <a href={liveTwin?.studio_viewer_url || 'http://localhost:8080/'} target="_blank" rel="noreferrer">
                    <button className="primary">Open Interactive 3D Studio</button>
                  </a>
                </div>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 10 }}>
                {[
                  ['lab_overview', '1. Lab Overview'],
                  ['robot_closeup', '2. Robot Close-up'],
                  ['sample_handling', '3. Sample Handling'],
                  ['dispensing', '4. Dispensing'],
                  ['mixing', '5. Mixing'],
                  ['inspection', '6. Inspection'],
                  ['quarantine', '7. Quarantine'],
                ].map(([k, label]) => (
                  <button
                    key={k}
                    className={camPreset === k ? 'primary' : 'secondary'}
                    onClick={() => { setCamPreset(k); refreshTwin(k) }}
                    style={{ fontSize: 12, padding: '5px 9px' }}
                  >{label}</button>
                ))}
              </div>
              {camImg ? (
                <img src={`data:image/jpeg;base64,${camImg}`} alt="MuJoCo Digital Twin" style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />
              ) : (
                <div style={{ height: 340, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--muted)', border: '1px dashed var(--border)', borderRadius: 8 }}>
                  Waiting for MuJoCo offscreen render...
                </div>
              )}
              <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
                <button className="primary" onClick={async () => { await fetch('/api/live-twin/transfer', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source_id: 'VIAL_01', dest_station: 'dispensing' }) }); setTimeout(() => refreshTwin(camPreset), 1000) }}>
                  Trigger Live Transfer (VIAL_01 → dispensing)
                </button>
                <button className="secondary" onClick={async () => { await fetch('/api/live-twin/reset', { method: 'POST' }); setTimeout(() => refreshTwin(camPreset), 1200) }}>
                  Reset Live Lab
                </button>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="card">
                <h3>Live Robot & Studio Sync</h3>
                <p style={{ fontSize: 12, margin: '4px 0' }}>
                  <strong>Studio:</strong> <span className={`badge ${liveTwin?.studio_connected ? 'ok' : 'warn'}`}>{liveTwin?.studio_connected ? 'CONNECTED' : 'OFFLINE'}</span>
                  {' '} | <strong>Sim Time:</strong> {(liveTwin?.sim_time || 0).toFixed(2)}s | <strong>Contacts:</strong> {liveTwin?.ncon ?? 0}
                </p>
                <p style={{ fontSize: 12, margin: '4px 0' }}>
                  <strong>Last Transfer:</strong> {liveTwin?.last_transfer?.run_id || '—'} (<span className="badge info">{liveTwin?.last_transfer?.final_sample_state || 'IDLE'}</span>)
                </p>
                <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 6 }}>
                  {Object.entries(liveTwin?.joints || {}).map(([jn, jv]) => (
                    <div key={jn} style={{ display: 'flex', justifyContent: 'space-between' }}><span>{jn}</span><code>{Number(jv).toFixed(3)}</code></div>
                  ))}
                </div>
              </div>

              <div className="card">
                <h3>Object Inspector</h3>
                <select value={selectedObj} onChange={e => setSelectedObj(e.target.value)} style={{ width: '100%', marginBottom: 8 }}>
                  {Object.keys(liveTwin?.objects || { VIAL_01: {} }).map(id => <option key={id} value={id}>{id}</option>)}
                </select>
                {liveTwin?.objects?.[selectedObj] && (
                  <div style={{ fontSize: 12 }}>
                    <div><strong>Reagent:</strong> {liveTwin.objects[selectedObj].reagent}</div>
                    <div><strong>Type:</strong> {liveTwin.objects[selectedObj].kind} ({liveTwin.objects[selectedObj].color})</div>
                    <div><strong>Pos (m):</strong> <code>[{liveTwin.objects[selectedObj].pos.map(x => x.toFixed(3)).join(', ')}]</code></div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {view === 'sensors' && (
          <div className="card">
            <h3>Anomaly & Temporal Signal Timeline (Simulated Episode)</h3>
            <PlotlyChart
              data={[{
                x: (diag?.temporal_localization?.anomaly_timeline || []).map((_, i) => i),
                y: diag?.temporal_localization?.anomaly_timeline || [],
                type: 'scatter', mode: 'lines+markers', name: 'Combined Anomaly Score',
                line: { color: '#38bdf8', width: 2.5 },
              }]}
              layout={{ title: 'Step-wise Anomaly Score', xaxis: { title: 'Step' }, yaxis: { title: 'Score [0..1]', range: [0, 1.05] } }}
            />
          </div>
        )}

        {view === 'intelligence' && (
          <div className="card">
            <h3>Multimodal Diagnosis Report</h3>
            {diag ? (
              <div>
                <p><strong>Category:</strong> {diag.failure_category} | <strong>Severity:</strong> {diag.severity} | <strong>Confidence:</strong> {diag.confidence} | <strong>Abstain:</strong> {String(diag.abstain)}</p>
                <p><strong>Inferred Root Cause:</strong> {diag.likely_root_cause}</p>
                <p><strong>Recommended Action:</strong> <span className="badge warn">{diag.recommended_next_action}</span></p>
                <h4>Supporting Observed Facts (Distinct from Inferred Causes)</h4>
                <ul>{(diag.supporting_evidence || []).map((ev, i) => <li key={i}><code>{ev.rule_id}</code>: {ev.signal} = {String(ev.observed_value)} (threshold {String(ev.threshold)})</li>)}</ul>
              </div>
            ) : <p>Run an episode to inspect diagnosis.</p>}
          </div>
        )}

        {view === 'causal' && (
          <div className="card">
            <h3>Causal Evidence Graph (Observed Facts → Inferred Cause → Impact → Action)</h3>
            {(diag?.causal_graph?.nodes || []).map(n => (
              <div key={n.id} className="node-chip">
                <span className="badge info" style={{ marginRight: 8 }}>{n.node_type}</span> {n.label}
              </div>
            ))}
            {(!diag?.causal_graph?.nodes?.length) && <p style={{ color: 'var(--muted)' }}>No failure causal graph generated for nominal run.</p>}
          </div>
        )}

        {view === 'safety' && (
          <div className="card">
            <h3>Independent Safety Supervisor</h3>
            {safety ? (
              <pre style={{ fontSize: 12, overflowX: 'auto' }}>{JSON.stringify(safety, null, 2)}</pre>
            ) : <p>No safety intervention triggered (nominal episode).</p>}
          </div>
        )}

        {view === 'recovery' && (
          <div className="card">
            <h3>Recovery Operations & Independent Verification</h3>
            <pre style={{ fontSize: 12, overflowX: 'auto' }}>{JSON.stringify({ recovery: rec, verification: ver }, null, 2)}</pre>
          </div>
        )}

        {view === 'integrity' && (
          <div className="card">
            <h3>Sample Integrity Ledger</h3>
            <table>
              <thead><tr><th>Sample</th><th>Reagent</th><th>Vol (uL)</th><th>Location</th><th>State</th><th>Contaminated</th><th>Valid</th></tr></thead>
              <tbody>
                {(ep?.final_samples || []).map(s => (
                  <tr key={s.sample_id}>
                    <td>{s.sample_id}</td><td>{s.reagent}</td><td>{s.current_volume_ul.toFixed(1)}</td>
                    <td>{s.location}</td><td><span className="badge info">{s.state}</span></td>
                    <td>{String(Boolean(s.contaminated))}</td><td>{String(Boolean(s.experimental_validity))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {view === 'timeline' && (
          <div className="card">
            <h3>Experiment Event Timeline</h3>
            <table>
              <thead><tr><th>Step</th><th>Sim Time (s)</th><th>Event</th></tr></thead>
              <tbody>
                {(ep?.timeline || []).map((t, i) => (
                  <tr key={i}><td>{t.step}</td><td>{t.time.toFixed(3)}</td><td>{t.event}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {view === 'dataset' && (
          <div className="card">
            <h3>TraceSafe-Lab Dataset Manifest</h3>
            <pre style={{ fontSize: 12 }}>{JSON.stringify(bench?.dataset_summary || { info: 'Run Benchmark to generate 3,240 trajectories' }, null, 2)}</pre>
          </div>
        )}

        {view === 'benchmark' && (
          <div className="card">
            <h3>Measured Benchmark Evaluation (Baselines B0–B5)</h3>
            {bench ? (
              <table>
                <thead><tr><th>Baseline</th><th>F1</th><th>AUROC</th><th>Root-Cause Acc</th><th>Recovery</th><th>Prohibited</th><th>ECE</th></tr></thead>
                <tbody>
                  {Object.entries(bench.baselines_all_test).map(([k, v]) => (
                    <tr key={k}>
                      <td><strong>{k}</strong></td><td>{v.f1}</td><td>{v.auroc}</td><td>{v.root_cause_accuracy}</td>
                      <td>{v.recovery_success}</td><td>{v.prohibited_action_count}</td><td>{v.ece}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : <p>Click "Run Benchmark" to execute E1–E8 across 3,240 trajectories.</p>}
          </div>
        )}

        {view === 'analytics' && (
          <div className="card">
            <h3>Research Analytics (Actual Measured Benchmark Results)</h3>
            {bench ? (
              <PlotlyChart
                data={[
                  {
                    x: Object.keys(bench.baselines_all_test),
                    y: Object.values(bench.baselines_all_test).map(v => v.f1),
                    type: 'bar', name: 'Detection F1', marker: { color: '#38bdf8' },
                  },
                  {
                    x: Object.keys(bench.baselines_all_test),
                    y: Object.values(bench.baselines_all_test).map(v => v.root_cause_accuracy),
                    type: 'bar', name: 'Root-Cause Acc', marker: { color: '#22c55e' },
                  },
                  {
                    x: Object.keys(bench.baselines_all_test),
                    y: Object.values(bench.baselines_all_test).map(v => v.recovery_success),
                    type: 'bar', name: 'Recovery Success', marker: { color: '#a855f7' },
                  },
                ]}
                layout={{ barmode: 'group', title: 'Baselines B0–B5 Performance Comparison', yaxis: { range: [0, 1.05] } }}
              />
            ) : <p>Run Benchmark to populate analytics charts.</p>}
          </div>
        )}
      </main>
    </div>
  )
}
