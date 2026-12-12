import React, { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-dist-min'
import {
  Activity, AlertTriangle, BarChart3, Beaker, Box, CheckCircle2, Cpu,
  FileText, FlaskConical, GitBranch, LogOut, Settings, ShieldCheck, Sliders, Wrench
} from 'lucide-react'
import { apiFetch, clearAuth, getStoredUser, getToken, setAuth } from './api'

const PAGES = [
  { id: 'overview', label: '1. Overview Dashboard', icon: FlaskConical },
  { id: 'twin', label: '2. Digital Twin Studio', icon: Box },
  { id: 'robot', label: '3. Robot Operations', icon: Cpu },
  { id: 'experiments', label: '4. Experiment Manager', icon: Beaker },
  { id: 'samples', label: '5. Sample Management', icon: CheckCircle2 },
  { id: 'sensors', label: '6. Live Sensor Monitoring', icon: Activity },
  { id: 'intelligence', label: '7. Failure Intelligence', icon: AlertTriangle },
  { id: 'causal', label: '8. Causal Evidence Graph', icon: GitBranch },
  { id: 'safety', label: '9. Safety Supervisor', icon: ShieldCheck },
  { id: 'recovery', label: '10. Recovery Operations', icon: Wrench },
  { id: 'instruments', label: '11. Instrument & Process', icon: Sliders },
  { id: 'benchmark', label: '12. Benchmark & Research', icon: BarChart3 },
  { id: 'audit', label: '13. Audit & Reports', icon: FileText },
  { id: 'admin', label: '14. System Administration', icon: Settings, adminOnly: true },
]

function PlotlyChart({ data, layout, style }) {
  const ref = useRef(null)
  useEffect(() => {
    if (!ref.current) return
    Plotly.newPlot(ref.current, data, {
      paper_bgcolor: '#101624',
      plot_bgcolor: '#101624',
      font: { color: '#e6edf7', size: 12 },
      margin: { t: 36, r: 20, b: 42, l: 48 },
      ...layout,
    }, { responsive: true, displayModeBar: false })
  }, [data, layout])
  return <div ref={ref} style={{ width: '100%', height: 290, ...style }} />
}

export default function App() {
  const [user, setUser] = useState(getStoredUser())
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [authErr, setAuthErr] = useState('')
  const [cloudConnected, setCloudConnected] = useState(false)

  const [page, setPage] = useState('overview')
  const [state, setState] = useState(null)
  const [catalog, setCatalog] = useState([])
  const [liveTwin, setLiveTwin] = useState(null)
  const [experiments, setExperiments] = useState([])
  const [samples, setSamples] = useState([])
  const [auditRows, setAuditRows] = useState([])
  const [adminUsers, setAdminUsers] = useState([])
  const [adminSessions, setAdminSessions] = useState([])
  const [errorMsg, setErrorMsg] = useState('')
  const [busy, setBusy] = useState(false)

  // Controls state
  const [camPreset, setCamPreset] = useState('lab_overview')
  const [camImg, setCamImg] = useState(null)
  const [selectedObj, setSelectedObj] = useState('VIAL_01')
  const [faultFilter, setFaultFilter] = useState('')
  const [auditSearch, setAuditSearch] = useState('')
  const [expName, setExpName] = useState('Vial Transfer & Dispense Verification')
  const [expFault, setExpFault] = useState('NONE')
  const [expSeed, setExpSeed] = useState(42)
  const [manualEnabled, setManualEnabled] = useState(false)
  const [armJoints, setArmJoints] = useState([0.0, 0.45, 0.95, 1.74, 0.0])
  const [gripJoints, setGripJoints] = useState([0.0, 0.0])

  useEffect(() => {
    const onExpired = () => setUser(null)
    window.addEventListener('labsentinel:auth-expired', onExpired)
    return () => window.removeEventListener('labsentinel:auth-expired', onExpired)
  }, [])

  const loadAll = async () => {
    if (!getToken()) return
    try {
      const [st, cat, lt, exps, smps, aud] = await Promise.all([
        apiFetch('/api/state'),
        apiFetch('/api/fault-catalog'),
        apiFetch('/api/live-twin'),
        apiFetch('/api/experiments'),
        apiFetch('/api/samples'),
        apiFetch('/api/audit?limit=150'),
      ])
      setState(st)
      setCatalog(cat)
      setLiveTwin(lt)
      setExperiments(exps)
      setSamples(smps)
      setAuditRows(aud)
      setCloudConnected(true)
      if (user?.role === 'Administrator') {
        const [us, ss] = await Promise.all([apiFetch('/api/admin/users'), apiFetch('/api/admin/sessions')])
        setAdminUsers(us)
        setAdminSessions(ss)
      }
      setErrorMsg('')
    } catch (e) {
      setCloudConnected(false)
      setErrorMsg(e.message)
    }
  }

  const refreshCam = async (preset = camPreset) => {
    if (!getToken()) return
    try {
      const cf = await apiFetch(`/api/camera-feed/${preset}`)
      if (cf?.image_b64) setCamImg(cf.image_b64)
    } catch (_) {}
  }

  useEffect(() => {
    if (!user) return
    loadAll()
    refreshCam()
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/live?token=${encodeURIComponent(getToken() || '')}`)
    ws.onmessage = () => loadAll()
    return () => ws.close()
  }, [user])

  const handleLogin = async (e) => {
    e.preventDefault()
    setAuthErr('')
    try {
      const data = await apiFetch('/api/auth/login', {
        method: 'POST',
        body: JSON.stringify({ username, password }),
      })
      setAuth(data.token, data.user)
      setUser(data.user)
    } catch (err) {
      setAuthErr(err.message)
    }
  }

  const handleLogout = async () => {
    try { await apiFetch('/api/auth/logout', { method: 'POST' }) } catch (_) {}
    clearAuth()
    setUser(null)
  }

  const canControlRobot = user && ['Administrator', 'Researcher', 'Operator'].includes(user.role)
  const canBenchmark = user && ['Administrator', 'Researcher'].includes(user.role)
  const studioOnline = Boolean(liveTwin?.studio_connected)
  const hybridOnline = Boolean(liveTwin?.remote_node_connected)
  const nodeOnline = studioOnline || hybridOnline || liveTwin?.node_status === 'ONLINE'
  const nodeLabel = studioOnline ? 'Connected (Local Studio)' : (hybridOnline ? 'Connected (Hybrid Node)' : 'Disconnected')

  if (!user) {
    return (
      <div className="login-wrap">
        <form className="login-card" onSubmit={handleLogin}>
          <div className="brand" style={{ fontSize: 20 }}>LabSentinel AI</div>
          <div className="subbrand">Laboratory Operations Platform — Sign In</div>
          {authErr && <div className="err-banner">{authErr}</div>}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <label style={{ fontSize: 12, color: 'var(--muted)' }}>Username</label>
            <input value={username} onChange={e => setUsername(e.target.value)} placeholder="operator" required />
            <label style={{ fontSize: 12, color: 'var(--muted)' }}>Password</label>
            <input type="password" value={password} onChange={e => setPassword(e.target.value)} placeholder="Enter password" required />
            <button className="primary" type="submit" style={{ marginTop: 6 }}>Sign In</button>
          </div>
          <div style={{ marginTop: 14, fontSize: 11, color: 'var(--muted)' }}>
            Simulation-only platform. Local dev accounts: <code>admin</code>, <code>researcher</code>, <code>operator</code>, <code>viewer</code>.
          </div>
        </form>
      </div>
    )
  }

  const ep = state?.latest_episode
  const diag = ep?.diagnosis
  const safety = ep?.safety_evaluation
  const rec = ep?.recovery_outcome
  const ver = ep?.verification_result
  const bench = state?.benchmark
  const estopActive = Boolean(state?.emergency_stop_active || liveTwin?.emergency_stop_active || safety?.decision === 'EMERGENCY_STOP')
  const faultDetected = Boolean(diag?.failure_detected)
  const expStatusLabel = busy ? 'Running' : (ep ? 'Completed' : 'Idle')

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">LabSentinel AI</div>
        <div className="subbrand">Laboratory Operations Platform</div>
        {PAGES.filter(p => !p.adminOnly || user.role === 'Administrator').map(p => {
          const Icon = p.icon
          return (
            <button key={p.id} className={`nav-btn ${page === p.id ? 'active' : ''}`} onClick={() => setPage(p.id)}>
              <Icon size={14} /> {p.label}
            </button>
          )
        })}
      </aside>

      <main className="main">
        <div className="topbar">
          <div>
            <div style={{ fontSize: 11, color: 'var(--muted)' }}>LabSentinel / {PAGES.find(p => p.id === page)?.label}</div>
            <h2 style={{ margin: '2px 0 0 0', fontSize: 18 }}>{PAGES.find(p => p.id === page)?.label}</h2>
          </div>
          <div className="controls">
            <span className={`badge ${cloudConnected ? 'ok' : 'err'}`}>
              Cloud: {cloudConnected ? 'Connected' : 'Disconnected'}
            </span>
            <span className={`badge ${nodeOnline ? 'ok' : 'err'}`}>
              Sim Node: {nodeLabel}
            </span>
            <span className={`badge ${busy ? 'warn' : 'info'}`}>
              Experiment: {expStatusLabel}
            </span>
            {faultDetected && (
              <span className="badge err">Fault Detected: {diag.fault_code}</span>
            )}
            <span className={`badge ${estopActive ? 'err' : 'ok'}`}>
              E-Stop: {estopActive ? 'ACTIVE' : 'Clear'}
            </span>
            <span className="badge purple">{user.username} ({user.role})</span>
            <button className="secondary" onClick={loadAll}>Refresh</button>
            <button className="secondary" onClick={handleLogout}><LogOut size={13} /></button>
          </div>
        </div>

        <div className="banner">
          <strong>Simulation & Safety Notice:</strong> MuJoCo simulates rigid-body mechanics & contacts; liquid volume, mixing, and analytical instruments are simulated by <code>ProcessStateEngine</code>. Configured safety thresholds are simulation-only limits, not certified wet-lab safety ratings.
        </div>
        {errorMsg && <div className="err-banner">{errorMsg}</div>}

        {/* PAGE 1: OVERVIEW */}
        {page === 'overview' && (
          <>
            <div className="grid">
              <div className="card"><h3>Cloud Backend</h3><div className="metric">{cloudConnected ? 'Connected' : 'Disconnected'}</div></div>
              <div className="card"><h3>Simulation Node</h3><div className="metric" style={{ fontSize: 16 }}>{nodeLabel}</div></div>
              <div className="card"><h3>Experiment Status</h3><div className="metric" style={{ fontSize: 17 }}>{expStatusLabel}</div></div>
              <div className="card"><h3>Latest Fault</h3><div className="metric">{diag ? (diag.failure_detected ? `FAULT: ${diag.fault_code}` : 'NOMINAL') : 'Unavailable'}</div></div>
              <div className="card"><h3>E-Stop / Safety</h3><div className="metric" style={{ fontSize: 17 }}>{estopActive ? 'E-STOP ACTIVE' : (safety?.decision || 'NOMINAL_GUARD')}</div></div>
            </div>
            <div className="card">
              <h3>Recent Episode Activity</h3>
              {(state?.recent_episodes || []).length ? (
                <table>
                  <thead><tr><th>Run ID</th><th>Fault</th><th>Severity</th><th>Verified</th><th>Valid</th><th>State</th></tr></thead>
                  <tbody>
                    {state.recent_episodes.map(r => (
                      <tr key={r.run_id}>
                        <td><code>{r.run_id}</code></td><td>{r.fault_code || 'NOMINAL'}</td><td>{r.severity || '—'}</td>
                        <td>{String(r.verified)}</td><td>{String(r.experiment_valid)}</td><td><span className="badge info">{r.final_sample_state}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : <p style={{ color: 'var(--muted)', fontSize: 13 }}>No episodes run in current backend session yet.</p>}
            </div>
          </>
        )}

        {/* PAGE 2: DIGITAL TWIN STUDIO */}
        {page === 'twin' && (
          <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 14 }}>
            <div className="card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                <h3 style={{ margin: 0 }}>MuJoCo PBR Digital Twin ({camPreset})</h3>
                <a href={liveTwin?.studio_viewer_url || 'http://localhost:8080/'} target="_blank" rel="noreferrer">
                  <button className="primary">Open Interactive 3D Studio</button>
                </a>
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 10 }}>
                {Object.keys(liveTwin?.camera_presets || { lab_overview: '' }).map(k => (
                  <button key={k} className={camPreset === k ? 'primary' : 'secondary'} onClick={() => { setCamPreset(k); refreshCam(k) }}>{k}</button>
                ))}
              </div>
              {camImg ? (
                <img src={`data:image/jpeg;base64,${camImg}`} alt="MuJoCo Digital Twin" style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />
              ) : <p style={{ color: 'var(--muted)' }}>Offscreen render unavailable.</p>}
              <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
                <button className="primary" disabled={!canControlRobot || !nodeOnline} onClick={async () => { await apiFetch('/api/live-twin/transfer', { method: 'POST', body: JSON.stringify({ source_id: 'VIAL_01', dest_station: 'dispensing' }) }); loadAll() }}>
                  Run Transfer (VIAL_01 → dispensing)
                </button>
                <button className="secondary" disabled={!canControlRobot || !nodeOnline} onClick={async () => { await apiFetch('/api/live-twin/reset', { method: 'POST' }); loadAll() }}>
                  Reset Simulation
                </button>
              </div>
            </div>
            <div className="card">
              <h3>Object Inspector & Live Sync</h3>
              <p style={{ fontSize: 12 }}><strong>Sim Time:</strong> {liveTwin?.sim_time != null ? `${liveTwin.sim_time.toFixed(2)}s` : 'OFFLINE'} | <strong>Contacts:</strong> {liveTwin?.ncon ?? '—'}</p>
              <select value={selectedObj} onChange={e => setSelectedObj(e.target.value)} style={{ width: '100%', marginBottom: 8 }}>
                {Object.keys(liveTwin?.objects || { VIAL_01: {} }).map(id => <option key={id} value={id}>{id}</option>)}
              </select>
              {liveTwin?.objects?.[selectedObj] && (
                <div style={{ fontSize: 12, marginBottom: 10 }}>
                  <div><strong>Reagent:</strong> {liveTwin.objects[selectedObj].reagent}</div>
                  <div><strong>Pos (m):</strong> <code>[{liveTwin.objects[selectedObj].pos.map(x => x.toFixed(3)).join(', ')}]</code></div>
                </div>
              )}
              <h4>Last Live Transfer</h4>
              <pre style={{ fontSize: 11, overflowX: 'auto' }}>{JSON.stringify(liveTwin?.last_transfer ? { run_id: liveTwin.last_transfer.run_id, grasp: liveTwin.last_transfer.grasp_verified, transfer: liveTwin.last_transfer.transfer_verified, release: liveTwin.last_transfer.release_verified, state: liveTwin.last_transfer.final_sample_state } : { status: 'None' }, null, 2)}</pre>
            </div>
          </div>
        )}

        {/* PAGE 3: ROBOT OPERATIONS */}
        {page === 'robot' && (
          <div className="card">
            <h3>7-Joint Robot Operations & Control Ownership</h3>
            {!nodeOnline && <div className="err-banner">Simulation node OFFLINE — live robot commands disabled.</div>}
            <div style={{ display: 'flex', gap: 8, marginBottom: 14, flexWrap: 'wrap' }}>
              <button className="danger" disabled={!canControlRobot || !nodeOnline} onClick={() => apiFetch('/api/robot/estop', { method: 'POST' }).then(loadAll)}>EMERGENCY STOP</button>
              <button className="amethyst" disabled={!canControlRobot || !nodeOnline} onClick={() => apiFetch('/api/robot/reset-safe', { method: 'POST' }).then(loadAll)}>Reset to Safe Position</button>
              <button className={manualEnabled ? 'primary' : 'secondary'} disabled={!canControlRobot || !nodeOnline} onClick={async () => { const next = !manualEnabled; setManualEnabled(next); await apiFetch('/api/robot/manual', { method: 'POST', body: JSON.stringify({ manual_enabled: next, arm: armJoints, gripper: gripJoints }) }); loadAll() }}>
                {manualEnabled ? 'Disable Manual Control' : 'Enable Manual Control'}
              </button>
            </div>
            {['j1_pan', 'j2_lift', 'j3_elbow', 'j4_wrist_pitch', 'j5_wrist_roll'].map((jn, idx) => (
              <div key={jn} style={{ display: 'grid', gridTemplateColumns: '140px 1fr 90px', gap: 10, alignItems: 'center', marginBottom: 8 }}>
                <code>{jn}</code>
                <input type="range" min={-2.5} max={2.5} step={0.02} value={armJoints[idx]} disabled={!manualEnabled || !canControlRobot || !nodeOnline}
                  onChange={e => { const next = [...armJoints]; next[idx] = Number(e.target.value); setArmJoints(next) }} />
                <code>actual: {liveTwin?.joints?.[jn] != null ? liveTwin.joints[jn].toFixed(2) : '—'}</code>
              </div>
            ))}
            <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
              <button className="primary" disabled={!manualEnabled || !canControlRobot || !nodeOnline} onClick={() => apiFetch('/api/robot/manual', { method: 'POST', body: JSON.stringify({ manual_enabled: true, arm: armJoints, gripper: gripJoints }) }).then(loadAll)}>Apply Joint Targets</button>
              <button className="secondary" disabled={!manualEnabled || !canControlRobot || !nodeOnline} onClick={() => { setGripJoints([0.0, 0.0]); apiFetch('/api/robot/manual', { method: 'POST', body: JSON.stringify({ manual_enabled: true, arm: armJoints, gripper: [0.0, 0.0] }) }).then(loadAll) }}>Open Gripper</button>
              <button className="secondary" disabled={!manualEnabled || !canControlRobot || !nodeOnline} onClick={() => { setGripJoints([0.018, 0.018]); apiFetch('/api/robot/manual', { method: 'POST', body: JSON.stringify({ manual_enabled: true, arm: armJoints, gripper: [0.018, 0.018] }) }).then(loadAll) }}>Close Gripper</button>
            </div>
          </div>
        )}

        {/* PAGE 4: EXPERIMENT MANAGER */}
        {page === 'experiments' && (
          <>
            <div className="card">
              <h3>Create & Run Experiment</h3>
              <div className="controls">
                <input value={expName} onChange={e => setExpName(e.target.value)} style={{ width: 260 }} placeholder="Experiment name" />
                <select value={expFault} onChange={e => setExpFault(e.target.value)}>
                  <option value="NONE">Nominal (No Fault)</option>
                  {catalog.map(f => <option key={f.code} value={f.code}>{f.code}: {f.name}</option>)}
                </select>
                <input type="number" value={expSeed} onChange={e => setExpSeed(Number(e.target.value))} style={{ width: 80 }} />
                <button className="primary" disabled={!canControlRobot || busy} onClick={async () => { setBusy(true); try { await apiFetch('/api/experiments', { method: 'POST', body: JSON.stringify({ name: expName, fault_code: expFault === 'NONE' ? null : expFault, seed: expSeed }) }); await loadAll() } finally { setBusy(false) } }}>Create Experiment</button>
                <button className="amethyst" disabled={!canControlRobot || busy} onClick={async () => { setBusy(true); try { await apiFetch('/api/episode/run', { method: 'POST', body: JSON.stringify({ fault_code: expFault === 'NONE' ? null : expFault, seed: expSeed }) }); await loadAll() } finally { setBusy(false) } }}>Quick Run Episode</button>
              </div>
            </div>
            <div className="card">
              <h3>Saved Experiments</h3>
              <table>
                <thead><tr><th>ID</th><th>Name</th><th>Fault</th><th>Seed</th><th>Status</th><th>Run ID</th><th>Action</th></tr></thead>
                <tbody>
                  {experiments.map(ex => (
                    <tr key={ex.exp_id}>
                      <td><code>{ex.exp_id}</code></td><td>{ex.name}</td><td>{ex.fault_code || 'NOMINAL'}</td><td>{ex.seed}</td>
                      <td><span className="badge info">{ex.status}</span></td><td><code>{ex.run_id || '—'}</code></td>
                      <td><button className="primary" disabled={!canControlRobot || busy} onClick={async () => { setBusy(true); try { await apiFetch(`/api/experiments/${ex.exp_id}/run`, { method: 'POST' }); await loadAll() } finally { setBusy(false) } }}>Execute</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {/* PAGE 5: SAMPLE MANAGEMENT */}
        {page === 'samples' && (
          <div className="card">
            <h3>Sample Inventory & Provenance Ledger</h3>
            <table>
              <thead><tr><th>Run ID</th><th>Sample</th><th>Reagent</th><th>Vol (uL)</th><th>Location</th><th>State</th><th>Contam</th><th>Valid</th><th>Action</th></tr></thead>
              <tbody>
                {samples.slice(0, 30).map(s => (
                  <tr key={`${s.run_id}_${s.sample_id}`}>
                    <td><code>{s.run_id}</code></td><td>{s.sample_id}</td><td>{s.reagent}</td><td>{s.current_volume_ul}</td><td>{s.location}</td>
                    <td><span className="badge info">{s.state}</span></td><td>{String(Boolean(s.contaminated))}</td><td>{String(Boolean(s.experimental_validity))}</td>
                    <td><button className="danger" disabled={!canControlRobot} onClick={() => apiFetch(`/api/samples/${s.run_id}/${s.sample_id}/quarantine`, { method: 'POST', body: JSON.stringify({ reason: 'Operator manual quarantine' }) }).then(loadAll)}>Quarantine</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* PAGE 6: LIVE SENSOR MONITORING */}
        {page === 'sensors' && (
          <div className="card">
            <h3>Multimodal Sensor & Anomaly Timeline</h3>
            <PlotlyChart
              data={[{ x: (diag?.temporal_localization?.anomaly_timeline || []).map((_, i) => i), y: diag?.temporal_localization?.anomaly_timeline || [], type: 'scatter', mode: 'lines+markers', line: { color: '#38bdf8' } }]}
              layout={{ title: 'Step-wise Anomaly Score (from latest episode)', xaxis: { title: 'Step' }, yaxis: { title: 'Score [0..1]', range: [0, 1.05] } }}
            />
          </div>
        )}

        {/* PAGE 7: FAILURE INTELLIGENCE */}
        {page === 'intelligence' && (
          <>
            <div className="card">
              <h3>Latest Diagnosis (Observed Facts vs Inferred Root Cause)</h3>
              {diag ? (
                <div style={{ fontSize: 13 }}>
                  <p><strong>Detected:</strong> {String(diag.failure_detected)} | <strong>Code:</strong> {diag.fault_code || 'NONE'} | <strong>Confidence:</strong> {diag.confidence} | <strong>Abstain:</strong> {String(diag.abstain)}</p>
                  <p><strong>Inferred Root Cause (Hypothesis):</strong> {diag.likely_root_cause}</p>
                  <h4>Observed Evidence (Raw Facts)</h4>
                  <ul>{(diag.supporting_evidence || []).map((ev, i) => <li key={i}><code>{ev.rule_id}</code>: {ev.signal} = {String(ev.observed_value)} (thr {String(ev.threshold)})</li>)}</ul>
                </div>
              ) : <p style={{ color: 'var(--muted)' }}>Run an episode to inspect diagnosis.</p>}
            </div>
            <div className="card">
              <h3>18-Scenario Fault Catalog (F01–F18)</h3>
              <input placeholder="Filter faults..." value={faultFilter} onChange={e => setFaultFilter(e.target.value)} style={{ marginBottom: 10, width: 260 }} />
              <table>
                <thead><tr><th>Code</th><th>Name</th><th>Category</th><th>Recoverable</th><th>Impact</th></tr></thead>
                <tbody>
                  {catalog.filter(f => f.code.includes(faultFilter.toUpperCase()) || f.name.toLowerCase().includes(faultFilter.toLowerCase())).map(f => (
                    <tr key={f.code}><td><code>{f.code}</code></td><td>{f.name}</td><td>{f.category}</td><td>{String(f.recoverable)}</td><td><span className="badge warn">{f.default_sample_impact}</span></td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {/* PAGE 8: CAUSAL EVIDENCE GRAPH */}
        {page === 'causal' && (
          <div className="card">
            <h3>Causal Evidence Graph</h3>
            {(diag?.causal_graph?.nodes || []).map(n => (
              <div key={n.id} className="node-chip"><span className="badge info" style={{ marginRight: 8 }}>{n.node_type}</span> {n.label}</div>
            ))}
            {(!diag?.causal_graph?.nodes?.length) && <p style={{ color: 'var(--muted)' }}>No causal graph generated for nominal or unexecuted episode.</p>}
          </div>
        )}

        {/* PAGE 9: SAFETY SUPERVISOR */}
        {page === 'safety' && (
          <div className="card">
            <h3>Deterministic Safety Supervisor (Configured Simulation Limits)</h3>
            <pre style={{ fontSize: 12 }}>{JSON.stringify({ configured_limits: state?.safety_limits, latest_safety_evaluation: safety || 'Nominal (no intervention)' }, null, 2)}</pre>
          </div>
        )}

        {/* PAGE 10: RECOVERY OPERATIONS */}
        {page === 'recovery' && (
          <div className="card">
            <h3>Recovery Operations & Independent Verification</h3>
            <pre style={{ fontSize: 12 }}>{JSON.stringify({ recovery: rec, independent_verification: ver }, null, 2)}</pre>
          </div>
        )}

        {/* PAGE 11: INSTRUMENT & PROCESS MONITORING */}
        {page === 'instruments' && (
          <div className="card">
            <h3>Simulated Laboratory Instruments (ProcessStateEngine)</h3>
            <p style={{ fontSize: 12, color: 'var(--muted)' }}>Note: Dispenser, orbital mixer, spectrometer, balance, and pH readings are software-simulated.</p>
            <pre style={{ fontSize: 12 }}>{JSON.stringify(ep?.final_samples || samples.slice(0, 5), null, 2)}</pre>
          </div>
        )}

        {/* PAGE 12: BENCHMARK & RESEARCH LAB */}
        {page === 'benchmark' && (
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>TraceSafe-Lab Benchmark (B0–B5, E1–E8)</h3>
              <button className="primary" disabled={!canBenchmark || busy} onClick={async () => { setBusy(true); try { await apiFetch('/api/benchmark/run', { method: 'POST', body: JSON.stringify({ trajectories_per_fault_severity: 50, nominal_count: 540, log_mlflow: true }) }); await loadAll() } finally { setBusy(false) } }}>
                {busy ? 'Running...' : 'Run Benchmark (3,240 Trajectories)'}
              </button>
            </div>
            {bench ? (
              <>
                <PlotlyChart
                  data={[
                    { x: Object.keys(bench.baselines_all_test), y: Object.values(bench.baselines_all_test).map(v => v.f1), type: 'bar', name: 'F1', marker: { color: '#38bdf8' } },
                    { x: Object.keys(bench.baselines_all_test), y: Object.values(bench.baselines_all_test).map(v => v.root_cause_accuracy), type: 'bar', name: 'Root-Cause Acc', marker: { color: '#22c55e' } },
                    { x: Object.keys(bench.baselines_all_test), y: Object.values(bench.baselines_all_test).map(v => v.recovery_success), type: 'bar', name: 'Recovery', marker: { color: '#8b5cf6' } },
                  ]}
                  layout={{ barmode: 'group', title: 'Measured Baselines B0–B5', yaxis: { range: [0, 1.05] } }}
                />
              </>
            ) : <p style={{ color: 'var(--muted)' }}>Benchmark not yet executed in this artifacts directory.</p>}
          </div>
        )}

        {/* PAGE 13: AUDIT & REPORTS */}
        {page === 'audit' && (
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>Append-Only System Audit Log</h3>
              <div className="controls">
                <input placeholder="Search actor/action..." value={auditSearch} onChange={e => setAuditSearch(e.target.value)} />
                <button className="secondary" onClick={() => apiFetch(`/api/audit?search=${encodeURIComponent(auditSearch)}`).then(setAuditRows)}>Search</button>
                <button className="primary" onClick={async () => { const csv = await apiFetch('/api/audit/export'); const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' })); a.download = 'labsentinel_audit.csv'; a.click() }}>Export CSV</button>
              </div>
            </div>
            <table>
              <thead><tr><th>Time</th><th>Actor</th><th>Role</th><th>Category</th><th>Action</th><th>Outcome</th></tr></thead>
              <tbody>
                {auditRows.slice(0, 40).map(a => (
                  <tr key={a.audit_id}>
                    <td>{new Date(a.timestamp * 1000).toLocaleTimeString()}</td><td>{a.actor}</td><td>{a.role}</td><td>{a.category}</td><td>{a.action}</td><td><span className="badge info">{a.outcome}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* PAGE 14: SYSTEM ADMINISTRATION */}
        {page === 'admin' && user.role === 'Administrator' && (
          <div className="card">
            <h3>Users, Roles & Active Sessions</h3>
            <table>
              <thead><tr><th>Username</th><th>Full Name</th><th>Role</th><th>Active</th></tr></thead>
              <tbody>
                {adminUsers.map(u => (
                  <tr key={u.user_id}><td>{u.username}</td><td>{u.full_name}</td><td><span className="badge purple">{u.role}</span></td><td>{String(Boolean(u.active))}</td></tr>
                ))}
              </tbody>
            </table>
            <h4 style={{ marginTop: 14 }}>Recent Sessions</h4>
            <table>
              <thead><tr><th>Session ID</th><th>User</th><th>Role</th><th>Revoked</th></tr></thead>
              <tbody>
                {adminSessions.slice(0, 15).map(s => (
                  <tr key={s.session_id}><td><code>{s.session_id}</code></td><td>{s.username}</td><td>{s.role}</td><td>{String(Boolean(s.revoked))}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </main>
    </div>
  )
}
