import { useEffect, useState } from 'react'
import { api, type Sequence, type Triage } from './api'

// how odd a line looked to LogBERT: the rank of the real key when it was masked alone
function heat(rank: number | null, unseen: boolean) {
  if (unseen) return 'h4'
  if (rank === null) return ''
  if (rank > 10) return 'h3'
  if (rank > 3) return 'h2'
  if (rank > 1) return 'h1'
  return ''
}

export function LogView({ id }: { id: string }) {
  const [seq, setSeq] = useState<Sequence | null>(null)
  const [triage, setTriage] = useState<Triage | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [reviewer, setReviewer] = useState('')
  const [choices, setChoices] = useState<Record<number, boolean>>({})

  useEffect(() => {
    setSeq(null)
    setTriage(null)
    setChoices({})
    setError('')
    api.sequence(id).then(setSeq)
  }, [id])

  const runTriage = () => {
    setBusy(true)
    setError('')
    api
      .triage(id)
      .then(setTriage)
      .catch((e) => setError(String(e.message ?? e)))
      .finally(() => setBusy(false))
  }

  const submit = () => {
    if (!triage) return
    const decisions = triage.actions.map((_, i) => ({ approved: !!choices[i], by: reviewer }))
    api
      .decide(triage.thread, decisions)
      .then((r) => setTriage({ ...triage, actions: r.actions }))
      .catch((e) => setError(String(e.message ?? e)))
  }

  if (!seq) return <section className="detail muted">Loading…</section>
  const odd = seq.lines.filter((l) => l.unseen || (l.rank ?? 0) > 3).length

  return (
    <section className="detail">
      <header className="detail-head">
        <div>
          <div className="eyebrow">{seq.system}</div>
          <h2 className="mono">{seq.name}</h2>
        </div>
        <dl>
          <div>
            <dt>Detector</dt>
            <dd className={seq.flagged ? 'red' : seq.flagged === false ? 'green' : ''}>
              {seq.flagged === null ? 'not scored' : seq.flagged ? 'anomalous' : 'normal'}
            </dd>
          </div>
          {seq.misses !== null && (
            <div>
              <dt>Misses / allowed</dt>
              <dd>
                {seq.misses} / {seq.r}
              </dd>
            </div>
          )}
          <div>
            <dt>Ground truth</dt>
            <dd className={seq.label ? 'red' : 'green'}>{seq.label ? 'anomaly' : 'normal'}</dd>
          </div>
          <div>
            <dt>Lines</dt>
            <dd>{seq.length ?? seq.lines.length}</dd>
          </div>
        </dl>
      </header>

      <div className="panes">
        <div className="logs">
          <div className="pane-head">
            <span>Log lines</span>
            {seq.dataset !== 'SSH' && (
              <span className="legend">
                <i className="h1" />
                2nd–3rd guess <i className="h2" />
                4th–10th <i className="h3" />
                beyond <i className="h4" />
                never seen in training · {odd} odd lines
              </span>
            )}
          </div>
          <ol>
            {seq.lines.map((l, i) => (
              <li
                key={i}
                className={heat(l.rank, l.unseen)}
                title={l.rank ? `rank ${l.rank}; expected: ${l.expected.join(' | ')}` : ''}
              >
                <span className="ln">{i + 1}</span>
                <span className="txt">{l.text}</span>
              </li>
            ))}
          </ol>
        </div>

        <aside className="triage">
          <div className="pane-head">
            <span>Triage</span>
            <button onClick={runTriage} disabled={busy}>
              {busy ? 'Assessing…' : triage ? 'Run again' : 'Run triage agent'}
            </button>
          </div>
          {error && <p className="error">{error}</p>}
          {!triage && !busy && (
            <p className="muted pad">
              The agent reads the excerpt, decides whether it is a fault, an attack or nothing, looks up MITRE ATT&CK
              only for attacks, and proposes next steps. It never runs them: each one waits for your decision.
            </p>
          )}
          {triage && (
            <div className="pad">
              <div className={'verdict v-' + triage.verdict.split(' ')[0]}>{triage.verdict}</div>
              <p className="sum">{triage.summary}</p>
              <dl className="facts">
                <dt>Component</dt>
                <dd>{triage.component}</dd>
                <dt>Evidence</dt>
                <dd>{triage.evidence_lines.length ? triage.evidence_lines.map((n) => `#${n}`).join(' ') : '—'}</dd>
                <dt>ATT&CK</dt>
                <dd>
                  {triage.techniques?.length
                    ? triage.techniques.map((t) => (
                        <a key={t} href={`https://attack.mitre.org/techniques/${t.replace('.', '/')}/`} target="_blank">
                          {t}
                        </a>
                      ))
                    : 'not looked up'}
                </dd>
              </dl>
              <h4>Proposed actions</h4>
              <ul className="actions">
                {triage.actions.map((a, i) => (
                  <li key={i} className={'st-' + a.status}>
                    <div>{a.description}</div>
                    {a.command && <code>{a.command}</code>}
                    {a.status === 'pending' ? (
                      <label>
                        <input
                          type="checkbox"
                          checked={!!choices[i]}
                          onChange={(e) => setChoices({ ...choices, [i]: e.target.checked })}
                        />{' '}
                        approve
                      </label>
                    ) : (
                      <span className="status">
                        {a.status} by {a.decided_by}
                      </span>
                    )}
                  </li>
                ))}
              </ul>
              {triage.actions.some((a) => a.status === 'pending') && (
                <div className="decide">
                  <input placeholder="your name" value={reviewer} onChange={(e) => setReviewer(e.target.value)} />
                  <button onClick={submit} disabled={!reviewer}>
                    Record decision
                  </button>
                </div>
              )}
              <p className="muted small">Recording a decision executes nothing; it only closes the review.</p>
            </div>
          )}
        </aside>
      </div>
    </section>
  )
}
