import { useEffect, useState } from 'react'
import { api } from './api'

const pct = (x?: number) => (x === undefined ? '—' : (x * 100).toFixed(1))

export function Results() {
  const [r, setR] = useState<Record<string, any> | null>(null)
  useEffect(() => {
    api.results().then(setR)
  }, [])
  if (!r) return <main className="results muted">Loading…</main>

  const rows: { name: string; m: any }[] = []
  for (const ds of ['HDFS_v1', 'BGL']) {
    for (const split of ['random', 'chrono']) {
      const lb = r[`detection/logbert_${ds}_${split}.json`]
      const bl = r[`detection/baselines_${ds}_${split}.json`] ?? {}
      if (lb) rows.push({ name: `${ds} · ${split} · LogBERT`, m: lb.test })
      for (const [k, v] of Object.entries(bl)) rows.push({ name: `${ds} · ${split} · ${k.replace(/_/g, ' ')}`, m: v })
    }
  }
  const llm = Object.entries(r).filter(([k]) => k.startsWith('llm/summary_'))

  return (
    <main className="results">
      <h2>Detector benchmark</h2>
      <p className="muted">
        Test sets of the random split (as in the LogBERT paper) and of a chronological split (train on the earliest
        logs). Thresholds tuned on validation only.
      </p>
      <table className="grid">
        <thead>
          <tr>
            <th>Dataset · split · method</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ name, m }) => (
            <tr key={name} className={name.includes('LogBERT') ? 'hl' : ''}>
              <td>{name}</td>
              <td>{pct(m.precision)}</td>
              <td>{pct(m.recall)}</td>
              <td>
                <b>{pct(m.f1)}</b>
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {llm.length > 0 && (
        <>
          <h2>Specialist vs. general LLM</h2>
          <p className="muted">Same balanced sample of test sequences for both. Precision is also projected to the real share of anomalies.</p>
          <table className="grid">
            <thead>
              <tr>
                <th>Setup</th>
                <th>Method</th>
                <th>Recall</th>
                <th>False positives</th>
                <th>F1 (sample)</th>
                <th>Precision at real rate</th>
                <th>Time per sequence</th>
              </tr>
            </thead>
            <tbody>
              {llm.flatMap(([k, v]) =>
                (['logbert', 'llm'] as const).map((m) => (
                  <tr key={k + m} className={m === 'logbert' ? 'hl' : ''}>
                    <td>
                      {v.dataset} · {v.model} · {v.shots}-shot
                    </td>
                    <td>{m === 'logbert' ? 'LogBERT' : 'LLM'}</td>
                    <td>{pct(v[m].recall)}</td>
                    <td>{pct(v[m].false_positive_rate)}</td>
                    <td>{pct(v[m].f1)}</td>
                    <td>{pct(v[m].precision_at_real_prevalence)}</td>
                    <td>{v[m].median_seconds < 0.01 ? `${(v[m].median_seconds * 1000).toFixed(2)} ms` : `${v[m].median_seconds.toFixed(1)} s`}</td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </>
      )}
    </main>
  )
}
