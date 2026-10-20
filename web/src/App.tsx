import { useEffect, useMemo, useState } from 'react'
import { api, type Summary } from './api'
import { LogView } from './LogView'
import { Results } from './Results'

const DATASETS = [
  { key: 'HDFS_v1', label: 'HDFS', hint: 'Hadoop blocks' },
  { key: 'BGL', label: 'BGL', hint: 'Supercomputer, 5-min windows' },
  { key: 'SSH', label: 'SSH', hint: 'Internet-facing server' },
] as const

type View = 'events' | 'results'

export default function App() {
  const [view, setView] = useState<View>('events')
  const [dataset, setDataset] = useState<string>('HDFS_v1')
  const [all, setAll] = useState<Summary[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [onlyFlagged, setOnlyFlagged] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    api.sequences().then(setAll).catch((e) => setError(String(e)))
  }, [])

  const queue = useMemo(
    () =>
      all
        .filter((s) => s.dataset === dataset)
        .filter((s) => !onlyFlagged || s.flagged)
        .sort((a, b) => (b.misses ?? b.label) - (a.misses ?? a.label)),
    [all, dataset, onlyFlagged],
  )

  useEffect(() => {
    if (queue.length && !queue.some((s) => s.id === selected)) setSelected(queue[0].id)
  }, [queue, selected])

  const counts = (key: string) => {
    const s = all.filter((x) => x.dataset === key)
    return { total: s.length, flagged: s.filter((x) => x.flagged).length }
  }

  return (
    <div className="shell">
      <nav className="rail">
        <div className="brand">
          <span className="logo" />
          log-sentinel
        </div>
        <button className={view === 'events' ? 'on' : ''} onClick={() => setView('events')}>
          Events
        </button>
        <button className={view === 'results' ? 'on' : ''} onClick={() => setView('results')}>
          Detector benchmark
        </button>
        <div className="rail-foot">
          LogBERT on an RTX 4060
          <br />
          qwen3:4b via Ollama, local
        </div>
      </nav>

      {view === 'results' ? (
        <Results />
      ) : (
        <main className="events">
          <header className="tabs">
            {DATASETS.map((d) => {
              const c = counts(d.key)
              return (
                <button key={d.key} className={dataset === d.key ? 'on' : ''} onClick={() => setDataset(d.key)}>
                  <b>{d.label}</b>
                  <span>{d.hint}</span>
                  <em>{d.key === 'SSH' ? `${c.total} incidents` : `${c.flagged}/${c.total} flagged`}</em>
                </button>
              )
            })}
          </header>
          {error && <p className="error">API not reachable: {error}</p>}
          <div className="split">
            <aside className="queue">
              <div className="queue-head">
                <span>{queue.length} sequences</span>
                {dataset !== 'SSH' && (
                  <label>
                    <input type="checkbox" checked={onlyFlagged} onChange={(e) => setOnlyFlagged(e.target.checked)} />{' '}
                    flagged only
                  </label>
                )}
              </div>
              <table>
                <thead>
                  <tr>
                    <th>Sequence</th>
                    <th>Detector</th>
                    <th>Truth</th>
                  </tr>
                </thead>
                <tbody>
                  {queue.map((s) => (
                    <tr key={s.id} className={s.id === selected ? 'sel' : ''} onClick={() => setSelected(s.id)}>
                      <td className="mono">{s.name.length > 22 ? s.name.slice(0, 22) + '…' : s.name}</td>
                      <td>
                        {s.flagged === null ? (
                          <span className="tag dim">—</span>
                        ) : s.flagged ? (
                          <span className="tag red">{s.misses} misses</span>
                        ) : (
                          <span className="tag green">normal</span>
                        )}
                      </td>
                      <td>
                        <span className={'dot ' + (s.label ? 'red' : 'green')} />
                        {s.label ? 'anomaly' : 'normal'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </aside>
            {selected && <LogView id={selected} />}
          </div>
        </main>
      )}
    </div>
  )
}
