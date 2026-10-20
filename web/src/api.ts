export const API = 'http://localhost:8000'

export interface Line {
  text: string
  rank: number | null
  unseen: boolean
  expected: string[]
}

export interface Summary {
  id: string
  dataset: 'HDFS_v1' | 'BGL' | 'SSH'
  name: string
  label: number
  flagged: boolean | null
  misses: number | null
  r: number | null
  start: number | null
  length: number | null
}

export interface Sequence extends Summary {
  system: string
  lines: Line[]
}

export interface Action {
  description: string
  command: string
  status: 'pending' | 'approved' | 'rejected'
  decided_by?: string
}

export interface Triage {
  thread: string
  lines: string[]
  summary: string
  verdict: string
  component: string
  techniques: string[] | null
  evidence_lines: number[]
  actions: Action[]
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, init)
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? res.statusText)
  return res.json()
}

export const api = {
  sequences: () => call<Summary[]>('/sequences'),
  sequence: (id: string) => call<Sequence>(`/sequences/${id}`),
  triage: (id: string) => call<Triage>(`/sequences/${id}/triage`, { method: 'POST' }),
  decide: (thread: string, decisions: { approved: boolean; by: string }[]) =>
    call<{ actions: Action[] }>(`/triage/${thread}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(decisions),
    }),
  results: () => call<Record<string, any>>('/results'),
}
