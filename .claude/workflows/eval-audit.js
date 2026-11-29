export const meta = {
  name: 'eval-audit',
  description: 'Multi-lens integrity audit of HoneyIQ evaluation code; findings deduplicated then adversarially verified (reproduce + code-read)',
  whenToUse: 'Before citing results, after evaluation code changes, or when numbers disagree across scripts. args: {scope?: string[] (files), rounds?: number}',
  phases: [
    { title: 'Find', detail: 'one eval-auditor per lens over the evaluation surface' },
    { title: 'Verify', detail: 'two claim-verifiers per unique finding: reproduce vs code-path' },
  ],
}

const A = Array.isArray(args) ? { scope: args } : (args || {})
const SCOPE = (A.scope && A.scope.length) ? A.scope : [
  'evaluate.py', 'evaluation/metrics.py', 'evaluation/sedm_eval.py', 'main.py', 'train.py',
  'environment/cyber_env.py', 'thesis-01/eval_scripts/', 'defender/classifier.py',
]
const ROUNDS = Math.min(3, Math.max(1, A.rounds || 2))   // loop-until-dry, bounded

const LENSES = [
  { key: 'alignment', focus: 'Temporal alignment (eval-integrity §A): every recorded field, reward attribution, feature/state pairing, reset handling, episode boundaries.' },
  { key: 'tautology', focus: 'Tautology & leakage (§B): oracle vs classifier variants, partial one-hot substitution, ground-truth stage/intent available to the defender, classifier train/test seed overlap, which model file is loaded.' },
  { key: 'statistics', focus: 'Statistics (§C): raw counts, Wilson CIs, small denominators, pooled vs mean-of-episode rates, paired seeds, std vs SEM confusion.' },
  { key: 'consistency', focus: 'Definitions & cross-script consistency (§D): same metric defined identically in evaluate.py, sedm_eval.py, MetricsCollector, thesis-01 scripts; identical protocols produce comparable numbers.' },
  { key: 'provenance', focus: 'Artifacts & provenance (§E): outputs overwrite canonical files, hard-coded output paths, figures/tables cited in README/thesis-01 traceable to a producing command, stale artifacts vs code history.' },
]

const FINDINGS = {
  type: 'object',
  properties: {
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          title: { type: 'string' },
          file: { type: 'string' },
          line: { type: 'integer' },
          scenario: { type: 'string' },
          bias: { type: 'string', description: 'direction and rough size of the effect on a reported number' },
          cited_numbers_affected: { type: 'string' },
          self_status: { type: 'string', enum: ['CONFIRMED', 'PLAUSIBLE'] },
        },
        required: ['title', 'file', 'line', 'scenario', 'bias', 'self_status'],
      },
    },
  },
  required: ['findings'],
}

const VERDICT = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['supported', 'refuted', 'unsupported', 'stale'] },
    evidence: { type: 'string' },
    correct_statement: { type: 'string' },
  },
  required: ['verdict', 'evidence'],
}

const key = f => `${f.file}:${Math.round((f.line || 0) / 5)}:${f.title.toLowerCase().slice(0, 40)}`
const seen = new Set()
const confirmed = []
const rejected = []
let dry = 0

for (let round = 1; round <= ROUNDS && dry < 1; round++) {
  phase('Find')
  const prior = [...confirmed, ...rejected].map(f => `- ${f.title} @ ${f.file}:${f.line}`).join('\n') || '(none)'
  // Barrier justified: dedup across all lenses before spending verifier agents.
  const found = (await parallel(LENSES.map(l => () =>
    agent(`Audit HoneyIQ evaluation code. Scope: ${SCOPE.join(', ')}.\nLens — ${l.focus}\n` +
          `Already reported (do not repeat):\n${prior}\nReturn only defects that can make a reported number or figure wrong.`,
      { label: `find:${l.key}:r${round}`, phase: 'Find', agentType: 'eval-auditor', schema: FINDINGS }))))
    .filter(Boolean).flatMap(r => r.findings)

  const fresh = []
  for (const f of found) {               // sequential so duplicates WITHIN a round collapse too
    const k = key(f)
    if (!seen.has(k)) { seen.add(k); fresh.push(f) }
  }
  log(`Round ${round}: ${found.length} raw, ${fresh.length} new`)
  if (!fresh.length) { dry++; continue }

  phase('Verify')
  const judged = await parallel(fresh.map(f => () =>
    parallel([
      'Reproduce it: write a throwaway script in the session scratchpad, run a 3-episode x 50-step comparison (as-written vs corrected) on identical seeds, report both numbers.',
      'Code-path only: trace the exact lines; is the described mechanism real, and does it actually reach a reported number?',
    ].map((lens, k) => () =>
      agent(`Claimed defect: "${f.title}" at ${f.file}:${f.line}.\nScenario: ${f.scenario}\nClaimed bias: ${f.bias}\n${lens}`,
        { label: `verify:${f.file}:${f.line}:${k}`, phase: 'Verify', agentType: 'claim-verifier', schema: VERDICT })))
      .then(vs => {
        const v = vs.filter(Boolean)
        const supported = v.filter(x => x.verdict === 'supported').length
        return { ...f, votes: v.map(x => x.verdict), evidence: v.map(x => x.evidence).join('\n---\n'),
                 keep: supported === v.length && v.length > 0 }   // both lenses must agree
      })))

  for (const j of judged.filter(Boolean)) (j.keep ? confirmed : rejected).push(j)
}

return {
  scope: SCOPE,
  confirmed: confirmed.map(f => ({ title: f.title, at: `${f.file}:${f.line}`, scenario: f.scenario, bias: f.bias,
                                   cited_numbers_affected: f.cited_numbers_affected || '', evidence: f.evidence })),
  rejected_or_split: rejected.map(f => ({ title: f.title, at: `${f.file}:${f.line}`, votes: f.votes })),
  note: 'Confirmed findings change published numbers: route fixes through the research-change workflow, not ad-hoc edits.',
}
