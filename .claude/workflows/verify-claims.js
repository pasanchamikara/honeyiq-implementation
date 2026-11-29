export const meta = {
  name: 'verify-claims',
  description: 'Extract every numeric/behavioural claim from HoneyIQ documents and adversarially verify each against code and results files',
  whenToUse: 'Before submission/defence, after regenerating results, or when docs may be stale. args: {files?: string[], max_claims_per_file?: number, votes?: 1|2|3}',
  phases: [
    { title: 'Extract', detail: 'one agent per document lists checkable claims with expected sources' },
    { title: 'Verify', detail: 'claim-verifier skeptics per claim (majority vote)' },
    { title: 'Critic', detail: 'completeness check: what claim types or documents were missed' },
  ],
}

const A = Array.isArray(args) ? { files: args } : (args || {})
const FILES = (A.files && A.files.length) ? A.files : [
  'README.md',
  'thesis-01/doc0/00_abstract.md',
  'thesis-01/doc0/03_methodology.md',
  'thesis-01/doc0/04_results.md',
  'thesis-01/doc0/06_conclusion.md',
  'docs01/defender.md',
  'docs01/dynamic_response.md',
]
const CAP = A.max_claims_per_file || 40
const VOTES = Math.min(3, Math.max(1, A.votes || 2))

const CLAIMS = {
  type: 'object',
  properties: {
    claims: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          claim: { type: 'string', description: 'self-contained statement incl. number, variant, protocol as written' },
          location: { type: 'string', description: 'file:line' },
          kind: { type: 'string', enum: ['number', 'behaviour', 'definition', 'api', 'causal'] },
          expected_source: { type: 'string', description: 'results/logs file or code location that should back it; "unknown" if none' },
        },
        required: ['claim', 'location', 'kind', 'expected_source'],
      },
    },
    total_found: { type: 'integer' },
  },
  required: ['claims', 'total_found'],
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

const LENSES = [
  'SOURCE lens: locate the backing file and compare the exact value, protocol and variant.',
  'CODE-PATH lens: check that the code which produced it computes what the claim says (label lag, oracle tautology, denominators, defaults).',
  'STALENESS/REPRO lens: compare artifact vs code modification history, and re-run a reduced version into the scratchpad if cheap.',
]

function tally(votes) {
  const v = votes.filter(Boolean)
  const count = k => v.filter(x => x.verdict === k).length
  const order = ['refuted', 'stale', 'unsupported', 'supported']
  // Skeptical aggregation: supported only with a strict majority; otherwise the worst well-attested verdict.
  if (count('supported') * 2 > v.length) return 'supported'
  for (const k of order) if (count(k) > 0) return k
  return 'unsupported'
}

phase('Extract')
const perFile = await pipeline(
  FILES,
  f => agent(
    `Read ${f} in the HoneyIQ repo. List every CHECKABLE claim: numbers (metrics, CIs, counts, thresholds), ` +
    `behavioural statements about the policy/env/pipeline, metric definitions, API signatures, and causal claims ` +
    `("X because Y"). Skip rhetoric. Include protocol/variant qualifiers exactly as written (or note their absence). ` +
    `For each, name the results/logs file or code location that should back it (see .claude/skills/research-sync/SKILL.md ` +
    `"Where facts live"). Return at most ${CAP}, prioritising headline numbers and strong claims; set total_found to the full count.`,
    { label: `extract:${f}`, phase: 'Extract', schema: CLAIMS, effort: 'medium' }),
  (res, f) => {
    if (!res) return []
    if (res.total_found > res.claims.length) log(`${f}: verifying ${res.claims.length}/${res.total_found} claims (cap ${CAP})`)
    return parallel(res.claims.map((c, i) => () =>
      parallel(Array.from({ length: VOTES }, (_, k) => () =>
        agent(`Claim from ${c.location} (${c.kind}): "${c.claim}"\nExpected source: ${c.expected_source}\n${LENSES[k % LENSES.length]}`,
          { label: `verify:${f}#${i}:${k}`, phase: 'Verify', agentType: 'claim-verifier', schema: VERDICT })))
        .then(votes => ({
          ...c, file: f,
          verdict: tally(votes),
          votes: votes.filter(Boolean).map(v => v.verdict),
          evidence: votes.filter(Boolean).map(v => v.evidence).join('\n---\n'),
          correct_statement: (votes.filter(Boolean).find(v => v.verdict !== 'supported' && v.correct_statement) || {}).correct_statement || '',
        }))))
  },
)

const results = perFile.filter(Boolean).flat().filter(Boolean)
const bad = results.filter(r => r.verdict !== 'supported')
log(`${results.length} claims checked: ${results.length - bad.length} supported, ${bad.length} need attention`)

phase('Critic')
const critic = await agent(
  `A claim-verification pass over these HoneyIQ documents just finished: ${FILES.join(', ')}.\n` +
  `Kinds covered: ${[...new Set(results.map(r => r.kind))].join(', ')}. ${results.length} claims checked.\n` +
  `What is MISSING? Consider: mirrored copies not checked (thesis-01/latex vs doc0, slides-01, explanation.md), ` +
  `figures whose source data changed, claims only in captions/tables, numbers repeated with different values ` +
  `across documents. Grep to confirm. Return a short list of concrete follow-up checks (file:line + why).`,
  { label: 'completeness-critic', phase: 'Critic', effort: 'medium' })

return {
  summary: {
    files: FILES, checked: results.length,
    supported: results.length - bad.length,
    refuted: bad.filter(r => r.verdict === 'refuted').length,
    stale: bad.filter(r => r.verdict === 'stale').length,
    unsupported: bad.filter(r => r.verdict === 'unsupported').length,
  },
  needs_attention: bad.map(r => ({ location: r.location, claim: r.claim, verdict: r.verdict, votes: r.votes,
                                   correct_statement: r.correct_statement, evidence: r.evidence })),
  supported: results.filter(r => r.verdict === 'supported').map(r => ({ location: r.location, claim: r.claim })),
  follow_up: critic,
}
