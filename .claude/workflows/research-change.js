export const meta = {
  name: 'research-change',
  description: 'HoneyIQ change pipeline: design -> implement -> invariant gate -> adversarial integrity review -> paired measurement -> doc/thesis sync',
  whenToUse: 'Any non-trivial change to HoneyIQ research code (policy, env, attacker, evaluation, live pipeline). args: {task: string, confirmed?: boolean, regenerate_canonical?: boolean, sync?: boolean}',
  phases: [
    { title: 'Design', detail: 'blast radius, signal, defaults-off, invariants, experiment plan' },
    { title: 'Implement', detail: 'policy-engineer edits + invariant gate (with bounded repair)' },
    { title: 'Review', detail: 'integrity + design review, each finding adversarially verified' },
    { title: 'Measure', detail: 'experiment-runner: paired protocol, counts + Wilson CIs' },
    { title: 'Sync', detail: 'research-writer: docs01 / thesis-01 md+tex / slides / README' },
  ],
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------
const A = (typeof args === 'string') ? { task: args } : (args || {})
if (!A.task) throw new Error('research-change needs args.task (a description of the change)')
const TASK = A.task
const CONFIRMED = !!A.confirmed
const CANONICAL = !!A.regenerate_canonical
const DO_SYNC = A.sync !== false

// ---------------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------------
const DESIGN = {
  type: 'object',
  properties: {
    summary: { type: 'string' },
    blast_radius: { type: 'string', enum: ['low', 'medium', 'high', 'very_high'] },
    signal: { type: 'string', description: 'observed quantity driving the change, and where it is available (env / live / both)' },
    defaults_off: { type: 'string', description: 'how default behaviour stays byte-identical, or why not applicable' },
    non_claims: { type: 'string' },
    files_to_change: { type: 'array', items: { type: 'string' } },
    invariants_to_add: { type: 'array', items: { type: 'string' } },
    experiment: { type: 'string', description: 'paired experiment: question, arms, protocol, primary metric, no-effect rule; "none" if purely non-behavioural' },
    docs_affected: { type: 'array', items: { type: 'string' } },
    needs_user_confirmation: { type: 'boolean' },
    confirmation_reason: { type: 'string' },
  },
  required: ['summary', 'blast_radius', 'signal', 'defaults_off', 'files_to_change', 'invariants_to_add',
             'experiment', 'docs_affected', 'needs_user_confirmation'],
}

const IMPL = {
  type: 'object',
  properties: {
    files_changed: { type: 'array', items: { type: 'string' } },
    invariants_ran: { type: 'boolean', description: 'false if the checker could not execute (deps, blocked DLL, ...)' },
    invariants_failed: { type: 'integer' },
    invariants_output_tail: { type: 'string' },
    smoke: { type: 'string' },
    canonical_artifacts_touched: { type: 'boolean' },
    stale_docs: { type: 'array', items: { type: 'string' } },
    notes: { type: 'string' },
  },
  required: ['files_changed', 'invariants_ran', 'invariants_failed', 'invariants_output_tail', 'smoke',
             'canonical_artifacts_touched', 'stale_docs'],
}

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
          scenario: { type: 'string', description: 'concrete inputs -> wrong behaviour / wrong number' },
          severity: { type: 'string', enum: ['blocker', 'major', 'minor'] },
        },
        required: ['title', 'file', 'scenario', 'severity'],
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

const MEASURE = {
  type: 'object',
  properties: {
    ran: { type: 'boolean' },
    output_dir: { type: 'string' },
    table_markdown: { type: 'string', description: 'per metric: value, CI/n, variant, protocol, source file' },
    vs_cited: { type: 'string', description: 'comparison with currently cited numbers and whether outside CI' },
    surprises: { type: 'string' },
    failures: { type: 'string' },
  },
  required: ['ran', 'output_dir', 'table_markdown', 'vs_cited'],
}

// ---------------------------------------------------------------------------
// Design
// ---------------------------------------------------------------------------
phase('Design')
const design = await agent(
  `Design (do NOT edit files) this HoneyIQ change:\n\n${TASK}\n\n` +
  `Read .claude/skills/sedm-policy-change/SKILL.md and .claude/skills/experiment-protocol/SKILL.md, then the ` +
  `code involved. Classify blast radius with the table in sedm-policy-change. Answer the design checks ` +
  `(signal availability in env vs live pipeline, precedence, upgrade semantics, defaults-off, counterfactual ` +
  `logging, non-claims). Propose invariants to add to check_invariants.py and a pre-registered paired experiment. ` +
  `List every doc/thesis location whose claims would change (grep for them). ` +
  `Set needs_user_confirmation=true for high/very_high blast radius, any change to a default, any SEDM cell / ` +
  `threshold / TransitionModel / weight change, or anything that would retrain models/classifier.joblib.`,
  { label: 'design', phase: 'Design', schema: DESIGN, effort: 'high' })

if (!design) return { status: 'aborted', reason: 'design agent returned nothing' }
log(`Design: ${design.blast_radius} blast radius, ${design.files_to_change.length} files`)

if (design.needs_user_confirmation && !CONFIRMED) {
  return {
    status: 'needs_confirmation',
    reason: design.confirmation_reason || 'high blast radius',
    design,
    next: 'Re-run with args.confirmed=true after the user approves this design.',
  }
}

// ---------------------------------------------------------------------------
// Implement + gate (bounded repair loop)
// ---------------------------------------------------------------------------
phase('Implement')
const designText = JSON.stringify(design, null, 2)
let impl = await agent(
  `Implement this approved HoneyIQ change.\n\nTask: ${TASK}\n\nApproved design:\n${designText}\n\n` +
  `Add the listed invariants to .claude/skills/honeyiq-invariants/scripts/check_invariants.py. ` +
  `All smoke output goes to results/_scratch/. Do not touch thesis/docs prose.`,
  { label: 'implement', phase: 'Implement', agentType: 'policy-engineer', schema: IMPL })

if (!impl) return { status: 'aborted', reason: 'implementation agent returned nothing', design }

for (let attempt = 1; attempt <= 2 && impl.invariants_ran && impl.invariants_failed > 0; attempt++) {
  log(`Invariant gate failed (${impl.invariants_failed}) — repair attempt ${attempt}/2`)
  const next = await agent(
    `The invariant gate failed after implementing: ${TASK}\n\nOutput tail:\n${impl.invariants_output_tail}\n\n` +
    `Decide for each failure whether the implementation is wrong (fix the code) or the change was INTENDED to ` +
    `alter that invariant per the approved design below (then update the check and its rationale — never weaken ` +
    `a check just to pass). Re-run the gate.\n\nDesign:\n${designText}`,
    { label: `repair-${attempt}`, phase: 'Implement', agentType: 'policy-engineer', schema: IMPL })
  if (next) impl = { ...next, files_changed: [...new Set([...impl.files_changed, ...next.files_changed])] }
}

if (!impl.invariants_ran) log('WARNING: invariant checker could not execute — results below are unverified')
if (impl.invariants_ran && impl.invariants_failed > 0) {
  return { status: 'gate_failed', design, impl }
}
if (impl.canonical_artifacts_touched && !CANONICAL) {
  log('WARNING: canonical results/logs/models were touched without regenerate_canonical — flagged in output')
}

// ---------------------------------------------------------------------------
// Review: two lenses, findings adversarially verified as they arrive
// ---------------------------------------------------------------------------
phase('Review')
const changed = impl.files_changed.join(', ')
const LENSES = [
  {
    key: 'integrity',
    agentType: 'eval-auditor',
    prompt: `Audit the working-tree diff (git diff) for this change: ${TASK}. Files: ${changed}. ` +
      `Focus on anything that can make a reported number wrong: label alignment, oracle tautology, leakage, ` +
      `denominators, seeds/pairing, defaults leaking into headline runs. Report only real defects.`,
  },
  {
    key: 'design',
    agentType: 'eval-auditor',
    prompt: `Review the working-tree diff (git diff) against the approved design and CLAUDE.md rules. Change: ${TASK}. ` +
      `Design: ${designText}\nCheck: defaults reproduce prior behaviour exactly; MatrixPolicy remains the single ` +
      `policy for env and live pipeline; every action-affecting value surfaces in the info dict; new tunables ` +
      `documented with rationale; added invariants actually test the property (not a snapshot); no dead/legacy ` +
      `code touched. Report only real defects.`,
  },
]

const reviewed = await pipeline(
  LENSES,
  l => agent(l.prompt, { label: `review:${l.key}`, phase: 'Review', agentType: l.agentType, schema: FINDINGS }),
  (res, l) => parallel((res ? res.findings : []).map(f => () =>
    agent(`Claim: "${f.title}" at ${f.file}:${f.line || '?'} — ${f.scenario}. ` +
          `This is claimed to be a defect in the current working tree. Try to refute it.`,
      { label: `verify:${l.key}:${f.file}`, phase: 'Review', agentType: 'claim-verifier', schema: VERDICT })
      .then(v => ({ ...f, lens: l.key, verdict: v ? v.verdict : 'unsupported', evidence: v ? v.evidence : '' })))),
)
const findings = reviewed.filter(Boolean).flat().filter(Boolean)
const confirmed = findings.filter(f => f.verdict === 'supported')
const dropped = findings.length - confirmed.length
log(`Review: ${confirmed.length} confirmed, ${dropped} refuted/unsupported`)

let fix = null
const blocking = confirmed.filter(f => f.severity !== 'minor')
if (blocking.length) {
  fix = await agent(
    `Fix these verified defects in the HoneyIQ change "${TASK}", then re-run the invariant gate and smoke:\n` +
    blocking.map((f, i) => `${i + 1}. [${f.severity}] ${f.title} @ ${f.file}:${f.line || '?'} — ${f.scenario}\n   evidence: ${f.evidence}`).join('\n'),
    { label: 'fix-findings', phase: 'Review', agentType: 'policy-engineer', schema: IMPL })
  if (fix && fix.invariants_ran && fix.invariants_failed > 0) {
    return { status: 'gate_failed_after_review_fix', design, impl, confirmed, fix }
  }
}

// ---------------------------------------------------------------------------
// Measure
// ---------------------------------------------------------------------------
phase('Measure')
let measurement = null
if (design.experiment && design.experiment.trim().toLowerCase() !== 'none') {
  measurement = await agent(
    `Run the pre-registered experiment for the HoneyIQ change "${TASK}":\n${design.experiment}\n\n` +
    (CANONICAL
      ? `The user requested canonical regeneration: after a clean smoke run, write to the canonical location and report git diff --stat results/ logs/.`
      : `Write ONLY to results/_scratch/research-change/. Do not regenerate canonical artifacts.`) +
    ` Also re-run the headline primary protocol (classifier-driven, benign 0.3, 50x500) for the default ` +
    `configuration and confirm it is unchanged vs results/thesis01_eval/primary_benign_comparison.json ` +
    `(defaults-off check at the metric level).`,
    { label: 'measure', phase: 'Measure', agentType: 'experiment-runner', schema: MEASURE })
} else {
  log('Design declares no behavioural experiment — skipping Measure')
}

// ---------------------------------------------------------------------------
// Sync
// ---------------------------------------------------------------------------
phase('Sync')
let sync = null
const staleDocs = [...new Set([...(design.docs_affected || []), ...(impl.stale_docs || []), ...((fix && fix.stale_docs) || [])])]
if (DO_SYNC && staleDocs.length) {
  sync = await agent(
    `Synchronise HoneyIQ prose with this change: ${TASK}\n\nAffected locations (from design + implementation):\n` +
    staleDocs.map(d => `- ${d}`).join('\n') + '\n\n' +
    (CANONICAL && measurement && measurement.ran
      ? `Canonical artifacts were regenerated (${measurement.output_dir}); update numbers from those files only.\n`
      : `Numbers were NOT regenerated canonically. Update behavioural/API/table descriptions only; do NOT insert ` +
        `scratch numbers. Instead list every cited number that is now potentially stale.\n`) +
    (measurement ? `Measurement summary (for context, not for citation unless canonical):\n${measurement.table_markdown}\n` : ''),
    { label: 'sync', phase: 'Sync', agentType: 'research-writer' })
}

return {
  status: 'done',
  task: TASK,
  design,
  implementation: impl,
  review: { confirmed, refuted_or_unsupported: dropped, fix },
  measurement,
  sync,
  warnings: [
    !impl.invariants_ran ? 'invariant checker could not execute' : null,
    impl.canonical_artifacts_touched && !CANONICAL ? 'canonical artifacts touched without regenerate_canonical' : null,
    measurement && !measurement.ran ? 'measurement did not run' : null,
  ].filter(Boolean),
}
