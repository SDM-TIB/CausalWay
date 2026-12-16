import type { BoardPrediction, CfPrediction } from '../api/client'
import type { ModuleId } from '../stores/useStore'
import type { useStore } from '../stores/useStore'

/**
 * The suggested next step: one answer to "what do I press now?", for the whole app.
 *
 * It is *derived* from what the project already holds, never recorded. A "current step"
 * counter would have to be kept in step with every reset cascade in the store (a curation
 * change drops the runs, a new source drops everything), and would be wrong for a project
 * imported halfway through. Reading the state from the far end backwards gives all of
 * that for free: whoever skips a step is picked up at the furthest one they reached.
 *
 * It only ever suggests. Nothing is disabled because it is not the next step.
 *
 * A filled indigo control means "next step" and nothing else, so exactly one is lit at a
 * time. That is why a finished step goes back to an ordinary button instead of staying
 * filled, and why the top bar marks the *current* module with a tint.
 */
export type GuideStep =
  | 'load'
  | 'materialise'
  | 'run'
  | 'select'
  | 'handoff'
  | 'train'
  | 'evaluate'
  | 'pin'
  | 'predict'
  | 'unit'
  | 'hypothetical'
  | 'cf-predict'

/** Where each step's control lives; `rail` is null for the centre column. */
export const STEP_HOME: Record<GuideStep, { module: ModuleId; rail: 'left' | 'right' | null }> = {
  load: { module: 'preprocess', rail: 'left' },
  materialise: { module: 'preprocess', rail: null },
  run: { module: 'discovery', rail: 'left' },
  select: { module: 'discovery', rail: 'right' },
  handoff: { module: 'discovery', rail: 'right' },
  train: { module: 'inference', rail: 'left' },
  evaluate: { module: 'inference', rail: 'right' },
  pin: { module: 'inference', rail: null },
  predict: { module: 'inference', rail: null },
  unit: { module: 'counterfactual', rail: 'left' },
  hypothetical: { module: 'counterfactual', rail: null },
  'cf-predict': { module: 'counterfactual', rail: null },
}

type State = ReturnType<typeof useStore.getState>
type Assignments = State['assignments']

/**
 * Has the inference board moved since its answer? Compares the *assignments*, not the two
 * rendered estimands: the board rounds for display while the server prints the value it
 * was handed, so comparing strings left the "board moved" badge up over a current answer.
 */
export function boardMoved(prediction: BoardPrediction | null, assignments: Assignments): boolean {
  if (!prediction) return Object.keys(assignments).length > 0
  const matches = (answered: Record<string, unknown>, mode: string) => {
    const pinned = Object.entries(assignments).filter(([, a]) => a.mode === mode)
    return (
      pinned.length === Object.keys(answered).length &&
      pinned.every(([k, a]) => String(answered[k]) === String(a.value))
    )
  }
  return !(
    matches(prediction.evidence, 'observed') && matches(prediction.interventions, 'intervened')
  )
}

/**
 * Is the counterfactual answer about a different unit than the one chosen now? A described
 * unit has no IRI to compare, so its answer is stale when the *values* moved; comparing
 * `entity` alone (null === null) would call every edit of a described unit fresh.
 */
export function unitMoved(
  cf: CfPrediction | null,
  entity: string | null,
  observed: State['observed'],
): boolean {
  return observed
    ? !cf?.hypothetical || JSON.stringify(cf.factual) !== JSON.stringify(observed)
    : cf?.entity !== entity
}

/** The unit moved, or the hypotheticals did. */
export function counterfactualMoved(
  cf: CfPrediction | null,
  entity: string | null,
  observed: State['observed'],
  hypotheticals: Assignments,
): boolean {
  return (
    !cf ||
    unitMoved(cf, entity, observed) ||
    JSON.stringify(Object.keys(cf.interventions).sort()) !==
      JSON.stringify(Object.keys(hypotheticals).sort()) ||
    Object.entries(hypotheticals).some(([k, a]) => String(cf.interventions[k]) !== String(a.value))
  )
}

/** The next step, or null once the pipeline has been walked to its end. */
export function nextStep(s: State): GuideStep | null {
  if (!s.model) {
    if ((s.graph?.n_edges ?? 0) > 0) return s.module === 'discovery' ? 'handoff' : 'train'
    // The same filter "Select top k" applies on the server. A ledger of only hand-authored
    // or invalid edges would light a button that then selects nothing.
    if (s.ledger?.edges.some((e) => e.frequency > 0 && e.topologically_valid)) return 'select'
    // Entering module 2 builds its frame itself, so `ctx` counts as materialised.
    if (s.mat || s.ctx || s.runs.length > 0) return 'run'
    return s.schema ? 'materialise' : 'load'
  }

  // An answered board that has since moved is the nearest thing to do, but only while
  // looking at it: from module 4, an old edit in module 3 is not the next step.
  if (s.module === 'inference' && s.prediction && boardMoved(s.prediction, s.assignments)) {
    return 'predict'
  }

  const cf = s.model.supports_counterfactual
  const hasUnit = !!s.entity || s.observed !== null
  const nHyp = Object.keys(s.hypotheticals).length
  if (cf && (s.prediction || hasUnit || nHyp > 0)) {
    if (!hasUnit) return 'unit'
    if (nHyp === 0) return 'hypothetical'
    return counterfactualMoved(s.cfPrediction, s.entity, s.observed, s.hypotheticals)
      ? 'cf-predict'
      : null
  }
  if (s.prediction) return null // a Bayesian network has no counterfactuals: module 3 is the end
  if (Object.keys(s.assignments).length > 0) return 'predict'
  // Cross-validation needs the rows, which a model imported without its source lacks.
  return s.evaluation || !s.model.has_rows ? 'pin' : 'evaluate'
}
