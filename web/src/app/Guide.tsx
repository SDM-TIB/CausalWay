import { useEffect, type ReactNode } from 'react'
import { useStore } from '../stores/useStore'
import { STEP_HOME, nextStep, type GuideStep } from '../lib/guide'
import { Button, Icon, type BtnProps } from './ui'

/** Is this the suggested next step? See `lib/guide.ts` for how that is decided. */
export const useIsNext = (step: GuideStep) => useStore((s) => nextStep(s) === step)

/** Colour never carries "next" alone (HIG color › Best practices): an arrow for the eye,
 *  words for a screen reader. */
export function NextMark() {
  return (
    <>
      <Icon name="arrowRight" className="text-[13px]" />
      <span className="sr-only"> (next step)</span>
    </>
  )
}

/** A button that is filled while it is the next step, and an ordinary one otherwise. */
export function StepButton({ step, children, ...rest }: BtnProps & { step: GuideStep }) {
  const next = useIsNext(step)
  return (
    <Button {...rest} variant={next ? 'primary' : 'default'} data-guide-next={next || undefined}>
      {children}
      {next && <NextMark />}
    </Button>
  )
}

/**
 * The next step when it is not a button: pin a value, choose a unit. Tinted, not filled,
 * because a filled pill would look like something to press.
 */
export function StepHint({ step, children }: { step: GuideStep; children: ReactNode }) {
  if (!useIsNext(step)) return null
  return (
    <p
      data-guide-next
      className="flex items-center gap-1.5 rounded-lg border border-indigo/50 bg-indigo/12 px-2 py-1 text-[12px] font-medium text-indigo"
    >
      <Icon name="arrowRight" className="text-[13px]" />
      <span>
        <span className="sr-only">Next step: </span>
        {children}
      </span>
    </p>
  )
}

/**
 * Brings the next step into view when it changes. A lit button below the fold guides
 * nobody, and "Materialise" sits under a full-height canvas. `nearest` does nothing when
 * it is already visible. The board's own steps are left alone: they change on a click on
 * a card, and scrolling would move that card from under the pointer.
 */
export function GuideReveal() {
  const step = useStore(nextStep)
  const module = useStore((s) => s.module)
  useEffect(() => {
    if (!step || STEP_HOME[step].module !== module) return
    if (['pin', 'predict', 'hypothetical', 'cf-predict'].includes(step)) return
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    document
      .querySelector('[data-guide-next]')
      ?.scrollIntoView({ block: 'nearest', behavior: reduce ? 'auto' : 'smooth' })
  }, [step, module])
  return null
}
