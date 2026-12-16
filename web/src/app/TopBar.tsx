import { useStore } from '../stores/useStore'
import { MODULES } from './modules'
import type { ModuleId } from '../stores/useStore'
import { Button, Icon, IconButton, Spinner } from './ui'
import { NextMark } from './Guide'
import { STEP_HOME, nextStep } from '../lib/guide'
import { ExportMenu } from './ExportMenu'
import { ImportButton } from './ImportButton'

function Wordmark() {
  return (
    <div className="flex shrink-0 items-center gap-2 pr-1">
      {/* Three nodes and a directed edge — the thing the app is about. */}
      <svg viewBox="0 0 28 28" className="size-[22px]" aria-hidden>
        <path d="M8 8.5 L20 8.5" stroke="var(--ck-faint)" strokeWidth="1.5" />
        <path
          d="M8 8.5 L14 19.5"
          stroke="var(--ck-indigo)"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
        <circle cx="8" cy="8.5" r="3.6" fill="var(--ck-teal)" />
        <circle cx="20" cy="8.5" r="2.6" fill="var(--ck-sky)" />
        <circle cx="14" cy="19.5" r="3" fill="var(--ck-indigo)" />
      </svg>
      <span className="text-[14px] font-semibold tracking-tight">CausalWay</span>
    </div>
  )
}

function ModuleNav() {
  const module = useStore((s) => s.module)
  const setModule = useStore((s) => s.setModule)
  const hasSchema = useStore((s) => s.schema !== null)
  const graph = useStore((s) => s.graph)
  const caps = useStore((s) => s.capabilities)
  const step = useStore(nextStep)

  /**
   * W29. "No source loaded" used to be the only way a module could be
   * unreachable, so the rule was `everything except module 1 needs a schema`.
   * An imported bundle breaks that: it arrives with a fitted model and *no*
   * source, and modules 3 and 4 are exactly the ones that still work. So the
   * server's own capability report decides when it has one, and the old rule
   * stays as the fallback for an ordinary project.
   */
  const lockOf = (id: ModuleId): string | null => {
    if (caps) {
      const key = id === 'preprocess' ? 'source' : id
      const cap = caps[key as keyof typeof caps] as { available: boolean; reason: string | null }
      return cap && !cap.available ? cap.reason ?? 'Not available yet' : null
    }
    return id !== 'preprocess' && !hasSchema ? 'Load a source in module 1 first' : null
  }

  return (
    <nav
      aria-label="Pipeline modules"
      className="flex items-center gap-0.5 rounded-xl border border-line bg-surface2/70 p-[3px] backdrop-blur"
    >
      {MODULES.map((m) => {
        const active = module === m.id
        const lockReason = lockOf(m.id)
        const locked = lockReason !== null
        // The next step lives in another module: its tab is the thing to press.
        const next = step !== null && STEP_HOME[step].module === m.id && !active && !locked
        const done =
          (m.id === 'preprocess' && hasSchema) ||
          (m.id === 'discovery' && (graph?.n_edges ?? 0) > 0)
        return (
          <button
            key={m.id}
            onClick={() => !locked && setModule(m.id)}
            disabled={locked}
            title={lockReason ?? `${m.label} — ${m.sub}`}
            aria-label={`Step ${m.n}: ${m.label}${locked ? ` (${lockReason})` : next ? ' (next step)' : ''}`}
            aria-current={active ? 'page' : undefined}
            className={`group relative flex shrink-0 items-center gap-1.5 rounded-lg px-2 py-1.5 text-left transition-all duration-150 min-[1400px]:gap-2 min-[1400px]:px-2.5 ${
              active
                ? 'bg-surface text-ink shadow-[var(--ck-shadow)]'
                : locked
                  ? 'cursor-not-allowed text-faint/70'
                  : next
                    ? 'bg-indigo text-onaccent shadow-sm hover:brightness-110'
                    : 'text-muted hover:bg-surface/70 hover:text-ink'
            }`}
          >
            <span
              className={`grid size-[18px] shrink-0 place-items-center rounded-md font-mono text-[10px] font-semibold transition-colors ${
                // Tinted, not filled: filled indigo is the next step (lib/guide.ts).
                active
                  ? 'bg-indigo/15 text-indigo'
                  : next
                    ? 'bg-onaccent/20 text-onaccent'
                    : done
                      ? 'bg-green/15 text-green'
                      : 'bg-surface3 text-faint'
              }`}
            >
              {done && !active && !next ? <Icon name="check" className="text-[11px]" /> : m.n}
            </span>
            {/* Three widths, one set of functions (HIG layout › Adaptability): the
                two-line label only where it fits beside everything else; the label
                alone down to a laptop; the number alone on a narrow window, with the
                name kept in the accessible label and the tooltip. The nav used to
                keep the two-line form down to 1024px and scroll its last two steps
                out of sight behind a hidden scrollbar. */}
            <span className="hidden flex-col leading-tight min-[1400px]:flex">
              <span className="text-[13px] font-medium">{m.label}</span>
              <span
                className={`text-[10px] uppercase tracking-wide ${next ? 'text-onaccent' : 'text-faint'}`}
              >
                {m.built ? m.sub : 'planned'}
              </span>
            </span>
            <span className="hidden text-[13px] font-medium md:max-[1399px]:inline">
              {m.label}
            </span>
            {next && <NextMark />}
          </button>
        )
      })}
    </nav>
  )
}

export function TopBar() {
  const { leftOpen, rightOpen, theme, busy } = useStore()
  const { toggleLeft, toggleRight, toggleTheme, newProject } = useStore()
  // A next step inside a collapsed rail is invisible, so the rail's own toggle stands in.
  const hiddenRail = useStore((s) => {
    const step = nextStep(s)
    if (!step || STEP_HOME[step].module !== s.module) return null
    const rail = STEP_HOME[step].rail
    return (rail === 'left' && !s.leftOpen) || (rail === 'right' && !s.rightOpen) ? rail : null
  })

  return (
    <header className="themed z-30 flex h-13 shrink-0 items-center gap-3 border-b border-line bg-surface/85 px-3 py-2 backdrop-blur-xl">
      <Wordmark />

      <div className="flex shrink-0 items-center gap-0.5 border-l border-line pl-2">
        <IconButton
          label={leftOpen ? 'Hide left sidebar (⌘[)' : `Show left sidebar (⌘[)${hiddenRail === 'left' ? ' (next step)' : ''}`}
          variant={hiddenRail === 'left' ? 'primary' : 'ghost'}
          size="sm"
          active={leftOpen}
          onClick={toggleLeft}
        >
          <Icon name="panelLeft" className="text-[15px]" />
        </IconButton>
        <IconButton
          label={rightOpen ? 'Hide right sidebar (⌘])' : `Show right sidebar (⌘])${hiddenRail === 'right' ? ' (next step)' : ''}`}
          variant={hiddenRail === 'right' ? 'primary' : 'ghost'}
          size="sm"
          active={rightOpen}
          onClick={toggleRight}
        >
          <Icon name="panelRight" className="text-[15px]" />
        </IconButton>
      </div>

      {/* The nav is the one thing allowed to shrink and scroll: the sidebar and
          theme toggles must stay reachable at every width, so they never yield.
          `mx-auto` on the child rather than `justify-center` on the box — centring
          an overflowing flex container clips both ends and strands the scroll. */}
      <div className="flex min-w-0 flex-1 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
        <div className="mx-auto">
          <ModuleNav />
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1.5">
        {busy && (
          <span className="mr-1 hidden items-center gap-1.5 text-[12px] text-muted md:flex">
            <Spinner className="text-indigo" />
            {busy}
          </span>
        )}
        <ExportMenu />
        <ImportButton />
        <IconButton
          label={
            {
              system: 'Appearance: follows the system — click for light',
              light: 'Appearance: light — click for dark',
              dark: 'Appearance: dark — click to follow the system',
            }[theme]
          }
          variant="ghost"
          size="sm"
          onClick={toggleTheme}
        >
          <Icon
            name={({ system: 'contrast', light: 'sun', dark: 'moon' } as const)[theme]}
            className="text-[15px]"
          />
        </IconButton>
        <Button size="sm" onClick={newProject} title="Discard this session and start over">
          New project
        </Button>
      </div>
    </header>
  )
}
