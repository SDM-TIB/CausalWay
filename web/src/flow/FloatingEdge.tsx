import { useCallback } from 'react'
import {
  EdgeLabelRenderer,
  useInternalNode,
  useStore,
  type EdgeProps,
  type InternalNode,
  type Node,
  type ReactFlowState,
} from '@xyflow/react'
import { arrow, type ArrowTone } from './Defs'

/**
 * A floating edge: it attaches to the *border* of each card rather than to a
 * fixed handle, so a card can be dragged anywhere and the edge still points at
 * it sensibly. Adapted from React Flow's floating-edges example — the geometry
 * is the standard ellipse/rect intersection, the styling is ours.
 */
function intersection(
  from: InternalNode<Node>,
  to: InternalNode<Node>,
  off: { x: number; y: number } = { x: 0, y: 0 },
) {
  const w = (from.measured.width ?? 120) / 2
  const h = (from.measured.height ?? 40) / 2
  const cx = from.internals.positionAbsolute.x + w + off.x
  const cy = from.internals.positionAbsolute.y + h + off.y
  const tx = to.internals.positionAbsolute.x + (to.measured.width ?? 120) / 2
  const ty = to.internals.positionAbsolute.y + (to.measured.height ?? 40) / 2

  const x1 = (tx - cx) / (2 * w) - (ty - cy) / (2 * h)
  const y1 = (tx - cx) / (2 * w) + (ty - cy) / (2 * h)
  const denom = Math.abs(x1) + Math.abs(y1)
  if (!denom) return { x: cx, y: cy }
  const a = 1 / denom
  return { x: w * (a * x1 + a * y1) + cx, y: h * (-a * x1 + a * y1) + cy }
}

/**
 * Where on a card's border this edge attaches, among the edges sharing that end.
 *
 * Every edge used to aim at the card's centre, so three causes of `survival` arriving
 * from above met at one point and read as one thick arrow — which source was which
 * could not be seen. The edges sharing an end are ranked by where their other end sits
 * (left-to-right for edges arriving over the top or bottom, top-to-bottom for the
 * sides, so they never cross on the way in) and spread along that side. Returned as a
 * string so the selector is value-stable and an edge only re-renders when its own
 * slot moves.
 */
function useAnchorSlot(node: string, other: string, end: 'source' | 'target'): string {
  return useStore(
    useCallback(
      (s: ReactFlowState) => {
        const self = s.nodeLookup.get(node)
        if (!self) return '0/1/v'
        const peers: string[] = []
        for (const e of s.edges) {
          if (e.source === e.target) continue
          if (end === 'target' && e.target === node) peers.push(e.source)
          if (end === 'source' && e.source === node) peers.push(e.target)
        }
        if (peers.length < 2) return '0/1/v'
        const centre = (n: InternalNode<Node>) => ({
          x: n.internals.positionAbsolute.x + (n.measured.width ?? 120) / 2,
          y: n.internals.positionAbsolute.y + (n.measured.height ?? 40) / 2,
        })
        const c = centre(self)
        const o = s.nodeLookup.get(other)
        const oc = o ? centre(o) : c
        const w = self.measured.width ?? 120
        const h = self.measured.height ?? 40
        // Which side the other end is on decides the axis to spread along.
        const vertical = Math.abs(oc.y - c.y) / h >= Math.abs(oc.x - c.x) / w
        const key = (id: string) => {
          const n = s.nodeLookup.get(id)
          const p = n ? centre(n) : c
          return vertical ? p.x : p.y
        }
        const sameSide = peers.filter((id) => {
          const n = s.nodeLookup.get(id)
          const p = n ? centre(n) : c
          const v = Math.abs(p.y - c.y) / h >= Math.abs(p.x - c.x) / w
          return v === vertical
        })
        sameSide.sort((a, b) => key(a) - key(b) || a.localeCompare(b))
        return `${sameSide.indexOf(other)}/${sameSide.length}/${vertical ? 'v' : 'h'}`
      },
      [node, other, end],
    ),
  )
}

function slotOffset(slot: string, n: InternalNode<Node>) {
  const [i, count, axis] = slot.split('/')
  const k = Number(i)
  const total = Number(count)
  if (total < 2 || k < 0) return { x: 0, y: 0 }
  const span = axis === 'v' ? (n.measured.width ?? 120) * 0.6 : (n.measured.height ?? 40) * 0.6
  const step = Math.min(26, span / (total - 1))
  const d = (k - (total - 1) / 2) * step
  return axis === 'v' ? { x: d, y: 0 } : { x: 0, y: d }
}

export interface FloatingEdgeData extends Record<string, unknown> {
  tone: ArrowTone
  /**
   * More than one tone on one edge, drawn as interleaved dashes in a fixed order.
   *
   * An edge in the discovery ledger is not found by *a* method, it is found by a set of
   * them, and the set is the interesting part — GES and PC agreeing is a different claim
   * from GES alone. Colouring by "the first method" would throw the agreement away and
   * stacking parallel lines would move the geometry, so the same path is stroked once per
   * method with complementary dash patterns: a two-method edge reads as two alternating
   * colours along one line, and the arrowhead takes `tone` (the first).
   */
  tones?: ArrowTone[]
  label?: string
  dashed?: boolean
  width?: number
  dim?: boolean
  head?: boolean
  emphasis?: boolean
  title?: string
}

export function FloatingEdge({ id, source, target, data, markerEnd: _m }: EdgeProps) {
  const s = useInternalNode(source)
  const t = useInternalNode(target)
  const outSlot = useAnchorSlot(source, target, 'source')
  const inSlot = useAnchorSlot(target, source, 'target')
  if (!s || !t) return null

  const d = (data ?? {}) as FloatingEdgeData
  const tone = d.tone ?? 'faint'
  const width = d.width ?? 1.6
  const stroke = `var(--ck-${tone})`

  let path: string
  let lx: number
  let ly: number

  if (source === target) {
    // Reflexive object property (Class -> itself): a small loop above the card.
    const x = s.internals.positionAbsolute.x + (s.measured.width ?? 120) / 2
    const y = s.internals.positionAbsolute.y
    path = `M ${x - 16} ${y} C ${x - 52} ${y - 58}, ${x + 52} ${y - 58}, ${x + 16} ${y}`
    lx = x
    ly = y - 40
  } else {
    const a = intersection(s, t, slotOffset(outSlot, s))
    const b = intersection(t, s, slotOffset(inSlot, t))
    // A gentle arc, perpendicular to the chord, so reciprocal pairs (A→B and
    // B→A) never collapse onto the same line — which is exactly the
    // Markov-equivalence conflict the user needs to see as two edges.
    const dx = b.x - a.x
    const dy = b.y - a.y
    const len = Math.hypot(dx, dy) || 1
    const bow = Math.min(34, len * 0.16)
    const mx = (a.x + b.x) / 2 - (dy / len) * bow
    const my = (a.y + b.y) / 2 + (dx / len) * bow
    path = `M ${a.x} ${a.y} Q ${mx} ${my} ${b.x} ${b.y}`
    lx = (a.x + b.x) / 4 + mx / 2
    ly = (a.y + b.y) / 4 + my / 2
  }

  // The dash geometry for an n-tone edge: each stroke draws `seg` px then skips the
  // other n-1 segments, offset so the colours land in sequence rather than on top of
  // each other. n = 1 falls straight back to the plain single-colour path.
  const tones = d.tones && d.tones.length > 1 ? d.tones : null
  const seg = 7

  return (
    <>
      {/* Fat transparent path: the click target. Edges are selectable, and a
          1.6px line is not a usable hit area. */}
      <path d={path} fill="none" stroke="transparent" strokeWidth={20} className="react-flow__edge-interaction" />
      {tones ? (
        tones.map((t, i) => (
          <path
            key={t}
            id={i === 0 ? id : undefined}
            d={path}
            fill="none"
            stroke={`var(--ck-${t})`}
            strokeWidth={width}
            strokeDasharray={`${seg} ${seg * (tones.length - 1)}`}
            strokeDashoffset={-seg * i}
            strokeLinecap="butt"
            opacity={d.dim ? 0.55 : 1}
            markerEnd={i === 0 && d.head !== false ? arrow(tones[0]) : undefined}
            style={d.emphasis ? { filter: `drop-shadow(0 0 5px var(--ck-${t}))` } : undefined}
          >
            {i === 0 && d.title && <title>{d.title}</title>}
          </path>
        ))
      ) : (
        <path
          id={id}
          d={path}
          fill="none"
          stroke={stroke}
          strokeWidth={width}
          strokeDasharray={d.dashed ? '5 4' : undefined}
          strokeLinecap="round"
          opacity={d.dim ? 0.55 : 1}
          markerEnd={d.head === false ? undefined : arrow(tone)}
          style={d.emphasis ? { filter: `drop-shadow(0 0 5px ${stroke})` } : undefined}
        >
          {d.title && <title>{d.title}</title>}
        </path>
      )}
      {d.label !== undefined && (
        <EdgeLabelRenderer>
          <div
            className="pointer-events-none absolute origin-center rounded-md border px-1.5 py-[1px] font-mono text-[10px] leading-[14px] backdrop-blur-[2px]"
            style={{
              transform: `translate(-50%, -50%) translate(${lx}px, ${ly}px)`,
              borderColor: `color-mix(in srgb, ${stroke} 45%, transparent)`,
              background: `color-mix(in srgb, ${stroke} 12%, var(--ck-surface))`,
              color: stroke,
              opacity: d.dim ? 0.85 : 1,
              fontWeight: d.emphasis ? 600 : 400,
            }}
          >
            {d.label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  )
}

export const edgeTypes = { floating: FloatingEdge }
