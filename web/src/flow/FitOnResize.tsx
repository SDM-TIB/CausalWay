import { useCallback, useEffect, useRef } from 'react'
import { useNodesInitialized, useReactFlow } from '@xyflow/react'

/**
 * React Flow's `fitView` prop only runs on init, so collapsing a sidebar (which
 * changes the canvas width) would leave the graph drifting off-centre. Refit on
 * container resize instead — rendered as a child of <ReactFlow> so it can find
 * the container without threading a ref through.
 *
 * `minZoom` is a *legibility floor* (HIG accessibility: 10pt minimum on macOS).
 * Plain `fitView` will shrink any graph until it fits, and on an 11-node board
 * that meant zoom 0.57 — card text styled at 9px drawn at 5px, unreadable, on
 * exactly the canvases whose cards *are* the answer. With a floor, a graph that
 * does not fit at a readable size is shown at that size instead, centred
 * horizontally and aligned to its top (roots first, since causes are drawn
 * above effects), and the user pans or zooms out by choice. Without `minZoom`
 * the behaviour is the old one.
 */
export function FitOnResize({
  padding = 0.18,
  focus,
  minZoom,
  maxZoom = 1.1,
  initial = false,
}: {
  padding?: number
  /**
   * The cards a refit should frame, when the canvas has a subject smaller than
   * itself — the ontology canvas's chosen connected component (W31). Without
   * it, any resize refits to *everything*, which on a 70-component schema means
   * the panel below growing by a row silently zooms the user back out from the
   * component they just picked to the whole T-Box at 15%.
   *
   * A getter rather than an array, read through a ref, so the observer is
   * installed once instead of being town down and rebuilt on every curation
   * change. Returning null or an empty list means "fit everything", as before.
   */
  focus?: () => { id: string }[] | null
  minZoom?: number
  maxZoom?: number
  /**
   * Also do the first fit, once the cards have been measured. Set this when the
   * <ReactFlow> has no `fitView` prop of its own — which it must not have when a
   * floor is wanted, because the prop's fit would run first and shrink past it.
   */
  initial?: boolean
}) {
  const rf = useReactFlow()
  const ref = useRef<HTMLDivElement>(null)
  const focusRef = useRef(focus)
  focusRef.current = focus
  const inited = useNodesInitialized()
  const didInitial = useRef(false)

  const fit = useCallback(
    (duration: number) => {
      const el = ref.current?.closest('.react-flow') as HTMLElement | null
      const picked = focusRef.current?.() ?? null
      const opts = {
        padding,
        maxZoom,
        duration,
        ...(picked && picked.length > 0 ? { nodes: picked } : {}),
      }
      if (minZoom === undefined || !el) {
        void rf.fitView(opts)
        return
      }
      const all = rf.getNodes()
      const nodes =
        picked && picked.length > 0 ? all.filter((n) => picked.some((p) => p.id === n.id)) : all
      if (!nodes.length) return
      const b = rf.getNodesBounds(nodes)
      const w = el.clientWidth
      const h = el.clientHeight
      const fitZoom = Math.min(
        w / (b.width * (1 + 2 * padding)),
        h / (b.height * (1 + 2 * padding)),
        maxZoom,
      )
      if (fitZoom >= minZoom) {
        void rf.fitView(opts)
        return
      }
      const z = minZoom
      const pad = 24
      const x = b.width * z <= w ? (w - b.width * z) / 2 - b.x * z : pad - b.x * z
      const y = pad - b.y * z
      void rf.setViewport({ x, y, zoom: z }, { duration })
    },
    [rf, padding, maxZoom, minZoom],
  )

  useEffect(() => {
    if (!initial || didInitial.current || !inited) return
    didInitial.current = true
    fit(0)
  }, [initial, inited, fit])

  useEffect(() => {
    const el = ref.current?.closest('.react-flow') as HTMLElement | null
    if (!el) return
    let timer = 0
    const ro = new ResizeObserver(() => {
      window.clearTimeout(timer)
      timer = window.setTimeout(() => fit(220), 140)
    })
    ro.observe(el)
    return () => {
      ro.disconnect()
      window.clearTimeout(timer)
    }
  }, [fit])

  return <div ref={ref} className="hidden" />
}
