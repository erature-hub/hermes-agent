/**
 * Native kanban terminal-event notification (completion, blocker, failure).
 *
 * No maintained exact-fit OSS exists and the SDK
 * has no kanban event door, so this module rides the kanban plugin's EXISTING
 * /events socket (api.ts onEventsFrame). No new WebSocket, no new process,
 * no DB, no auth, no persistence — cursor is an in-memory per-board high-water
 * mark. Notifies on the same terminal kinds the gateway watcher pings
 * (gateway/kanban_watchers.py): 'completed' (kanban_db.complete_task —
 * payload: summary + artifacts), 'blocked' (payload: reason), 'gave_up'
 * (payload: error), 'crashed', 'timed_out', and 'block_loop_detected'
 * (payload: reason — the routed-to-triage orchestration handoff).
 *
 * Two delivery doors, complementary by design:
 *  - `host.notify` — the in-app toast, covers the foreground case;
 *  - `ctx.os.notify` (when bound) — the native OS notification, which the
 *    desktop shell fires only while the user is AWAY from Hermes. This is the
 *    door that covers "walked away and the worker hit a blocker".
 *
 * Cursor contract: first observation of a board baselines
 * seen[board] = GET /board latest_event_id (MAX task_events.id for that
 * board). Events id <= seen are historical/replay — never notified, no
 * cursor change. id > seen advances cursor for EVERY kind; only terminal
 * kinds emit. Reconnect replays from 0; cursor filters. Board switch never
 * mixes cursors; returning reuses prior cursor (never reset to current MAX).
 * Fail-closed: while a board's baseline is unknown, no event can be
 * classified so none is notified. Empty slug ('') suppressed.
 */

import { host, type PluginOs, type PluginRestOptions, type PluginTranslate } from '@hermes/plugin-sdk'

import { en } from './i18n'

type Rest = <T>(path: string, opts?: PluginRestOptions) => Promise<T>

export interface CompletionEvent {
  id?: unknown
  task_id?: string
  kind?: string
  payload?: Record<string, unknown> | null
}

type ToastKind = 'error' | 'success' | 'warning'

/** Auto-dismiss TTL for kanban terminal-event toasts. Unlike fatal app errors
 *  (disk full, broken auth), task outcomes are already persisted on the board
 *  and must not pile up permanently in the global toast stack. */
export const KANBAN_TOAST_DURATION_MS = 10_000

/** Frames with more than this many distinct terminal events collapse into a
 *  single board-level summary toast instead of flooding the stack. */
export const KANBAN_BURST_COALESCE_THRESHOLD = 3

const TOAST_SEVERITY: Record<ToastKind, number> = {
  success: 1,
  warning: 2,
  error: 3
}

/** Terminal kinds → toast severity + i18n title key. Mirrors the gateway
 *  watcher's ping set (gateway/kanban_watchers.py) minus the intentionally
 *  silent kinds (status/archived/unblocked, which only advance the cursor). */
const TERMINAL_NOTIFY = new Map<string, { titleKey: string; toast: ToastKind }>([
  ['blocked', { titleKey: 'notify.blockedTitle', toast: 'warning' }],
  ['block_loop_detected', { titleKey: 'notify.blockLoopTitle', toast: 'warning' }],
  ['completed', { titleKey: 'notify.completedTitle', toast: 'success' }],
  ['crashed', { titleKey: 'notify.crashedTitle', toast: 'error' }],
  ['gave_up', { titleKey: 'notify.gaveUpTitle', toast: 'error' }],
  ['timed_out', { titleKey: 'notify.timedOutTitle', toast: 'warning' }]
])

const seenEventIdByBoard = new Map<string, number>()
const baselinePending = new Set<string>()

let rest: Rest | null = null
let translate: PluginTranslate | null = null
let osDoor: PluginOs | null = null

function boardCursorKey(scope: string, slug: string): string {
  return scope ? `${scope}\0${slug}` : slug
}

/** True when the desktop router is currently showing the `/kanban` board.
 *  When already on the board, cards update live via React Query invalidation,
 *  so popping top-center "Open Kanban" toasts over the board is pure noise. */
function isViewingKanban(): boolean {
  if (typeof window === 'undefined') {
    return false
  }

  const hash = window.location?.hash ?? ''
  const route = hash.startsWith('#') ? hash.slice(1) : (window.location?.pathname ?? '')

  return /^\/kanban(?:[/?#]|$)/.test(route)
}

/** Resolve a dot-path against the plugin's own English bundle — the same
 *  last-rung fallback the plugin i18n registry applies, usable before (or
 *  without) a bound translator. */
function fallbackT(key: string, ...args: unknown[]): string {
  let node: unknown = en

  for (const part of key.split('.')) {
    node = (node as Record<string, unknown> | undefined)?.[part]
  }

  if (typeof node === 'function') {
    return (node as (...a: unknown[]) => string)(...args)
  }

  return typeof node === 'string' ? node : key
}

function t(key: string, ...args: unknown[]): string {
  const translated = translate?.(key, ...args)

  // The registry returns the raw key when the bundle isn't registered yet.
  return translated && translated !== key ? translated : fallbackT(key, ...args)
}

export function bindCompletionNotify(r: Rest, pluginTranslate?: PluginTranslate, os?: PluginOs): void {
  rest = r
  translate = pluginTranslate ?? null
  osDoor = os ?? null
}

/** Reset cursors and doors on plugin unload/disable so a fresh bind or gateway
 *  switch cannot inherit stale board cursors. */
export function unbindCompletionNotify(): void {
  seenEventIdByBoard.clear()
  baselinePending.clear()
  rest = null
  translate = null
  osDoor = null
}

async function ensureBaseline(scope: string, slug: string): Promise<void> {
  const key = boardCursorKey(scope, slug)

  if (seenEventIdByBoard.has(key) || baselinePending.has(key)) {
    return
  }

  baselinePending.add(key)

  try {
    const board = (await rest!<{ latest_event_id?: unknown }>(`/board?board=${encodeURIComponent(slug)}`)) as {
      latest_event_id?: unknown
    }

    seenEventIdByBoard.set(key, typeof board.latest_event_id === 'number' ? board.latest_event_id : 0)
  } catch {
    // Fail-closed: unknown baseline → notifications stay suppressed.
  } finally {
    baselinePending.delete(key)
  }
}

function trimmed(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

/** The human handoff carried in the event payload, per kind (mirrors the
 *  payload contract the gateway watcher reads). `gave_up` deliberately has no
 *  payload body: its `error` is raw worker text, which belongs in the toast
 *  `detail` (see rawErrorFor), and the body is the plain-words i18n hint. */
function bodyFor(kind: string, ev: CompletionEvent): string {
  const payload = ev.payload

  if (kind === 'completed') {
    return trimmed(payload?.summary)
  }

  if (kind === 'blocked' || kind === 'block_loop_detected') {
    return trimmed(payload?.reason)
  }

  if (kind === 'gave_up') {
    return t('notify.gaveUpBody')
  }

  return ''
}

/** Raw machine text that must never be the toast body — surfaced muted in `detail`. */
function rawErrorFor(kind: string, ev: CompletionEvent): string {
  return kind === 'gave_up' ? trimmed(ev.payload?.error) : ''
}

interface MatchedTerminalEvent {
  kind: string
  spec: { titleKey: string; toast: ToastKind }
  ev: CompletionEvent
}

function notifyOne(slug: string, kind: string, spec: { titleKey: string; toast: ToastKind }, ev: CompletionEvent): boolean {
  const taskId = (ev.task_id ?? '').trim()
  const body = bodyFor(kind, ev)

  const artifacts =
    kind === 'completed' && Array.isArray(ev.payload?.artifacts)
      ? (ev.payload!.artifacts as unknown[])
          .filter((a): a is string => typeof a === 'string' && a.trim().length > 0)
          .map(a => a.trim())
      : []

  const artifactText =
    artifacts.length === 1
      ? artifacts[0].split(/[\\/]/).pop() || artifacts[0]
      : artifacts.length > 1
        ? t('notify.artifacts', artifacts.length)
        : ''

  const detail = [taskId, artifactText, rawErrorFor(kind, ev)].filter(Boolean).join(' · ')
  const title = t(spec.titleKey)
  const message = body || taskId || title
  let firedToast = false

  if (!isViewingKanban()) {
    host.notify({
      id: `kanban:${slug}:${taskId || kind}`,
      kind: spec.toast,
      title,
      message,
      ...(detail ? { detail } : {}),
      durationMs: KANBAN_TOAST_DURATION_MS,
      action: { label: t('notify.openKanban'), onClick: () => host.navigate('/kanban') }
    })
    firedToast = true
  }

  // Native OS notification — the desktop shell fires it only while the user
  // is away from Hermes (the toast above covers the foreground case). Isolated:
  // a missing/broken shell must not mark the toast as unfired.
  try {
    osDoor?.notify({ title, body: [message, detail].filter(Boolean).join('\n') })
  } catch {
    /* swallowed */
  }

  return firedToast
}

function notifyBurst(slug: string, matched: readonly MatchedTerminalEvent[]): boolean {
  let topSpec = matched[0].spec
  const countsByTitle = new Map<string, number>()
  const taskIds: string[] = []
  const seenTasks = new Set<string>()

  for (const item of matched) {
    if (TOAST_SEVERITY[item.spec.toast] > TOAST_SEVERITY[topSpec.toast]) {
      topSpec = item.spec
    }

    const label = t(item.spec.titleKey)
    countsByTitle.set(label, (countsByTitle.get(label) ?? 0) + 1)

    const taskId = (item.ev.task_id ?? '').trim()

    if (taskId && !seenTasks.has(taskId)) {
      seenTasks.add(taskId)
      taskIds.push(taskId)
    }
  }

  const title = t(topSpec.titleKey)
  const summaryParts = [...countsByTitle.entries()].map(([label, count]) => `${count} ${label}`)
  const message = summaryParts.join(' · ')
  const visibleTasks = taskIds.slice(0, 5)
  const overflow = taskIds.length - visibleTasks.length
  const detail = visibleTasks.length
    ? `${visibleTasks.join(', ')}${overflow > 0 ? ` (+${overflow} more)` : ''}`
    : ''

  let firedToast = false

  if (!isViewingKanban()) {
    host.notify({
      id: `kanban-batch:${slug}`,
      kind: topSpec.toast,
      title,
      message,
      ...(detail ? { detail } : {}),
      durationMs: KANBAN_TOAST_DURATION_MS,
      action: { label: t('notify.openKanban'), onClick: () => host.navigate('/kanban') }
    })
    firedToast = true
  }

  try {
    osDoor?.notify({ title, body: [message, detail].filter(Boolean).join('\n') })
  } catch {
    /* swallowed */
  }

  return firedToast
}

/** Deduplicate multiple terminal events for the same task inside one frame,
 *  keeping the latest event while preserving order for tasks without an id. */
function dedupeFrameByTask(matched: readonly MatchedTerminalEvent[]): MatchedTerminalEvent[] {
  const lastIndexByTask = new Map<string, number>()

  for (let i = 0; i < matched.length; i += 1) {
    const taskId = (matched[i].ev.task_id ?? '').trim()

    if (taskId) {
      lastIndexByTask.set(taskId, i)
    }
  }

  return matched.filter((item, index) => {
    const taskId = (item.ev.task_id ?? '').trim()

    return !taskId || lastIndexByTask.get(taskId) === index
  })
}

/** Consume one /events frame for a board. Returns true when a terminal-event
 *  notification was fired. Never throws: notification failure cannot
 *  interfere with api.ts cache invalidation. */
export async function onKanbanEventsFrame(
  slug: string,
  events?: CompletionEvent[],
  scope = ''
): Promise<boolean> {
  if (!events?.length || slug === '' || !rest) {
    return false
  }

  await ensureBaseline(scope, slug)
  const key = boardCursorKey(scope, slug)
  const seen = seenEventIdByBoard.get(key)

  if (seen === undefined) {
    return false
  } // fail-closed

  let cursor = seen
  const matched: MatchedTerminalEvent[] = []

  for (const ev of events) {
    if (typeof ev.id !== 'number' || ev.id <= cursor) {
      continue
    }

    cursor = ev.id
    seenEventIdByBoard.set(key, cursor)
    const spec = TERMINAL_NOTIFY.get(ev.kind ?? '')

    if (spec) {
      matched.push({ kind: ev.kind!, spec, ev })
    }
  }

  if (!matched.length) {
    return false
  }

  const deduped = dedupeFrameByTask(matched)

  if (deduped.length > KANBAN_BURST_COALESCE_THRESHOLD) {
    try {
      return notifyBurst(slug, deduped)
    } catch {
      return false
    }
  }

  let fired = false

  for (const item of deduped) {
    try {
      if (notifyOne(slug, item.kind, item.spec, item.ev)) {
        fired = true
      }
    } catch {
      /* swallowed */
    }
  }

  return fired
}
