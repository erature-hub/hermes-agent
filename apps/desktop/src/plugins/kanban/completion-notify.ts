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
 *
 * Truth contract: the cursor is an in-memory high-water mark, so it replays
 * history after a restart — an event is not proof that the card is still in
 * that state. The three kinds whose title promises an automatic retry
 * ('crashed', 'gave_up', 'timed_out') therefore consult the card's CURRENT
 * status via GET /tasks/:id before announcing. A finished card ('done',
 * 'archived', 'cancelled') is suppressed: nothing is queued and the work may
 * already have landed. A 'blocked' card is announced as dead/needs-unblocking,
 * never as "will retry": dispatch_once only claims the ready and review lanes
 * and only rescues 'running', and a failure trip flips the card to 'blocked'
 * (kanban_db._record_task_failure), so a retry will never come without an
 * explicit unblock. An unreadable status keeps the default copy — a real
 * failure must not be silenced by a failed probe.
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

/** A card in one of these states is finished: a failure event still sitting in
 *  a replayed frame is history, not news (the work may already have landed). */
const FINISHED_STATUSES = new Set(['done', 'archived', 'cancelled', 'canceled'])

/** Statuses the dispatcher will never re-claim. `dispatch_once` claims only the
 *  ready and review lanes; its reclaim phase only rescues `running`, and a
 *  failure trip parks the card at `blocked` (kanban_db: "a trip flips the task
 *  to blocked + gave_up"). The only way forward is an explicit unblock. */
const NO_RETRY_STATUSES = new Set(['blocked'])

/** Kinds whose default title promises an automatic retry — the copy is a claim
 *  about the card's state, so these must read it before speaking. */
const RETRY_CLAIMING_KINDS = new Set(['crashed', 'gave_up', 'timed_out'])

/** Dead-card title per retry-claiming kind. One shared body (`notify.deadBody`)
 *  because the remedy — unblock it — is the same for all three. */
const DEAD_TITLE_KEY: Record<string, string> = {
  crashed: 'notify.crashedBlockedTitle',
  gave_up: 'notify.gaveUpBlockedTitle',
  timed_out: 'notify.timedOutBlockedTitle'
}

let rest: Rest | null = null
let translate: PluginTranslate | null = null
let osDoor: PluginOs | null = null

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

async function ensureBaseline(slug: string): Promise<void> {
  if (seenEventIdByBoard.has(slug) || baselinePending.has(slug)) {
    return
  }

  baselinePending.add(slug)

  try {
    const board = (await rest!<{ latest_event_id?: unknown }>(`/board?board=${encodeURIComponent(slug)}`)) as {
      latest_event_id?: unknown
    }

    seenEventIdByBoard.set(slug, typeof board.latest_event_id === 'number' ? board.latest_event_id : 0)
  } catch {
    // Fail-closed: unknown baseline → notifications stay suppressed.
  } finally {
    baselinePending.delete(slug)
  }
}

/** Current status of one card, from the detail route the drawer already uses.
 *  Cached per frame: a burst of events for the same task costs one request.
 *  `undefined` means "unknown" (the read failed) — callers then keep the
 *  default copy instead of silencing a genuine failure. */
async function currentStatus(
  slug: string,
  taskId: string,
  cache: Map<string, string | undefined>
): Promise<string | undefined> {
  if (cache.has(taskId)) {
    return cache.get(taskId)
  }

  let status: string | undefined

  try {
    const detail = await rest!<{ task?: { status?: unknown }; status?: unknown }>(
      `/tasks/${encodeURIComponent(taskId)}?board=${encodeURIComponent(slug)}`
    )

    const raw = detail?.task?.status ?? detail?.status
    status = typeof raw === 'string' ? raw.trim().toLowerCase() : undefined
  } catch {
    status = undefined
  }

  cache.set(taskId, status)

  return status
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

function notifyOne(
  kind: string,
  spec: { titleKey: string; toast: ToastKind },
  ev: CompletionEvent,
  dead = false
): void {
  const taskId = (ev.task_id ?? '').trim()
  const body = dead ? t('notify.deadBody') : bodyFor(kind, ev)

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
  const titleKey = dead ? (DEAD_TITLE_KEY[kind] ?? spec.titleKey) : spec.titleKey
  const title = t(titleKey)
  const message = body || taskId || title
  host.notify({
    kind: spec.toast,
    title,
    message,
    ...(detail ? { detail } : {}),
    action: { label: t('notify.openKanban'), onClick: () => host.navigate('/kanban') }
  })

  // Native OS notification — the desktop shell fires it only while the user
  // is away from Hermes (the toast above covers the foreground case). Isolated:
  // a missing/broken shell must not mark the toast as unfired.
  try {
    osDoor?.notify({ title, body: [message, detail].filter(Boolean).join('\n') })
  } catch {
    /* swallowed */
  }
}

/** Consume one /events frame for a board. Returns true when a terminal-event
 *  notification was fired. Never throws: notification failure cannot
 *  interfere with api.ts cache invalidation. */
export async function onKanbanEventsFrame(slug: string, events?: CompletionEvent[]): Promise<boolean> {
  if (!events?.length || slug === '' || !rest) {
    return false
  }

  await ensureBaseline(slug)
  const seen = seenEventIdByBoard.get(slug)

  if (seen === undefined) {
    return false
  } // fail-closed

  let fired = false
  let cursor = seen
  const statusByTask = new Map<string, string | undefined>()

  for (const ev of events) {
    if (typeof ev.id !== 'number' || ev.id <= cursor) {
      continue
    }

    cursor = ev.id
    seenEventIdByBoard.set(slug, cursor)
    const kind = ev.kind ?? ''
    const spec = TERMINAL_NOTIFY.get(kind)

    if (!spec) {
      continue
    }

    const taskId = (ev.task_id ?? '').trim()

    const status =
      taskId && RETRY_CLAIMING_KINDS.has(kind) ? await currentStatus(slug, taskId, statusByTask) : undefined

    // Finished work: the cursor replays history after a restart, so an old
    // failure event says nothing about the card now. Announce nothing.
    if (status !== undefined && FINISHED_STATUSES.has(status)) {
      continue
    }

    try {
      notifyOne(kind, spec, ev, status !== undefined && NO_RETRY_STATUSES.has(status))
      fired = true
    } catch {
      /* swallowed */
    }
  }

  return fired
}
