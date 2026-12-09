import { afterEach, expect, test, vi } from 'vitest'

import { createBackendConnectionState } from './backend-connection-state'
import { configurePythonGatewayControlClient, createRecoveryGate, ensureLocalGateway, probeStaleOwner, redialLocalGateway, restartOwnerInBandFirst, staleOwnerEpisode } from './local-gateway'

interface Descriptor {
  baseUrl: string
  gatewayEndpoint: { instance_id: string; code_sha?: string }
}

const staleDescriptor: Descriptor = { baseUrl: 'http://127.0.0.1:1', gatewayEndpoint: { instance_id: 'old' } }
const freshDescriptor: Descriptor = { baseUrl: 'http://127.0.0.1:2', gatewayEndpoint: { instance_id: 'new' } }

/**
 * The PRIMARY route's cached owner, modelled on the REAL production cache primitive
 * (`backend-connection-state.ts`), which main.ts uses for exactly this: `startHermes` reads
 * `getPromise()` and returns the cached connection, and `forgetLocalGatewayDescriptor` clears
 * it with `clearPromiseForAttempt`.
 *
 * `clients` counts the `hermes gateway ensure` CLIENTS: main.ts spawns one per connection
 * attempt (startHermes -> preflightGateway.run -> runEnsure -> runGatewayEnsure -> spawn), and a
 * connection attempt happens exactly when the cache is EMPTY. So the count of empty-cache
 * attempts IS the count of spawned clients — which is what the card asks the test to prove.
 */
function cachedOwner(stale: Descriptor, fresh: Descriptor) {
  const state = createBackendConnectionState<unknown, Descriptor>()
  let clients = 0

  // The cached owner the dials are using: the stale one. Production seeds this the same way
  // (startHermes publishes the connection promise the renderer then dials).
  state.setPromise(state.startAttempt(), Promise.resolve(stale))

  const ensure = async (): Promise<Descriptor> => {
    const existing = state.getPromise()

    if (existing) { return existing }

    const attempt = state.startAttempt()

    const promise = (async () => { clients += 1;

 return fresh })()

    state.setPromise(attempt, promise)

    return promise
  }

  // main.ts:10025-10028 — clear the cached promise, so the next ensure starts a new owner.
  const forget = () => {
    const attempt = state.startAttempt()

    attempt.promise = state.getPromise()
    state.clearPromiseForAttempt(attempt)
  }

  const use = async (connection: Descriptor) => {
    if (connection === stale) { throw new Error('Invalid gateway control pointer') }

    return connection.baseUrl
  }

  return { ensure, forget, use, clients: () => clients }
}

// The re-ensure amplifier: N concurrent stale-control failures each dropped the cached descriptor
// and re-ensured on its own, so N requests raced N `hermes gateway ensure` clients — each free
// to conclude the owner was gone and start a gateway of its own over the same home. ONE re-ensure
// is enough: the CLIENT count is what proves it, not the number of recovery calls.
test('N concurrent stale-control failures on one slot spawn ONE ensure client', async () => {
  const owner = cachedOwner(staleDescriptor, freshDescriptor)
  const gate = createRecoveryGate()

  const results = await Promise.all(Array.from({ length: 7 }, () => redialLocalGateway({
    ensure: owner.ensure, forget: owner.forget, use: owner.use, slot: 'primary', recovery: gate
  })))

  expect(results).toEqual(Array.from({ length: 7 }, () => 'http://127.0.0.1:2'))
  expect(owner.clients()).toBe(1)
})

// A straggler that still holds the OLD descriptor reports the owner that was already replaced.
// Recovering again would drop the descriptor that recovery installed — and spawn another client.
test('a late report of an already-replaced owner spawns no second client', async () => {
  const owner = cachedOwner(staleDescriptor, freshDescriptor)
  const gate = createRecoveryGate()

  await redialLocalGateway({ ensure: owner.ensure, forget: owner.forget, use: owner.use, slot: 'primary', recovery: gate })
  await redialLocalGateway({ ensure: owner.ensure, forget: owner.forget, use: owner.use, slot: 'primary', recovery: gate })

  expect(owner.clients()).toBe(1)
})

// Without a slot every caller recovers on its own — the pre-coalescing behaviour, kept for the
// callers that cannot name their cached entry.
test('concurrent stale-control failures without a slot each recover on their own', async () => {
  const owner = cachedOwner(staleDescriptor, freshDescriptor)
  let forgets = 0

  const forget = () => { forgets += 1; owner.forget() }

  await Promise.all(Array.from({ length: 4 }, () => redialLocalGateway({
    ensure: owner.ensure, forget, use: owner.use
  })))

  // Each caller dropped the cached descriptor on its own: the amplifier the gate removes.
  expect(forgets).toBe(4)
})

// Two slots are two cached entries: dropping one must not drop the other's recovery, and the two
// must not share one recovery. One gate, as in the Desktop: the SLOT separates the two.
test('stale failures on different slots recover independently', async () => {
  const primary = cachedOwner(staleDescriptor, freshDescriptor)
  const pooled = cachedOwner(staleDescriptor, freshDescriptor)
  const gate = createRecoveryGate()

  await Promise.all([
    redialLocalGateway({ ensure: primary.ensure, forget: primary.forget, use: primary.use, slot: 'primary', recovery: gate }),
    redialLocalGateway({ ensure: pooled.ensure, forget: pooled.forget, use: pooled.use, slot: 'pool:work', recovery: gate })
  ])

  expect(primary.clients()).toBe(1)
  expect(pooled.clients()).toBe(1)
})

// The gate keys on the STALE OWNER, not only the slot: a later report of a DIFFERENT dead owner is
// a new recovery, while a repeat report of the same one joins the recovery already run for it.
test('the shared gate recovers a slot once per dead owner', async () => {
  const gate = createRecoveryGate()
  const runs: string[] = []

  await gate.recover('primary', 'owner-a', async () => { runs.push('a') })
  await gate.recover('primary', 'owner-a', async () => { runs.push('a-again') })
  await gate.recover('primary', 'owner-b', async () => { runs.push('b') })

  expect(runs).toEqual(['a', 'b'])
})

// A DIFFERENT owner reported while a recovery is still in flight must NOT start a second
// recovery beside it: two forgets over one cached entry race each other, and each spawns its own
// ensure client. The in-flight recovery re-resolves the slot, which is what the newcomer needs.
test('a different owner reported during a recovery joins it instead of racing a second one', async () => {
  const gate = createRecoveryGate()
  const runs: string[] = []

  let release = () => {}
  const held = new Promise<void>(resolve => { release = resolve })

  const first = gate.recover('primary', 'owner-a', async () => { runs.push('a'); await held })
  const second = gate.recover('primary', 'owner-b', async () => { runs.push('b') })

  release()
  await Promise.all([first, second])

  expect(runs).toEqual(['a'])
})

// A failed recovery releases the slot: the next report retries instead of joining a dead flight.
test('a failed recovery releases the slot for the next report', async () => {
  const gate = createRecoveryGate()
  const runs: string[] = []

  await expect(gate.recover('primary', 'owner-a', async () => {
    runs.push('a')

    throw new Error('ensure failed')
  })).rejects.toThrow('ensure failed')

  await gate.recover('primary', 'owner-a', async () => { runs.push('a-retry') })

  expect(runs).toEqual(['a', 'a-retry'])
})

// The owner a failed dial was talking to: the instance that went away.
test('the stale-owner episode is the instance that went away', () => {
  expect(staleOwnerEpisode({ gatewayEndpoint: { instance_id: 'old' } })).toBe('old')
  expect(staleOwnerEpisode({ gatewayEndpoint: {} })).toBe('unidentified-owner')
  expect(staleOwnerEpisode({})).toBe('unidentified-owner')
})

const ownerEndpoint = {
  profile_id: '/h', instance_id: 'old', authority_epoch: 1, runtime_protocol: 1,
  api_origin: 'http://127.0.0.1:1234', capabilities: ['session-authority-v1'], supervisor: 'none'
}

// The Desktop's own stale-code restart used to be a hard restart: `hermes gateway restart` on
// Windows is stop() + start(), which escalates to `taskkill /PID /T /F` and kills a live cron fire
// mid-flight. The owner is asked to drain IN BAND first, and only an owner that does not answer at
// all is hard-restarted.
test('an owner that answers is drained in band and never hard-restarted', async () => {
  const drain = vi.fn(async () => 'accepted' as const)
  const waitForExit = vi.fn(async () => true)
  const hardRestart = vi.fn(async () => undefined)
  const logs: string[] = []

  await restartOwnerInBandFirst({
    endpoint: ownerEndpoint, drain, waitForExit, hardRestart, log: line => logs.push(line)
  })

  expect(drain).toHaveBeenCalledTimes(1)
  expect(waitForExit).toHaveBeenCalledTimes(1)
  expect(hardRestart).not.toHaveBeenCalled()
  expect(logs.join('\n')).toContain('drain in band')
})

// A wedged owner cannot be asked anything, and a hard restart is all that is left for it.
test('an owner that does not answer is hard-restarted', async () => {
  const drain = vi.fn(async () => 'unanswered' as const)
  const waitForExit = vi.fn(async () => true)
  const hardRestart = vi.fn(async () => undefined)
  const logs: string[] = []

  await restartOwnerInBandFirst({
    endpoint: ownerEndpoint, drain, waitForExit, hardRestart, log: line => logs.push(line)
  })

  expect(drain).toHaveBeenCalledTimes(1)
  expect(hardRestart).toHaveBeenCalledTimes(1)
  expect(logs.join('\n')).toContain('did not answer an in-band drain')
})

// An owner that took the drain is draining by agreement: killing it afterwards would undo the
// drain the caller just asked for, and the fire it holds would die with it.
test('an owner that accepted the drain is never hard-restarted, even if it has not exited yet', async () => {
  const hardRestart = vi.fn(async () => undefined)

  await restartOwnerInBandFirst({
    endpoint: ownerEndpoint,
    drain: async () => 'accepted',
    waitForExit: async () => false,
    hardRestart,
    log: () => undefined
  })

  expect(hardRestart).not.toHaveBeenCalled()
})

// An owner that says it is already stopping is leaving by itself. A kill there is the orphaning
// this exists to prevent, so it waits instead — the successor answers the re-ensure.
test('an owner that is already stopping is waited for, never hard-restarted', async () => {
  const drain = vi.fn(async () => 'stopping' as const)
  const waitForExit = vi.fn(async () => true)
  const hardRestart = vi.fn(async () => undefined)
  const logs: string[] = []

  await restartOwnerInBandFirst({
    endpoint: ownerEndpoint, drain, waitForExit, hardRestart, log: line => logs.push(line)
  })

  expect(drain).toHaveBeenCalledTimes(1)
  expect(waitForExit).toHaveBeenCalledTimes(1)
  expect(hardRestart).not.toHaveBeenCalled()
  expect(logs.join('\n')).toContain('already stopping')
})

// Without a known owner there is nothing to ask, so the hard restart is the only path.
test('a restart with no known owner is hard-restarted', async () => {
  const drain = vi.fn(async () => 'accepted' as const)
  const hardRestart = vi.fn(async () => undefined)

  await restartOwnerInBandFirst({
    drain,
    waitForExit: async () => true,
    hardRestart,
    log: () => undefined
  })

  expect(drain).not.toHaveBeenCalled()
  expect(hardRestart).toHaveBeenCalledTimes(1)
})

afterEach(() => { vi.useRealTimers() })

// The drain waits for the live work the old owner holds — a cron fire can hold it for minutes.
// Asking the ensure client every second through that wait would spawn a client per second, which
// is the amplifier this card exists to remove. The owner's OWN control socket answers the same
// question for the price of a round trip.
test('the drain wait asks the owner, not the ensure client, until the owner hands over', async () => {
  vi.useFakeTimers()

  const endpoint = { ...ownerEndpoint, code_sha: 'old' }
  const replacement = { ...ownerEndpoint, instance_id: 'new', code_sha: 'new' }

  // The boot's own ensure answers the STALE owner; after the handover the successor answers.
  const answers = [
    JSON.stringify({ state: 'ready', endpoint, client_code_sha: 'new' }),
    JSON.stringify({ state: 'ready', endpoint: replacement, client_code_sha: 'new' })
  ]

  let ensures = 0

  const run = async () => {
    ensures += 1

    return { code: 0, stdout: answers.shift() ?? answers[0] }
  }

  let finishRestart = () => {}
  const restartStale = async () => ({ done: new Promise<void>(resolve => { finishRestart = resolve }) })

  let probes = 0
  let draining = true

  const probeStale = async () => {
    probes += 1

    // The owner is still draining the work it holds: it answers on its own socket and the
    // handover has not happened yet.
    return draining ? 'waiting' as const : 'gone' as const
  }

  const attached = ensureLocalGateway(run, undefined, restartStale, probeStale)

  await vi.advanceTimersByTimeAsync(10_000)

  // One ensure so far (the boot's own), and the drain wait cost NO further clients: the owner
  // was asked on its own socket instead.
  expect(ensures).toBe(1)
  expect(probes).toBeGreaterThan(1)

  // The drain completes: the owner hands over, and its restart settles.
  draining = false
  finishRestart()
  await vi.advanceTimersByTimeAsync(10_000)

  // The successor answers, and the Desktop attaches to IT.
  await expect(attached).resolves.toMatchObject({ gatewayEndpoint: { instance_id: 'new' } })
  expect(ensures).toBe(2)
})

// The probe reads the owner's own control socket: the same owner still holding the slot means it
// is still draining, and a DIFFERENT instance answering means the replacement took the socket.
test('the owner probe tells a draining owner from a replaced one', async () => {
  const answer = vi.fn(async () => ({ instance_id: 'old' }))
  configurePythonGatewayControlClient(answer as never)

  expect(await probeStaleOwner(ownerEndpoint, 'old')).toBe('waiting')

  answer.mockResolvedValueOnce({ instance_id: 'new' } as never)
  expect(await probeStaleOwner(ownerEndpoint, 'old')).toBe('gone')

  answer.mockResolvedValueOnce(null as never)
  expect(await probeStaleOwner(ownerEndpoint, 'old')).toBe('gone')
})
