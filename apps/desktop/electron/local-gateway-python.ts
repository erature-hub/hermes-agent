import { type ChildProcessWithoutNullStreams, spawn } from 'node:child_process'
import { statSync } from 'node:fs'
import path from 'node:path'

import type { GatewayTicketPurpose } from './local-gateway'
import { hiddenWindowsChildOptions, windowsShellCommand } from './windows-child-options'

interface TicketEndpoint {
  profile_id: string
  instance_id: string
  runtime_protocol: number
  /** Multiplexer home whose control socket mints tickets for a served secondary. */
  control_home?: string | null
}

// Reuse the runtime's bounded control client: POSIX home/ACL/socket checks and
// Windows pipe server PID/SID validation have one canonical implementation.
//
// Two request kinds share the bridge: a ticket mint (purpose) and a control VERB
// (verb/params). The verb rides the SAME private, same-user channel as the mint, so the
// Desktop can ask a live owner to drain in band without a second, weaker transport.
const TICKET_SCRIPT = `
import json, os, sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
with redirect_stdout(sys.stderr):
    from hermes_cli.gateway_client import _session_ticket
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, _private_node
while True:
    line = sys.stdin.buffer.readline(65537)
    if not line:
        break
    if len(line) > 65536 or not line.endswith(b'\\n'):
        break
    request = json.loads(line)
    try:
        with redirect_stdout(sys.stderr):
            endpoint = SimpleNamespace(**{'control_home': None, **request['endpoint']})
            home = Path(endpoint.profile_id)
            if str(home.resolve()) != endpoint.profile_id or endpoint.runtime_protocol != 1:
                raise ValueError('invalid ticket endpoint')
            if os.name != 'nt':
                _private_node(home, kind='directory', home=True)
            if request.get('verb'):
                # A control verb on the owner's own socket: the same private channel the
                # ticket mint uses, so the ask is authenticated exactly like the mint.
                from hermes_cli.gateway_client import private_control_query
                from hermes_cli.gateway_runtime import control_home_for
                verb_line = json.dumps({'protocol': 1, 'id': 1, 'verb': request['verb'],
                                        'params': request.get('params') or {}}).encode('utf-8') + b'\\n'
                answer = private_control_query(control_home_for(home, endpoint), verb_line,
                                               timeout=float(request.get('timeout', 5)))
                parsed = json.loads(answer.decode('utf-8').split('\\n', 1)[0]) if answer else None
                # The verb's RESULT, or None: an unknown verb, a refusal and a dead socket all
                # answer "no owner took it", which is what the caller falls back on.
                ok = isinstance(parsed, dict) and parsed.get('ok') is True
                reply = {'id': request['id'], 'control': parsed.get('result') if ok else None}
            else:
                ticket = _session_ticket(home, endpoint, purpose=request['purpose'],
                                         scope='host' if request['purpose'] == 'interactive' else None)
                reply = {'id': request['id'], 'ticket': ticket}
    except DiscoveryError as exc:
        reply = {'id': request['id'], 'error': exc.reason}
    except Exception:
        reply = {'id': request['id'], 'error': 'control_failed' if request.get('verb') else 'ticket_failed'}
    print(json.dumps(reply), flush=True)
`

interface PendingTicket {
  resolve: (ticket: string) => void
  reject: (error: Error) => void
  timer: ReturnType<typeof setTimeout>
  /** A control-verb reply carries a payload, not a ticket string. */
  verb?: boolean
}

const bridges = new Map<string, TicketBridge>()
let bridgeGeneration = 0

/** Reuse one private helper per runtime/profile; every ticket still verifies the live owner. */
class TicketBridge {
  private child: ChildProcessWithoutNullStreams
  private pending = new Map<number, PendingTicket>()
  private sequence = 0
  private output = ''
  private idleTimer?: ReturnType<typeof setTimeout>
  private closed = false

  constructor(command: string, cwd: string, env: NodeJS.ProcessEnv, private key: string) {
    this.child = spawn(command, ['-P', '-u', '-c', TICKET_SCRIPT], hiddenWindowsChildOptions({
      cwd, env, shell: false, stdio: ['pipe', 'pipe', 'pipe']
    }))
    this.child.stderr.resume()
    this.child.stdout.setEncoding('utf8')
    this.child.stdout.on('data', data => this.receive(String(data)))
    this.child.on('error', () => this.dispose())
    this.child.stdin.on('error', () => this.dispose())
    this.child.on('close', () => this.dispose())
  }

  request(endpoint: TicketEndpoint, purpose: GatewayTicketPurpose): Promise<string> {
    return this.send(endpoint, { purpose }) as Promise<string>
  }

  /** Ask the owner a control VERB over the same private channel the ticket mint uses. */
  control(endpoint: TicketEndpoint, verb: string, params: Record<string, unknown> = {}, timeout = 5): Promise<unknown> {
    return this.send(endpoint, { verb, params, timeout }, true) as Promise<unknown>
  }

  private send(endpoint: TicketEndpoint, payload: Record<string, unknown>, verb = false): Promise<unknown> {
    clearTimeout(this.idleTimer)

    return new Promise((resolve, reject) => {
      if (this.closed) { reject(new Error('Gateway ticket bootstrap failed'));

return }

      const id = ++this.sequence
      const request = JSON.stringify({ id, endpoint, ...payload }) + '\n'

      if (Buffer.byteLength(request) > 65536) { reject(new Error('Gateway ticket request too large'));

return }

      const timer = setTimeout(() => this.dispose(), 10_000)
      this.pending.set(id, { resolve: resolve as (ticket: string) => void, reject, timer, verb })
      // Private stdin carries identity as data. EOF also retires the helper if Desktop exits.
      this.child.stdin.write(request)
    })
  }

  private receive(data: string): void {
    this.output += data

    if (this.output.length > 65536) { this.dispose();

 return }

    let end: number

    while ((end = this.output.indexOf('\n')) >= 0) {
      const line = this.output.slice(0, end)
      this.output = this.output.slice(end + 1)

      try {
        const reply = JSON.parse(line)
        const waiter = this.pending.get(reply.id)

        if (!waiter) { this.dispose();

 return }

        this.pending.delete(reply.id)
        clearTimeout(waiter.timer)

        if (waiter.verb) {
          // A verb answers with a payload; an error answer means the owner did not take it.
          if (reply.control && typeof reply.control === 'object') { waiter.resolve(reply.control as unknown as string) }
          else { waiter.reject(Object.assign(new Error('Gateway control verb failed'), typeof reply.error === 'string' ? { reason: reply.error } : {})) }

          return
        }

        if (typeof reply.ticket === 'string' && reply.ticket) { waiter.resolve(reply.ticket) }
        else { waiter.reject(Object.assign(new Error('Gateway ticket bootstrap failed'),
          typeof reply.error === 'string' ? { reason: reply.error } : {})) }
      } catch { this.dispose();

 return }
    }

    if (!this.pending.size) { this.idleTimer = setTimeout(() => this.dispose(), 30_000) }
  }

  dispose(): void {
    if (this.closed) { return }
    this.closed = true
    clearTimeout(this.idleTimer)

    if (bridges.get(this.key) === this) { bridges.delete(this.key) }

    for (const waiter of this.pending.values()) {
      clearTimeout(waiter.timer)
      waiter.reject(new Error('Gateway ticket bootstrap failed'))
    }

    this.pending.clear()
    this.child.kill('SIGKILL')
  }
}

export function closeGatewayTicketBridges(): void {
  bridgeGeneration++

  for (const bridge of bridges.values()) { bridge.dispose() }
}

interface ResolvedTicketBackend {
  command: string
  kind: string
  shell?: boolean
  env?: NodeJS.ProcessEnv
  root?: string
  /** A bundled CLI still launches normally, but ticket minting needs its interpreter. */
  ticketCommand?: string
  ticketEnv?: NodeJS.ProcessEnv
}

const RUNTIME_COMMAND_TIMEOUT_MS = 30_000

/** Ask an installation launcher for its interpreter; it owns ABI and store selection. */
function launcherRuntimePython(backend: ResolvedTicketBackend & { root: string }): Promise<string> {
  return new Promise((resolve, reject) => {
    const fail = (detail: string) => reject(new Error(`Gateway ticket bootstrap could not resolve the installed Hermes Python runtime: ${detail}`))

    // A .cmd override is a shell backend: quote it as the backend spawn does, or cmd.exe
    // splits a launcher path with a space at the first one (#74064).
    const child = spawn(windowsShellCommand(backend.command, Boolean(backend.shell)), ['--print-runtime-command'], hiddenWindowsChildOptions({
      cwd: backend.root, env: { ...process.env, ...backend.env }, shell: Boolean(backend.shell), stdio: ['ignore', 'pipe', 'ignore']
    }))

    let output = ''
    const timer = setTimeout(() => child.kill('SIGKILL'), RUNTIME_COMMAND_TIMEOUT_MS)
    child.stdout!.setEncoding('utf8')
    child.stdout!.on('data', data => {
      output += String(data)

      if (output.length > 65536) { child.kill('SIGKILL') }
    })
    child.on('error', error => { clearTimeout(timer); fail(error.message) })
    child.on('close', code => {
      clearTimeout(timer)

      if (code !== 0) { fail(`launcher exited ${code ?? 'without a code'}; refresh this installation's launcher`);

 return }

      let command: unknown

      try { command = JSON.parse(output) } catch { fail('launcher did not report a runtime command');

 return }

      const python = Array.isArray(command) ? command[0] : undefined

      if (typeof python !== 'string' || !path.isAbsolute(python) || python.includes('\0') || !isFile(python)) {
        fail('launcher reported an invalid runtime command');

 return
      }

      resolve(python)
    })
  })
}

function isFile(candidate: string): boolean {
  try { return statSync(candidate).isFile() } catch { return false }
}

/**
 * The helper needs a bare interpreter. A Python backend is one; an installed
 * launcher backend names its own. The helper is stdlib-only, so the checkout on
 * PYTHONPATH is its whole import closure (-P still keeps the cwd out).
 */
export async function ticketRuntimeFor(backend: ResolvedTicketBackend): Promise<{ command: string; env?: NodeJS.ProcessEnv }> {
  if (backend.ticketCommand) {
    return { command: backend.ticketCommand, env: { ...backend.env, ...backend.ticketEnv } }
  }

  if (backend.kind === 'python' && !backend.shell) {
    return backend
  }

  if (backend.kind === 'command' && backend.root) {
    const python = await launcherRuntimePython({ ...backend, root: backend.root })

    return { command: python, env: { ...backend.env, PYTHONPATH: backend.root } }
  }

  throw new Error('Gateway ticket bootstrap requires the installed Hermes Python runtime')
}

export function createGatewayTicketResolver(resolveBackend: () => Promise<ResolvedTicketBackend>, cwd: () => string) {
  let cached: Promise<{ command: string; env?: NodeJS.ProcessEnv }> | undefined
  let cachedGeneration = -1

  return async (endpoint: TicketEndpoint, purpose: GatewayTicketPurpose): Promise<string> => {
    const generation = bridgeGeneration

    if (!cached || cachedGeneration !== generation) {
      cachedGeneration = generation

      const flight = resolveBackend().then(ticketRuntimeFor).catch(error => {
        if (cached === flight) { cached = undefined }
        throw error
      })

      cached = flight
    }

    const backend = await cached

    if (generation !== bridgeGeneration) { throw new Error('Gateway ticket runtime changed; retry connection') }

    return mintGatewayTicketWithPython(backend, cwd(), endpoint, purpose)
  }
}

/** The bridge for a runtime/cwd/home: one private helper per identity, reused by every ask. */
function bridgeFor(backend: { command: string; env?: NodeJS.ProcessEnv }, cwd: string, endpoint: TicketEndpoint): TicketBridge {
  const env = { ...process.env, ...backend.env, HERMES_HOME: endpoint.profile_id,
    PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1' }

  const key = JSON.stringify([backend.command, cwd, Object.entries(env).sort(([a], [b]) => a.localeCompare(b))])
  let bridge = bridges.get(key)

  if (!bridge) {
    bridge = new TicketBridge(backend.command, cwd, env, key)
    bridges.set(key, bridge)
  }

  return bridge
}

export function mintGatewayTicketWithPython(
  backend: { command: string; env?: NodeJS.ProcessEnv },
  cwd: string,
  endpoint: TicketEndpoint,
  purpose: GatewayTicketPurpose
): Promise<string> {
  return bridgeFor(backend, cwd, endpoint).request(endpoint, purpose)
}

/** Ask the owner a control verb over the SAME private bridge the ticket mint uses. */
export function mintGatewayControlWithPython(
  backend: { command: string; env?: NodeJS.ProcessEnv },
  cwd: string,
  endpoint: TicketEndpoint,
  verb: string,
  params: Record<string, unknown> = {},
  timeout = 5
): Promise<unknown> {
  return bridgeFor(backend, cwd, endpoint).control(endpoint, verb, params, timeout)
}

/** The control-verb client: the runtime's own bounded control channel, resolved like a mint. */
export function createGatewayControlResolver(resolveBackend: () => Promise<ResolvedTicketBackend>, cwd: () => string) {
  let cached: Promise<{ command: string; env?: NodeJS.ProcessEnv }> | undefined
  let cachedGeneration = -1

  return async (endpoint: TicketEndpoint, verb: string, params: Record<string, unknown> = {}, timeout = 5): Promise<unknown> => {
    const generation = bridgeGeneration

    if (!cached || cachedGeneration !== generation) {
      cachedGeneration = generation

      const flight = resolveBackend().then(ticketRuntimeFor).catch(error => {
        if (cached === flight) { cached = undefined }
        throw error
      })

      cached = flight
    }

    const backend = await cached

    if (generation !== bridgeGeneration) { throw new Error('Gateway control runtime changed; retry connection') }

    return mintGatewayControlWithPython(backend, cwd(), endpoint, verb, params, timeout)
  }
}
