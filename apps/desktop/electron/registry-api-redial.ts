import { isStaleLocalGatewayError, type RecoveryGate, staleOwnerEpisode, staleRecovery } from './local-gateway'

/** One registry REST send: the descriptor that answered, the path scoped to it, and the reply. */
export interface RegistryApiSend<TDescriptor, TResponse> {
  connection: TDescriptor
  requestPath: string
  response: TResponse
}

/**
 * Send a registry-pinned REST request. A local gateway descriptor (`gatewayEndpoint`) pins the owner
 * that answered the first ensure; once a gateway restart retires it, every ticket mint fails before the
 * request is sent. Forget it and re-ensure once, as the v1 route and the registry WS dial do. A second
 * failure is a real error. A remote descriptor mints no local ticket, so it is sent exactly once, and a
 * request the server may have received is never retried.
 *
 * The slot is the CACHED ENTRY the failure drops: concurrent failures that would drop the same entry
 * share ONE re-ensure (one `gateway ensure` client) instead of racing one each.
 */
export async function sendRegistryApiRequest<TDescriptor extends { gatewayEndpoint?: unknown }, TResponse>(deps: {
  ensure: () => Promise<TDescriptor>
  fetch: (connection: TDescriptor, requestPath: string) => Promise<TResponse>
  forget: () => Promise<void> | void
  pathFor: (connection: TDescriptor) => string
  slot?: string
  recovery?: RecoveryGate
}): Promise<RegistryApiSend<TDescriptor, TResponse>> {
  const send = async (connection: TDescriptor): Promise<RegistryApiSend<TDescriptor, TResponse>> => {
    const requestPath = deps.pathFor(connection)

    return { connection, requestPath, response: await deps.fetch(connection, requestPath) }
  }

  const first = await deps.ensure()

  try {
    return await send(first)
  } catch (error) {
    if (!first.gatewayEndpoint || !isStaleLocalGatewayError(error)) {
      throw error
    }

    if (deps.slot) {
      await (deps.recovery ?? staleRecovery).recover(deps.slot, staleOwnerEpisode(first), async () => {
        await deps.forget()
        await deps.ensure()
      })
    } else {
      await deps.forget()
    }

    return send(await deps.ensure())
  }
}
