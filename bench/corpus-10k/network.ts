import type { TcpNetConnectOpts } from 'node:net'
import { lookup } from 'node:dns'
import { BlockList } from 'node:net'
import { Agent, fetch } from 'undici'

interface ResponseBody {
  readonly locked: boolean
  cancel: () => Promise<void>
  getReader: () => {
    read: () => Promise<{ done: true, value?: Uint8Array } | { done: false, value: Uint8Array }>
    releaseLock: () => void
  }
}

export type ResponseHeaders = Pick<Headers, 'get' | 'has'>

export type FetchPage = (
  url: URL,
  options: { headers: Record<string, string>, signal: AbortSignal, redirect: 'manual' },
) => Promise<{ status: number, headers: ResponseHeaders, body: ResponseBody | null }>

export function publicFetcher(): { fetcher: FetchPage, close: () => Promise<void> } {
  const blocked = new BlockList()
  for (const [address, prefix] of [
    ['0.0.0.0', 8],
    ['10.0.0.0', 8],
    ['100.64.0.0', 10],
    ['127.0.0.0', 8],
    ['169.254.0.0', 16],
    ['172.16.0.0', 12],
    ['192.0.0.0', 24],
    ['192.0.2.0', 24],
    ['192.88.99.0', 24],
    ['192.168.0.0', 16],
    ['198.18.0.0', 15],
    ['198.51.100.0', 24],
    ['203.0.113.0', 24],
    ['224.0.0.0', 3],
  ] as const)
    blocked.addSubnet(address, prefix, 'ipv4')
  blocked.addSubnet('2001::', 23, 'ipv6')
  blocked.addSubnet('2001:db8::', 32, 'ipv6')
  blocked.addSubnet('2002::', 16, 'ipv6')
  blocked.addSubnet('3fff::', 20, 'ipv6')
  const globalV6 = new BlockList()
  globalV6.addSubnet('2000::', 3, 'ipv6')

  // Filter the actual socket lookup so DNS changes cannot bypass the public-address check.
  const lookupPublic: NonNullable<TcpNetConnectOpts['lookup']> = (host, options, callback) => {
    lookup(host, { ...options, all: true }, (error, addresses) => {
      if (error)
        return callback(error, '', 0)
      const allowed = addresses.filter(({ address, family }) => family === 4
        ? !blocked.check(address, 'ipv4')
        : globalV6.check(address, 'ipv6') && !blocked.check(address, 'ipv6'))
      const first = allowed[0]
      if (!first)
        return callback(new Error('Host has no public address.'), '', 0)
      if (options.all)
        return callback(null, allowed)
      callback(null, first.address, first.family)
    })
  }
  const dispatcher = new Agent({ connections: 1, connect: { lookup: lookupPublic } })
  const fetcher: FetchPage = (url, options) => fetch(url, { ...options, dispatcher })
  return { fetcher, close: () => dispatcher.close() }
}
