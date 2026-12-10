/** Resolve API, asset and stream paths for local and prefixed deployments. */
export function createPaths(config, pageLocation) {
  const base = (config.basePath || '').replace(/\/$/, '');
  if (base && (!base.startsWith('/') || base.includes('..'))) throw Error('Invalid base path');
  const withBase = path => {
    if (!path.startsWith('/') || path.startsWith('//')) throw Error('Expected an absolute path');
    const unprefixed = base && (path === base || path.startsWith(base + '/')) ? path.slice(base.length) || '/' : path;
    return base + unprefixed;
  };
  const withoutBase = path => {
    if (!path.startsWith('/') || path.startsWith('//')) throw Error('Expected an absolute path');
    return base && (path === base || path.startsWith(base + '/')) ? path.slice(base.length) || '/' : path;
  };
  const apiOrigin = (config.apiOrigin || '').replace(/\/$/, '');
  const socketHost = (config.webSocketOrigin || apiOrigin || `${pageLocation.protocol}//${pageLocation.host}`)
    .replace(/^http:/, 'ws:').replace(/^https:/, 'wss:').replace(/\/$/, '');
  return {
    apiPath: path => apiOrigin ? apiOrigin + withoutBase(path) : withBase(path),
    assetPath: withBase,
    streamUrl: (path, afterSequence = 0) => `${socketHost}${config.webSocketOrigin || apiOrigin ? withoutBase(path) : withBase(path)}?after_sequence=${encodeURIComponent(afterSequence)}`,
  };
}
