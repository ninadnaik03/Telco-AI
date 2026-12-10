/** Return the accepted cursor, or null for a duplicate/stale incremental event. */
export function nextSequence(current, event) {
  if (!event.sequence) return current;
  if (event.sequence <= current && !(event.event_type === 'Snapshot' && event.resync)) return null;
  return event.sequence;
}
