// Pure decision function for the slot picker. Given per-channel activity
// flags and Silero probabilities (plus the previously-picked channel for
// stickiness), return which source ('mic' | 'system' | 'silent') to forward
// this 50 ms frame as.
//
// Stickiness avoids mid-word flapping: when both channels are simultaneously
// active and their probabilities cross by small margins, we keep sending the
// current channel unless the other one's probability beats it by at least
// `stickiness`.

export function decideSource({
  micActive,
  sysActive,
  micProb,
  sysProb,
  currentChannel,
  stickiness,
}) {
  if (!micActive && !sysActive) return 'silent';
  if (micActive && !sysActive) return 'mic';
  if (sysActive && !micActive) return 'system';

  // Both active.
  if (currentChannel === 'mic') {
    return sysProb > micProb + stickiness ? 'system' : 'mic';
  }
  if (currentChannel === 'system') {
    return micProb > sysProb + stickiness ? 'mic' : 'system';
  }
  return micProb >= sysProb ? 'mic' : 'system';
}
