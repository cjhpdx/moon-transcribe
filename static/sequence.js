// Sequence reconciliation shared by the recording page and the recovery tests.
// The next capture must stay strictly above every local and server sequence.

function reconcileSequence(input) {
  const source = input || {};
  const sequences = [];
  const serverSequences = source.serverSequences || [];
  for (let index = 0; index < serverSequences.length; index += 1) {
    const sequence = serverSequences[index];
    if (Number.isInteger(sequence) && sequence >= 0) sequences.push(sequence);
  }
  const localChunks = source.localChunks || [];
  for (let index = 0; index < localChunks.length; index += 1) {
    const chunk = localChunks[index];
    if (chunk && Number.isInteger(chunk.sequence) && chunk.sequence >= 0) sequences.push(chunk.sequence);
  }
  let highest = -1;
  for (let index = 0; index < sequences.length; index += 1) {
    if (sequences[index] > highest) highest = sequences[index];
  }
  const serverNext = Number.isInteger(source.serverNext) && source.serverNext > 0 ? source.serverNext : 0;
  const persistedNext = Number.isInteger(source.persistedNext) && source.persistedNext > 0 ? source.persistedNext : 0;
  const nextSequence = Math.max(serverNext, persistedNext, highest + 1, 0);

  let emittedSamples = Number.isInteger(source.persistedEmitted) && source.persistedEmitted > 0
    ? source.persistedEmitted
    : 0;
  const samplesBySequence = new Map();
  let samplesKnown = localChunks.length > 0;
  for (let index = 0; index < localChunks.length; index += 1) {
    const chunk = localChunks[index];
    if (!chunk || !Number.isInteger(chunk.sequence) || chunk.sequence < 0) continue;
    if (!Number.isInteger(chunk.samples) || chunk.samples <= 0) {
      samplesKnown = false;
      continue;
    }
    samplesBySequence.set(chunk.sequence, chunk.samples);
  }
  if (samplesKnown) {
    let covered = 0;
    let complete = true;
    for (let sequence = 0; sequence < nextSequence; sequence += 1) {
      const samples = samplesBySequence.get(sequence);
      if (!samples) {
        complete = false;
        break;
      }
      covered += samples;
    }
    if (complete) emittedSamples = covered;
  }
  return { nextSequence, emittedSamples };
}

function recoveryBoundary(input) {
  const reconciled = reconcileSequence(input);
  const pending = [];
  const localChunks = (input && input.localChunks) || [];
  for (let index = 0; index < localChunks.length; index += 1) {
    const chunk = localChunks[index];
    if (chunk && chunk.acked !== true && Number.isInteger(chunk.sequence)) pending.push(chunk.sequence);
  }
  return {
    nextSequence: reconciled.nextSequence,
    emittedSamples: reconciled.emittedSamples,
    ready: pending.length === 0,
    pending,
    lastSequence: reconciled.nextSequence - 1,
  };
}

globalThis.reconcileSequence = reconcileSequence;
globalThis.recoveryBoundary = recoveryBoundary;
