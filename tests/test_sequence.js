const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "static", "sequence.js"), "utf8");
const context = {};
vm.runInNewContext(source, context);
const { reconcileSequence, recoveryBoundary } = context;

function range(last) {
  const sequences = [];
  for (let sequence = 0; sequence <= last; sequence += 1) sequences.push(sequence);
  return sequences;
}

function chunks(last, { shortTail = 240000, acked = true } = {}) {
  const rows = [];
  for (let sequence = 0; sequence <= last; sequence += 1) {
    rows.push({
      sequence,
      samples: sequence === last ? shortTail : 240000,
      acked,
    });
  }
  return rows;
}

const recovered = chunks(197, { shortTail: 90876, acked: true });
for (const chunk of recovered) {
  if (chunk.sequence >= 181) chunk.acked = false;
}
const duringUpload = recoveryBoundary({
  serverNext: 181,
  serverSequences: range(180),
  localChunks: recovered,
  persistedNext: 181,
  persistedEmitted: 181 * 240000,
});
assert.equal(duringUpload.nextSequence, 198);
assert.equal(duringUpload.ready, false);
assert.deepEqual([...duringUpload.pending], range(197).filter((sequence) => sequence >= 181));
assert.equal(duringUpload.lastSequence, 197);

recovered.forEach((chunk) => {
  chunk.acked = true;
});
const ready = recoveryBoundary({
  serverNext: 198,
  serverSequences: range(197),
  localChunks: recovered,
  persistedNext: 181,
  persistedEmitted: 181 * 240000,
});
assert.equal(ready.ready, true);
assert.equal(ready.nextSequence, 198);
assert.equal(ready.lastSequence, 197);
assert.equal(ready.emittedSamples, 197 * 240000 + 90876);
assert.equal(ready.emittedSamples, 47370876);
assert.ok(ready.nextSequence > 181);

const continued = reconcileSequence({
  serverNext: 198,
  serverSequences: range(197),
  localChunks: recovered,
  persistedNext: 198,
  persistedEmitted: 47370876,
});
assert.equal(continued.nextSequence, 198);
assert.equal(continued.emittedSamples, 47370876);

const partial = recoveryBoundary({
  serverNext: 1,
  serverSequences: [0],
  localChunks: [
    { sequence: 0, samples: 240000, acked: true },
    { sequence: 1, samples: 8000, acked: true },
  ],
  persistedNext: 1,
  persistedEmitted: 240000,
});
assert.equal(partial.nextSequence, 2);
assert.equal(partial.lastSequence, 1);
assert.equal(partial.emittedSamples, 248000);
assert.equal(partial.ready, true);

const duplicate = reconcileSequence({
  serverNext: 2,
  serverSequences: [0, 1, 1],
  localChunks: [
    { sequence: 0, samples: 1000, acked: true },
    { sequence: 1, samples: 1000, acked: true },
  ],
  persistedNext: 2,
  persistedEmitted: 2000,
});
assert.equal(duplicate.nextSequence, 2);

const serverAhead = recoveryBoundary({
  serverNext: 6,
  serverSequences: range(5),
  localChunks: chunks(3),
  persistedNext: 4,
  persistedEmitted: 4 * 240000,
});
assert.equal(serverAhead.nextSequence, 6);
assert.equal(serverAhead.lastSequence, 5);
assert.equal(serverAhead.ready, true);

const refused = recoveryBoundary({
  serverNext: 1,
  serverSequences: [0],
  localChunks: [
    { sequence: 0, samples: 240000, acked: true },
    { sequence: 1, samples: 8000, acked: false },
  ],
  persistedNext: 1,
  persistedEmitted: 240000,
});
assert.equal(refused.ready, false);
assert.deepEqual([...refused.pending], [1]);
assert.equal(refused.nextSequence, 2);
assert.ok(refused.lastSequence !== 0);

const empty = recoveryBoundary({
  serverNext: 0,
  serverSequences: [],
  localChunks: [],
  persistedNext: 0,
  persistedEmitted: 0,
});
assert.equal(empty.nextSequence, 0);
assert.equal(empty.lastSequence, -1);
assert.equal(empty.ready, true);

console.log("sequence reconciliation ok");
