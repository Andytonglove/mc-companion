import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Metrics } from '../../src/core/metrics.js';

test('metrics: counters increment and survive snapshot flattening', () => {
  const metrics = new Metrics();
  metrics.increment('submitted');
  metrics.increment('submitted');
  metrics.increment('submitted', 3);
  metrics.increment('zero', 0);
  assert.equal(metrics.count('submitted'), 5);
  const snapshot = metrics.snapshot();
  assert.equal(snapshot.submitted, 5);
  assert.equal(snapshot.zero, 0);
});

test('metrics: nearest-rank percentiles on small samples', () => {
  const metrics = new Metrics();
  for (const value of [10, 20, 30, 40]) metrics.observe('latency', value);
  // nearest-rank: rank = ceil(p/100 * n)
  assert.equal(metrics.percentile('latency', 0), 10);
  assert.equal(metrics.percentile('latency', 25), 10); // ceil(1) = 1
  assert.equal(metrics.percentile('latency', 50), 20); // ceil(2) = 2
  assert.equal(metrics.percentile('latency', 51), 30); // ceil(2.04) = 3
  assert.equal(metrics.percentile('latency', 95), 40);
  assert.equal(metrics.percentile('latency', 100), 40);
  assert.equal(metrics.percentile('missing', 50), null);
});

test('metrics: slow samples are never dropped from percentiles', () => {
  const metrics = new Metrics();
  for (let i = 1; i <= 100; i += 1) metrics.observe('task.duration', i);
  metrics.observe('task.duration', 10_000);
  // 101 samples: P95 rank = ceil(95.95) = 96 -> value 96 (unchanged by one slow
  // sample), but P100 must expose the slow tail instead of trimming it.
  assert.equal(metrics.percentile('task.duration', 100), 10_000);
  assert.equal(metrics.percentile('task.duration', 99), 100);
  assert.equal(metrics.sampleCount('task.duration'), 101);
  assert.equal(metrics.snapshot()['task.duration.count'], 101);
  assert.equal(metrics.snapshot()['task.duration.max'], 10_000);
});

test('metrics: success rate keeps failed/timeout/missing-action samples', () => {
  const metrics = new Metrics();
  metrics.recordOutcome('task.outcome', true);
  metrics.recordOutcome('task.outcome', true);
  metrics.recordOutcome('task.outcome', false); // failed
  metrics.recordOutcome('task.outcome', false); // timeout
  metrics.recordOutcome('task.outcome', false); // missing action
  assert.equal(metrics.successRate('task.outcome'), 2 / 5);
  assert.equal(metrics.successRate('unknown'), null);
  const snapshot = metrics.snapshot();
  assert.equal(snapshot['task.outcome.total'], 5);
  assert.equal(snapshot['task.outcome.success'], 2);
  assert.equal(snapshot['task.outcome.successRate'], 0.4);
});

test('metrics: mean/min/max/p50/p95 are exposed for observations', () => {
  const metrics = new Metrics();
  for (const value of [5, 1, 3]) metrics.observe('script', value);
  const snapshot = metrics.snapshot();
  assert.equal(snapshot['script.count'], 3);
  assert.equal(snapshot['script.min'], 1);
  assert.equal(snapshot['script.max'], 5);
  assert.equal(snapshot['script.mean'], 3);
  assert.equal(snapshot['script.p50'], 3);
  assert.equal(snapshot['script.p95'], 5);
});

test('metrics: reset clears counters, samples and outcomes', () => {
  const metrics = new Metrics();
  metrics.increment('a');
  metrics.observe('b', 1);
  metrics.recordOutcome('c', false);
  metrics.reset();
  assert.deepEqual(metrics.snapshot(), {});
  assert.equal(metrics.percentile('b', 50), null);
  assert.equal(metrics.successRate('c'), null);
});

test('metrics: invalid names and non-finite values are rejected', () => {
  const metrics = new Metrics();
  assert.throws(() => metrics.increment(''), TypeError);
  assert.throws(() => metrics.observe('x', Number.NaN), TypeError);
  assert.throws(() => metrics.observe('x', Number.POSITIVE_INFINITY), TypeError);
  assert.throws(() => metrics.increment('x', Number.NaN), TypeError);
});
