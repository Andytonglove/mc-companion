import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer, type Server } from 'node:http';

import { classifyIntent } from '../../src/core/intentJudge.js';

interface FakeJudge {
  url: string;
  close: () => Promise<void>;
  lastBody: () => unknown;
}

async function fakeJudge(handler: (body: Record<string, unknown>) => { status: number; body: unknown }): Promise<FakeJudge> {
  let last: unknown = null;
  const server: Server = createServer((req, res) => {
    let raw = '';
    req.on('data', (chunk) => {
      raw += chunk;
    });
    req.on('end', () => {
      let parsed: Record<string, unknown> = {};
      try {
        parsed = JSON.parse(raw) as Record<string, unknown>;
      } catch {
        parsed = {};
      }
      last = parsed;
      const { status, body } = handler(parsed);
      res.statusCode = status;
      res.setHeader('content-type', 'application/json');
      res.end(JSON.stringify(body));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  if (address === null || typeof address === 'string') throw new Error('no address');
  return {
    url: `http://127.0.0.1:${address.port}`,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
    lastBody: () => last,
  };
}

const options = (url: string) => ({
  url,
  model: 'intent-judge',
  timeoutMs: 1000,
  threshold: 0.45,
});

test('classifyIntent returns the judge route and sends the state', async () => {
  const judge = await fakeJudge(() => ({
    status: 200,
    body: {
      answers: {
        route: {
          choice: 'control',
          confidence: 0.82,
          probabilities: { control: 0.82, query: 0.1, chat: 0.08 },
        },
      },
    },
  }));
  try {
    const verdict = await classifyIntent('做个工作台', options(judge.url));
    assert.equal(verdict?.route, 'control');
    assert.equal(verdict?.confidence, 0.82);
    assert.deepEqual(verdict?.probabilities, { control: 0.82, query: 0.1, chat: 0.08 });
    assert.equal((judge.lastBody() as { state?: string }).state, '做个工作台');
  } finally {
    await judge.close();
  }
});

test('classifyIntent refuses low confidence so the regex router can run', async () => {
  const judge = await fakeJudge(() => ({
    status: 200,
    body: { answers: { route: { choice: 'query', confidence: 0.2, probabilities: {} } } },
  }));
  try {
    assert.equal(await classifyIntent('嗯', options(judge.url)), null);
  } finally {
    await judge.close();
  }
});

test('classifyIntent refuses unknown choices and HTTP errors', async () => {
  const badChoice = await fakeJudge(() => ({
    status: 200,
    body: { answers: { route: { choice: 'banana', confidence: 0.9 } } },
  }));
  try {
    assert.equal(await classifyIntent('做个工作台', options(badChoice.url)), null);
  } finally {
    await badChoice.close();
  }
  const broken = await fakeJudge(() => ({ status: 503, body: {} }));
  try {
    assert.equal(await classifyIntent('做个工作台', options(broken.url)), null);
  } finally {
    await broken.close();
  }
});

test('classifyIntent returns null when the judge is unreachable', async () => {
  // Nothing listens on port 9.
  assert.equal(await classifyIntent('做个工作台', options('http://127.0.0.1:9')), null);
});

test('classifyIntent rejects low-confidence or question/container stop misroutes', async () => {
  const lowStop = await fakeJudge(() => ({
    status: 200,
    body: { answers: { route: { choice: 'stop', confidence: 0.495, probabilities: { stop: 0.495 } } } },
  }));
  try {
    assert.equal(await classifyIntent('看储箱里？', options(lowStop.url)), null);
  } finally {
    await lowStop.close();
  }
  const hiStop = await fakeJudge(() => ({
    status: 200,
    body: { answers: { route: { choice: 'stop', confidence: 0.92, probabilities: { stop: 0.92 } } } },
  }));
  try {
    assert.equal(await classifyIntent('看储箱里？', options(hiStop.url)), null, 'questions/container words must never map to stop');
    const realStop = await classifyIntent('先停一下别动', options(hiStop.url));
    assert.equal(realStop?.route, 'stop');
  } finally {
    await hiStop.close();
  }
});
