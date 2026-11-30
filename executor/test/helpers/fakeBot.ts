/**
 * Shared fake-bot harness for executor unit tests.
 *
 * The fake is structurally compatible with the parts of mineflayer `Bot` that
 * the scheduler, the thirteen skills and the bridges touch. It uses the real
 * minecraft-data 1.21.6 registry and real prismarine Block/Item instances, so
 * name/type/harvest checks exercise the same data the production path uses.
 *
 * Tests configure behaviour through `harness.script` and assert on
 * `harness.calls`, `harness.world` and `harness.inventory`.
 *
 * NOTE: this file is shared by several test suites. Keep exports stable; add
 * methods rather than renaming them.
 */
import { EventEmitter } from 'node:events';
import minecraftData from 'minecraft-data';
import blockFactory from 'prismarine-block';
import itemFactory from 'prismarine-item';
import vec3Module from 'vec3';

const Vec3: any = (vec3Module as any).Vec3 ?? vec3Module;
export const MC_VERSION = '1.21.6';
export const registry: any = minecraftData(MC_VERSION);
const Block: any = (blockFactory as any)(MC_VERSION);
const Item: any = (itemFactory as any)(MC_VERSION);

export { Vec3, Block, Item, MC_VERSION as version };

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface FakeItemSpec {
  name: string;
  count: number;
}

export interface FakeEntityOptions {
  name?: string;
  type?: string;
  kind?: string;
  position?: Vec3Like;
  username?: string;
  health?: number;
  /** For dropped items: the item name. */
  item?: string;
  metadata?: unknown[];
}

export interface FakeScript {
  digMs: number;
  gotoMs: number;
  equipMs: number;
  tossMs: number;
  craftMs: number;
  placeMs: number;
  attackMs: number;
  lookMs: number;
  consumeMs: number;
  /** Injected failures; the corresponding native promise rejects. */
  fail: Partial<Record<'dig' | 'goto' | 'equip' | 'toss' | 'craft' | 'place' | 'attack' | 'lookAt' | 'consume', Error>>;
  /** When true (default) dig/place mutate the world. */
  mutateWorld: boolean;
  /** When true (default) dig adds the mapped drop to the inventory. */
  produceDrops: boolean;
  /** Attack removes the target entity (simulates a kill). */
  attackKills: boolean;
  /** When true, `dig` resolves but the block stays (unknown effect). */
  digNoWorldChange: boolean;
}

export type NativeOpName =
  | 'dig'
  | 'goto'
  | 'equip'
  | 'unequip'
  | 'toss'
  | 'tossStack'
  | 'craft'
  | 'place'
  | 'activateBlock'
  | 'attack'
  | 'look'
  | 'consume'
  | 'clickWindow';

export interface FakeCallLog {
  dig: Vec3Like[];
  goto: string[];
  equip: { name: string; destination: string }[];
  unequip: string[];
  toss: { name: string; count: number }[];
  tossStack: { name: string; count: number }[];
  craft: { name: string; count: number }[];
  place: Vec3Like[];
  attack: number[];
  look: Vec3Like[];
  consume: string[];
  chat: string[];
  setGoal: (string | null)[];
  clickWindow: { slot: number; button: number; mode: number }[];
  pvpAttack: number[];
  pvpStop: number;
  openBlock: Vec3Like[];
}

export interface FakeBotHarness {
  bot: any;
  emitter: EventEmitter;
  world: Map<string, any>;
  calls: FakeCallLog;
  script: FakeScript;
  /** Number of tracked native operations currently in flight. */
  pending: number;
  /** Absolute timestamps (ms) of operation start/end for race assertions. */
  rawOps: { op: NativeOpName; startedAt: number; endedAt?: number }[];
  now(): number;
  setBlock(name: string, pos: Vec3Like): any;
  getBlock(pos: Vec3Like): any;
  fill(name: string, from: Vec3Like, to: Vec3Like): void;
  spawnEntity(opts: FakeEntityOptions): any;
  removeEntity(id: number): void;
  setInventory(items: FakeItemSpec[]): void;
  addItem(name: string, count: number): void;
  removeItem(name: string, count: number): boolean;
  countItem(name: string): number;
  setHost(name: string, position?: Vec3Like): void;
  setHealth(value: number): void;
  setFood(value: number): void;
  emit(event: string, ...args: unknown[]): void;
  /** Resolves once no native operations are pending (poll with small delay). */
  whenIdle(timeoutMs?: number): Promise<void>;
  /** Simulated host chat event. */
  hostSays(message: string, username?: string): void;
}

export interface FakeBotOptions {
  username?: string;
  hostPlayer?: string;
  hostPosition?: Vec3Like;
  position?: Vec3Like;
  health?: number;
  food?: number;
  oxygen?: number;
  inWater?: boolean;
  inventory?: FakeItemSpec[];
  onFire?: boolean | null;
  dimension?: string;
  script?: Partial<FakeScript>;
}

const key = (p: Vec3Like): string => `${Math.floor(p.x)},${Math.floor(p.y)},${Math.floor(p.z)}`;
const delay = (ms: number): Promise<void> => (ms > 0 ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve());

/** Map a mined block to the item it yields (best effort, 1.21.6 vanilla). */
export function dropFor(blockName: string): { name: string; count: number } | null {
  if (blockName === 'stone') return { name: 'cobblestone', count: 1 };
  if (blockName === 'deepslate') return { name: 'cobbled_deepslate', count: 1 };
  if (blockName.endsWith('_ore')) {
    const base = blockName.replace('_ore', '');
    const map: Record<string, string> = {
      iron: 'raw_iron',
      copper: 'raw_copper',
      gold: 'raw_gold',
      coal: 'coal',
      diamond: 'diamond',
      emerald: 'emerald',
      redstone: 'redstone',
      lapis: 'lapis_lazuli',
    };
    if (map[base]) return { name: map[base], count: 1 };
    if (base.startsWith('deepslate_')) {
      const inner = base.replace('deepslate_', '');
      if (map[inner]) return { name: map[inner], count: 1 };
    }
    return null;
  }
  if (blockName === 'grass_block') return { name: 'dirt', count: 1 };
  const def = registry.blocksByName[blockName];
  if (!def) return null;
  if (def.drops && def.drops.length > 0) {
    const first = def.drops[0];
    const item = typeof first === 'number' ? first : first.drop;
    const byId = registry.items[item];
    if (byId) return { name: byId.name, count: 1 };
  }
  if (registry.itemsByName[blockName]) return { name: blockName, count: 1 };
  return null;
}

export function makeItem(name: string, count = 1): any {
  const def = registry.itemsByName[name];
  if (!def) throw new Error(`unknown item: ${name}`);
  return new Item(def.id, count);
}

export function makeBlock(name: string, position: Vec3Like): any {
  const def = registry.blocksByName[name];
  if (!def) throw new Error(`unknown block: ${name}`);
  const block = new Block(def.id, 1, 0);
  block.position = new Vec3(position.x, position.y, position.z);
  return block;
}

export function createFakeBot(opts: FakeBotOptions = {}): FakeBotHarness {
  const emitter = new EventEmitter();
  const username = opts.username ?? 'Companion';
  const hostPlayer = opts.hostPlayer ?? 'Owner';
  const startPos = opts.position ?? { x: 0, y: 64, z: 0 };
  const hostPos = opts.hostPosition ?? { x: 2, y: 64, z: 0 };

  const script: FakeScript = {
    digMs: 0,
    gotoMs: 0,
    equipMs: 0,
    tossMs: 0,
    craftMs: 0,
    placeMs: 0,
    attackMs: 0,
    lookMs: 0,
    consumeMs: 0,
    fail: {},
    mutateWorld: true,
    produceDrops: true,
    attackKills: true,
    digNoWorldChange: false,
    ...opts.script,
  };

  const world = new Map<string, any>();
  const calls: FakeCallLog = {
    dig: [],
    goto: [],
    equip: [],
    unequip: [],
    toss: [],
    tossStack: [],
    craft: [],
    place: [],
    attack: [],
    look: [],
    consume: [],
    chat: [],
    setGoal: [],
    clickWindow: [],
    pvpAttack: [],
    pvpStop: 0,
    openBlock: [],
  };

  const rawOps: FakeBotHarness['rawOps'] = [];
  let pending = 0;
  const equipment: (any | null)[] = [null, null, null, null, null, null, null, null, null];
  const slots: (any | null)[] = new Array(46).fill(null);

  const bot: any = emitter;
  bot.username = username;
  bot.version = MC_VERSION;
  bot.registry = registry;
  bot.physicsTickCounter = 0;

  bot.entity = {
    id: 1,
    username,
    name: username,
    type: 'player',
    kind: 'player',
    position: new Vec3(startPos.x, startPos.y, startPos.z),
    velocity: new Vec3(0, 0, 0),
    yaw: 0,
    pitch: 0,
    onGround: true,
    height: 1.8,
    width: 0.6,
    isInWater: opts.inWater === true,
    inWater: opts.inWater === true,
    effects: {},
    equipment,
    metadata: [],
    isValid: true,
    health: opts.health ?? 20,
  };
  bot.health = opts.health ?? 20;
  bot.food = opts.food ?? 20;
  bot.foodSaturation = 5;
  bot.oxygenLevel = opts.oxygen ?? 20;
  bot.inWater = opts.inWater === true;
  bot.onFire = opts.onFire ?? false;
  bot.entity.onFire = bot.onFire;
  bot.game = { dimension: opts.dimension ?? 'minecraft:overworld', mode: 'survival', difficulty: 2 };
  bot.time = { timeOfDay: 6000, day: 1, time: 6000 };
  bot.players = {
    [hostPlayer]: { username: hostPlayer, entity: { position: new Vec3(hostPos.x, hostPos.y, hostPos.z), username: hostPlayer } },
  };
  bot.entities = {};
  bot.entityId = 1;

  bot.inventory = {
    items(): any[] {
      return slots.filter((s): s is any => s !== null);
    },
    slots,
    count(itemType: number, metadata?: number | null): number {
      return slots
        .filter((s) => s !== null && s.type === itemType && (metadata == null || s.metadata === metadata))
        .reduce((n, s) => n + (s ? s.count : 0), 0);
    },
    findItemRange(itemType: number, metadata?: number | null): { slot: number; count: number; inRange?: boolean } | null {
      for (let i = 0; i < slots.length; i++) {
        const it = slots[i];
        if (it && it.type === itemType && (metadata == null || it.metadata === metadata)) {
          return { slot: i, count: it.count, inRange: i < 36 };
        }
      }
      return null;
    },
    findInventoryItem(itemType: number, metadata?: number | null): any | null {
      return slots.find((s) => s !== null && s.type === itemType && (metadata == null || s.metadata === metadata)) ?? null;
    },
    emptySlotCount(): number {
      return 36 - slots.slice(9, 45).filter((s) => s !== null).length;
    },
    setQuickBarSlot(i: number): void {
      bot.heldItem = slots[36 + i] ?? null;
    },
  };

  const addToInventory = (name: string, count: number): void => {
    const def = registry.itemsByName[name];
    if (!def) return;
    const stackSize = def.stackSize ?? 64;
    let remaining = count;
    // merge into existing stacks
    for (let i = 0; i < slots.length && remaining > 0; i++) {
      const it = slots[i];
      if (it && it.type === def.id && it.count < stackSize) {
        const add = Math.min(stackSize - it.count, remaining);
        it.count += add;
        remaining -= add;
      }
    }
    for (let i = 0; i < slots.length && remaining > 0; i++) {
      if (slots[i] === null) {
        const add = Math.min(stackSize, remaining);
        slots[i] = new Item(def.id, add);
        remaining -= add;
      }
    }
  };

  const takeFromInventory = (name: string, count: number): boolean => {
    const def = registry.itemsByName[name];
    if (!def) return false;
    let have = 0;
    for (const s of slots) if (s && s.type === def.id) have += s.count;
    if (have < count) return false;
    let remaining = count;
    for (let i = 0; i < slots.length && remaining > 0; i++) {
      const it = slots[i];
      if (it && it.type === def.id) {
        const take = Math.min(it.count, remaining);
        it.count -= take;
        remaining -= take;
        if (it.count <= 0) slots[i] = null;
      }
    }
    return true;
  };

  const track = <T>(op: NativeOpName, work: () => Promise<T>): Promise<T> => {
    pending++;
    const entry: { op: NativeOpName; startedAt: number; endedAt?: number } = { op, startedAt: Date.now() };
    rawOps.push(entry);
    const done = (): void => {
      pending--;
      entry.endedAt = Date.now();
    };
    return work().then(
      (v) => {
        done();
        return v;
      },
      (e) => {
        done();
        throw e;
      },
    );
  };

  // Mirror mineflayer's contract: blockAt() calls pos.floored(), so a plain
  // {x,y,z} object must fail here too. A permissive fake previously masked a
  // live-only bug where skills passed plain objects and silently saw "no block".
  bot.blockAt = (pos: any): any | null => {
    if (!pos || typeof pos.floored !== 'function') {
      throw new TypeError('pos.floored is not a function');
    }
    return world.get(key(pos.floored())) ?? null;
  };
  bot.getBlock = (pos: Vec3Like): any | null => bot.blockAt(pos instanceof Vec3 ? pos : new Vec3(pos.x, pos.y, pos.z));
  bot.canSeeBlock = (block: any): boolean => block != null;
  bot.digTime = (): number => 100;
  bot.canDigBlock = (block: any): boolean =>
    Boolean(block) && block.diggable !== false && (block.hardness ?? 0) >= 0 && !block.blockEntity;
  bot.findBlock = (o: any): any | null => {
    for (const b of world.values()) {
      if (!o || !o.matching || o.matching === b.type || (Array.isArray(o.matching) && o.matching.includes(b.type))) return b;
    }
    return null;
  };
  bot.findBlocks = (o: any): Vec3Like[] => {
    const out: Vec3Like[] = [];
    const max = o?.maxDistance ?? 16;
    const want = o?.count ?? 1;
    const p = bot.entity.position;
    for (const b of world.values()) {
      const match =
        o?.matching == null ||
        o.matching === b.type ||
        (Array.isArray(o.matching) && o.matching.includes(b.type)) ||
        (typeof o.matching === 'function' && Boolean(o.matching(b)));
      if (!match) continue;
      const d = Math.hypot(b.position.x - p.x, b.position.y - p.y, b.position.z - p.z);
      if (d <= max) out.push({ x: b.position.x, y: b.position.y, z: b.position.z });
      if (out.length >= want) break;
    }
    return out;
  };

  bot.dig = (block: any, forceLook?: boolean | 'ignore'): Promise<void> =>
    track('dig', async () => {
      const fail = script.fail.dig;
      if (fail) throw fail;
      calls.dig.push({ ...block.position });
      await delay(script.digMs);
      if (script.mutateWorld && !script.digNoWorldChange) {
        world.delete(key(block.position));
        if (script.produceDrops) {
          const drop = dropFor(block.name);
          if (drop) addToInventory(drop.name, drop.count);
        }
        emitter.emit('blockUpdate', block.position, null);
      }
    });

  const lookAt = (point: Vec3Like, force?: boolean | 'ignore'): Promise<void> =>
    track('look', async () => {
      const fail = script.fail.lookAt;
      if (fail) throw fail;
      calls.look.push({ ...point });
      const d = { x: point.x - bot.entity.position.x, z: point.z - bot.entity.position.z };
      bot.entity.yaw = Math.atan2(-d.x, -d.z);
      bot.entity.pitch = 0;
      await delay(script.lookMs);
    });
  bot.lookAt = lookAt;
  bot.look = lookAt;

  bot.equip = (item: any, destination: string = 'hand'): Promise<void> =>
    track('equip', async () => {
      const fail = script.fail.equip;
      if (fail) throw fail;
      const slotIndex = destination === 'hand' ? 0 : destination === 'head' ? 5 : destination === 'torso' ? 6 : destination === 'legs' ? 7 : destination === 'feet' ? 8 : destination === 'off-hand' ? 45 : -1;
      if (slotIndex < 0) throw new Error(`unknown destination ${destination}`);
      const invIndex = slots.findIndex((s) => s !== null && s.type === item.type && s.count >= (item.count ?? 1));
      if (invIndex < 0) throw new Error(`item not found in inventory: ${item.name}`);
      await delay(script.equipMs);
      if (slotIndex === 45) {
        slots[45] = slots[invIndex] ?? null;
        slots[invIndex] = null;
      } else {
        const previous = equipment[slotIndex];
        equipment[slotIndex] = slots[invIndex];
        slots[invIndex] = previous;
      }
      calls.equip.push({ name: item.name, destination });
      bot.heldItem = equipment[0] ?? null;
    });

  bot.unequip = (destination: string): Promise<void> =>
    track('unequip', async () => {
      const slotIndex = destination === 'hand' ? 0 : destination === 'head' ? 5 : destination === 'torso' ? 6 : destination === 'legs' ? 7 : destination === 'feet' ? 8 : destination === 'off-hand' ? 45 : -1;
      if (slotIndex < 0) throw new Error(`unknown destination ${destination}`);
      if (slotIndex === 45) {
        const it = slots[45];
        slots[45] = null;
        const empty = slots.findIndex((s) => s === null);
        if (empty >= 0) slots[empty] = it;
      } else {
        const it = equipment[slotIndex];
        equipment[slotIndex] = null;
        const empty = slots.findIndex((s) => s === null);
        if (empty >= 0) slots[empty] = it;
      }
      bot.heldItem = equipment[0] ?? null;
      calls.unequip.push(destination);
    });

  const activation = { main: false, offhand: false };
  bot.activateItem = (offHand?: boolean): Promise<void> => {
    if (offHand) activation.offhand = true;
    else activation.main = true;
    bot.activeItem = activation.main;
    return Promise.resolve();
  };
  bot.isActivating = (offHand?: boolean): boolean => (offHand ? activation.offhand : activation.main);
  bot.deactivateItem = (): Promise<void> => {
    activation.main = false;
    activation.offhand = false;
    bot.activeItem = false;
    return Promise.resolve();
  };

  bot.consume = (): Promise<void> =>
    track('consume', async () => {
      const fail = script.fail.consume;
      if (fail) throw fail;
      const held = equipment[0] ?? slots.find((s) => s !== null && s.foodPoints != null);
      const name = held?.name ?? 'apple';
      calls.consume.push(name);
      await delay(script.consumeMs);
      if (held) takeFromInventory(held.name, 1);
      bot.food = Math.min(20, bot.food + 4);
    });

  bot.toss = (itemType: number, metadata: number | null, count?: number): Promise<void> =>
    track('toss', async () => {
      const fail = script.fail.toss;
      if (fail) throw fail;
      const def = registry.items[itemType];
      const amount = count ?? 1;
      await delay(script.tossMs);
      takeFromInventory(def.name, amount);
      calls.toss.push({ name: def.name, count: amount });
      const ent = spawnEntity({
        name: 'item',
        type: 'object',
        item: def.name,
        position: {
          x: bot.entity.position.x + Math.sin(-bot.entity.yaw) * 0.5,
          y: bot.entity.position.y + 1.2,
          z: bot.entity.position.z + Math.cos(-bot.entity.yaw) * 0.5,
        },
        metadata: [def.id],
      });
      emitter.emit('playerCollect', bot.entity, ent);
    });

  bot.tossStack = (item: any): Promise<void> =>
    track('tossStack', async () => {
      const fail = script.fail.toss;
      if (fail) throw fail;
      await delay(script.tossMs);
      takeFromInventory(item.name, item.count);
      calls.tossStack.push({ name: item.name, count: item.count });
      const ent = spawnEntity({
        name: 'item',
        type: 'object',
        item: item.name,
        position: { x: bot.entity.position.x, y: bot.entity.position.y + 1.2, z: bot.entity.position.z },
        metadata: [item.type],
      });
      emitter.emit('playerCollect', bot.entity, ent);
    });

  bot.craft = (recipe: any, count: number, craftingTable?: any): Promise<void> =>
    track('craft', async () => {
      const fail = script.fail.craft;
      if (fail) throw fail;
      const times = Number(count ?? 1);
      await delay(script.craftMs * Math.max(1, Math.min(times, 3)));
      // Consume ingredients naively: delta*times, ignore tools/remainders.
      const ingredients = new Map<string, number>();
      const consumeGrid = (grid: any[]): void => {
        for (const cell of grid) {
          if (cell == null) continue;
          const id = Array.isArray(cell) ? cell[0] : cell;
          const def = registry.items[id];
          if (!def) continue;
          ingredients.set(def.name, (ingredients.get(def.name) ?? 0) + 1);
        }
      };
      if (Array.isArray(recipe.inShape)) for (const row of recipe.inShape) consumeGrid(row);
      else if (recipe.ingredients) consumeGrid(recipe.ingredients);
      if (Array.isArray(recipe.delta)) for (const d of recipe.delta) {
        if (d.count < 0) {
          const def = registry.items[d.id];
          ingredients.set(def.name, (ingredients.get(def.name) ?? 0) + -d.count);
        }
      }
      for (const [name, needed] of ingredients) {
        if (!takeFromInventory(name, needed * times)) {
          throw new Error(`missing ingredient after reservation: ${name}`);
        }
      }
      const resultName = registry.items[recipe.result.id].name;
      addToInventory(resultName, recipe.result.count * times);
      calls.craft.push({ name: resultName, count: recipe.result.count * times });
    });

  bot.recipesFor = (itemType: number, metadata?: number | null, minResultCount?: number, craftingTable?: any): any[] => {
    const table = recipesForItem(itemType);
    return table.filter((r: any) => !r.requiresTable || Boolean(craftingTable));
  };
  bot.recipesAll = (itemType: number, metadata?: number | null, craftingTable?: any): any[] =>
    recipesForItem(itemType).filter((r: any) => !r.requiresTable || Boolean(craftingTable));

  bot.placeBlock = (referenceBlock: any, faceVector: any): Promise<void> =>
    track('place', async () => {
      const fail = script.fail.place;
      if (fail) throw fail;
      const target = {
        x: referenceBlock.position.x + faceVector.x,
        y: referenceBlock.position.y + faceVector.y,
        z: referenceBlock.position.z + faceVector.z,
      };
      await delay(script.placeMs);
      const held = equipment[0];
      if (!held) throw new Error('no item in hand');
      const heldDef = registry.items[held.type];
      if (!heldDef || !registry.blocksByName[heldDef.name]) throw new Error(`cannot place ${held.name}`);
      takeFromInventory(held.name, 1);
      if (script.mutateWorld) world.set(key(target), makeBlock(heldDef.name, target));
      calls.place.push(target);
      emitter.emit('blockUpdate', target, world.get(key(target)) ?? null);
    });

  bot.attack = (entity: any): Promise<void> =>
    track('attack', async () => {
      const fail = script.fail.attack;
      if (fail) throw fail;
      await delay(script.attackMs);
      calls.attack.push(entity.id);
      if (script.attackKills && bot.entities[entity.id]) {
        delete bot.entities[entity.id];
        emitter.emit('entityGone', entity);
        emitter.emit('entityDead', entity);
      }
    });

  bot.nearestEntity = (filter?: (e: any) => boolean): any | null => {
    let best: any = null;
    let bestD = Infinity;
    for (const e of Object.values(bot.entities) as any[]) {
      if (filter && !filter(e)) continue;
      const d = Math.hypot(e.position.x - bot.entity.position.x, e.position.z - bot.entity.position.z);
      if (d < bestD) {
        bestD = d;
        best = e;
      }
    }
    return best;
  };

  bot.setControlState = (state: string, value: boolean): void => {
    bot.controls = { ...(bot.controls ?? {}), [state]: value };
  };
  bot.clearControlStates = (): void => {
    bot.controls = {};
  };
  bot.getControlState = (state: string): boolean => Boolean(bot.controls?.[state] ?? false);

  bot.chat = (message: string): void => {
    calls.chat.push(message);
  };
  bot.whisper = (target: string, message: string): void => {
    calls.chat.push(`${target}:${message}`);
  };

  bot.waitForTicks = (ticks: number): Promise<void> => {
    bot.physicsTickCounter += ticks;
    return Promise.resolve();
  };
  bot.waitForChunksToLoad = (): Promise<void> => Promise.resolve();

  bot.setQuickBarSlot = (i: number): void => {
    bot.heldItem = slots[36 + i] ?? null;
  };
  bot.heldItem = null;

  let entityId = 100;
  const spawnEntity = (o: FakeEntityOptions): any => {
    const id = entityId++;
    const ent: any = {
      id,
      name: o.name ?? 'zombie',
      type: o.type ?? 'mob',
      kind: o.kind ?? o.type ?? 'mob',
      position: new Vec3(o.position?.x ?? 0, o.position?.y ?? 64, o.position?.z ?? 0),
      velocity: new Vec3(0, 0, 0),
      height: 1.8,
      width: 0.6,
      username: o.username,
      health: o.health ?? 20,
      metadata: o.metadata ?? [],
      isValid: true,
      displayName: o.name ?? 'zombie',
      label: o.item ?? o.name ?? 'zombie',
    };
    bot.entities[id] = ent;
    emitter.emit('entitySpawn', ent);
    return ent;
  };

  bot.pathfinder = {
    goal: null as any,
    moving: false,
    setGoal(goal: any): void {
      bot.pathfinder.goal = goal;
      calls.setGoal.push(goal ? goal.constructor?.name ?? 'goal' : null);
      if (goal === null) bot.pathfinder.moving = false;
    },
    async goto(goal: any): Promise<void> {
      calls.setGoal.push(goal ? goal.constructor?.name ?? 'goal' : null);
      calls.goto.push(goal ? goal.constructor?.name ?? 'goal' : 'goal');
      return track('goto', async () => {
        const fail = script.fail.goto;
        bot.pathfinder.moving = true;
        await delay(script.gotoMs);
        bot.pathfinder.moving = false;
        bot.pathfinder.goal = goal;
        if (fail) {
          throw fail;
        }
      });
    },
    stop(): void {
      bot.pathfinder.moving = false;
      bot.pathfinder.goal = null;
    },
    isMoving(): boolean {
      return bot.pathfinder.moving;
    },
    isMining(): boolean {
      return false;
    },
    isBuilding(): boolean {
      return false;
    },
  };

  bot.collectBlock = {
    collecting: null as any,
    targets: [] as any[],
    async collect(target: any, options?: any): Promise<void> {
      const blocks = Array.isArray(target) ? target : [target];
      bot.collectBlock.collecting = blocks[0];
      bot.collectBlock.targets = blocks;
      for (const block of blocks) {
        await bot.dig(block);
      }
      bot.collectBlock.collecting = null;
      bot.collectBlock.targets = [];
      void options;
    },
    cancelTask(): void {
      bot.collectBlock.collecting = null;
      bot.collectBlock.targets = [];
    },
  };

  bot.tool = {
    async equipForBlock(block: any, options?: any): Promise<any> {
      void options;
      const candidates = [
        'netherite_pickaxe',
        'diamond_pickaxe',
        'iron_pickaxe',
        'stone_pickaxe',
        'wooden_pickaxe',
        'iron_axe',
        'stone_axe',
      ];
      for (const name of candidates) {
        const found = slots.find((s) => s !== null && s.name === name);
        if (found && (!block?.harvestTools || block.harvestTools[found.type])) {
          await bot.equip(found, 'hand');
          return found;
        }
      }
      throw new Error(`no suitable tool for ${block?.name}`);
    },
  };

  bot.pvp = {
    target: null as any,
    async attack(entity: any): Promise<void> {
      bot.pvp.target = entity;
      calls.pvpAttack.push(entity.id);
      while (bot.pvp.target === entity) {
        await delay(script.attackMs || 1);
        if (!bot.entities[entity.id]) break;
        if (script.attackKills) {
          delete bot.entities[entity.id];
          emitter.emit('entityGone', entity);
          emitter.emit('entityDead', entity);
          break;
        }
        await delay(1);
        break;
      }
    },
    stop(): void {
      bot.pvp.target = null;
      calls.pvpStop++;
    },
    forceStop(): void {
      bot.pvp.target = null;
      calls.pvpStop++;
    },
  };

  bot.armorManager = {
    equipAllArmor(): Promise<void> {
      return Promise.resolve();
    },
    unequipAllArmor(): Promise<void> {
      return Promise.resolve();
    },
  };

  // container / window surface used by crafting and placement skills
  bot.currentWindow = null;
  bot.openBlock = (block: any): Promise<any> =>
    track('activateBlock', async () => {
      calls.openBlock.push({ ...block.position });
      const window: any = {
        id: 1,
        type: 'minecraft:crafting',
        slots: new Array(46).fill(null),
        craftingResultSlot: 0,
        requiresConfirmation: false,
        acceptTransaction: () => {},
        close: () => {
          bot.currentWindow = null;
        },
      };
      bot.currentWindow = window;
      return window;
    });
  bot.openContainer = (block: any): Promise<any> => bot.openBlock(block);
  bot.closeWindow = (window: any): void => {
    if (window && typeof window.close === 'function') window.close();
    bot.currentWindow = null;
  };
  bot.clickWindow = (slot: number, mouseButton: number, mode: number): Promise<void> =>
    track('clickWindow', async () => {
      calls.clickWindow.push({ slot, button: mouseButton, mode });
    });

  bot.quit = (): void => {
    emitter.emit('end', 'quit');
  };
  bot.end = bot.quit;

  const harness: FakeBotHarness = {
    bot,
    emitter,
    world,
    calls,
    script,
    rawOps,
    get pending(): number {
      return pending;
    },
    now: () => Date.now(),
    setBlock(name: string, pos: Vec3Like): any {
      const b = makeBlock(name, pos);
      world.set(key(pos), b);
      return b;
    },
    getBlock(pos: Vec3Like): any {
      return world.get(key(pos)) ?? null;
    },
    fill(name: string, from: Vec3Like, to: Vec3Like): void {
      for (let x = Math.min(from.x, to.x); x <= Math.max(from.x, to.x); x++) {
        for (let y = Math.min(from.y, to.y); y <= Math.max(from.y, to.y); y++) {
          for (let z = Math.min(from.z, to.z); z <= Math.max(from.z, to.z); z++) {
            harness.setBlock(name, { x, y, z });
          }
        }
      }
    },
    spawnEntity: (o: FakeEntityOptions): any => spawnEntity(o),
    removeEntity(id: number): void {
      const ent = bot.entities[id];
      delete bot.entities[id];
      if (ent) emitter.emit('entityGone', ent);
    },
    setInventory(items: FakeItemSpec[]): void {
      for (let i = 0; i < slots.length; i++) slots[i] = null;
      for (const spec of items) addToInventory(spec.name, spec.count);
      bot.heldItem = slots[36] ?? slots[0] ?? null;
    },
    addItem: (name: string, count: number): void => addToInventory(name, count),
    removeItem: (name: string, count: number): boolean => takeFromInventory(name, count),
    countItem(name: string): number {
      const def = registry.itemsByName[name];
      if (!def) return 0;
      return slots.filter((s) => s !== null && s.type === def.id).reduce((n, s) => n + (s ? s.count : 0), 0);
    },
    setHost(name: string, position?: Vec3Like): void {
      bot.players[name] = {
        username: name,
        entity: { position: new Vec3(position?.x ?? hostPos.x, position?.y ?? hostPos.y, position?.z ?? hostPos.z), username: name },
      };
    },
    setHealth(value: number): void {
      bot.health = value;
      bot.entity.health = value;
    },
    setFood(value: number): void {
      bot.food = value;
    },
    emit(event: string, ...args: unknown[]): void {
      emitter.emit(event, ...args);
    },
    async whenIdle(timeoutMs = 2000): Promise<void> {
      const deadline = Date.now() + timeoutMs;
      while (pending > 0 && Date.now() < deadline) await delay(2);
      if (pending > 0) throw new Error(`still ${pending} native operations pending`);
    },
    hostSays(message: string, username = hostPlayer): void {
      emitter.emit('chat', username, message, null, false);
    },
  };

  if (opts.inventory) harness.setInventory(opts.inventory);
  return harness;
}

/** Build prismarine-recipe instances for an item id from minecraft-data. */
function recipesForItem(itemId: number): any[] {
  const raw = (registry.recipes as Record<string, any[]>)[String(itemId)];
  if (!raw) return [];
  return raw.map((r: any) => {
    const recipe: any = {
      inShape: r.inShape,
      ingredients: r.ingredients,
      delta: r.delta,
      result: r.result,
      requiresTable: Boolean(r.inShape && (r.inShape.length > 2 || (r.inShape[0]?.length ?? 0) > 2)),
    };
    return recipe;
  });
}
