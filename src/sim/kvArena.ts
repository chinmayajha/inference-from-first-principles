export type KvWorkloadPreset =
  | 'mixed-chat'
  | 'shared-system-agents'
  | 'contiguous-oom-collapse'
  | 'parallel-beam-sampling';

export type PhysicalBlockRole =
  | 'free'
  | 'active'
  | 'internal-frag'
  | 'external-frag'
  | 'shared-cow';

export interface PhysicalBlock {
  index: number;
  role: PhysicalBlockRole;
  /** Request IDs referencing this block (length > 1 when shared CoW) */
  ownerIds: number[];
  /** Logical block offset within the owning sequence */
  logicalIndex: number;
  refCount: number;
  /** Number of tokens written in this block (0..blockSize) */
  tokensFilled: number;
  /** True for 1 tick when a Copy-on-Write fork just happened on this block */
  justForked: boolean;
}

export interface ArenaRequest {
  id: number;
  label: string;
  colorIndex: number;
  promptTokens: number;
  targetOutputTokens: number;
  sharedPrefixTokens: number;
  tokensGenerated: number;
  status: 'queued' | 'active' | 'completed';
  naiveStartBlock: number;
  naiveReservedBlocks: number;
  pagedBlockTable: number[];
  admittedAtTick: number;
  completedAtTick: number | null;
}

export interface AllocatorStats {
  activeBlocks: number;
  sharedBlocks: number;
  internalFragBlocks: number;
  externalFragBlocks: number;
  freeBlocks: number;
  effectiveUtilizationPct: number;
  /** Waste as a % of committed blocks (active + reserved + stranded) */
  wastePct: number;
  /** Waste as a % of total physical HBM blocks (identical denominator for both arenas) */
  wasteOverTotalPct: number;
  activeRequests: number;
  queuedRequests: number;
  completedRequests: number;
  cowSavedBlocks: number;
  cowForkCount: number;
  preemptionCount: number;
}

export interface KvArenaConfig {
  totalBlocks: number;
  blockSize: 8 | 16 | 32;
  /** Maximum sequence length each naive request must pre-reserve (in tokens) */
  naiveMaxSeqLen: number;
  enableCowPrefix: boolean;
  arrivalRate: number;
  preset: KvWorkloadPreset;
}

export interface KvArenaState {
  tick: number;
  seed: number;
  nextReqId: number;
  config: KvArenaConfig;
  naiveBlocks: PhysicalBlock[];
  pagedBlocks: PhysicalBlock[];
  naiveRequests: ArenaRequest[];
  pagedRequests: ArenaRequest[];
  /** Shared prefix pool physical block indices (including optional partially-filled tail for CoW fork!) */
  sharedPrefixPool: number[];
  naiveCompletedTotal: number;
  pagedCompletedTotal: number;
  cowForkTotal: number;
  pagedPreemptionTotal: number;
  naiveStats: AllocatorStats;
  pagedStats: AllocatorStats;
  lastEvent: string;
  history: Array<{
    tick: number;
    naiveActive: number;
    pagedActive: number;
    naiveUtilPct: number;
    pagedUtilPct: number;
    naiveWastePct: number;
    pagedWastePct: number;
  }>;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createEmptyBlocks(total: number): PhysicalBlock[] {
  return Array.from({ length: total }, (_, index) => ({
    index,
    role: 'free' as PhysicalBlockRole,
    ownerIds: [],
    logicalIndex: -1,
    refCount: 0,
    tokensFilled: 0,
    justForked: false,
  }));
}

function cloneBlocks(blocks: PhysicalBlock[]): PhysicalBlock[] {
  return blocks.map((b) => ({
    ...b,
    ownerIds: [...b.ownerIds],
    justForked: false,
  }));
}

function cloneRequests(reqs: ArenaRequest[]): ArenaRequest[] {
  return reqs.map((r) => ({
    ...r,
    pagedBlockTable: [...r.pagedBlockTable],
  }));
}

/**
 * Generates an identical request workload regardless of `enableCowPrefix`
 * so turning CoW on/off compares allocator behavior on the exact same traffic!
 */
function generateRequestSpec(
  id: number,
  config: KvArenaConfig,
  rand: () => number
): Omit<
  ArenaRequest,
  | 'status'
  | 'naiveStartBlock'
  | 'naiveReservedBlocks'
  | 'pagedBlockTable'
  | 'admittedAtTick'
  | 'completedAtTick'
> {
  const bSize = config.blockSize;
  const maxNaive = Math.max(bSize * 3, config.naiveMaxSeqLen);

  let promptTokens = bSize * 2;
  let targetOutputTokens = bSize * 2;
  let sharedPrefixTokens = 0;
  let label = `REQ-${id}`;

  switch (config.preset) {
    case 'shared-system-agents': {
      // Deliberately non-block-aligned shared prefix (e.g. 3.5 blocks) so trailing block triggers real CoW fork on append!
      sharedPrefixTokens = Math.floor(bSize * 3.5);
      promptTokens = sharedPrefixTokens + Math.floor(bSize * (0.4 + rand() * 1.4));
      targetOutputTokens = Math.floor(bSize * (1.2 + rand() * 2.0));
      label = `AGENT-${id}`;
      break;
    }
    case 'contiguous-oom-collapse': {
      sharedPrefixTokens = bSize * 2;
      promptTokens = sharedPrefixTokens + Math.floor(bSize * (0.6 + rand() * 1.2));
      targetOutputTokens = Math.floor(bSize * (1.0 + rand() * 1.8));
      label = `USER-${id}`;
      break;
    }
    case 'parallel-beam-sampling': {
      // Parallel sampling / beam branches share an identical prompt ending mid-block -> immediate CoW fork on first token!
      sharedPrefixTokens = Math.floor(bSize * 4.5);
      promptTokens = sharedPrefixTokens;
      targetOutputTokens = Math.floor(bSize * (1.4 + rand() * 1.4));
      label = `BEAM-${id}`;
      break;
    }
    case 'mixed-chat':
    default: {
      sharedPrefixTokens = Math.floor(bSize * 2.0);
      const isLong = rand() < 0.3;
      promptTokens =
        sharedPrefixTokens +
        Math.floor(bSize * (isLong ? 2.2 + rand() * 1.8 : 0.6 + rand() * 1.1));
      targetOutputTokens = Math.floor(
        bSize * (isLong ? 2.0 + rand() * 1.8 : 0.8 + rand() * 1.4)
      );
      label = `CHAT-${id}`;
      break;
    }
  }

  // Clamp cleanly within maxNaive while guaranteeing targetOutputTokens >= 4
  const totalDesired = promptTokens + targetOutputTokens;
  if (totalDesired > maxNaive) {
    const scale = (maxNaive - 2) / totalDesired;
    promptTokens = Math.max(Math.min(bSize, maxNaive - 8), Math.floor(promptTokens * scale));
    targetOutputTokens = Math.max(4, Math.floor(targetOutputTokens * scale));
    sharedPrefixTokens = Math.min(sharedPrefixTokens, promptTokens);
  }

  return {
    id,
    label,
    colorIndex: (id - 1) % 8,
    promptTokens,
    targetOutputTokens,
    sharedPrefixTokens,
    tokensGenerated: promptTokens,
  };
}

function findFirstFitContiguous(
  blocks: PhysicalBlock[],
  needed: number
): number {
  let runStart = -1;
  let runLen = 0;
  for (let i = 0; i < blocks.length; i++) {
    if (blocks[i].role === 'free' || blocks[i].role === 'external-frag') {
      if (runStart === -1) runStart = i;
      runLen++;
      if (runLen >= needed) return runStart;
    } else {
      runStart = -1;
      runLen = 0;
    }
  }
  return -1;
}

/**
 * Only marks free islands as `external-frag` when TOTAL free blocks >= minNeededBlocks
 * (i.e. compaction would actually allow admitting the waiting request, not merely full VRAM).
 */
function markNaiveExternalFragmentation(
  blocks: PhysicalBlock[],
  minNeededBlocks: number,
  hasQueued: boolean
): void {
  let totalFree = 0;
  for (const b of blocks) {
    if (b.role === 'external-frag') b.role = 'free';
    if (b.role === 'free') totalFree++;
  }
  if (!hasQueued || totalFree < minNeededBlocks) return;

  let i = 0;
  while (i < blocks.length) {
    if (blocks[i].role === 'free') {
      const start = i;
      while (i < blocks.length && blocks[i].role === 'free') i++;
      const len = i - start;
      if (len < minNeededBlocks) {
        for (let k = start; k < i; k++) {
          blocks[k].role = 'external-frag';
        }
      }
    } else {
      i++;
    }
  }
}

function computeStats(
  blocks: PhysicalBlock[],
  reqs: ArenaRequest[],
  blockSize: number,
  completedTotal: number,
  cowForkCount: number,
  preemptionCount: number
): AllocatorStats {
  let activeBlocks = 0;
  let sharedBlocks = 0;
  let internalFragBlocks = 0;
  let externalFragBlocks = 0;
  let freeBlocks = 0;
  let cowSavedBlocks = 0;
  let totalFilledTokenCapacity = 0;
  let wasteTokens = 0;

  for (const b of blocks) {
    if (b.role === 'active') {
      activeBlocks++;
      totalFilledTokenCapacity += b.tokensFilled;
      wasteTokens += Math.max(0, blockSize - b.tokensFilled);
    } else if (b.role === 'shared-cow') {
      sharedBlocks++;
      totalFilledTokenCapacity += b.tokensFilled;
      wasteTokens += Math.max(0, blockSize - b.tokensFilled);
      if (b.refCount > 1) {
        cowSavedBlocks += b.refCount - 1;
      }
    } else if (b.role === 'internal-frag') {
      internalFragBlocks++;
      wasteTokens += blockSize;
    } else if (b.role === 'external-frag') {
      externalFragBlocks++;
      wasteTokens += blockSize;
    } else {
      freeBlocks++;
    }
  }

  const totalTokenSlots = Math.max(1, blocks.length * blockSize);
  const effectiveUtilizationPct = (totalFilledTokenCapacity / totalTokenSlots) * 100;

  const activeRequests = reqs.filter((r) => r.status === 'active').length;
  const queuedRequests = reqs.filter((r) => r.status === 'queued').length;

  const committedBlocks = activeBlocks + sharedBlocks + internalFragBlocks + externalFragBlocks;
  const wastePct =
    committedBlocks > 0
      ? Math.min(100, (wasteTokens / (committedBlocks * blockSize)) * 100)
      : 0;
  const wasteOverTotalPct = Math.min(100, (wasteTokens / totalTokenSlots) * 100);

  return {
    activeBlocks,
    sharedBlocks,
    internalFragBlocks,
    externalFragBlocks,
    freeBlocks,
    effectiveUtilizationPct,
    wastePct,
    wasteOverTotalPct,
    activeRequests,
    queuedRequests,
    completedRequests: completedTotal,
    cowSavedBlocks,
    cowForkCount,
    preemptionCount,
  };
}

function allocateFreePagedBlock(blocks: PhysicalBlock[]): number {
  for (let i = 0; i < blocks.length; i++) {
    if (blocks[i].role === 'free') return i;
  }
  return -1;
}

function freePagedRequestBlocks(
  blocks: PhysicalBlock[],
  req: ArenaRequest,
  sharedPrefixPool: number[]
): void {
  for (const physIdx of req.pagedBlockTable) {
    const blk = blocks[physIdx];
    if (!blk) continue;
    blk.ownerIds = blk.ownerIds.filter((oid) => oid !== req.id);
    blk.refCount = Math.max(0, blk.refCount - 1);
    if (blk.refCount === 0) {
      blk.role = 'free';
      blk.logicalIndex = -1;
      blk.tokensFilled = 0;
      const poolPos = sharedPrefixPool.indexOf(physIdx);
      if (poolPos !== -1) sharedPrefixPool.splice(poolPos, 1);
    } else if (blk.refCount === 1 && !sharedPrefixPool.includes(physIdx)) {
      blk.role = 'active';
    }
  }
  req.pagedBlockTable = [];
}

/**
 * Updates `tokensFilled` across ALL private blocks of a paged request so intermediate blocks
 * crossed during decode are always marked completely full (`blockSize`).
 */
function syncPagedBlockFills(
  blocks: PhysicalBlock[],
  req: ArenaRequest,
  blockSize: number
): void {
  const fullBlocks = Math.floor(req.tokensGenerated / blockSize);
  const rem = req.tokensGenerated % blockSize;
  for (let logical = 0; logical < req.pagedBlockTable.length; logical++) {
    const physIdx = req.pagedBlockTable[logical];
    const blk = blocks[physIdx];
    if (!blk) continue;
    // Do not overwrite shared blocks that belong to multiple requests with a single request's tail
    if (blk.refCount > 1 && blk.role === 'shared-cow') continue;
    if (logical < fullBlocks) {
      blk.tokensFilled = blockSize;
    } else if (logical === fullBlocks && rem > 0) {
      blk.tokensFilled = rem;
    } else if (logical === fullBlocks - 1 && rem === 0) {
      blk.tokensFilled = blockSize;
    }
  }
}

export function createInitialKvArena(
  config: KvArenaConfig,
  seed = 1337
): KvArenaState {
  const safeConfig: KvArenaConfig = {
    ...config,
    totalBlocks: Math.max(24, config.totalBlocks),
    naiveMaxSeqLen: Math.max(config.blockSize * 3, config.naiveMaxSeqLen),
  };

  const emptyStats: AllocatorStats = {
    activeBlocks: 0,
    sharedBlocks: 0,
    internalFragBlocks: 0,
    externalFragBlocks: 0,
    freeBlocks: safeConfig.totalBlocks,
    effectiveUtilizationPct: 0,
    wastePct: 0,
    wasteOverTotalPct: 0,
    activeRequests: 0,
    queuedRequests: 0,
    completedRequests: 0,
    cowSavedBlocks: 0,
    cowForkCount: 0,
    preemptionCount: 0,
  };

  let state: KvArenaState = {
    tick: 0,
    seed,
    nextReqId: 1,
    config: safeConfig,
    naiveBlocks: createEmptyBlocks(safeConfig.totalBlocks),
    pagedBlocks: createEmptyBlocks(safeConfig.totalBlocks),
    naiveRequests: [],
    pagedRequests: [],
    sharedPrefixPool: [],
    naiveCompletedTotal: 0,
    pagedCompletedTotal: 0,
    cowForkTotal: 0,
    pagedPreemptionTotal: 0,
    naiveStats: emptyStats,
    pagedStats: emptyStats,
    lastEvent: 'Arenas initialized. Press Play or inject requests to compare allocators.',
    history: [],
  };

  // Warm-start with 8 realistic requests so both banks show clear density & fragmentation immediately
  state = injectKvRequests(state, 8);
  for (let i = 0; i < 4; i++) {
    state = stepKvArena(state, false);
  }
  return state;
}

export function injectKvRequests(
  prev: KvArenaState,
  count: number
): KvArenaState {
  const rand = mulberry32(prev.seed + prev.tick * 97 + prev.nextReqId * 31);
  const naiveRequests = cloneRequests(prev.naiveRequests);
  const pagedRequests = cloneRequests(prev.pagedRequests);
  let nextReqId = prev.nextReqId;

  for (let i = 0; i < count; i++) {
    const spec = generateRequestSpec(nextReqId++, prev.config, rand);
    naiveRequests.push({
      ...spec,
      status: 'queued',
      naiveStartBlock: -1,
      naiveReservedBlocks: Math.ceil(prev.config.naiveMaxSeqLen / prev.config.blockSize),
      pagedBlockTable: [],
      admittedAtTick: -1,
      completedAtTick: null,
    });
    pagedRequests.push({
      ...spec,
      status: 'queued',
      naiveStartBlock: -1,
      naiveReservedBlocks: 0,
      pagedBlockTable: [],
      admittedAtTick: -1,
      completedAtTick: null,
    });
  }

  return stepKvArena(
    {
      ...prev,
      nextReqId,
      naiveRequests,
      pagedRequests,
      lastEvent: `Injected ${count} new request${count > 1 ? 's' : ''} into both queues.`,
    },
    false
  );
}

export function stepKvArena(
  prev: KvArenaState,
  autoArrive = true
): KvArenaState {
  const tick = prev.tick + 1;
  const { config } = prev;
  const rand = mulberry32(prev.seed + tick * 7919);

  const naiveBlocks = cloneBlocks(prev.naiveBlocks);
  const pagedBlocks = cloneBlocks(prev.pagedBlocks);
  const naiveRequests = cloneRequests(prev.naiveRequests);
  const pagedRequests = cloneRequests(prev.pagedRequests);
  const sharedPrefixPool = [...prev.sharedPrefixPool];
  let nextReqId = prev.nextReqId;
  let naiveCompletedTotal = prev.naiveCompletedTotal;
  let pagedCompletedTotal = prev.pagedCompletedTotal;
  let cowForkTotal = prev.cowForkTotal;
  let pagedPreemptionTotal = prev.pagedPreemptionTotal;
  let lastEvent = prev.lastEvent;

  // 1. Optional stochastic request arrival (allows up to 2 arrivals/tick under high pressure)
  if (autoArrive) {
    const activeQueuedCount = pagedRequests.filter(
      (r) => r.status === 'active' || r.status === 'queued'
    ).length;
    const maxNew = config.arrivalRate >= 0.72 ? 2 : 1;
    for (let a = 0; a < maxNew; a++) {
      if (activeQueuedCount + a < 22 && rand() < config.arrivalRate) {
        const spec = generateRequestSpec(nextReqId++, config, rand);
        naiveRequests.push({
          ...spec,
          status: 'queued',
          naiveStartBlock: -1,
          naiveReservedBlocks: Math.ceil(config.naiveMaxSeqLen / config.blockSize),
          pagedBlockTable: [],
          admittedAtTick: -1,
          completedAtTick: null,
        });
        pagedRequests.push({
          ...spec,
          status: 'queued',
          naiveStartBlock: -1,
          naiveReservedBlocks: 0,
          pagedBlockTable: [],
          admittedAtTick: -1,
          completedAtTick: null,
        });
        lastEvent = `${spec.label} arrived (${spec.promptTokens} prompt + ${spec.targetOutputTokens} out tokens).`;
      }
    }
  }

  const tokensPerTick = Math.max(4, Math.floor(config.blockSize / 2));

  // 2. Advance active Naive requests & free completed slabs
  for (const req of naiveRequests) {
    if (req.status !== 'active') continue;
    const targetTotal = req.promptTokens + req.targetOutputTokens;
    req.tokensGenerated = Math.min(targetTotal, req.tokensGenerated + tokensPerTick);

    const usedBlocks = Math.ceil(req.tokensGenerated / config.blockSize);
    for (let offset = 0; offset < req.naiveReservedBlocks; offset++) {
      const blk = naiveBlocks[req.naiveStartBlock + offset];
      if (!blk) continue;
      if (offset < usedBlocks) {
        blk.role = 'active';
        const remaining = req.tokensGenerated - offset * config.blockSize;
        blk.tokensFilled = Math.min(config.blockSize, Math.max(0, remaining));
      } else {
        blk.role = 'internal-frag';
        blk.tokensFilled = 0;
      }
    }

    if (req.tokensGenerated >= targetTotal) {
      req.status = 'completed';
      req.completedAtTick = tick;
      naiveCompletedTotal++;
      for (let offset = 0; offset < req.naiveReservedBlocks; offset++) {
        const blk = naiveBlocks[req.naiveStartBlock + offset];
        if (!blk) continue;
        blk.role = 'free';
        blk.ownerIds = [];
        blk.logicalIndex = -1;
        blk.refCount = 0;
        blk.tokensFilled = 0;
      }
      lastEvent = `${req.label} completed in Naive arena, freeing a ${req.naiveReservedBlocks}-block contiguous hole.`;
    }
  }

  // 3. Admit queued Naive requests (contiguous first-fit reservation)
  const naiveReserveBlocks = Math.ceil(config.naiveMaxSeqLen / config.blockSize);
  for (const req of naiveRequests) {
    if (req.status !== 'queued') continue;
    const startIdx = findFirstFitContiguous(naiveBlocks, naiveReserveBlocks);
    if (startIdx !== -1) {
      req.status = 'active';
      req.naiveStartBlock = startIdx;
      req.naiveReservedBlocks = naiveReserveBlocks;
      req.admittedAtTick = tick;
      const usedBlocks = Math.ceil(req.tokensGenerated / config.blockSize);
      for (let offset = 0; offset < naiveReserveBlocks; offset++) {
        const blk = naiveBlocks[startIdx + offset];
        blk.ownerIds = [req.id];
        blk.logicalIndex = offset;
        blk.refCount = 1;
        if (offset < usedBlocks) {
          blk.role = 'active';
          const rem = req.tokensGenerated - offset * config.blockSize;
          blk.tokensFilled = Math.min(config.blockSize, Math.max(0, rem));
        } else {
          blk.role = 'internal-frag';
          blk.tokensFilled = 0;
        }
      }
    }
  }

  const naiveHasQueued = naiveRequests.some((r) => r.status === 'queued');
  markNaiveExternalFragmentation(naiveBlocks, naiveReserveBlocks, naiveHasQueued);

  // Helper: vLLM-style LIFO preemption to guarantee liveness (zero deadlocks even in small arenas!)
  const ensureFreePagedBlock = (protectedReqId: number): number => {
    let freeIdx = allocateFreePagedBlock(pagedBlocks);
    if (freeIdx !== -1) return freeIdx;

    // Preempt newest other active request (recompute eviction)
    const candidates = pagedRequests
      .filter((r) => r.status === 'active' && r.id !== protectedReqId)
      .sort((a, b) => b.admittedAtTick - a.admittedAtTick || b.id - a.id);

    for (const victim of candidates) {
      freePagedRequestBlocks(pagedBlocks, victim, sharedPrefixPool);
      victim.status = 'queued';
      victim.tokensGenerated = victim.promptTokens;
      victim.admittedAtTick = -1;
      pagedPreemptionTotal++;
      lastEvent = `PagedAttention preempted ${victim.label} (vLLM recompute) to avoid KV deadlock.`;
      freeIdx = allocateFreePagedBlock(pagedBlocks);
      if (freeIdx !== -1) return freeIdx;
    }
    return -1;
  };

  // 4. Advance active PagedAttention requests (with real CoW fork on partial shared tail + vLLM preemption)
  const activePagedSorted = pagedRequests
    .filter((r) => r.status === 'active')
    .sort((a, b) => a.admittedAtTick - b.admittedAtTick || a.id - b.id);

  for (const req of activePagedSorted) {
    if (req.status !== 'active') continue; // Might have been preempted earlier in this tick
    const targetTotal = req.promptTokens + req.targetOutputTokens;
    const nextTokens = Math.min(targetTotal, req.tokensGenerated + tokensPerTick);
    const neededBlocks = Math.ceil(nextTokens / config.blockSize);

    // 4a. Check if the current tail block is a shared CoW block being written into -> real CoW fork!
    const currentTailLogical = Math.max(0, req.pagedBlockTable.length - 1);
    const currentTailPhys = req.pagedBlockTable[currentTailLogical];
    if (
      currentTailPhys !== undefined &&
      pagedBlocks[currentTailPhys].role === 'shared-cow' &&
      pagedBlocks[currentTailPhys].refCount > 1 &&
      pagedBlocks[currentTailPhys].tokensFilled < config.blockSize &&
      nextTokens > req.tokensGenerated
    ) {
      const forkIdx = ensureFreePagedBlock(req.id);
      if (forkIdx !== -1) {
        const oldBlk = pagedBlocks[currentTailPhys];
        oldBlk.ownerIds = oldBlk.ownerIds.filter((oid) => oid !== req.id);
        oldBlk.refCount = Math.max(0, oldBlk.refCount - 1);
        if (oldBlk.refCount === 0) {
          oldBlk.role = 'free';
          oldBlk.logicalIndex = -1;
          oldBlk.tokensFilled = 0;
          const p = sharedPrefixPool.indexOf(currentTailPhys);
          if (p !== -1) sharedPrefixPool.splice(p, 1);
        } else if (oldBlk.refCount === 1 && !sharedPrefixPool.includes(currentTailPhys)) {
          oldBlk.role = 'active';
        }
        req.pagedBlockTable[currentTailLogical] = forkIdx;
        pagedBlocks[forkIdx] = {
          index: forkIdx,
          role: 'active',
          ownerIds: [req.id],
          logicalIndex: currentTailLogical,
          refCount: 1,
          tokensFilled: Math.min(
            config.blockSize,
            nextTokens - currentTailLogical * config.blockSize
          ),
          justForked: true,
        };
        cowForkTotal++;
        lastEvent = `Copy-on-Write fork: ${req.label} copied shared tail block #${currentTailPhys} -> private block #${forkIdx}.`;
      }
    }

    // 4b. Allocate any newly needed blocks on demand (with preemption safety)
    let allocationFailed = false;
    while (req.pagedBlockTable.length < neededBlocks) {
      const freeIdx = ensureFreePagedBlock(req.id);
      if (freeIdx === -1) {
        allocationFailed = true;
        break;
      }
      const logicalIdx = req.pagedBlockTable.length;
      req.pagedBlockTable.push(freeIdx);
      pagedBlocks[freeIdx] = {
        index: freeIdx,
        role: 'active',
        ownerIds: [req.id],
        logicalIndex: logicalIdx,
        refCount: 1,
        tokensFilled: 0,
        justForked: false,
      };
    }

    if (!allocationFailed) {
      req.tokensGenerated = nextTokens;
      syncPagedBlockFills(pagedBlocks, req, config.blockSize);
    }

    if (req.tokensGenerated >= targetTotal) {
      req.status = 'completed';
      req.completedAtTick = tick;
      pagedCompletedTotal++;
      freePagedRequestBlocks(pagedBlocks, req, sharedPrefixPool);
    }
  }

  // 5. Admit queued PagedAttention requests (with Copy-on-Write shared prefix reuse including partial tail!)
  for (const req of pagedRequests) {
    if (req.status !== 'queued') continue;
    const totalInitialBlocks = Math.ceil(req.promptTokens / config.blockSize);
    // When CoW is on, share up to ceil(sharedPrefixTokens / blockSize) when prompt == sharedPrefix (beam sampling),
    // or full prefix blocks + partial tail if prompt starts with the shared prefix.
    const shareWholeTail =
      config.enableCowPrefix &&
      req.sharedPrefixTokens > 0 &&
      req.promptTokens === req.sharedPrefixTokens;
    const sharedBlocksDesired = config.enableCowPrefix
      ? shareWholeTail
        ? Math.ceil(req.sharedPrefixTokens / config.blockSize)
        : Math.floor(req.sharedPrefixTokens / config.blockSize)
      : 0;

    // Verify prefix pool order invariant: existing pool blocks are valid shared-cow blocks
    const validPool = sharedPrefixPool.filter(
      (idx) => pagedBlocks[idx] && pagedBlocks[idx].role === 'shared-cow'
    );
    if (validPool.length !== sharedPrefixPool.length) {
      sharedPrefixPool.length = 0;
      sharedPrefixPool.push(...validPool);
    }

    const reusablePrefixBlocks = Math.min(sharedBlocksDesired, sharedPrefixPool.length);
    const newPrefixToAllocate = Math.max(0, sharedBlocksDesired - reusablePrefixBlocks);
    const privateInitialBlocks = Math.max(0, totalInitialBlocks - sharedBlocksDesired);
    const blocksNeededNow = newPrefixToAllocate + privateInitialBlocks;

    // Keep 1 block of headroom when arena already has active work to prevent thrashing
    const freeCount = pagedBlocks.filter((b) => b.role === 'free').length;
    const hasActive = pagedRequests.some((r) => r.status === 'active');
    const watermark = hasActive ? 1 : 0;
    if (freeCount < blocksNeededNow + watermark) continue;

    // 5a. Reuse existing shared prefix blocks (0 copy cost!)
    for (let i = 0; i < reusablePrefixBlocks; i++) {
      const physIdx = sharedPrefixPool[i];
      const blk = pagedBlocks[physIdx];
      blk.role = 'shared-cow';
      blk.refCount += 1;
      if (!blk.ownerIds.includes(req.id)) blk.ownerIds.push(req.id);
      req.pagedBlockTable.push(physIdx);
    }

    // 5b. Allocate new shared prefix blocks into the pool
    for (let i = 0; i < newPrefixToAllocate; i++) {
      const physIdx = allocateFreePagedBlock(pagedBlocks);
      if (physIdx === -1) break;
      const logicalIdx = req.pagedBlockTable.length;
      const rem = req.sharedPrefixTokens - logicalIdx * config.blockSize;
      sharedPrefixPool.push(physIdx);
      pagedBlocks[physIdx] = {
        index: physIdx,
        role: 'shared-cow',
        ownerIds: [req.id],
        logicalIndex: logicalIdx,
        refCount: 1,
        tokensFilled: Math.min(config.blockSize, Math.max(1, rem)),
        justForked: false,
      };
      req.pagedBlockTable.push(physIdx);
    }

    // 5c. Allocate private prompt blocks anywhere in HBM
    for (let i = 0; i < privateInitialBlocks; i++) {
      const physIdx = allocateFreePagedBlock(pagedBlocks);
      if (physIdx === -1) break;
      const logicalIdx = req.pagedBlockTable.length;
      const rem = req.promptTokens - logicalIdx * config.blockSize;
      pagedBlocks[physIdx] = {
        index: physIdx,
        role: 'active',
        ownerIds: [req.id],
        logicalIndex: logicalIdx,
        refCount: 1,
        tokensFilled: Math.min(config.blockSize, Math.max(1, rem)),
        justForked: false,
      };
      req.pagedBlockTable.push(physIdx);
    }

    req.status = 'active';
    req.admittedAtTick = tick;
    if (reusablePrefixBlocks > 0) {
      lastEvent = `${req.label} admitted in PagedAttention reusing ${reusablePrefixBlocks} CoW prefix blocks (0 copy cost).`;
    }
  }

  const trimCompleted = (list: ArenaRequest[]): ArenaRequest[] => {
    const activeOrQueued = list.filter((r) => r.status !== 'completed');
    const completed = list.filter((r) => r.status === 'completed');
    if (completed.length <= 40) return list;
    return [...activeOrQueued, ...completed.slice(-40)];
  };

  const naiveStats = computeStats(
    naiveBlocks,
    naiveRequests,
    config.blockSize,
    naiveCompletedTotal,
    0,
    0
  );
  const pagedStats = computeStats(
    pagedBlocks,
    pagedRequests,
    config.blockSize,
    pagedCompletedTotal,
    cowForkTotal,
    pagedPreemptionTotal
  );

  const history = [
    ...prev.history.slice(-59),
    {
      tick,
      naiveActive: naiveStats.activeRequests,
      pagedActive: pagedStats.activeRequests,
      naiveUtilPct: naiveStats.effectiveUtilizationPct,
      pagedUtilPct: pagedStats.effectiveUtilizationPct,
      naiveWastePct: naiveStats.wastePct,
      pagedWastePct: pagedStats.wastePct,
    },
  ];

  return {
    tick,
    seed: prev.seed,
    nextReqId,
    config,
    naiveBlocks,
    pagedBlocks,
    naiveRequests: trimCompleted(naiveRequests),
    pagedRequests: trimCompleted(pagedRequests),
    sharedPrefixPool,
    naiveCompletedTotal,
    pagedCompletedTotal,
    cowForkTotal,
    pagedPreemptionTotal,
    naiveStats,
    pagedStats,
    lastEvent,
    history,
  };
}
