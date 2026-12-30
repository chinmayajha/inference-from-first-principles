import { ModelSpec, PrecisionId } from './catalog';

export interface HfParseResult {
  model: ModelSpec;
  warnings: string[];
  estimatedParamsBreakdown: {
    embeddingB: number;
    attentionB: number;
    mlpDenseB: number;
    moeRoutedB: number;
  };
}

const ALLOWED_HF_HOSTS = new Set(['huggingface.co', 'www.huggingface.co', 'hf.co']);

/**
 * Normalizes a Hugging Face repo ID or HTTPS URL into a safe config.json URL.
 * Rejects non-HTTPS schemes, private IPs, and dataset paths.
 */
export function normalizeHfConfigUrl(input: string): {
  url: string;
  repoId: string;
} | null {
  const trimmed = input.trim();
  if (!trimmed) return null;

  // Bare "owner/model" format (reject datasets/spaces prefixes)
  if (/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(trimmed)) {
    if (/^(datasets|spaces)\//i.test(trimmed)) return null;
    return {
      repoId: trimmed,
      url: `https://huggingface.co/${trimmed}/resolve/main/config.json`,
    };
  }

  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'https:') return null;
    const host = parsed.hostname.toLowerCase();
    if (!ALLOWED_HF_HOSTS.has(host)) return null;

    const parts = parsed.pathname.split('/').filter(Boolean);
    if (parts.length < 2) return null;
    if (parts[0] === 'datasets' || parts[0] === 'spaces') return null;

    const repoId = `${parts[0]}/${parts[1]}`;
    const cleanPath = parsed.pathname.includes('config.json')
      ? parsed.pathname.replace('/blob/', '/resolve/')
      : `/${repoId}/resolve/main/config.json`;
    return {
      repoId,
      url: `https://huggingface.co${cleanPath}`,
    };
  } catch {
    return null;
  }
}

function positiveInt(val: unknown): number | null {
  if (val === null || val === undefined || val === '') return null;
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.round(n) : null;
}

function parseOptionalBool(val: unknown): boolean | null {
  if (typeof val === 'boolean') return val;
  if (typeof val === 'string') {
    const low = val.trim().toLowerCase();
    if (low === 'true') return true;
    if (low === 'false') return false;
  }
  return null;
}

function detectPrecision(cfg: Record<string, unknown>): PrecisionId {
  const qCfg = cfg.quantization_config as Record<string, unknown> | undefined;
  const quantMethod = String(qCfg?.quant_method ?? '').toLowerCase();
  const fmt = String(qCfg?.fmt ?? qCfg?.quant_algo ?? '').toLowerCase();
  const bits = positiveInt(qCfg?.bits);

  if (quantMethod.includes('nvfp4') || fmt.includes('nvfp4')) return 'nvfp4';
  if (quantMethod.includes('mxfp4') || fmt.includes('mxfp4')) return 'mxfp4';
  if (quantMethod.includes('fp8') || fmt.includes('fp8') || fmt.includes('e4m3')) {
    return 'fp8_e4m3';
  }
  if (bits === 8 || quantMethod.includes('int8') || qCfg?.load_in_8bit === true) {
    return 'int8';
  }
  if (
    bits === 4 ||
    quantMethod.includes('awq') ||
    quantMethod.includes('gptq') ||
    qCfg?.load_in_4bit === true
  ) {
    return 'int4_awq';
  }
  return 'bf16';
}

function defaultTieWordEmbeddings(modelType: string): boolean {
  const mt = modelType.toLowerCase();
  if (
    mt.includes('llama') ||
    mt.includes('qwen') ||
    mt.includes('mistral') ||
    mt.includes('mixtral') ||
    mt.includes('deepseek') ||
    mt.includes('gpt_neox') ||
    mt.includes('command') ||
    mt.includes('olmo')
  ) {
    return false;
  }
  // Hugging Face PretrainedConfig base default (gemma*, gpt2, opt, etc.) is true
  return true;
}

function countMoeLayersClosedForm(
  numLayers: number,
  firstKDense: number,
  sparseStep: number,
  interleaveStep: number | null,
  mlpOnlyLayers: Set<number>
): number {
  let count = 0;
  for (let l = 0; l < numLayers; l++) {
    if (mlpOnlyLayers.has(l)) continue;
    if (interleaveStep && interleaveStep > 0) {
      // Llama 4 Maverick/Scout: MoE on layers where (l + 1) % interleaveStep === 0
      if ((l + 1) % interleaveStep === 0) count++;
    } else if (l >= firstKDense && (l + 1) % sparseStep === 0) {
      count++;
    }
  }
  return count;
}

/**
 * Parses any Hugging Face transformers `config.json` into a validated first-principles ModelSpec.
 * Supports dense GQA/MHA, multimodal VLM `text_config` wrappers (Gemma 3, Llama 4),
 * Llama 4 interleaved MoE, Qwen2/3 MoE (`shared_expert_intermediate_size`), Mixtral,
 * DeepSeek-V2/V3/R1 MLA+MoE, and Gemma/Qwen/Mistral sliding-window layouts.
 */
export function parseHfConfigJson(
  rawInput: unknown,
  nameOverride?: string
): HfParseResult {
  if (!rawInput || typeof rawInput !== 'object' || Array.isArray(rawInput)) {
    throw new Error('config.json must be a JSON object.');
  }

  const root = rawInput as Record<string, unknown>;
  const warnings: string[] = [];

  const cfg =
    root.text_config && typeof root.text_config === 'object' && !Array.isArray(root.text_config)
      ? ({ ...root, ...(root.text_config as Record<string, unknown>) } as Record<string, unknown>)
      : root;

  const numLayersRaw =
    positiveInt(cfg.num_hidden_layers) ??
    positiveInt(cfg.n_layer) ??
    positiveInt(cfg.num_layers);
  const hiddenSize =
    positiveInt(cfg.hidden_size) ??
    positiveInt(cfg.n_embd) ??
    positiveInt(cfg.d_model);
  const numQueryHeads =
    positiveInt(cfg.num_attention_heads) ??
    positiveInt(cfg.n_head) ??
    positiveInt(cfg.num_heads);

  if (!numLayersRaw || !hiddenSize || !numQueryHeads) {
    throw new Error(
      'Missing required transformer dimensions (num_hidden_layers, hidden_size, num_attention_heads) in config.json.'
    );
  }
  if (numLayersRaw > 512) {
    throw new Error(`num_hidden_layers (${numLayersRaw}) exceeds supported upper bound (512).`);
  }
  if (hiddenSize > 65536) {
    throw new Error(`hidden_size (${hiddenSize}) exceeds supported upper bound (65,536).`);
  }
  if (numQueryHeads > 512) {
    throw new Error(`num_attention_heads (${numQueryHeads}) exceeds supported upper bound (512).`);
  }
  const numLayers = numLayersRaw;

  const archList = Array.isArray(cfg.architectures) ? cfg.architectures.map(String) : [];
  const modelType = String(cfg.model_type ?? archList[0] ?? 'custom').trim().toLowerCase();

  const isMultiQuery = parseOptionalBool(cfg.multi_query) === true;
  const numKvHeadsRaw = isMultiQuery
    ? 1
    : positiveInt(cfg.num_key_value_heads) ??
      positiveInt(cfg.num_kv_heads) ??
      numQueryHeads;

  // Model-aware head_dim default (Qwen3 defaults to 128, Gemma 2/3 to 256)
  let headDim = positiveInt(cfg.head_dim);
  if (!headDim) {
    if (modelType.includes('qwen3')) headDim = 128;
    else if (modelType.includes('gemma')) headDim = 256;
    else headDim = Math.max(32, Math.floor(hiddenSize / numQueryHeads));
    if (hiddenSize % numQueryHeads !== 0 && !modelType.includes('qwen3') && !modelType.includes('gemma')) {
      warnings.push(
        `head_dim omitted and hidden_size (${hiddenSize}) is not divisible by num_attention_heads (${numQueryHeads}); approximated head_dim = ${headDim}.`
      );
    }
  }

  if (headDim > 1024) {
    throw new Error(`head_dim (${headDim}) exceeds supported upper bound (1,024).`);
  }

  const intermediateSize =
    positiveInt(cfg.intermediate_size) ??
    positiveInt(cfg.n_inner) ??
    Math.round(hiddenSize * 4);
  if (intermediateSize > 262144) {
    throw new Error(`intermediate_size (${intermediateSize}) exceeds supported upper bound (262,144).`);
  }
  const vocabSize = positiveInt(cfg.vocab_size) ?? 128000;
  if (vocabSize > 2_000_000) {
    throw new Error(`vocab_size (${vocabSize}) exceeds supported upper bound (2,000,000).`);
  }
  const maxContext = Math.min(
    16_777_216,
    positiveInt(cfg.max_position_embeddings) ??
      positiveInt(cfg.n_positions) ??
      positiveInt(cfg.seq_length) ??
      32768
  );

  const hiddenAct = String(cfg.hidden_act ?? cfg.activation_function ?? 'silu').toLowerCase();
  const isClassicTwoMatrix =
    modelType.includes('gpt2') ||
    modelType.includes('gpt_neox') ||
    modelType.includes('gptj') ||
    modelType.includes('gpt_bigcode') ||
    modelType.includes('starcoder2') ||
    modelType.includes('phi') ||
    modelType.includes('opt') ||
    modelType.includes('falcon') ||
    modelType.includes('bloom');
  const mlpMatrices = isClassicTwoMatrix ? 2 : 3;

  // Multi-head Latent Attention (MLA — DeepSeek-V2/V3/R1)
  const kvLoraRank = positiveInt(cfg.kv_lora_rank);
  const qkRopeHeadDim = positiveInt(cfg.qk_rope_head_dim);
  const qkNopeHeadDim = positiveInt(cfg.qk_nope_head_dim);
  const vHeadDim = positiveInt(cfg.v_head_dim);
  const isMla = Boolean(kvLoraRank && qkRopeHeadDim);

  // Mixture-of-Experts (including Llama 4 interleaved MoE + Qwen2 shared_expert_intermediate_size!)
  const isLlama4 = modelType.includes('llama4');
  const numRoutedExperts =
    positiveInt(cfg.n_routed_experts) ??
    positiveInt(cfg.num_local_experts) ??
    positiveInt(cfg.num_experts) ??
    0;
  if (numRoutedExperts > 2048) {
    throw new Error(`num_experts (${numRoutedExperts}) exceeds supported upper bound (2,048).`);
  }
  const isMoe = numRoutedExperts > 1;
  const activeRoutedExperts = isMoe
    ? positiveInt(cfg.num_experts_per_tok) ??
      positiveInt(cfg.num_selected_experts) ??
      2
    : 0;

  // Llama 4 puts dense MLP size in `intermediate_size_mlp` and per-expert size in `intermediate_size`
  const denseIntermediateSize = isLlama4
    ? positiveInt(cfg.intermediate_size_mlp) ?? intermediateSize
    : intermediateSize;
  const moeIntermediateSize = isMoe
    ? positiveInt(cfg.moe_intermediate_size) ?? intermediateSize
    : intermediateSize;

  // Shared experts: Llama 4 has 1 implicit shared expert per MoE layer; Qwen2-MoE uses `shared_expert_intermediate_size`
  const sharedExpertIntermediateSize = positiveInt(cfg.shared_expert_intermediate_size);
  const numSharedExperts = isMoe
    ? positiveInt(cfg.n_shared_experts) ??
      (isLlama4 ? 1 : sharedExpertIntermediateSize ? 1 : 0)
    : 0;
  const effSharedIntermediate =
    sharedExpertIntermediateSize ?? moeIntermediateSize;

  const firstKDenseLayers = isMoe
    ? Math.min(numLayers, Math.max(0, Number(cfg.first_k_dense_replace ?? 0) || 0))
    : numLayers;
  const sparseStep = Math.max(
    1,
    positiveInt(cfg.decoder_sparse_step) ?? positiveInt(cfg.moe_layer_freq) ?? 1
  );
  const interleaveStep = isLlama4
    ? positiveInt(cfg.interleave_moe_layer_step) ?? 1
    : positiveInt(cfg.interleave_moe_layer_step);
  const mlpOnlyLayers = new Set<number>(
    Array.isArray(cfg.mlp_only_layers)
      ? cfg.mlp_only_layers.map((v) => Number(v)).filter(Number.isFinite)
      : []
  );

  const moeLayers = isMoe
    ? countMoeLayersClosedForm(
        numLayers,
        firstKDenseLayers,
        sparseStep,
        interleaveStep,
        mlpOnlyLayers
      )
    : 0;
  const denseLayers = numLayers - moeLayers;

  // Sliding-window attention (respect `use_sliding_window: false` and `max_window_layers`!)
  const useSlidingFlag = parseOptionalBool(cfg.use_sliding_window);
  const slidingWindowTokens =
    useSlidingFlag === false ? null : positiveInt(cfg.sliding_window);
  let slidingWindow: ModelSpec['slidingWindow'] = undefined;
  if (slidingWindowTokens && slidingWindowTokens < maxContext) {
    if (Array.isArray(cfg.layer_types) && cfg.layer_types.length === numLayers) {
      const localLayers = cfg.layer_types.filter((t) =>
        String(t).toLowerCase().includes('sliding')
      ).length;
      if (localLayers > 0) {
        slidingWindow = {
          windowTokens: slidingWindowTokens,
          localLayers,
          globalLayers: numLayers - localLayers,
        };
      }
    } else if (positiveInt(cfg.max_window_layers) !== null) {
      // Qwen2 convention: layers >= max_window_layers use sliding window, layers < max_window_layers are global
      const globalLayers = Math.min(numLayers, positiveInt(cfg.max_window_layers)!);
      const localLayers = numLayers - globalLayers;
      if (localLayers > 0) {
        slidingWindow = {
          windowTokens: slidingWindowTokens,
          localLayers,
          globalLayers,
        };
      }
    } else {
      const pattern = positiveInt(cfg.sliding_window_pattern);
      if (pattern && pattern > 1) {
        const globalLayers = Math.floor(numLayers / pattern);
        slidingWindow = {
          windowTokens: slidingWindowTokens,
          localLayers: numLayers - globalLayers,
          globalLayers,
        };
      } else if (modelType.includes('gemma2')) {
        const globalLayers = Math.floor(numLayers / 2);
        slidingWindow = {
          windowTokens: slidingWindowTokens,
          localLayers: numLayers - globalLayers,
          globalLayers,
        };
      } else {
        slidingWindow = {
          windowTokens: slidingWindowTokens,
          localLayers: numLayers,
          globalLayers: 0,
        };
      }
    }
  }

  // Exact parameter counts
  const tieParsed = parseOptionalBool(cfg.tie_word_embeddings);
  const tieEmbeddings = tieParsed ?? defaultTieWordEmbeddings(modelType);
  const embeddingParams = vocabSize * hiddenSize * (tieEmbeddings ? 1 : 2);

  let attnParamsPerLayer = 0;
  if (isMla && kvLoraRank && qkRopeHeadDim) {
    const qkNope = qkNopeHeadDim ?? headDim;
    const vDim = vHeadDim ?? headDim;
    const qLoraRank = positiveInt(cfg.q_lora_rank);
    const qProj = qLoraRank
      ? hiddenSize * qLoraRank + qLoraRank * numQueryHeads * (qkNope + qkRopeHeadDim)
      : hiddenSize * numQueryHeads * (qkNope + qkRopeHeadDim);
    const kvProj =
      hiddenSize * (kvLoraRank + qkRopeHeadDim) +
      kvLoraRank * numQueryHeads * (qkNope + vDim);
    const oProj = numQueryHeads * vDim * hiddenSize;
    attnParamsPerLayer = qProj + kvProj + oProj;
  } else {
    attnParamsPerLayer =
      hiddenSize * (numQueryHeads * headDim * 2 + 2 * numKvHeadsRaw * headDim);
  }
  const attentionTotalParams = numLayers * attnParamsPerLayer;

  const denseMlpParams =
    denseLayers * mlpMatrices * hiddenSize * denseIntermediateSize;
  const sharedExpertParams =
    moeLayers * numSharedExperts * mlpMatrices * hiddenSize * effSharedIntermediate;
  const routerParams = moeLayers * hiddenSize * numRoutedExperts;
  const perRoutedExpertParams = mlpMatrices * hiddenSize * moeIntermediateSize;
  const routedPoolParams = moeLayers * numRoutedExperts * perRoutedExpertParams;
  const activeRoutedParams =
    moeLayers * activeRoutedExperts * perRoutedExpertParams;
  const normParams = numLayers * 2 * hiddenSize + hiddenSize;

  const alwaysOnParams =
    embeddingParams +
    attentionTotalParams +
    denseMlpParams +
    sharedExpertParams +
    routerParams +
    normParams;
  const totalParams = alwaysOnParams + routedPoolParams;
  const activeParams = alwaysOnParams + activeRoutedParams;

  const totalParamsB = Number((totalParams / 1e9).toFixed(2));
  const activeParamsB = Number((activeParams / 1e9).toFixed(2));

  const cleanName =
    nameOverride?.trim() ||
    String(cfg._name_or_path ?? '')
      .split('/')
      .pop()
      ?.trim() ||
    `${modelType} ${totalParamsB}B`;

  // Collision-resistant deterministic slug
  const hash = Math.abs(
    numLayers * 131 + hiddenSize * 17 + numRoutedExperts * 7 + Math.round(totalParamsB * 10)
  );
  const slug = `custom-${cleanName
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/(^-|-$)/g, '')
    .slice(0, 28)}-${hash.toString(36)}`;

  if (root.text_config) {
    warnings.push('Unwrapped language backbone from multimodal text_config.');
  }
  if (isLlama4) {
    warnings.push(
      `Applied Llama 4 interleaved MoE schedule (${moeLayers} MoE / ${denseLayers} dense layers + 1 shared expert per MoE layer).`
    );
  }

  const attentionType: ModelSpec['attentionType'] = isMla
    ? 'mla'
    : numKvHeadsRaw < numQueryHeads
    ? 'gqa'
    : 'mha';

  const model: ModelSpec = {
    id: slug,
    name: `${cleanName} (${totalParamsB}B${isMoe ? ` / A${activeParamsB}B MoE` : ''})`,
    shortName: cleanName.slice(0, 22),
    family: `Imported (${modelType})`,
    totalParamsB,
    activeParamsB,
    isMoe,
    moe: isMoe
      ? {
          numRoutedExperts,
          activeRoutedExperts,
          alwaysOnParamsB: Number((alwaysOnParams / 1e9).toFixed(2)),
          routedPoolParamsB: Number((routedPoolParams / 1e9).toFixed(2)),
          moeIntermediateSize,
          firstKDenseLayers,
          moeLayerCount: moeLayers,
        }
      : undefined,
    moeDetail: isMoe
      ? `${numRoutedExperts} routed experts (${activeRoutedExperts} active${
          numSharedExperts > 0 ? ` + ${numSharedExperts} shared` : ''
        }) across ${moeLayers} MoE layers`
      : undefined,
    numLayers,
    hiddenSize,
    numQueryHeads,
    numKvHeads: isMla ? 1 : numKvHeadsRaw,
    headDim,
    intermediateSize: denseIntermediateSize,
    vocabSize,
    maxContext,
    attentionType,
    mla:
      isMla && kvLoraRank && qkRopeHeadDim
        ? {
            kvLoraRank,
            qkRopeHeadDim,
            qkNopeHeadDim: qkNopeHeadDim ?? headDim,
            vHeadDim: vHeadDim ?? headDim,
          }
        : undefined,
    slidingWindow,
    nativePrecision: detectPrecision(cfg),
    notes: `Imported from config.json (${modelType}, act=${hiddenAct}, ${
      tieEmbeddings ? 'tied' : 'untied'
    } embeddings). Estimated ${totalParamsB}B total / ${activeParamsB}B active params.`,
  };

  return {
    model,
    warnings,
    estimatedParamsBreakdown: {
      embeddingB: Number((embeddingParams / 1e9).toFixed(2)),
      attentionB: Number((attentionTotalParams / 1e9).toFixed(2)),
      mlpDenseB: Number(((denseMlpParams + sharedExpertParams) / 1e9).toFixed(2)),
      moeRoutedB: Number((routedPoolParams / 1e9).toFixed(2)),
    },
  };
}

export async function fetchAndParseHfConfig(
  repoOrUrl: string
): Promise<HfParseResult> {
  const normalized = normalizeHfConfigUrl(repoOrUrl);
  if (!normalized) {
    throw new Error(
      'Enter a Hugging Face repo ID (e.g. Qwen/Qwen2.5-72B-Instruct) or an https://huggingface.co/... URL.'
    );
  }

  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 10000);
  let resp: Response;
  try {
    resp = await fetch(normalized.url, {
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error('Request to Hugging Face timed out after 10 s. Paste config.json directly below.');
    }
    throw new Error(
      'Network or CORS error fetching Hugging Face config.json. Copy the raw JSON and paste it below.'
    );
  } finally {
    window.clearTimeout(timeout);
  }

  if (resp.status === 401 || resp.status === 403) {
    throw new Error(
      `${normalized.repoId} is gated on Hugging Face. Copy its config.json content and paste it into the raw JSON box below.`
    );
  }
  if (!resp.ok) {
    throw new Error(
      `Could not fetch ${normalized.url} (HTTP ${resp.status}). Verify the repo ID or paste config.json directly.`
    );
  }

  const MAX_BYTES = 2_000_000;
  const contentLen = Number(resp.headers.get('content-length') || 0);
  if (contentLen > MAX_BYTES) {
    throw new Error('Remote config.json exceeds 2 MB safety limit.');
  }
  let text = '';
  if (resp.body && typeof resp.body.getReader === 'function') {
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let totalBytes = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      totalBytes += value.byteLength;
      if (totalBytes > MAX_BYTES) {
        reader.cancel().catch(() => {});
        throw new Error('Remote config.json exceeds 2 MB safety limit.');
      }
      text += decoder.decode(value, { stream: true });
    }
    text += decoder.decode();
  } else {
    text = await resp.text();
    if (text.length > MAX_BYTES) {
      throw new Error('Remote config.json exceeds 2 MB safety limit.');
    }
  }
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    throw new Error('Remote response was not valid JSON. Verify the Hugging Face repo ID.');
  }
  const shortRepoName = normalized.repoId.split('/').pop() ?? normalized.repoId;
  return parseHfConfigJson(json, shortRepoName);
}
