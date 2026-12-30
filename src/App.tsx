import { Suspense, useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Camera,
  Download,
  ExternalLink,
  Moon,
  Plus,
  RotateCcw,
  Sun,
  X,
} from 'lucide-react';
import {
  HARDWARE_CATALOG,
  LEGAL_TP_VALUES,
  MODEL_CATALOG,
  PRECISION_CATALOG,
  PRECISION_ORDER,
  PrecisionId,
  formatBytes,
  formatGB,
  getDefaultGpu,
  getDefaultModel,
  normalizeTp,
} from './sim/catalog';
import {
  loadCustomGpus,
  loadCustomModels,
  saveCustomGpus,
  saveCustomModels,
} from './sim/customStore';
import { computeRoofline, efficiencyProfile, solveAutoFitConfig } from './sim/roofline';
import { LAB_META, LAB_ORDER, LabId, ReadingMode } from './content/guideContent';
import {
  DEFAULT_GLOBAL_STATE,
  GlobalLabState,
  buildEmbedUrl,
  buildShareUrl,
  buildSizingReportMarkdown,
} from './utils/urlState';
import { lazyWithRetry } from './utils/lazyWithRetry';
import {
  appReducer,
  createInitialAppState,
  getActiveLabUrlSlice,
} from './state/appStore';
import { LabExportProvider } from './state/LabExportContext';
import { useShortcuts } from './hooks/useShortcuts';
import { BrandMark } from './components/BrandMark';
import { ErrorBoundary } from './components/ErrorBoundary';
import { FieldGuideDrawer } from './components/FieldGuideDrawer';
import { CustomHardwareModelModal } from './components/CustomHardwareModelModal';
import { ShareEmbedModal } from './components/ShareEmbedModal';
import { Segmented, Status } from './components/ui';

// Code-split all five labs with retry-on-deploy recovery (M10).
const RooflineLab = lazyWithRetry(() => import('./labs/RooflineLab'));
const KvArenaLab = lazyWithRetry(() => import('./labs/KvArenaLab'));
const SchedulerLab = lazyWithRetry(() => import('./labs/SchedulerLab'));
const QuantizationLab = lazyWithRetry(() => import('./labs/QuantizationLab'));
const ClusterLab = lazyWithRetry(() => import('./labs/ClusterLab'));

const QS_DISMISSED_KEY = 'iffp_qs_dismissed_v1';

const QUICK_STEPS: Array<{ lab: LabId; label: string }> = [
  { lab: 'roofline', label: 'Why GPUs stall' },
  { lab: 'kv-arena', label: 'Why memory fragments' },
  { lab: 'scheduler', label: 'How servers batch users' },
  { lab: 'quantization', label: 'Why 4-bit loses sharpness' },
  { lab: 'cluster', label: 'Size a cluster & $/1M tok' },
];

function AppWorkbench() {
  const [store, dispatch] = useReducer(appReducer, undefined, () =>
    createInitialAppState(
      typeof window !== 'undefined' ? window.location.search : '',
      loadCustomGpus(),
      loadCustomModels()
    )
  );

  const [guideOpen, setGuideOpen] = useState(false);
  const [customizerOpen, setCustomizerOpen] = useState(false);
  const [customizerTab, setCustomizerTab] = useState<'model' | 'gpu'>('model');
  const [shareOpen, setShareOpen] = useState(false);
  const [showQuickStart, setShowQuickStart] = useState(() => {
    try {
      return window.localStorage.getItem(QS_DISMISSED_KEY) !== '1';
    } catch {
      return true;
    }
  });

  const anyModalOpen = guideOpen || customizerOpen || shareOpen;
  const { global: state, customGpus, customModels, labSlices, notices } = store;

  // Persist custom catalogs via effect (never inside state updaters — M3 StrictMode fix)
  useEffect(() => {
    saveCustomGpus(customGpus);
  }, [customGpus]);

  useEffect(() => {
    saveCustomModels(customModels);
  }, [customModels]);

  // Auto-dismiss oldest toast notice after 3.4s
  const activeNotice = notices[notices.length - 1] ?? null;
  useEffect(() => {
    if (!activeNotice) return;
    const t = window.setTimeout(() => {
      dispatch({ type: 'DISMISS_NOTICE', id: activeNotice.id });
    }, 3400);
    return () => window.clearTimeout(t);
  }, [activeNotice]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', state.theme);
  }, [state.theme]);

  const allGpus = useMemo(() => [...HARDWARE_CATALOG, ...customGpus], [customGpus]);
  const allModels = useMemo(() => [...MODEL_CATALOG, ...customModels], [customModels]);

  const gpu = useMemo(
    () => allGpus.find((g) => g.id === state.gpuId) ?? getDefaultGpu(allGpus),
    [allGpus, state.gpuId]
  );
  const model = useMemo(
    () => allModels.find((m) => m.id === state.modelId) ?? getDefaultModel(allModels),
    [allModels, state.modelId]
  );
  const effectiveTp = useMemo(() => normalizeTp(state.tp, gpu), [state.tp, gpu]);
  const normalizedState = useMemo(() => ({ ...state, tp: effectiveTp }), [state, effectiveTp]);

  const activeCustomGpu = useMemo(
    () => customGpus.find((g) => g.id === gpu.id) ?? null,
    [customGpus, gpu.id]
  );
  const activeCustomModel = useMemo(
    () => customModels.find((m) => m.id === model.id) ?? null,
    [customModels, model.id]
  );
  const activeLabSlice = useMemo(
    () => getActiveLabUrlSlice(state.lab, labSlices),
    [state.lab, labSlices]
  );

  // Full reproducible share & embed URLs (C1 fix: includes ?ls= lab slice and custom GPU/model payload!)
  const shareUrl = useMemo(
    () =>
      buildShareUrl(normalizedState, {
        labSlice: activeLabSlice,
        customGpu: activeCustomGpu,
        customModel: activeCustomModel,
      }),
    [normalizedState, activeLabSlice, activeCustomGpu, activeCustomModel]
  );
  const embedUrl = useMemo(
    () =>
      buildEmbedUrl(normalizedState, {
        labSlice: activeLabSlice,
        customGpu: activeCustomGpu,
        customModel: activeCustomModel,
      }),
    [normalizedState, activeLabSlice, activeCustomGpu, activeCustomModel]
  );

  // Compact live URL (keeps address bar clean while preserving active lab slice + global state; flushes before pushState — M5 fix!)
  const addressBarUrl = useMemo(
    () => buildShareUrl(normalizedState, { labSlice: activeLabSlice }),
    [normalizedState, activeLabSlice]
  );

  const prevLabRef = useRef<LabId>(state.lab);
  const prevUrlRef = useRef<string>(addressBarUrl);
  const isPopstateRef = useRef(false);

  useEffect(() => {
    if (state.embed) return;
    if (isPopstateRef.current) {
      isPopstateRef.current = false;
      prevLabRef.current = state.lab;
      prevUrlRef.current = addressBarUrl;
      return;
    }

    const labChanged = prevLabRef.current !== state.lab;
    if (labChanged) {
      // Flush latest URL onto the outgoing history entry before pushing the new lab
      if (window.location.href !== prevUrlRef.current) {
        window.history.replaceState(null, '', prevUrlRef.current);
      }
      window.history.pushState(null, '', addressBarUrl);
      prevLabRef.current = state.lab;
      prevUrlRef.current = addressBarUrl;
      return;
    }

    prevUrlRef.current = addressBarUrl;
    const id = window.setTimeout(() => {
      if (window.location.href !== addressBarUrl) {
        window.history.replaceState(null, '', addressBarUrl);
      }
    }, 260);
    return () => window.clearTimeout(id);
  }, [addressBarUrl, state.lab, state.embed]);

  useEffect(() => {
    if (state.embed) return;
    const onPop = () => {
      isPopstateRef.current = true;
      dispatch({ type: 'POPSTATE_NAVIGATE', search: window.location.search });
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [state.embed]);

  const showToast = useCallback((text: string) => {
    dispatch({ type: 'PUSH_NOTICE', text });
  }, []);

  const updateGlobal = useCallback((patch: Partial<GlobalLabState>) => {
    dispatch({ type: 'UPDATE_GLOBAL', patch });
  }, []);

  // Single modal-aware shortcut registry (M4 fix: works even right after clicking buttons/tabs!)
  useShortcuts(
    [
      {
        key: '?',
        handler: () => {
          if (!customizerOpen && !shareOpen) setGuideOpen((open) => !open);
        },
      },
      { key: '1', handler: () => !anyModalOpen && updateGlobal({ lab: 'roofline' }) },
      { key: '2', handler: () => !anyModalOpen && updateGlobal({ lab: 'kv-arena' }) },
      { key: '3', handler: () => !anyModalOpen && updateGlobal({ lab: 'scheduler' }) },
      { key: '4', handler: () => !anyModalOpen && updateGlobal({ lab: 'quantization' }) },
      { key: '5', handler: () => !anyModalOpen && updateGlobal({ lab: 'cluster' }) },
    ],
    !state.embed
  );

  const eff = efficiencyProfile(state.realisticMode);
  const globalRoofline = useMemo(
    () =>
      computeRoofline({
        gpu,
        model,
        tp: effectiveTp,
        weightPrecision: state.weightPrecision,
        kvPrecision: state.kvPrecision,
        batchSize: state.batchSize,
        promptTokens: state.promptTokens,
        outputTokens: state.outputTokens,
        computeEfficiency: eff.computeEfficiency,
        bandwidthEfficiency: eff.bandwidthEfficiency,
      }),
    [
      gpu,
      model,
      effectiveTp,
      state.weightPrecision,
      state.kvPrecision,
      state.batchSize,
      state.promptTokens,
      state.outputTokens,
      eff.computeEfficiency,
      eff.bandwidthEfficiency,
    ]
  );

  const handleAutoFit = useCallback(() => {
    const sol = solveAutoFitConfig({
      gpu,
      model,
      tp: effectiveTp,
      weightPrecision: state.weightPrecision,
      kvPrecision: state.kvPrecision,
      batchSize: state.batchSize,
      promptTokens: state.promptTokens,
      outputTokens: state.outputTokens,
      computeEfficiency: eff.computeEfficiency,
      bandwidthEfficiency: eff.bandwidthEfficiency,
    });
    if (sol.fitted && Object.keys(sol.patch).length > 0) {
      updateGlobal(sol.patch);
    }
    showToast(sol.summary);
  }, [
    gpu,
    model,
    effectiveTp,
    state.weightPrecision,
    state.kvPrecision,
    state.batchSize,
    state.promptTokens,
    state.outputTokens,
    eff.computeEfficiency,
    eff.bandwidthEfficiency,
    updateGlobal,
    showToast,
  ]);

  const isModifiedFromDefault =
    state.gpuId !== DEFAULT_GLOBAL_STATE.gpuId ||
    state.modelId !== DEFAULT_GLOBAL_STATE.modelId ||
    effectiveTp !== DEFAULT_GLOBAL_STATE.tp ||
    state.weightPrecision !== DEFAULT_GLOBAL_STATE.weightPrecision ||
    state.kvPrecision !== DEFAULT_GLOBAL_STATE.kvPrecision ||
    state.batchSize !== DEFAULT_GLOBAL_STATE.batchSize ||
    state.promptTokens !== DEFAULT_GLOBAL_STATE.promptTokens ||
    state.outputTokens !== DEFAULT_GLOBAL_STATE.outputTokens ||
    state.realisticMode !== DEFAULT_GLOBAL_STATE.realisticMode;

  const handleDismissQuickStart = () => {
    setShowQuickStart(false);
    try {
      window.localStorage.setItem(QS_DISMISSED_KEY, '1');
    } catch {
      // ignore storage errors
    }
  };

  const fallbackSnapshotMetrics = useMemo(
    () => [
      {
        label: 'VRAM / GPU',
        value: `${formatGB(globalRoofline.totalVramPerGpuGB)} / ${formatGB(gpu.usableVramGB)}`,
      },
      {
        label: 'Prefill TTFT',
        value: `${globalRoofline.ttftMs.toFixed(0)} ms`,
      },
      {
        label: 'Decode TPOT',
        value: `${globalRoofline.tpotMs.toFixed(1)} ms (${globalRoofline.perUserTokSec.toFixed(0)} t/s)`,
      },
      {
        label: 'KV / Token',
        value: formatBytes(globalRoofline.kvBytesPerTokenPerGpu),
      },
    ],
    [globalRoofline, gpu.usableVramGB]
  );

  const fallbackSubtitle = `${effectiveTp}× ${gpu.shortName} · ${model.name} · W:${PRECISION_CATALOG[state.weightPrecision].shortLabel} KV:${PRECISION_CATALOG[state.kvPrecision].shortLabel} · B=${state.batchSize} · ${state.promptTokens}+${state.outputTokens} tok`;

  const handleExportReport = () => {
    const md = buildSizingReportMarkdown(gpu, model, normalizedState, globalRoofline);
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `inference-sizing-${model.id}-${gpu.id}-tp${effectiveTp}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast('Downloaded the sizing brief as Markdown.');
  };

  const allowedTps = LEGAL_TP_VALUES.filter((v) => v <= gpu.maxTp);
  const labIdx = LAB_ORDER.indexOf(state.lab);
  const prevLabId = labIdx > 0 ? LAB_ORDER[labIdx - 1] : null;
  const nextLabId = LAB_ORDER[(labIdx + 1) % LAB_ORDER.length];

  const closeGuide = useCallback(() => setGuideOpen(false), []);
  const closeCustomizer = useCallback(() => setCustomizerOpen(false), []);
  const closeShare = useCallback(() => setShareOpen(false), []);

  const themeToggle = (
    <button
      type="button"
      className="btn quiet icon"
      aria-label={`Switch to ${state.theme === 'light' ? 'dark' : 'light'} theme`}
      onClick={() => updateGlobal({ theme: state.theme === 'light' ? 'dark' : 'light' })}
    >
      {state.theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
    </button>
  );

  const goToLab = (lab: LabId) => {
    updateGlobal({ lab });
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const vramShare = globalRoofline.totalVramPerGpuGB / Math.max(0.001, gpu.usableVramGB);

  return (
    <div className={`app-shell ${state.embed ? 'is-embed' : ''}`}>
      <div id="app-main-chrome" className="app-chrome-root">
        {state.embed ? (
          <header className="embed-bar on-mask">
            <div className="embed-bar-meta">
              <BrandMark size={22} />
              <strong>{LAB_META[state.lab].title}</strong>
              <span className="embed-bar-config">
                {model.shortName} on {effectiveTp}× {gpu.shortName},{' '}
                {PRECISION_CATALOG[state.weightPrecision].shortLabel} weights,{' '}
                {PRECISION_CATALOG[state.kvPrecision].shortLabel} KV
              </span>
            </div>
            <div className="embed-bar-actions">
              {themeToggle}
              <a className="btn sm" href={shareUrl} target="_blank" rel="noopener noreferrer">
                Open Full Lab
                <ExternalLink size={14} />
              </a>
            </div>
          </header>
        ) : (
          <>
            <a className="skip-link" href="#lab">
              Skip to the lab
            </a>
            <header className="app-header on-mask">
              <div className="wordmark">
                <BrandMark size={32} />
                <span className="wordmark-text">
                  Inference from
                  <br />
                  First Principles
                </span>
              </div>

              <nav className="lab-tabs" aria-label="Simulation Labs">
                {LAB_ORDER.map((id) => {
                  const meta = LAB_META[id];
                  return (
                    <button
                      key={id}
                      type="button"
                      className={`lab-tab ${state.lab === id ? 'active' : ''}`}
                      onClick={() => updateGlobal({ lab: id })}
                      aria-current={state.lab === id ? 'page' : undefined}
                      aria-keyshortcuts={meta.shortcut}
                      title={`${meta.title} (press ${meta.shortcut})`}
                    >
                      {meta.shortTitle}
                    </button>
                  );
                })}
              </nav>

              <div className="header-tools">
                <Segmented<ReadingMode>
                  label="Explanation depth"
                  value={state.readingMode}
                  options={[
                    { id: 'plain', label: 'Plain English' },
                    { id: 'math', label: 'Systems Math' },
                  ]}
                  onChange={(readingMode) => updateGlobal({ readingMode })}
                />
                <button
                  type="button"
                  className="btn quiet"
                  aria-haspopup="dialog"
                  title="Searchable glossary and keyboard shortcuts (press ?)"
                  onClick={() => setGuideOpen(true)}
                >
                  <BookOpen size={16} />
                  <span>Field Guide</span>
                </button>
                <button
                  type="button"
                  className="btn quiet"
                  aria-haspopup="dialog"
                  onClick={() => setShareOpen(true)}
                  title="Export an image card or chart, copy a share link, or embed this lab"
                >
                  <Camera size={16} />
                  <span>Snapshot</span>
                </button>
                <button
                  type="button"
                  className="btn quiet"
                  onClick={handleExportReport}
                  title="Download a Markdown hardware sizing brief"
                >
                  <Download size={16} />
                  <span>Brief</span>
                </button>
                {themeToggle}
              </div>
            </header>

            <section className="config-bar" aria-label="Global hardware and model configuration">
              <div className="config-sentence">
                <span className="config-part">
                  <span>Running</span>
                  <label className="sr-only" htmlFor="global-model">
                    Model
                  </label>
                  <select
                    id="global-model"
                    className="config-select"
                    value={model.id}
                    onChange={(e) => updateGlobal({ modelId: e.target.value })}
                  >
                    <optgroup label="Built-in Models">
                      {MODEL_CATALOG.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.shortName}
                        </option>
                      ))}
                    </optgroup>
                    {customModels.length > 0 && (
                      <optgroup label="Custom / Hugging Face Models">
                        {customModels.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.shortName} (custom)
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </select>
                </span>

                <span className="config-part">
                  <span>on</span>
                  <label className="sr-only" htmlFor="global-tp">
                    TP: number of GPUs splitting each layer
                  </label>
                  <select
                    id="global-tp"
                    className="config-select"
                    title="Tensor parallelism: how many GPUs split each layer"
                    value={effectiveTp}
                    onChange={(e) => updateGlobal({ tp: Number(e.target.value) })}
                  >
                    {allowedTps.map((v) => (
                      <option key={v} value={v}>
                        {v}×
                      </option>
                    ))}
                  </select>
                  <label className="sr-only" htmlFor="global-gpu">
                    GPU
                  </label>
                  <select
                    id="global-gpu"
                    className="config-select"
                    value={gpu.id}
                    onChange={(e) => updateGlobal({ gpuId: e.target.value })}
                  >
                    <optgroup label="Built-in Accelerators">
                      {HARDWARE_CATALOG.map((g) => (
                        <option key={g.id} value={g.id}>
                          {g.shortName} ({g.vramGB}G)
                        </option>
                      ))}
                    </optgroup>
                    {customGpus.length > 0 && (
                      <optgroup label="Custom Hardware">
                        {customGpus.map((g) => (
                          <option key={g.id} value={g.id}>
                            {g.shortName} ({g.vramGB}G, custom)
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </select>
                </span>

                <span className="config-part">
                  <span>with</span>
                  <label className="sr-only" htmlFor="global-wprec">
                    Weights precision
                  </label>
                  <select
                    id="global-wprec"
                    className="config-select"
                    title="Numeric precision used to store model weights in GPU memory"
                    value={state.weightPrecision}
                    onChange={(e) =>
                      updateGlobal({ weightPrecision: e.target.value as PrecisionId })
                    }
                  >
                    {PRECISION_ORDER.map((pid) => (
                      <option key={pid} value={pid}>
                        {PRECISION_CATALOG[pid].shortLabel}
                      </option>
                    ))}
                  </select>
                  <span>weights</span>
                </span>

                <span className="config-part">
                  <span>and</span>
                  <label className="sr-only" htmlFor="global-kvprec">
                    KV cache precision
                  </label>
                  <select
                    id="global-kvprec"
                    className="config-select"
                    title="Numeric precision of the key-value cache stored for every token"
                    value={state.kvPrecision}
                    onChange={(e) => updateGlobal({ kvPrecision: e.target.value as PrecisionId })}
                  >
                    {PRECISION_ORDER.map((pid) => (
                      <option key={pid} value={pid}>
                        {PRECISION_CATALOG[pid].shortLabel}
                      </option>
                    ))}
                  </select>
                  <span>KV cache</span>
                </span>

                <button
                  type="button"
                  className="btn sm"
                  aria-haspopup="dialog"
                  onClick={() => {
                    setCustomizerTab('model');
                    setCustomizerOpen(true);
                  }}
                  title="Import a Hugging Face config.json or define a custom GPU"
                >
                  <Plus size={14} />
                  HF / Custom
                </button>
              </div>

              <div className="memory-fit">
                <span className="memory-fit-kv">
                  <b>{formatBytes(globalRoofline.kvBytesPerTokenPerGpu)}</b> KV per token
                </span>
                <div className="memory-gauge">
                  <span className="memory-gauge-label">
                    <span>VRAM</span>
                    <span>
                      <b>{formatGB(globalRoofline.totalVramPerGpuGB)}</b> of{' '}
                      {formatGB(gpu.usableVramGB)}
                    </span>
                  </span>
                  <span className="memory-gauge-track">
                    <span
                      className={`memory-gauge-fill ${globalRoofline.fitsInVram ? '' : 'over'}`}
                      style={{ display: 'block', transform: `scaleX(${Math.min(1, vramShare)})` }}
                    />
                  </span>
                </div>
                {globalRoofline.fitsInVram ? (
                  <Status tone="nominal">Fits up to {globalRoofline.maxSafeBatchSize} users</Status>
                ) : (
                  <>
                    <Status tone="critical">Out of memory</Status>
                    <button
                      type="button"
                      className="btn primary sm"
                      onClick={handleAutoFit}
                      title="Pick the smallest TP, precision or batch change that makes this model fit"
                    >
                      Auto-Fit
                    </button>
                  </>
                )}
                {isModifiedFromDefault && (
                  <button
                    type="button"
                    className="btn quiet sm"
                    onClick={() => dispatch({ type: 'RESET_DEFAULTS' })}
                    title="Reset GPU, model, TP, precision and workload to the defaults"
                  >
                    <RotateCcw size={14} />
                    Reset
                  </button>
                )}
              </div>
            </section>

            {showQuickStart && state.readingMode === 'plain' && (
              <div className="quickstart" role="region" aria-label="Quick start tour">
                <strong>New to LLM inference? Take the labs in order:</strong>
                <ol className="quickstart-steps">
                  {QUICK_STEPS.map((step) => (
                    <li key={step.lab}>
                      <button
                        type="button"
                        className={`quickstart-step ${state.lab === step.lab ? 'active' : ''}`}
                        aria-current={state.lab === step.lab ? 'step' : undefined}
                        onClick={() => updateGlobal({ lab: step.lab })}
                      >
                        {step.label}
                      </button>
                    </li>
                  ))}
                </ol>
                <button
                  type="button"
                  className="btn quiet sm"
                  aria-label="Hide quick start bar"
                  onClick={handleDismissQuickStart}
                >
                  <X size={14} />
                  Hide
                </button>
              </div>
            )}
          </>
        )}

        <ErrorBoundary resetKey={state.lab}>
          <Suspense
            fallback={
              <div className="page-loading">Loading the lab…</div>
            }
          >
            {state.lab === 'roofline' && (
              <RooflineLab
                gpu={gpu}
                model={model}
                tp={effectiveTp}
                weightPrecision={state.weightPrecision}
                kvPrecision={state.kvPrecision}
                batchSize={state.batchSize}
                promptTokens={state.promptTokens}
                outputTokens={state.outputTokens}
                realisticMode={state.realisticMode}
                result={globalRoofline}
                slice={labSlices.roofline}
                onUpdateSlice={(patch) => dispatch({ type: 'UPDATE_ROOFLINE_SLICE', patch })}
                onUpdateGlobal={updateGlobal}
                onAutoFit={handleAutoFit}
                readingMode={state.readingMode}
                theme={state.theme}
              />
            )}
            {state.lab === 'kv-arena' && (
              <KvArenaLab
                gpu={gpu}
                model={model}
                tp={effectiveTp}
                kvPrecision={state.kvPrecision}
                slice={labSlices['kv-arena']}
                onUpdateSlice={(patch) => dispatch({ type: 'UPDATE_KV_SLICE', patch })}
                readingMode={state.readingMode}
                theme={state.theme}
                shortcutsPaused={anyModalOpen || state.embed}
              />
            )}
            {state.lab === 'scheduler' && (
              <SchedulerLab
                gpu={gpu}
                model={model}
                tp={effectiveTp}
                weightPrecision={state.weightPrecision}
                kvPrecision={state.kvPrecision}
                realisticMode={state.realisticMode}
                slice={labSlices.scheduler}
                onUpdateSlice={(patch) => dispatch({ type: 'UPDATE_SCHEDULER_SLICE', patch })}
                readingMode={state.readingMode}
                theme={state.theme}
                shortcutsPaused={anyModalOpen || state.embed}
              />
            )}
            {state.lab === 'quantization' && (
              <QuantizationLab
                gpu={gpu}
                model={model}
                tp={effectiveTp}
                weightPrecision={state.weightPrecision}
                kvPrecision={state.kvPrecision}
                batchSize={state.batchSize}
                promptTokens={state.promptTokens}
                outputTokens={state.outputTokens}
                slice={labSlices.quantization}
                onUpdateSlice={(patch) => dispatch({ type: 'UPDATE_QUANT_SLICE', patch })}
                onUpdateGlobal={updateGlobal}
                readingMode={state.readingMode}
                theme={state.theme}
              />
            )}
            {state.lab === 'cluster' && (
              <ClusterLab
                allGpus={allGpus}
                gpu={gpu}
                model={model}
                weightPrecision={state.weightPrecision}
                kvPrecision={state.kvPrecision}
                promptTokens={state.promptTokens}
                outputTokens={state.outputTokens}
                realisticMode={state.realisticMode}
                slice={labSlices.cluster}
                onUpdateSlice={(patch) => dispatch({ type: 'UPDATE_CLUSTER_SLICE', patch })}
                onUpdateGlobal={updateGlobal}
                readingMode={state.readingMode}
                theme={state.theme}
              />
            )}
          </Suspense>
        </ErrorBoundary>

        {!state.embed && (
          <footer className="lab-footer" aria-label="Lab progression">
            {prevLabId ? (
              <button type="button" className="btn" onClick={() => goToLab(prevLabId)}>
                <ArrowLeft size={16} />
                Back: {LAB_META[prevLabId].shortTitle}
              </button>
            ) : (
              <span className="lab-footer-keys">
                Press <kbd className="kbd">?</kbd> for the glossary and shortcuts
              </span>
            )}
            <div className="lab-footer-next">
              <span className="lab-footer-hint">{LAB_META[state.lab].nextHint}</span>
              <button type="button" className="btn primary" onClick={() => goToLab(nextLabId)}>
                Next: {LAB_META[nextLabId].shortTitle}
                <ArrowRight size={16} />
              </button>
            </div>
          </footer>
        )}
      </div>

      <FieldGuideDrawer
        open={guideOpen}
        onClose={closeGuide}
        onJumpLab={(lab) => updateGlobal({ lab })}
      />

      <CustomHardwareModelModal
        open={customizerOpen}
        initialTab={customizerTab}
        onClose={closeCustomizer}
        customModels={customModels}
        customGpus={customGpus}
        onSaveModel={(m) => dispatch({ type: 'SAVE_CUSTOM_MODEL', model: m, activate: true })}
        onDeleteModel={(id) => dispatch({ type: 'DELETE_CUSTOM_MODEL', id })}
        onSelectModel={(id) => updateGlobal({ modelId: id })}
        onSaveGpu={(g) => dispatch({ type: 'SAVE_CUSTOM_GPU', gpu: g, activate: true })}
        onDeleteGpu={(id) => dispatch({ type: 'DELETE_CUSTOM_GPU', id })}
        onSelectGpu={(id) => updateGlobal({ gpuId: id })}
        onToast={showToast}
      />

      <ShareEmbedModal
        open={shareOpen}
        onClose={closeShare}
        labTitle={LAB_META[state.lab].title}
        configSubtitle={fallbackSubtitle}
        metrics={fallbackSnapshotMetrics}
        shareUrl={shareUrl}
        embedUrl={embedUrl}
        theme={state.theme}
        onToast={showToast}
      />

      {activeNotice && (
        <div className="toast on-mask" role="status" aria-live="polite">
          {activeNotice.text}
        </div>
      )}
    </div>
  );
}

export function App() {
  return (
    <LabExportProvider>
      <AppWorkbench />
    </LabExportProvider>
  );
}

export default App;
