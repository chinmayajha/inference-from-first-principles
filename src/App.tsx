import React, { Suspense, useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Camera,
  Cpu,
  Download,
  ExternalLink,
  Gauge,
  Grid2x2,
  Moon,
  Plus,
  RotateCcw,
  Server,
  SlidersHorizontal,
  Sparkles,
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
import { ErrorBoundary } from './components/ErrorBoundary';
import { FieldGuideDrawer } from './components/FieldGuideDrawer';
import { CustomHardwareModelModal } from './components/CustomHardwareModelModal';
import { ShareEmbedModal } from './components/ShareEmbedModal';

// Code-split all five labs with retry-on-deploy recovery (M10).
const RooflineLab = lazyWithRetry(() => import('./labs/RooflineLab'));
const KvArenaLab = lazyWithRetry(() => import('./labs/KvArenaLab'));
const SchedulerLab = lazyWithRetry(() => import('./labs/SchedulerLab'));
const QuantizationLab = lazyWithRetry(() => import('./labs/QuantizationLab'));
const ClusterLab = lazyWithRetry(() => import('./labs/ClusterLab'));

const QS_DISMISSED_KEY = 'iffp_qs_dismissed_v1';

const LAB_ICONS: Record<LabId, React.ReactNode> = {
  roofline: <Activity size={14} strokeWidth={2} />,
  'kv-arena': <Grid2x2 size={14} strokeWidth={2} />,
  scheduler: <Gauge size={14} strokeWidth={2} />,
  quantization: <SlidersHorizontal size={14} strokeWidth={2} />,
  cluster: <Server size={14} strokeWidth={2} />,
};

const QUICK_STEPS: Array<{ lab: LabId; label: string }> = [
  { lab: 'roofline', label: '1. Why GPUs stall' },
  { lab: 'kv-arena', label: '2. Why memory fragments' },
  { lab: 'scheduler', label: '3. How servers batch users' },
  { lab: 'quantization', label: '4. Why 4-bit loses sharpness' },
  { lab: 'cluster', label: '5. Size a cluster & $/1M tok' },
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
    showToast('Downloaded Markdown hardware sizing brief.');
  };

  const allowedTps = LEGAL_TP_VALUES.filter((v) => v <= gpu.maxTp);
  const labIdx = LAB_ORDER.indexOf(state.lab);
  const prevLabId = labIdx > 0 ? LAB_ORDER[labIdx - 1] : null;
  const nextLabId = LAB_ORDER[(labIdx + 1) % LAB_ORDER.length];

  const closeGuide = useCallback(() => setGuideOpen(false), []);
  const closeCustomizer = useCallback(() => setCustomizerOpen(false), []);
  const closeShare = useCallback(() => setShareOpen(false), []);

  return (
    <div className={`app-shell ${state.embed ? 'is-embed' : ''}`}>
      <div id="app-main-chrome" className="app-chrome-root">
        {state.embed ? (
          <header className="embed-bar">
            <div className="embed-bar-meta">
              <div className="brand-mark" aria-hidden="true" style={{ width: 24, height: 24 }}>
                <Cpu size={14} strokeWidth={2.1} />
              </div>
              <strong style={{ fontSize: 13 }}>{LAB_META[state.lab].title}</strong>
              <span className="embed-config-pill">
                {effectiveTp}× {gpu.shortName} · {model.shortName} ·{' '}
                {PRECISION_CATALOG[state.weightPrecision].shortLabel}/
                {PRECISION_CATALOG[state.kvPrecision].shortLabel}
              </span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <button
                type="button"
                className="shell-btn icon-only"
                aria-label={`Switch to ${state.theme === 'light' ? 'dark' : 'light'} studio theme`}
                onClick={() =>
                  updateGlobal({ theme: state.theme === 'light' ? 'dark' : 'light' })
                }
              >
                {state.theme === 'light' ? <Moon size={13} /> : <Sun size={13} />}
              </button>
              <a
                className="shell-btn"
                href={shareUrl}
                target="_blank"
                rel="noopener noreferrer"
                style={{ textDecoration: 'none' }}
              >
                Open Full Lab
                <ExternalLink size={12} />
              </a>
            </div>
          </header>
        ) : (
          <>
            <header className="command-header">
              <div className="brand-group">
                <div className="brand-mark" aria-hidden="true">
                  <Cpu size={17} strokeWidth={2.1} />
                </div>
                <div>
                  <div className="brand-title">Inference from First Principles</div>
                  <div className="brand-sub">Interactive 3D WebGPU Simulator &amp; Lab</div>
                </div>
              </div>

              <nav className="lab-nav" aria-label="Simulation Labs">
                {LAB_ORDER.map((id) => {
                  const meta = LAB_META[id];
                  return (
                    <button
                      key={id}
                      type="button"
                      className={`lab-tab ${state.lab === id ? 'active' : ''}`}
                      onClick={() => updateGlobal({ lab: id })}
                      aria-current={state.lab === id ? 'page' : undefined}
                    >
                      {LAB_ICONS[id]}
                      <span>{meta.shortTitle}</span>
                      <span className="tab-key">{meta.shortcut}</span>
                    </button>
                  );
                })}
              </nav>

              <div className="header-actions">
                <div className="shell-pill-group" role="group" aria-label="Explanation depth">
                  {(['plain', 'math'] as ReadingMode[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      className={`shell-pill ${state.readingMode === m ? 'active' : ''}`}
                      aria-pressed={state.readingMode === m}
                      onClick={() => updateGlobal({ readingMode: m })}
                    >
                      {m === 'plain' ? 'Plain English' : 'Systems Math'}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  className="shell-btn"
                  aria-haspopup="dialog"
                  title="Searchable glossary & keyboard shortcuts (shortcut: ?)"
                  onClick={() => setGuideOpen(true)}
                >
                  <BookOpen size={14} />
                  Field Guide
                </button>

                <button
                  type="button"
                  className="shell-btn"
                  aria-haspopup="dialog"
                  onClick={() => setShareOpen(true)}
                  aria-label="Snapshot, share, and embed widget"
                  title="Export 2x PNG snapshot cards, vector SVG charts, share link, or embed iframe"
                >
                  <Camera size={14} />
                  Snapshot
                </button>

                <button
                  type="button"
                  className="shell-btn"
                  onClick={handleExportReport}
                  aria-label="Export Markdown hardware sizing brief"
                  title="Download Markdown hardware sizing report"
                >
                  <Download size={14} />
                  Brief
                </button>

                <button
                  type="button"
                  className="shell-btn icon-only"
                  aria-label={`Switch to ${state.theme === 'light' ? 'dark' : 'light'} studio theme`}
                  onClick={() =>
                    updateGlobal({ theme: state.theme === 'light' ? 'dark' : 'light' })
                  }
                >
                  {state.theme === 'light' ? <Moon size={14} /> : <Sun size={14} />}
                </button>
              </div>
            </header>

            <section className="context-bar" aria-label="Global hardware and model configuration">
              <div className="context-selectors">
                <div className="context-field">
                  <label htmlFor="global-gpu">GPU</label>
                  <select
                    id="global-gpu"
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
                            ★ {g.shortName} ({g.vramGB}G)
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </select>
                </div>

                <div className="context-field">
                  <label htmlFor="global-tp">
                    <abbr title="Tensor Parallelism: number of GPUs splitting each layer in parallel">
                      TP
                    </abbr>
                  </label>
                  <select
                    id="global-tp"
                    value={effectiveTp}
                    onChange={(e) => updateGlobal({ tp: Number(e.target.value) })}
                  >
                    {allowedTps.map((v) => (
                      <option key={v} value={v}>
                        {v}×
                      </option>
                    ))}
                  </select>
                </div>

                <div className="context-field">
                  <label htmlFor="global-model">Model</label>
                  <select
                    id="global-model"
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
                            ★ {m.shortName}
                          </option>
                        ))}
                      </optgroup>
                    )}
                  </select>
                </div>

                <button
                  type="button"
                  className="context-custom-btn"
                  aria-haspopup="dialog"
                  onClick={() => {
                    setCustomizerTab('model');
                    setCustomizerOpen(true);
                  }}
                  title="Import any Hugging Face config.json or define a custom GPU profile"
                >
                  <Plus size={12} />
                  HF / Custom
                </button>

                <div className="context-field">
                  <label htmlFor="global-wprec">
                    <abbr title="Numeric precision used to store model weights in GPU memory">
                      Weights
                    </abbr>
                  </label>
                  <select
                    id="global-wprec"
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
                </div>

                <div className="context-field">
                  <label htmlFor="global-kvprec">
                    <abbr title="Numeric precision of the Key-Value conversation scratchpad stored per token">
                      KV
                    </abbr>
                  </label>
                  <select
                    id="global-kvprec"
                    value={state.kvPrecision}
                    onChange={(e) =>
                      updateGlobal({ kvPrecision: e.target.value as PrecisionId })
                    }
                  >
                    {PRECISION_ORDER.map((pid) => (
                      <option key={pid} value={pid}>
                        {PRECISION_CATALOG[pid].shortLabel}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="context-live-badges">
                <span className="context-stat">
                  <span className="stat-label">KV/tok</span>
                  <span className="stat-val">
                    {formatBytes(globalRoofline.kvBytesPerTokenPerGpu)}
                  </span>
                </span>
                <span className="context-stat">
                  <span className="stat-label">VRAM/GPU</span>
                  <span className="stat-val">
                    {formatGB(globalRoofline.totalVramPerGpuGB)} / {formatGB(gpu.usableVramGB)}
                  </span>
                </span>
                {globalRoofline.fitsInVram ? (
                  <span className="status-chip nominal">
                    ✓ Fits (B≤{globalRoofline.maxSafeBatchSize})
                  </span>
                ) : (
                  <span className="oom-action-group">
                    <span className="status-chip critical">✕ OOM</span>
                    <button
                      type="button"
                      className="autofit-btn"
                      onClick={handleAutoFit}
                      title="Automatically pick the smallest TP, precision, or batch change so this model fits in VRAM"
                    >
                      <Sparkles size={11} />
                      Auto-Fit
                    </button>
                  </span>
                )}
                {isModifiedFromDefault && (
                  <button
                    type="button"
                    className="reset-context-btn"
                    onClick={() => dispatch({ type: 'RESET_DEFAULTS' })}
                    title="Reset GPU, model, TP, precision, and workload to default baseline"
                  >
                    <RotateCcw size={11} />
                    Reset
                  </button>
                )}
              </div>
            </section>

            {showQuickStart && state.readingMode === 'plain' && (
              <div className="quickstart-bar" role="region" aria-label="Quick start tour">
                <div className="quickstart-steps">
                  <strong>New to LLM inference?</strong>
                  <span>Follow the 5-step path:</span>
                  {QUICK_STEPS.map((step) => (
                    <button
                      key={step.lab}
                      type="button"
                      className={`qs-step-btn ${state.lab === step.lab ? 'active' : ''}`}
                      aria-current={state.lab === step.lab ? 'step' : undefined}
                      onClick={() => updateGlobal({ lab: step.lab })}
                    >
                      {step.label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="qs-step-btn"
                  aria-label="Dismiss quick start bar"
                  onClick={handleDismissQuickStart}
                  style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
                >
                  <X size={12} />
                  Hide
                </button>
              </div>
            )}
          </>
        )}

        <ErrorBoundary resetKey={state.lab}>
          <Suspense
            fallback={
              <div style={{ padding: 32, textAlign: 'center', color: 'var(--fg-muted)' }}>
                Loading simulator lab…
              </div>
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
          <footer className="lab-footer-nav" aria-label="Lab progression">
            <div className="lab-footer-left">
              {prevLabId ? (
                <button
                  type="button"
                  className="btn sm"
                  onClick={() => {
                    updateGlobal({ lab: prevLabId });
                    window.scrollTo({ top: 0, behavior: 'smooth' });
                  }}
                >
                  <ArrowLeft size={13} />
                  Back: {LAB_META[prevLabId].shortTitle}
                </button>
              ) : (
                <span className="mono" style={{ fontSize: 11.5, color: 'var(--fg-muted)' }}>
                  Press <kbd className="kbd-key">?</kbd> anytime for glossary &amp; shortcuts
                </span>
              )}
            </div>
            <div className="lab-footer-next">
              <span className="lab-footer-hint">{LAB_META[state.lab].nextHint}</span>
              <button
                type="button"
                className="btn primary sm"
                onClick={() => {
                  updateGlobal({ lab: nextLabId });
                  window.scrollTo({ top: 0, behavior: 'smooth' });
                }}
              >
                Next: {LAB_META[nextLabId].shortTitle}
                <ArrowRight size={13} />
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
        <div className="toast" role="status" aria-live="polite">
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
