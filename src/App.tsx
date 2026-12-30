import React, { Suspense, lazy, useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BookOpen,
  Camera,
  Cpu,
  Download,
  ExternalLink,
  Gauge,
  Grid2x2,
  Moon,
  Plus,
  Server,
  SlidersHorizontal,
  Sun,
  X,
} from 'lucide-react';
import {
  GpuSpec,
  HARDWARE_CATALOG,
  LEGAL_TP_VALUES,
  MODEL_CATALOG,
  ModelSpec,
  PRECISION_CATALOG,
  PRECISION_ORDER,
  PrecisionId,
  formatBytes,
  formatGB,
  normalizeTp,
} from './sim/catalog';
import {
  EXTRA_GPU_TEMPLATES,
  loadCustomGpus,
  loadCustomModels,
  saveCustomGpus,
  saveCustomModels,
} from './sim/customStore';
import { computeRoofline } from './sim/roofline';
import { LAB_META, LabId, ReadingMode } from './content/guideContent';
import {
  GlobalLabState,
  buildEmbedUrl,
  buildShareUrl,
  buildSizingReportMarkdown,
  clampContextToModel,
  readStateFromUrl,
  snapPowerOfTwo,
} from './utils/urlState';
import { ErrorBoundary } from './components/ErrorBoundary';
import { FieldGuideDrawer } from './components/FieldGuideDrawer';
import { CustomHardwareModelModal } from './components/CustomHardwareModelModal';
import { ShareEmbedModal } from './components/ShareEmbedModal';

// Code-split all five 3D labs for faster initial load on real devices.
const RooflineLab = lazy(() => import('./labs/RooflineLab'));
const KvArenaLab = lazy(() => import('./labs/KvArenaLab'));
const SchedulerLab = lazy(() => import('./labs/SchedulerLab'));
const QuantizationLab = lazy(() => import('./labs/QuantizationLab'));
const ClusterLab = lazy(() => import('./labs/ClusterLab'));

const LAB_ICONS: Record<LabId, React.ReactNode> = {
  roofline: <Activity size={14} strokeWidth={2} />,
  'kv-arena': <Grid2x2 size={14} strokeWidth={2} />,
  scheduler: <Gauge size={14} strokeWidth={2} />,
  quantization: <SlidersHorizontal size={14} strokeWidth={2} />,
  cluster: <Server size={14} strokeWidth={2} />,
};

const LAB_ORDER: LabId[] = ['roofline', 'kv-arena', 'scheduler', 'quantization', 'cluster'];

function isInteractiveTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON', 'A'].includes(tag)) return true;
  return Boolean(target.closest('button, a, input, select, textarea, [role="button"]'));
}

export function App() {
  const [initialBoot] = useState(() => {
    const savedGpus = loadCustomGpus();
    const savedModels = loadCustomModels();
    // Auto-hydrate curated templates (MI300X / L40S / H100 PCIe) if linked directly via ?gpu=...
    const urlGpuId =
      typeof window !== 'undefined'
        ? new URLSearchParams(window.location.search).get('gpu')
        : null;
    const linkedTemplate =
      urlGpuId && !savedGpus.some((g) => g.id === urlGpuId)
        ? EXTRA_GPU_TEMPLATES.find((t) => t.id === urlGpuId)
        : undefined;
    const bootCustomGpus = linkedTemplate ? [...savedGpus, linkedTemplate] : savedGpus;
    const bootState = readStateFromUrl(
      [...HARDWARE_CATALOG, ...bootCustomGpus],
      [...MODEL_CATALOG, ...savedModels]
    );
    return { bootCustomGpus, savedModels, bootState };
  });

  const [customGpus, setCustomGpus] = useState<GpuSpec[]>(initialBoot.bootCustomGpus);
  const [customModels, setCustomModels] = useState<ModelSpec[]>(initialBoot.savedModels);

  const allGpus = useMemo(() => [...HARDWARE_CATALOG, ...customGpus], [customGpus]);
  const allModels = useMemo(() => [...MODEL_CATALOG, ...customModels], [customModels]);

  const [state, setState] = useState<GlobalLabState>(initialBoot.bootState);
  const [guideOpen, setGuideOpen] = useState(false);
  const [customizerOpen, setCustomizerOpen] = useState(false);
  const [customizerTab, setCustomizerTab] = useState<'model' | 'gpu'>('model');
  const [shareOpen, setShareOpen] = useState(false);
  const [showQuickStart, setShowQuickStart] = useState(true);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const anyModalOpen = guideOpen || customizerOpen || shareOpen;

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
  }, []);

  useEffect(() => {
    if (!toastMsg) return;
    const t = window.setTimeout(() => setToastMsg(null), 3000);
    return () => window.clearTimeout(t);
  }, [toastMsg]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', state.theme);
  }, [state.theme]);

  const resolveGpu = useCallback(
    (id: string) => allGpus.find((g) => g.id === id) ?? HARDWARE_CATALOG[0],
    [allGpus]
  );
  const resolveModel = useCallback(
    (id: string) => allModels.find((m) => m.id === id) ?? MODEL_CATALOG[0],
    [allModels]
  );

  const gpu = useMemo(() => resolveGpu(state.gpuId), [resolveGpu, state.gpuId]);
  const model = useMemo(() => resolveModel(state.modelId), [resolveModel, state.modelId]);
  const effectiveTp = useMemo(() => normalizeTp(state.tp, gpu), [state.tp, gpu]);

  const updateGlobal = useCallback(
    (patch: Partial<GlobalLabState>) => {
      let clampedNotice: string | null = null;
      setState((prev) => {
        const nextGpu = resolveGpu(patch.gpuId ?? prev.gpuId);
        const nextModel = resolveModel(patch.modelId ?? prev.modelId);
        const nextTp = normalizeTp(patch.tp ?? prev.tp, nextGpu);
        const nextBatch = snapPowerOfTwo(patch.batchSize ?? prev.batchSize, 0, 9);
        const ctx = clampContextToModel(
          nextModel,
          patch.promptTokens ?? prev.promptTokens,
          patch.outputTokens ?? prev.outputTokens
        );
        if (ctx.clamped) {
          clampedNotice = `Clamped context to ${nextModel.shortName}'s ${nextModel.maxContext.toLocaleString()}-token native limit.`;
        }
        return {
          ...prev,
          ...patch,
          gpuId: nextGpu.id,
          modelId: nextModel.id,
          tp: nextTp,
          batchSize: nextBatch,
          promptTokens: ctx.promptTokens,
          outputTokens: ctx.outputTokens,
        };
      });
      if (clampedNotice) showToast(clampedNotice);
    },
    [resolveGpu, resolveModel, showToast]
  );

  const handleSaveCustomModel = useCallback(
    (m: ModelSpec, activate = false) => {
      setCustomModels((prev) => {
        const next = [...prev.filter((x) => x.id !== m.id), m];
        saveCustomModels(next);
        return next;
      });
      if (activate) {
        setState((prev) => {
          const ctx = clampContextToModel(m, prev.promptTokens, prev.outputTokens);
          return {
            ...prev,
            modelId: m.id,
            promptTokens: ctx.promptTokens,
            outputTokens: ctx.outputTokens,
          };
        });
      }
    },
    []
  );

  const handleDeleteCustomModel = useCallback(
    (id: string) => {
      setCustomModels((prev) => {
        const next = prev.filter((x) => x.id !== id);
        saveCustomModels(next);
        return next;
      });
      setState((prev) =>
        prev.modelId === id ? { ...prev, modelId: MODEL_CATALOG[1].id } : prev
      );
      showToast('Removed custom model.');
    },
    [showToast]
  );

  const handleSaveCustomGpu = useCallback((g: GpuSpec, activate = false) => {
    setCustomGpus((prev) => {
      const next = [...prev.filter((x) => x.id !== g.id), g];
      saveCustomGpus(next);
      return next;
    });
    if (activate) {
      setState((prev) => ({
        ...prev,
        gpuId: g.id,
        tp: normalizeTp(prev.tp, g),
      }));
    }
  }, []);

  const handleDeleteCustomGpu = useCallback(
    (id: string) => {
      setCustomGpus((prev) => {
        const next = prev.filter((x) => x.id !== id);
        saveCustomGpus(next);
        return next;
      });
      setState((prev) =>
        prev.gpuId === id ? { ...prev, gpuId: HARDWARE_CATALOG[0].id } : prev
      );
      showToast('Removed custom hardware profile.');
    },
    [showToast]
  );

  // Global keyboard shortcuts 1-5 (paused in embed mode or when any modal is open)
  useEffect(() => {
    if (anyModalOpen || state.embed) return;
    const onKey = (ev: KeyboardEvent) => {
      if (ev.metaKey || ev.ctrlKey || ev.altKey || isInteractiveTarget(ev.target)) {
        return;
      }
      if (ev.key === '1') updateGlobal({ lab: 'roofline' });
      else if (ev.key === '2') updateGlobal({ lab: 'kv-arena' });
      else if (ev.key === '3') updateGlobal({ lab: 'scheduler' });
      else if (ev.key === '4') updateGlobal({ lab: 'quantization' });
      else if (ev.key === '5') updateGlobal({ lab: 'cluster' });
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [updateGlobal, anyModalOpen, state.embed]);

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
        computeEfficiency: state.realisticMode ? 0.7 : 1.0,
        bandwidthEfficiency: state.realisticMode ? 0.8 : 1.0,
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
      state.realisticMode,
    ]
  );

  const normalizedState = useMemo(
    () => ({ ...state, tp: effectiveTp }),
    [state, effectiveTp]
  );
  const shareUrl = useMemo(() => buildShareUrl(normalizedState), [normalizedState]);
  const embedUrl = useMemo(() => buildEmbedUrl(normalizedState), [normalizedState]);

  const snapshotMetrics = useMemo(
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

  const configSubtitle = `${effectiveTp}× ${gpu.shortName} · ${model.name} · W:${PRECISION_CATALOG[state.weightPrecision].shortLabel} KV:${PRECISION_CATALOG[state.kvPrecision].shortLabel} · B=${state.batchSize} · ${state.promptTokens}+${state.outputTokens} tok`;

  const handleOpenShareModal = () => {
    window.history.replaceState(null, '', shareUrl);
    setShareOpen(true);
  };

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

  return (
    <div className={`app-shell ${state.embed ? 'is-embed' : ''}`}>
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
                onClick={() => setGuideOpen(true)}
              >
                <BookOpen size={14} />
                Field Guide
              </button>

              <button
                type="button"
                className="shell-btn"
                aria-haspopup="dialog"
                onClick={handleOpenShareModal}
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

          {/* Global Shared Hardware & Model Context Ribbon */}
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
                <span className="stat-val">{formatBytes(globalRoofline.kvBytesPerTokenPerGpu)}</span>
              </span>
              <span className="context-stat">
                <span className="stat-label">VRAM/GPU</span>
                <span className="stat-val">
                  {formatGB(globalRoofline.totalVramPerGpuGB)} / {formatGB(gpu.usableVramGB)}
                </span>
              </span>
              <span className={`status-chip ${globalRoofline.fitsInVram ? 'nominal' : 'critical'}`}>
                {globalRoofline.fitsInVram
                  ? `✓ Fits (B≤${globalRoofline.maxSafeBatchSize})`
                  : '✕ OOM - raise TP or quantize'}
              </span>
            </div>
          </section>

          {/* Dismissible 1-row newcomer tour strip */}
          {showQuickStart && state.readingMode === 'plain' && (
            <div className="quickstart-bar" role="region" aria-label="Quick start tour">
              <div className="quickstart-steps">
                <strong>New to LLM inference?</strong>
                <span>Follow the 5-step path:</span>
                <button
                  type="button"
                  className="qs-step-btn"
                  onClick={() => updateGlobal({ lab: 'roofline' })}
                >
                  1. Why GPUs stall
                </button>
                <button
                  type="button"
                  className="qs-step-btn"
                  onClick={() => updateGlobal({ lab: 'kv-arena' })}
                >
                  2. Why memory fragments
                </button>
                <button
                  type="button"
                  className="qs-step-btn"
                  onClick={() => updateGlobal({ lab: 'scheduler' })}
                >
                  3. How servers batch users
                </button>
                <button
                  type="button"
                  className="qs-step-btn"
                  onClick={() => updateGlobal({ lab: 'quantization' })}
                >
                  4. Why 4-bit loses sharpness
                </button>
                <button
                  type="button"
                  className="qs-step-btn"
                  onClick={() => updateGlobal({ lab: 'cluster' })}
                >
                  5. Size a cluster &amp; $/1M tok
                </button>
              </div>
              <button
                type="button"
                className="qs-step-btn"
                aria-label="Dismiss quick start bar"
                onClick={() => setShowQuickStart(false)}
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
              Loading 3D WebGPU simulator lab…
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
              onUpdateGlobal={updateGlobal}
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
              tp={effectiveTp}
              weightPrecision={state.weightPrecision}
              kvPrecision={state.kvPrecision}
              promptTokens={state.promptTokens}
              outputTokens={state.outputTokens}
              realisticMode={state.realisticMode}
              onUpdateGlobal={updateGlobal}
              readingMode={state.readingMode}
              theme={state.theme}
            />
          )}
        </Suspense>
      </ErrorBoundary>

      <FieldGuideDrawer
        open={guideOpen}
        onClose={() => setGuideOpen(false)}
        onJumpLab={(lab) => updateGlobal({ lab })}
      />

      <CustomHardwareModelModal
        open={customizerOpen}
        initialTab={customizerTab}
        onClose={() => setCustomizerOpen(false)}
        customModels={customModels}
        customGpus={customGpus}
        onSaveModel={(m) => handleSaveCustomModel(m, true)}
        onDeleteModel={handleDeleteCustomModel}
        onSelectModel={(id) => updateGlobal({ modelId: id })}
        onSaveGpu={(g) => handleSaveCustomGpu(g, true)}
        onDeleteGpu={handleDeleteCustomGpu}
        onSelectGpu={(id) => updateGlobal({ gpuId: id })}
        onToast={showToast}
      />

      <ShareEmbedModal
        open={shareOpen}
        onClose={() => setShareOpen(false)}
        labTitle={LAB_META[state.lab].title}
        configSubtitle={configSubtitle}
        metrics={snapshotMetrics}
        shareUrl={shareUrl}
        embedUrl={embedUrl}
        theme={state.theme}
        onToast={showToast}
      />

      {toastMsg && (
        <div className="toast" role="status" aria-live="polite">
          {toastMsg}
        </div>
      )}
    </div>
  );
}

export default App;
