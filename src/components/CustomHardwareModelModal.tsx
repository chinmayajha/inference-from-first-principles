import React, { useEffect, useRef, useState } from 'react';
import { Check, Cpu, DownloadCloud, Plus, Trash2, X } from 'lucide-react';
import { GpuSpec, ModelSpec, formatBytes } from '../sim/catalog';
import {
  EXTRA_GPU_TEMPLATES,
  SAMPLE_HF_CONFIGS,
} from '../sim/customStore';
import {
  HfParseResult,
  fetchAndParseHfConfig,
  parseHfConfigJson,
} from '../sim/hfParser';
import { computeKvBytesPerToken } from '../sim/roofline';

interface CustomHardwareModelModalProps {
  open: boolean;
  initialTab?: 'model' | 'gpu';
  onClose: () => void;
  customModels: ModelSpec[];
  customGpus: GpuSpec[];
  onSaveModel: (model: ModelSpec) => void;
  onDeleteModel: (id: string) => void;
  onSelectModel: (id: string) => void;
  onSaveGpu: (gpu: GpuSpec) => void;
  onDeleteGpu: (id: string) => void;
  onSelectGpu: (id: string) => void;
  onToast: (msg: string) => void;
}

export const CustomHardwareModelModal: React.FC<CustomHardwareModelModalProps> = ({
  open,
  initialTab = 'model',
  onClose,
  customModels,
  customGpus,
  onSaveModel,
  onDeleteModel,
  onSelectModel,
  onSaveGpu,
  onDeleteGpu,
  onSelectGpu,
  onToast,
}) => {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  const [tab, setTab] = useState<'model' | 'gpu'>(initialTab);

  // HF Importer state
  const [repoInput, setRepoInput] = useState<string>('Qwen/Qwen2.5-72B-Instruct');
  const [rawJson, setRawJson] = useState<string>('');
  const [nameOverride, setNameOverride] = useState<string>('');
  const [fetching, setFetching] = useState<boolean>(false);
  const [parseError, setParseError] = useState<string | null>(null);
  const [parsedPreview, setParsedPreview] = useState<HfParseResult | null>(null);

  // Custom GPU form state
  const [gpuName, setGpuName] = useState<string>('Custom Accelerator 128G');
  const [gpuVendor, setGpuVendor] = useState<GpuSpec['vendor']>('Custom');
  const [gpuMemType, setGpuMemType] = useState<string>('HBM3e');
  const [gpuVram, setGpuVram] = useState<number>(128);
  const [gpuBw, setGpuBw] = useState<number>(4200);
  const [gpuBf16, setGpuBf16] = useState<number>(1100);
  const [gpuFp8, setGpuFp8] = useState<number>(2200);
  const [gpuFp4, setGpuFp4] = useState<number>(0);
  const [gpuInterconnect, setGpuInterconnect] = useState<number>(450);
  const [gpuMaxTp, setGpuMaxTp] = useState<number>(8);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab, open]);

  useEffect(() => {
    if (!open) return;
    prevFocusRef.current = document.activeElement as HTMLElement | null;
    closeBtnRef.current?.focus();

    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        ev.preventDefault();
        onClose();
        return;
      }
      if (ev.key === 'Tab' && panelRef.current) {
        const focusables = panelRef.current.querySelectorAll<HTMLElement>(
          'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (ev.shiftKey && document.activeElement === first) {
          ev.preventDefault();
          last.focus();
        } else if (!ev.shiftKey && document.activeElement === last) {
          ev.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      prevFocusRef.current?.focus();
    };
  }, [open, onClose]);

  if (!open) return null;

  const handleFetchHf = async () => {
    setFetching(true);
    setParseError(null);
    setParsedPreview(null);
    try {
      const res = await fetchAndParseHfConfig(repoInput);
      setParsedPreview(res);
      setNameOverride(res.model.shortName);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Failed to fetch Hugging Face config.');
    } finally {
      setFetching(false);
    }
  };

  const handleParseRaw = () => {
    setParseError(null);
    setParsedPreview(null);
    try {
      const obj = JSON.parse(rawJson);
      const res = parseHfConfigJson(obj, nameOverride || undefined);
      setParsedPreview(res);
    } catch (err) {
      setParseError(
        err instanceof Error ? err.message : 'Invalid JSON. Paste a Hugging Face config.json object.'
      );
    }
  };

  const handleLoadSample = (sample: (typeof SAMPLE_HF_CONFIGS)[number]) => {
    setParseError(null);
    setRepoInput(sample.repoId);
    setNameOverride(sample.label.split(' (')[0]);
    setRawJson(JSON.stringify(sample.json, null, 2));
    try {
      const res = parseHfConfigJson(sample.json, sample.label.split(' (')[0]);
      setParsedPreview(res);
    } catch (err) {
      setParseError(err instanceof Error ? err.message : 'Parse error.');
    }
  };

  const handleCommitModel = () => {
    if (!parsedPreview) return;
    const trimmedOverride = nameOverride.trim();
    const base = parsedPreview.model;
    const suffix = base.isMoe
      ? ` (${base.totalParamsB}B / A${base.activeParamsB}B MoE)`
      : ` (${base.totalParamsB}B)`;
    const modelToSave: ModelSpec = trimmedOverride
      ? {
          ...base,
          name: `${trimmedOverride}${suffix}`,
          shortName: trimmedOverride.slice(0, 22),
        }
      : base;
    onSaveModel(modelToSave);
    onToast(`Added and activated ${modelToSave.name} across all 5 labs.`);
    onClose();
  };

  const handleSaveCustomGpu = (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = gpuName.trim() || 'Custom GPU';
    const vram = Math.max(4, Math.min(2048, Number(gpuVram) || 64));
    const usable = Number((vram * 0.96).toFixed(1));
    const id = `custom-gpu-${cleanName
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .slice(0, 22)}-${Date.now().toString(36).slice(-4)}`;
    const spec: GpuSpec = {
      id,
      name: `${cleanName} (${vram} GB)`,
      shortName: cleanName.slice(0, 16),
      vendor: gpuVendor,
      architecture: 'Custom Silicon',
      tier: vram >= 48 ? 'datacenter' : 'workstation',
      vramGB: vram,
      usableVramGB: usable,
      memoryType: gpuMemType.trim() || 'HBM3',
      bandwidthGBs: Math.max(50, Number(gpuBw) || 1000),
      bf16Tflops: Math.max(5, Number(gpuBf16) || 200),
      fp8Tflops: gpuFp8 > 0 ? Number(gpuFp8) : null,
      fp4Tflops: gpuFp4 > 0 ? Number(gpuFp4) : null,
      interconnectUniGBs: Math.max(8, Number(gpuInterconnect) || 64),
      interconnectLabel: `Custom fabric (${Math.max(8, Number(gpuInterconnect) || 64)} GB/s uni)`,
      maxTp: Math.max(1, Math.min(8, Number(gpuMaxTp) || 8)),
      tdpWatts: 500,
      notes: 'User-defined hardware accelerator profile.',
    };
    onSaveGpu(spec);
    onToast(`Saved and activated ${spec.name} across all 5 labs.`);
    onClose();
  };

  const handleQuickAddGpuTemplate = (tpl: GpuSpec) => {
    onSaveGpu(tpl);
    onToast(`Added and activated ${tpl.name}.`);
    onClose();
  };

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="customizer-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="drawer-panel" ref={panelRef} style={{ width: 'min(580px, 95vw)' }}>
        <div className="drawer-header">
          <h2 id="customizer-title">Custom Model &amp; Hardware Editor</h2>
          <button
            ref={closeBtnRef}
            type="button"
            className="btn sm"
            onClick={onClose}
            aria-label="Close custom editor"
          >
            <X size={15} />
            Close
          </button>
        </div>

        <div style={{ padding: '10px 18px 0', borderBottom: '1px solid var(--border)' }}>
          <div className="segmented" role="tablist" aria-label="Customizer sections" style={{ marginBottom: 10 }}>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'model'}
              className={`seg-btn ${tab === 'model' ? 'active' : ''}`}
              onClick={() => setTab('model')}
            >
              Hugging Face / Custom Model
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'gpu'}
              className={`seg-btn ${tab === 'gpu' ? 'active' : ''}`}
              onClick={() => setTab('gpu')}
            >
              Custom GPU / Accelerator
            </button>
          </div>
        </div>

        <div className="drawer-content">
          {tab === 'model' ? (
            <>
              <div className="guide-block">
                <h3>1. Fetch Directly from Hugging Face</h3>
                <p>
                  Enter any public Hugging Face repo ID or URL. We parse its{' '}
                  <code className="mono">config.json</code> from first principles (dense, GQA, MLA,
                  MoE, Llama 4 interleaved experts, and sliding windows).
                </p>
                <div className="inline-pair">
                  <input
                    type="text"
                    aria-label="Hugging Face repository ID or URL"
                    className="rail-text-input mono"
                    placeholder="e.g. Qwen/Qwen2.5-72B-Instruct"
                    value={repoInput}
                    onChange={(e) => setRepoInput(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn primary sm"
                    disabled={fetching}
                    onClick={handleFetchHf}
                  >
                    <DownloadCloud size={14} />
                    {fetching ? 'Fetching…' : 'Fetch'}
                  </button>
                </div>

                <div style={{ marginTop: 8 }}>
                  <div className="control-hint" style={{ marginBottom: 5 }}>
                    Or load a curated real <code className="mono">config.json</code> in 1 click:
                  </div>
                  <div className="btn-row">
                    {SAMPLE_HF_CONFIGS.map((s) => (
                      <button
                        key={s.repoId}
                        type="button"
                        className="btn sm"
                        onClick={() => handleLoadSample(s)}
                      >
                        {s.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div className="guide-block">
                <h3>2. Or Paste Private / Gated config.json</h3>
                <div className="control-row">
                  <label className="control-hint" htmlFor="hf-name-override">
                    Display Name (optional)
                  </label>
                  <input
                    id="hf-name-override"
                    type="text"
                    className="rail-text-input"
                    placeholder="e.g. Internal-MoE-80B"
                    value={nameOverride}
                    onChange={(e) => setNameOverride(e.target.value)}
                  />
                </div>
                <textarea
                  aria-label="Raw Hugging Face config.json content"
                  className="rail-textarea mono"
                  rows={5}
                  placeholder='{"num_hidden_layers": 64, "hidden_size": 5120, "num_attention_heads": 40, "num_key_value_heads": 8, ...}'
                  value={rawJson}
                  onChange={(e) => setRawJson(e.target.value)}
                />
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn sm"
                    disabled={!rawJson.trim()}
                    onClick={handleParseRaw}
                  >
                    Parse Raw JSON
                  </button>
                </div>
              </div>

              {parseError && (
                <div
                  className="status-chip critical"
                  style={{ whiteSpace: 'normal', borderRadius: 8, padding: '8px 10px' }}
                >
                  {parseError}
                </div>
              )}

              {parsedPreview && (
                <div
                  className="panel"
                  style={{ background: 'var(--emerald-soft)', borderColor: 'var(--emerald)' }}
                >
                  <div className="panel-header">
                    <h2>Parsed Architecture Preview</h2>
                    <span className="mono">{parsedPreview.model.attentionType.toUpperCase()}</span>
                  </div>
                  <div className="mono" style={{ fontSize: 12, lineHeight: 1.6 }}>
                    <strong>{parsedPreview.model.name}</strong>
                    <br />
                    Layers: {parsedPreview.model.numLayers} · Hidden:{' '}
                    {parsedPreview.model.hiddenSize} · Q/KV Heads:{' '}
                    {parsedPreview.model.numQueryHeads}/{parsedPreview.model.numKvHeads} (d=
                    {parsedPreview.model.headDim})
                    <br />
                    KV/tok (BF16):{' '}
                    <strong>{formatBytes(computeKvBytesPerToken(parsedPreview.model, 'bf16'))}</strong>{' '}
                    · Context: {parsedPreview.model.maxContext.toLocaleString()}
                    <br />
                    Params: Emb {parsedPreview.estimatedParamsBreakdown.embeddingB}B + Attn{' '}
                    {parsedPreview.estimatedParamsBreakdown.attentionB}B + Dense MLP{' '}
                    {parsedPreview.estimatedParamsBreakdown.mlpDenseB}B
                    {parsedPreview.model.isMoe
                      ? ` + Routed MoE ${parsedPreview.estimatedParamsBreakdown.moeRoutedB}B (${parsedPreview.model.moe?.moeLayerCount} MoE layers)`
                      : ''}
                  </div>
                  {parsedPreview.warnings.map((w, i) => (
                    <div key={i} className="control-hint" style={{ color: 'var(--amber-ink)' }}>
                      Note: {w}
                    </div>
                  ))}
                  <div className="btn-row">
                    <button type="button" className="btn primary" onClick={handleCommitModel}>
                      <Check size={14} />
                      Save &amp; Use Across All 5 Labs
                    </button>
                  </div>
                </div>
              )}

              {customModels.length > 0 && (
                <div className="guide-block">
                  <h3>Saved Custom Models ({customModels.length})</h3>
                  {customModels.map((m) => (
                    <div key={m.id} className="saved-item-row">
                      <div>
                        <div style={{ fontWeight: 700, fontSize: 13 }}>{m.name}</div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--fg-muted)' }}>
                          L={m.numLayers} · d={m.hiddenSize} · {m.attentionType.toUpperCase()}
                        </div>
                      </div>
                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => {
                            onSelectModel(m.id);
                            onClose();
                          }}
                        >
                          Use
                        </button>
                        <button
                          type="button"
                          className="btn sm"
                          aria-label={`Delete custom model ${m.name}`}
                          onClick={() => onDeleteModel(m.id)}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : (
            <>
              <div className="guide-block">
                <h3>1-Click Real Hardware Templates</h3>
                <p>Add datacenter accelerators like AMD MI300X, NVIDIA L40S, or H100 PCIe instantly.</p>
                <div className="btn-row">
                  {EXTRA_GPU_TEMPLATES.map((tpl) => (
                    <button
                      key={tpl.id}
                      type="button"
                      className="btn sm"
                      onClick={() => handleQuickAddGpuTemplate(tpl)}
                    >
                      <Plus size={13} />
                      {tpl.name}
                    </button>
                  ))}
                </div>
              </div>

              <form className="guide-block" onSubmit={handleSaveCustomGpu}>
                <h3>Define Custom GPU / Silicon Profile</h3>
                <div className="mini-grid-2">
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-name">
                      Hardware Name
                    </label>
                    <input
                      id="cgpu-name"
                      type="text"
                      className="rail-text-input"
                      value={gpuName}
                      onChange={(e) => setGpuName(e.target.value)}
                      required
                    />
                  </div>
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-vendor">
                      Vendor
                    </label>
                    <select
                      id="cgpu-vendor"
                      className="rail-select"
                      value={gpuVendor}
                      onChange={(e) => setGpuVendor(e.target.value as GpuSpec['vendor'])}
                    >
                      <option value="Custom">Custom</option>
                      <option value="NVIDIA">NVIDIA</option>
                      <option value="AMD">AMD</option>
                      <option value="Google">Google TPU</option>
                      <option value="Apple">Apple Silicon</option>
                    </select>
                  </div>
                </div>

                <div className="mini-grid-3">
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-vram">
                      VRAM (GB)
                    </label>
                    <input
                      id="cgpu-vram"
                      type="number"
                      min={4}
                      max={2048}
                      className="rail-num-input mono"
                      value={gpuVram}
                      onChange={(e) => setGpuVram(Number(e.target.value))}
                    />
                  </div>
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-bw">
                      Bandwidth (GB/s)
                    </label>
                    <input
                      id="cgpu-bw"
                      type="number"
                      min={50}
                      max={40000}
                      className="rail-num-input mono"
                      value={gpuBw}
                      onChange={(e) => setGpuBw(Number(e.target.value))}
                    />
                  </div>
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-memtype">
                      Memory Type
                    </label>
                    <input
                      id="cgpu-memtype"
                      type="text"
                      className="rail-text-input"
                      value={gpuMemType}
                      onChange={(e) => setGpuMemType(e.target.value)}
                    />
                  </div>
                </div>

                <div className="mini-grid-3">
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-bf16">
                      BF16 TFLOPS
                    </label>
                    <input
                      id="cgpu-bf16"
                      type="number"
                      min={5}
                      max={50000}
                      className="rail-num-input mono"
                      value={gpuBf16}
                      onChange={(e) => setGpuBf16(Number(e.target.value))}
                    />
                  </div>
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-fp8">
                      FP8 TFLOPS (0=none)
                    </label>
                    <input
                      id="cgpu-fp8"
                      type="number"
                      min={0}
                      max={100000}
                      className="rail-num-input mono"
                      value={gpuFp8}
                      onChange={(e) => setGpuFp8(Number(e.target.value))}
                    />
                  </div>
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-fp4">
                      FP4 TFLOPS (0=none)
                    </label>
                    <input
                      id="cgpu-fp4"
                      type="number"
                      min={0}
                      max={200000}
                      className="rail-num-input mono"
                      value={gpuFp4}
                      onChange={(e) => setGpuFp4(Number(e.target.value))}
                    />
                  </div>
                </div>

                <div className="mini-grid-2">
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-link">
                      Unidirectional Link BW (GB/s)
                    </label>
                    <input
                      id="cgpu-link"
                      type="number"
                      min={8}
                      max={4000}
                      className="rail-num-input mono"
                      value={gpuInterconnect}
                      onChange={(e) => setGpuInterconnect(Number(e.target.value))}
                    />
                  </div>
                  <div className="control-row">
                    <label className="control-hint" htmlFor="cgpu-tp">
                      Max Intra-Node TP
                    </label>
                    <select
                      id="cgpu-tp"
                      className="rail-select"
                      value={gpuMaxTp}
                      onChange={(e) => setGpuMaxTp(Number(e.target.value))}
                    >
                      {[1, 2, 4, 8].map((v) => (
                        <option key={v} value={v}>
                          Up to {v}× GPU
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="btn-row" style={{ marginTop: 8 }}>
                  <button type="submit" className="btn primary">
                    <Cpu size={14} />
                    Save &amp; Use Hardware Profile
                  </button>
                </div>
              </form>

              {customGpus.length > 0 && (
                <div className="guide-block">
                  <h3>Saved Custom Hardware ({customGpus.length})</h3>
                  {customGpus.map((g) => (
                    <div key={g.id} className="saved-item-row">
                      <div>
                        <div style={{ fontWeight: 700, fontSize: 13 }}>{g.name}</div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--fg-muted)' }}>
                          {g.bf16Tflops} BF16 TF · {(g.bandwidthGBs / 1000).toFixed(2)} TB/s ·{' '}
                          {g.memoryType}
                        </div>
                      </div>
                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn sm"
                          onClick={() => {
                            onSelectGpu(g.id);
                            onClose();
                          }}
                        >
                          Use
                        </button>
                        <button
                          type="button"
                          className="btn sm"
                          aria-label={`Delete custom GPU ${g.name}`}
                          onClick={() => onDeleteGpu(g.id)}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
