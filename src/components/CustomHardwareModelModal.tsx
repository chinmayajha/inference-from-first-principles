import React, { useEffect, useState } from 'react';
import { Check, DownloadCloud, Plus, Trash2 } from 'lucide-react';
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
import { Sheet } from './Sheet';
import { Segmented } from './ui';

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

function previewRows({
  model: m,
  estimatedParamsBreakdown: b,
}: HfParseResult): Array<[string, string]> {
  const rows: Array<[string, string]> = [
    ['Attention', m.attentionType.toUpperCase()],
    ['Layers and width', `${m.numLayers} × ${m.hiddenSize}`],
    ['Query and KV heads', `${m.numQueryHeads} and ${m.numKvHeads}, ${m.headDim} dims each`],
    ['KV per token at BF16', formatBytes(computeKvBytesPerToken(m, 'bf16'))],
    ['Longest context', `${m.maxContext.toLocaleString()} tokens`],
    ['Embedding parameters', `${b.embeddingB}B`],
    ['Attention parameters', `${b.attentionB}B`],
    ['Dense MLP parameters', `${b.mlpDenseB}B`],
  ];
  if (m.isMoe) {
    rows.push(['Routed MoE parameters', `${b.moeRoutedB}B in ${m.moe?.moeLayerCount} layers`]);
  }
  return rows;
}

const NumberField: React.FC<{
  id: string;
  label: string;
  min: number;
  max: number;
  value: number;
  onChange: (v: number) => void;
}> = ({ id, label, min, max, value, onChange }) => (
  <div className="field">
    <label className="field-label" htmlFor={id}>
      {label}
    </label>
    <input
      id={id}
      type="number"
      min={min}
      max={max}
      className="input"
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
    />
  </div>
);

const SavedList: React.FC<{
  title: string;
  kind: string;
  items: Array<{ id: string; name: string; detail: string }>;
  onUse: (id: string) => void;
  onDelete: (id: string) => void;
}> = ({ title, kind, items, onUse, onDelete }) =>
  items.length === 0 ? null : (
    <section className="sheet-section">
      <h3>{title}</h3>
      <div className="custom-list">
        {items.map((it) => (
          <div key={it.id} className="custom-row">
            <div>
              <strong>{it.name}</strong>
              <span>{it.detail}</span>
            </div>
            <div className="btn-row">
              <button type="button" className="btn sm" onClick={() => onUse(it.id)}>
                Use
              </button>
              <button
                type="button"
                className="btn quiet sm"
                aria-label={`Delete custom ${kind} ${it.name}`}
                onClick={() => onDelete(it.id)}
              >
                <Trash2 size={14} />
              </button>
            </div>
          </div>
        ))}
      </div>
    </section>
  );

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

  const editorTabs = [
    { id: 'model' as const, label: 'Model' },
    { id: 'gpu' as const, label: 'GPU' },
  ];

  return (
    <Sheet
      title="Custom model and hardware"
      closeLabel="Close custom editor"
      onClose={onClose}
      wide
      toolbar={
        <Segmented
          label="What to customize"
          value={tab}
          options={editorTabs}
          onChange={setTab}
        />
      }
    >
      {tab === 'model' ? (
        <>
          <section className="sheet-section">
            <h3>Load from Hugging Face</h3>
            <p>
              Enter a public repo ID or URL. The lab reads its{' '}
              <code className="mono">config.json</code> and works out the architecture: dense or
              MoE, GQA or MLA, and sliding windows.
            </p>
            <div className="input-pair">
              <input
                type="text"
                aria-label="Hugging Face repository ID or URL"
                className="input mono"
                placeholder="Qwen/Qwen2.5-72B-Instruct"
                value={repoInput}
                onChange={(e) => setRepoInput(e.target.value)}
              />
              <button
                type="button"
                className="btn primary"
                disabled={fetching}
                onClick={handleFetchHf}
              >
                <DownloadCloud size={14} />
                {fetching ? 'Fetching…' : 'Fetch'}
              </button>
            </div>
            <span className="field-hint">Or start from a real config:</span>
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
          </section>

          <section className="sheet-section">
            <h3>Or paste a config.json</h3>
            <p>For private or gated models. The text is read in your browser and not uploaded.</p>
            <div className="field">
              <label className="field-label" htmlFor="hf-name-override">
                Display name (optional)
              </label>
              <input
                id="hf-name-override"
                type="text"
                className="input"
                placeholder="Internal-MoE-80B"
                value={nameOverride}
                onChange={(e) => setNameOverride(e.target.value)}
              />
            </div>
            <textarea
              aria-label="Raw Hugging Face config.json content"
              className="input mono"
              rows={5}
              placeholder='{"num_hidden_layers": 64, "hidden_size": 5120, "num_attention_heads": 40, "num_key_value_heads": 8, ...}'
              value={rawJson}
              onChange={(e) => setRawJson(e.target.value)}
            />
            <div className="btn-row">
              <button
                type="button"
                className="btn"
                disabled={!rawJson.trim()}
                onClick={handleParseRaw}
              >
                Parse JSON
              </button>
            </div>
          </section>

          {parseError && (
            <p className="form-error" role="alert">
              {parseError}
            </p>
          )}

          {parsedPreview && (
            <section className="sheet-section">
              <h3>{parsedPreview.model.name}</h3>
              <dl className="spec-list">
                {previewRows(parsedPreview).map(([label, value]) => (
                  <div key={label}>
                    <dt>{label}</dt>
                    <dd>{value}</dd>
                  </div>
                ))}
              </dl>
              {parsedPreview.warnings.map((w) => (
                <p key={w} className="field-hint warn">
                  {w}
                </p>
              ))}
              <div className="btn-row">
                <button type="button" className="btn primary" onClick={handleCommitModel}>
                  <Check size={14} />
                  Save and use in all labs
                </button>
              </div>
            </section>
          )}

          <SavedList
            title="Saved models"
            kind="model"
            items={customModels.map((m) => ({
              id: m.id,
              name: m.name,
              detail: `${m.numLayers} layers, ${m.hiddenSize} wide, ${m.attentionType.toUpperCase()}`,
            }))}
            onUse={(id) => {
              onSelectModel(id);
              onClose();
            }}
            onDelete={onDeleteModel}
          />
        </>
      ) : (
        <>
          <section className="sheet-section">
            <h3>Add a real accelerator</h3>
            <div className="btn-row">
              {EXTRA_GPU_TEMPLATES.map((tpl) => (
                <button
                  key={tpl.id}
                  type="button"
                  className="btn"
                  onClick={() => handleQuickAddGpuTemplate(tpl)}
                >
                  <Plus size={14} />
                  {tpl.name}
                </button>
              ))}
            </div>
          </section>

          <form className="sheet-section" onSubmit={handleSaveCustomGpu}>
            <h3>Or define your own</h3>
            <div className="grid-2">
              <div className="field">
                <label className="field-label" htmlFor="cgpu-name">
                  Name
                </label>
                <input
                  id="cgpu-name"
                  type="text"
                  className="input"
                  value={gpuName}
                  onChange={(e) => setGpuName(e.target.value)}
                  required
                />
              </div>
              <div className="field">
                <label className="field-label" htmlFor="cgpu-vendor">
                  Vendor
                </label>
                <select
                  id="cgpu-vendor"
                  className="input"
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
              <NumberField
                id="cgpu-vram"
                label="VRAM (GB)"
                min={4}
                max={2048}
                value={gpuVram}
                onChange={setGpuVram}
              />
              <NumberField
                id="cgpu-bw"
                label="Memory bandwidth (GB/s)"
                min={50}
                max={40000}
                value={gpuBw}
                onChange={setGpuBw}
              />
              <div className="field">
                <label className="field-label" htmlFor="cgpu-memtype">
                  Memory type
                </label>
                <input
                  id="cgpu-memtype"
                  type="text"
                  className="input"
                  value={gpuMemType}
                  onChange={(e) => setGpuMemType(e.target.value)}
                />
              </div>
              <NumberField
                id="cgpu-bf16"
                label="BF16 TFLOPS"
                min={5}
                max={50000}
                value={gpuBf16}
                onChange={setGpuBf16}
              />
              <NumberField
                id="cgpu-fp8"
                label="FP8 TFLOPS (0 if none)"
                min={0}
                max={100000}
                value={gpuFp8}
                onChange={setGpuFp8}
              />
              <NumberField
                id="cgpu-fp4"
                label="FP4 TFLOPS (0 if none)"
                min={0}
                max={200000}
                value={gpuFp4}
                onChange={setGpuFp4}
              />
              <NumberField
                id="cgpu-link"
                label="GPU link, one way (GB/s)"
                min={8}
                max={4000}
                value={gpuInterconnect}
                onChange={setGpuInterconnect}
              />
              <div className="field">
                <label className="field-label" htmlFor="cgpu-tp">
                  Most GPUs per node (TP)
                </label>
                <select
                  id="cgpu-tp"
                  className="input"
                  value={gpuMaxTp}
                  onChange={(e) => setGpuMaxTp(Number(e.target.value))}
                >
                  {[1, 2, 4, 8].map((v) => (
                    <option key={v} value={v}>
                      Up to {v}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div className="btn-row">
              <button type="submit" className="btn primary">
                <Check size={14} />
                Save and use this GPU
              </button>
            </div>
          </form>

          <SavedList
            title="Saved GPUs"
            kind="GPU"
            items={customGpus.map((g) => ({
              id: g.id,
              name: g.name,
              detail: `${g.bf16Tflops} BF16 TFLOPS, ${(g.bandwidthGBs / 1000).toFixed(2)} TB/s ${g.memoryType}`,
            }))}
            onUse={(id) => {
              onSelectGpu(id);
              onClose();
            }}
            onDelete={onDeleteGpu}
          />
        </>
      )}
    </Sheet>
  );
};
