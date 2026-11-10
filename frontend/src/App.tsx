import { useState, useEffect, useRef } from 'react';
import {
  Sparkles,
  Layers,
  Cpu,
  RefreshCw,
  Zap,
  Sliders,
  Play,
  Square,
  Activity,
  Gauge,
  Clock,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  FlaskConical
} from 'lucide-react';
import { AttentionHeatmap, type IncrementalRowPayload } from './components/Visualizers/AttentionHeatmap';
import { RWKVWaterfall, type RWKVIncrementalRowPayload } from './components/Visualizers/RWKVWaterfall';
import { RWKVStateModal } from './components/Visualizers/RWKVStateModal';
import { MambaStatePanel } from './components/Visualizers/MambaStatePanel';
import { ConceptLab } from './components/ConceptLab';
import { TopKBarChart } from './components/Visualizers/TopKBarChart';
import { LayerHeadSelector } from './components/LayerHeadSelector';
import { SmoothRenderPipeline, type TokenTimingMetric, type AnyTokenStepPayload } from './utils/renderPipeline';
import { STATIC_MODEL_STRUCTURE } from './config/modelStructure';
import type {
  SingleStepInspectResponse,
  ModelMetadata,
  TokenCandidate,
  InternalState,
  RWKVTokenStepPayload,
  RWKVStateResponse,
  SessionAttentionResponse
} from './types/schema';

const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000';

const getWsUrl = (wsEndpoint: string) => {
  if (import.meta.env.VITE_WS_BASE) {
    return `${import.meta.env.VITE_WS_BASE}${wsEndpoint}`;
  }
  if (import.meta.env.VITE_API_BASE) {
    const wsPrefix = import.meta.env.VITE_API_BASE.replace(/^http/, 'ws');
    return `${wsPrefix}${wsEndpoint}`;
  }
  return `ws://127.0.0.1:8000${wsEndpoint}`;
};

type StreamStatus = 'idle' | 'creating_session' | 'connecting' | 'streaming' | 'finished' | 'stopped' | 'error';
type ModelArch = 'transformer' | 'rwkv' | 'mamba';
type EngineStatus = 'unloaded' | 'loading' | 'ready' | 'busy' | 'error';
type BackendStatus = 'checking' | 'connected' | 'disconnected';

const MODEL_DISPLAY_NAMES: Record<ModelArch, string> = {
  transformer: 'Qwen3.5-0.8B 混合',
  rwkv: 'RWKV-7 Goose 0.4B',
  mamba: 'Mamba-130M 基座',
};

const redactUserPath = (value: string): string =>
  value
    .replace(/([A-Za-z]:[\\/]+Users[\\/]+)[^\\/]+/gi, '$1<user>')
    .replace(/(\/home\/)[^/]+/g, '$1<user>')
    .replace(/(\/Users\/)[^/]+/g, '$1<user>');

export function App() {
  const [prompt, setPrompt] = useState('注意力机制让大语言模型能够精确捕捉长距离语义依赖关系');
  const [modelArch, setModelArch] = useState<ModelArch>('transformer');
  const [showConceptLab, setShowConceptLab] = useState(false);
  const [currentLayer, setCurrentLayer] = useState(3);
  const [currentHead, setCurrentHead] = useState(0);
  const [temperature, setTemperature] = useState(0.7);
  const [topK, setTopK] = useState(10);
  const [maxNewTokens, setMaxNewTokens] = useState(50);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1.2);

  // RWKV waterfall state
  const [rwkvSummaries, setRwkvSummaries] = useState<number[][]>([]);
  const [rwkvDeltas, setRwkvDeltas] = useState<number[][]>([]);
  const [rwkvIncrementalRow, setRwkvIncrementalRow] = useState<RWKVIncrementalRowPayload | null>(null);
  const [rwkvTokens, setRwkvTokens] = useState<string[]>([]);
  const [rwkvModalMatrix, setRwkvModalMatrix] = useState<number[][] | null>(null);
  const [rwkvModalNorm, setRwkvModalNorm] = useState<number | undefined>(undefined);
  const [isRwkvModalOpen, setIsRwkvModalOpen] = useState(false);

  // Mamba state history (unified InternalState snapshots)
  const [mambaStates, setMambaStates] = useState<InternalState[]>([]);
  const [mambaState, setMambaState] = useState<InternalState | null>(null);

  // Model metadata & single-step inspect state
  const [singleLoading, setSingleLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [inspectData, setInspectData] = useState<SingleStepInspectResponse | null>(null);
  const [modelMetaByArch, setModelMetaByArch] = useState<Partial<Record<ModelArch, ModelMetadata>>>({});
  const [engineStatusByArch, setEngineStatusByArch] = useState<Record<ModelArch, EngineStatus>>({
    transformer: 'unloaded',
    rwkv: 'unloaded',
    mamba: 'unloaded',
  });
  const [backendStatus, setBackendStatus] = useState<BackendStatus>('checking');
  const modelMeta = modelMetaByArch[modelArch] ?? null;
  const engineStatus = engineStatusByArch[modelArch] ?? 'unloaded';

  // Streaming generation state
  const [streamStatus, setStreamStatus] = useState<StreamStatus>('idle');
  const [isStreaming, setIsStreaming] = useState(false);
  const [currentStep, setCurrentStep] = useState(0);
  const [generatedText, setGeneratedText] = useState('');
  const [tokenList, setTokenList] = useState<{ step: number; token: string }[]>([]);
  const [inspectedStep, setInspectedStep] = useState<number | null>(null);
  const [tokenClickMessage, setTokenClickMessage] = useState<string | null>(null);
  const [streamTopK, setStreamTopK] = useState<TokenCandidate[]>([]);
  const [streamNextToken, setStreamNextToken] = useState<TokenCandidate | null>(null);
  const [queueBacklog, setQueueBacklog] = useState(0);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  // Heatmap state
  const [heatmapMatrix, setHeatmapMatrix] = useState<number[][] | null>(null);
  const [heatmapTokens, setHeatmapTokens] = useState<string[]>([]);
  const [incrementalRow, setIncrementalRow] = useState<IncrementalRowPayload | null>(null);
  const [heatmapLoading, setHeatmapLoading] = useState(false);
  const [heatmapLoadingMessage, setHeatmapLoadingMessage] = useState('');

  // Timing & queue metrics
  const [timingMetrics, setTimingMetrics] = useState<TokenTimingMetric[]>([]);
  const [latestMetric, setLatestMetric] = useState<TokenTimingMetric | null>(null);
  const [showMetricsLog, setShowMetricsLog] = useState(false);

  // References
  const wsRef = useRef<WebSocket | null>(null);
  const pipelineRef = useRef<SmoothRenderPipeline | null>(null);
  const textEndRef = useRef<HTMLDivElement | null>(null);
  const promptTokensRef = useRef<string[]>([]);
  const allTokensRef = useRef<string[]>([]);
  const debounceTimerRef = useRef<number | null>(null);

  // Synced refs for unmount and unload cleanup
  const activeSessionIdRef = useRef<string | null>(null);
  const modelArchRef = useRef<ModelArch>('transformer');

  useEffect(() => {
    activeSessionIdRef.current = activeSessionId;
  }, [activeSessionId]);

  useEffect(() => {
    modelArchRef.current = modelArch;
  }, [modelArch]);

  const setArchStatus = (arch: ModelArch, status: EngineStatus) => {
    setEngineStatusByArch((prev) => ({ ...prev, [arch]: status }));
  };

  const clearArchMeta = (arch: ModelArch) => {
    setModelMetaByArch((prev) => {
      const next = { ...prev };
      delete next[arch];
      return next;
    });
  };

  const storeArchMeta = (arch: ModelArch, data: ModelMetadata) => {
    setModelMetaByArch((prev) => ({ ...prev, [arch]: data }));
    setArchStatus(arch, 'ready');
  };

  const refreshModelMeta = async (arch: ModelArch) => {
    setArchStatus(arch, 'loading');
    try {
      const res = await fetch(`${API_BASE}/api/model/info?model_type=${arch}`);
      setBackendStatus('connected');
      if (res.status === 409) {
        clearArchMeta(arch);
        setArchStatus(arch, 'busy');
        return;
      }
      if (!res.ok) {
        throw new Error(`模型信息读取失败 (${res.status})`);
      }
      const data: ModelMetadata = await res.json();
      storeArchMeta(arch, data);
    } catch {
      setBackendStatus('disconnected');
      clearArchMeta(arch);
      setArchStatus(arch, 'error');
    }
  };

  // Helper to cleanly terminate and release an active session from GPU VRAM
  const closeActiveSession = (sessId: string | null, arch: ModelArch) => {
    if (wsRef.current) {
      try {
        if (wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({ action: 'close' }));
        }
        wsRef.current.close();
      } catch (e) {
        console.warn('Error closing websocket:', e);
      }
      wsRef.current = null;
    }
    if (pipelineRef.current) {
      pipelineRef.current.stop();
    }
    if (sessId) {
      const endpoint =
        arch === 'transformer'
          ? `/api/session/${sessId}/close`
          : arch === 'rwkv'
            ? `/api/rwkv/session/${sessId}/close`
            : `/api/mamba/session/${sessId}/close`;
      fetch(`${API_BASE}${endpoint}`, { method: 'POST' }).catch((err) => {
        console.warn(`[Cleanup] Failed to close session ${sessId}:`, err);
      });
    }
  };

  const handleOpenConceptLab = () => {
    // 概念实验室会顺序加载模型；先释放在架构页面残留的会话，避免显存重叠。
    closeActiveSession(activeSessionId, modelArch);
    setActiveSessionId(null);
    setIsStreaming(false);
    setModelMetaByArch({});
    setEngineStatusByArch({
      transformer: 'unloaded',
      rwkv: 'unloaded',
      mamba: 'unloaded',
    });
    setShowConceptLab(true);
  };

  // Quick preset prompts: only the current architecture's two examples are shown.
  const presetsByArch: Record<ModelArch, Array<{ label: string; text: string }>> = {
    transformer: [
      {
        label: '中文',
        text: '注意力机制让大语言模型能够精确捕捉长距离语义依赖关系',
      },
      {
        label: 'English',
        text: 'Attention mechanisms allow large language models to capture long-range semantic dependencies.',
      },
    ],
    rwkv: [
      {
        label: '中文',
        text: 'RWKV通过线性状态递推摆脱了传统注意力机制的平方复杂度',
      },
      {
        label: 'English',
        text: 'RWKV replaces quadratic attention with linear recurrent state updates for efficient sequence modeling.',
      },
    ],
    mamba: [
      {
        label: '中文',
        text: 'Mamba通过选择性状态空间模型实现线性复杂度的长序列建模',
      },
      {
        label: 'English',
        text: 'Mamba uses selective state space models for efficient long-sequence modeling.',
      },
    ],
  };
  const presets = presetsByArch[modelArch];

  // Backend connectivity is independent from per-model load status.
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 5000);
    let cancelled = false;
    fetch(`${API_BASE}/health`, { signal: controller.signal })
      .then((res) => {
        if (!res.ok) throw new Error(`health ${res.status}`);
        return res.json();
      })
      .then(() => {
        if (!cancelled) setBackendStatus('connected');
      })
      .catch(() => {
        if (!cancelled) setBackendStatus('disconnected');
      })
      .finally(() => window.clearTimeout(timer));
    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, []);

  // Model metadata is loaded lazily when a tab first runs generation or inspection.
  useEffect(() => {
    const handleBeforeUnload = () => {
      const sid = activeSessionIdRef.current;
      const arch = modelArchRef.current;
      if (sid) {
        const endpoint =
          arch === 'transformer'
            ? `/api/session/${sid}/close`
            : arch === 'rwkv'
              ? `/api/rwkv/session/${sid}/close`
              : `/api/mamba/session/${sid}/close`;
        navigator.sendBeacon?.(`${API_BASE}${endpoint}`);
      }
    };
    window.addEventListener('beforeunload', handleBeforeUnload);

    return () => {
      window.removeEventListener('beforeunload', handleBeforeUnload);
      closeActiveSession(activeSessionIdRef.current, modelArchRef.current);
    };
  }, []);

  // Auto-scroll generated text container
  useEffect(() => {
    if (isStreaming && textEndRef.current) {
      textEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [generatedText, isStreaming]);

  // Handler: Single-step hook inspect
  const handleRunInspect = async (layer = currentLayer, head = currentHead) => {
    if (!prompt.trim() || isStreaming) return;
    setSingleLoading(true);
    setError(null);
    setActiveSessionId(null);
    setIncrementalRow(null);

    try {
      const res = await fetch(`${API_BASE}/api/inspect/single-step`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          layer,
          head,
          top_k: topK,
          temperature,
        }),
      });

      if (res.status === 409) {
        clearArchMeta(modelArch);
        setArchStatus(modelArch, 'busy');
        throw new Error('后端忙碌,稍后重试');
      }
      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `请求失败 (${res.status})`);
      }

      const data: SingleStepInspectResponse = await res.json();
      setInspectData(data);
      const unified = data.state;
      const stateMatrix =
        unified?.kind === 'attention' && Array.isArray(unified.matrix)
          ? (unified.matrix as number[][])
          : null;
      setHeatmapMatrix(stateMatrix ?? data.attention.matrix);
      setHeatmapTokens(
        unified?.tokens && unified.tokens.length > 0 ? unified.tokens : data.attention.tokens
      );
      if (data.model_meta) {
        storeArchMeta(modelArch, data.model_meta);
      }
    } catch (err: any) {
      setError(err.message || '网络连接错误，请确认后端已启动');
    } finally {
      setSingleLoading(false);
    }
  };

  // Architecture switch handler
  const handleArchSwitch = (newArch: ModelArch) => {
    setShowConceptLab(false);
    if (newArch === modelArch) return;

    // Explicitly terminate active session and release GPU VRAM before switching paradigm
    closeActiveSession(activeSessionId, modelArch);

    setModelArch(newArch);
    setActiveSessionId(null);
    setIsStreaming(false);
    setGeneratedText('');
    setTokenList([]);
    setInspectedStep(null);
    setTokenClickMessage(null);
    setTimingMetrics([]);
    setLatestMetric(null);
    setHeatmapMatrix(null);
    setRwkvSummaries([]);
    setRwkvDeltas([]);
    setRwkvIncrementalRow(null);
    setMambaStates([]);
    setMambaState(null);
    setStreamStatus('idle');

    if (newArch === 'transformer') {
      setPrompt('注意力机制让大语言模型能够精确捕捉长距离语义依赖关系');
      setCurrentLayer(3);
      setCurrentHead(0);
    } else if (newArch === 'rwkv') {
      setPrompt('RWKV通过线性状态递推摆脱了传统注意力机制的平方复杂度');
      setCurrentLayer(0);
      setCurrentHead(0);
    } else {
      setPrompt('Mamba uses selective state space models for efficient long-sequence modeling.');
      setMaxNewTokens((value) => Math.min(value, 128));
      setCurrentLayer(0);
      setCurrentHead(0);
    }
  };

  // Handler: Start WebSocket Streaming Generation
  const handleStartStreaming = async () => {
    if (!prompt.trim() || isStreaming) return;

    // If an existing session is still held in memory, explicitly close it before creating a new one
    if (activeSessionId) {
      closeActiveSession(activeSessionId, modelArch);
      setActiveSessionId(null);
    }

    setError(null);
    setGeneratedText('');
    setTokenList([]);
    setInspectedStep(null);
    setTokenClickMessage(null);
    setCurrentStep(0);
    setStreamTopK([]);
    setStreamNextToken(null);
    setTimingMetrics([]);
    setLatestMetric(null);
    setQueueBacklog(0);
    setIncrementalRow(null);
    setRwkvIncrementalRow(null);
    setMambaStates([]);
    setMambaState(null);
    setArchStatus(modelArch, 'loading');
    setStreamStatus('creating_session');

    if (wsRef.current) {
      try {
        wsRef.current.send(JSON.stringify({ action: 'close' }));
        wsRef.current.close();
      } catch (e) {}
      wsRef.current = null;
    }

    try {
      // 1. Create session via synchronous HTTP prefill
      const createEndpoint =
        modelArch === 'transformer'
          ? '/api/session/create'
          : modelArch === 'rwkv'
            ? '/api/rwkv/session/create'
            : '/api/mamba/session/create';
      const createRes = await fetch(`${API_BASE}${createEndpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          layer: currentLayer,
          head: currentHead,
        }),
      });

      if (createRes.status === 409) {
        clearArchMeta(modelArch);
        setArchStatus(modelArch, 'busy');
        throw new Error('后端忙碌,稍后重试');
      }
      if (!createRes.ok) {
        const errJson = await createRes.json().catch(() => ({}));
        setArchStatus(modelArch, 'error');
        throw new Error(errJson.detail || `会话创建失败 (${createRes.status})`);
      }

      const sessionData = await createRes.json();
      const sessionId = sessionData.session_id;
      setActiveSessionId(sessionId);
      void refreshModelMeta(modelArch);

      // Initialize Visualization buffers with Prefill data.
      // Prefer the unified `state` envelope; fall back to legacy fields for compatibility.
      const unifiedState = sessionData.state as InternalState | undefined;
      if (modelArch === 'transformer') {
        const stateMatrix =
          unifiedState?.kind === 'attention' && Array.isArray(unifiedState.matrix)
            ? (unifiedState.matrix as number[][])
            : null;
        if (stateMatrix && unifiedState?.tokens) {
          promptTokensRef.current = unifiedState.tokens;
          allTokensRef.current = [...unifiedState.tokens];
          setHeatmapMatrix(stateMatrix);
          setHeatmapTokens([...unifiedState.tokens]);
        } else if (sessionData.prefill_attention) {
          promptTokensRef.current = sessionData.prefill_attention.tokens;
          allTokensRef.current = [...sessionData.prefill_attention.tokens];
          setHeatmapMatrix(sessionData.prefill_attention.matrix);
          setHeatmapTokens([...sessionData.prefill_attention.tokens]);
        }
      } else if (modelArch === 'rwkv') {
        if (unifiedState?.kind === 'recurrent_state') {
          const summary = unifiedState.summary ?? unifiedState.head_norms ?? [];
          const delta = unifiedState.delta ?? new Array(summary.length).fill(0);
          promptTokensRef.current = unifiedState.tokens;
          allTokensRef.current = [...unifiedState.tokens];
          setRwkvTokens([...unifiedState.tokens]);
          setRwkvSummaries([summary]);
          setRwkvDeltas([delta]);
        } else if (sessionData.prefill_state) {
          const pState = sessionData.prefill_state;
          promptTokensRef.current = pState.tokens;
          allTokensRef.current = [...pState.tokens];
          setRwkvTokens([...pState.tokens]);
          setRwkvSummaries([pState.state_summary]);
          setRwkvDeltas([pState.delta]);
        }
      } else if (modelArch === 'mamba') {
        if (unifiedState?.kind === 'recurrent_state') {
          promptTokensRef.current = unifiedState.tokens;
          allTokensRef.current = [...unifiedState.tokens];
          setMambaState(unifiedState);
          setMambaStates([unifiedState]);
        } else if (sessionData.prefill_state) {
          promptTokensRef.current = sessionData.prefill_state.tokens;
          allTokensRef.current = [...sessionData.prefill_state.tokens];
        }
      }

      setStreamStatus('connecting');

      // 2. Initialize SmoothRenderPipeline
      if (pipelineRef.current) {
        pipelineRef.current.clear();
      }

      const pipeline = new SmoothRenderPipeline({
        onRenderToken: (item, metric) => {
          // The backend sends a final empty marker with the same step as the
          // last real token. Do not add it to the visible token stream.
          if (item.token === '' && item.token_id === -1) {
            setCurrentStep(item.step);
            setLatestMetric(metric);
            return;
          }
          // rAF consumed a token
          setGeneratedText((prev) => prev + item.token);
          setTokenList((prev) => [...prev, { step: item.step, token: item.token }]);
          setCurrentStep(item.step);
          setStreamNextToken({
            token: item.token,
            prob: item.token_prob,
            id: item.token_id,
          });
          setStreamTopK(item.topk_candidates);
          setLatestMetric(metric);
          setQueueBacklog(pipeline.getQueueLength());

          // Keep full sequence tokens in sync for axes
          allTokensRef.current.push(item.token);

          if (modelArch === 'transformer') {
            setHeatmapTokens([...allTokensRef.current]);
            const unified = item.state;
            const unifiedRow =
              unified?.kind === 'attention' ? (unified.row ?? undefined) : undefined;
            const row = unifiedRow && unifiedRow.length > 0 ? unifiedRow : item.attention_row;
            // Incremental Canvas row append:
            if (row && row.length > 0) {
              setIncrementalRow({
                rowIndex: promptTokensRef.current.length + item.step - 1,
                token: item.token,
                weights: row,
              });
            }
          } else if (modelArch === 'rwkv') {
            const rwkvItem = item as RWKVTokenStepPayload;
            setRwkvTokens([...allTokensRef.current]);
            const unified = rwkvItem.state;
            const summary =
              unified?.kind === 'recurrent_state'
                ? unified.summary ?? unified.head_norms
                : rwkvItem.state_summary;
            const delta =
              unified?.kind === 'recurrent_state' ? unified.delta : rwkvItem.delta;
            if (summary && delta) {
              setRwkvIncrementalRow({
                step: rwkvItem.step,
                token: rwkvItem.token,
                state_summary: summary,
                delta,
              });
            }
          } else if (modelArch === 'mamba') {
            const unified = item.state;
            if (unified?.kind === 'recurrent_state') {
              setMambaState(unified);
              setMambaStates((prev) => [
                ...prev.filter((snapshot) => snapshot.step !== unified.step),
                unified,
              ].sort((a, b) => a.step - b.step));
            }
          }
        },
        onMetricsUpdate: (allMetrics) => {
          setTimingMetrics(allMetrics.filter((metric) => metric.token !== ''));
        },
        onFinish: () => {
          setStreamStatus('finished');
          setIsStreaming(false);
          setQueueBacklog(0);
        },
      });
      pipelineRef.current = pipeline;

      // 3. Connect WebSocket
      const wsEndpoint =
        modelArch === 'transformer'
          ? `/ws/session/${sessionId}/stream`
          : modelArch === 'rwkv'
            ? `/ws/rwkv/session/${sessionId}/stream`
            : `/ws/mamba/session/${sessionId}/stream`;
      const wsUrl = getWsUrl(wsEndpoint);
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setStreamStatus('streaming');
        setIsStreaming(true);
        // Send start action with repetition_penalty
        ws.send(
          JSON.stringify({
            action: 'start',
            temperature,
            top_k: topK,
            repetition_penalty: repetitionPenalty,
            max_new_tokens: modelArch === 'mamba' ? Math.min(maxNewTokens, 128) : maxNewTokens,
            layer: currentLayer,
            head: currentHead,
          })
        );
      };

      ws.onmessage = (event) => {
        try {
          const data: AnyTokenStepPayload = JSON.parse(event.data);
          if (data.type === 'error') {
            setError(data.message || '推理服务返回错误');
            setStreamStatus('error');
            setIsStreaming(false);
            pipeline.stop();
            return;
          }

          // STRICT: onmessage ONLY enqueues to pipeline, does NOT trigger setState or Canvas draw directly!
          pipeline.push(data);
          setQueueBacklog(pipeline.getQueueLength());
        } catch (e: any) {
          console.error('Failed to parse WebSocket message:', e);
        }
      };

      ws.onerror = (err) => {
        console.error('WebSocket encountered an error:', err);
        setError('WebSocket 连接发生异常');
        setStreamStatus('error');
        setIsStreaming(false);
      };

      ws.onclose = () => {
        console.log(`[WebSocket] Closed for session ${sessionId}`);
      };
    } catch (err: any) {
      setError(err.message || '无法连接推理服务');
      setStreamStatus('error');
      setIsStreaming(false);
    }
  };

  // Handler: Stop Streaming
  const handleStopStreaming = () => {
    closeActiveSession(activeSessionId, modelArch);
    setActiveSessionId(null);
    setIsStreaming(false);
    setStreamStatus('stopped');
  };

  // Level 2 Backfill for Transformer when user switches Layer/Head after generation has finished
  const handleRefetchSessionAttention = async (sessId: string, targetLayer: number, targetHead: number) => {
    setHeatmapLoading(true);
    setHeatmapLoadingMessage(`正在回填 Layer ${targetLayer} / Head ${targetHead} 全量注意力矩阵...`);
    setError(null);

    try {
      const res = await fetch(
        `${API_BASE}/api/session/${sessId}/attention?layer=${targetLayer}&head=${targetHead}`
      );
      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `回填失败 (${res.status})`);
      }

      const data: SessionAttentionResponse = await res.json();
      const unified = data.state;
      const stateMatrix =
        unified?.kind === 'attention' && Array.isArray(unified.matrix)
          ? (unified.matrix as number[][])
          : null;
      setHeatmapMatrix(stateMatrix ?? data.full_matrix);
      setHeatmapTokens(
        unified?.tokens && unified.tokens.length > 0 ? unified.tokens : data.tokens
      );
      setIncrementalRow(null); // Switch to full redraw mode with new matrix
    } catch (err: any) {
      setError(err.message || '回填注意力数据失败');
    } finally {
      setHeatmapLoading(false);
    }
  };

  // Level 2 Backfill for RWKV when user switches Layer after generation has finished
  const handleRefetchRwkvLayer = async (sessId: string, targetLayer: number) => {
    setHeatmapLoading(true);
    setHeatmapLoadingMessage(`正在回填 RWKV Layer ${targetLayer} 历史状态数据...`);
    setError(null);

    try {
      const totalSteps = tokenList.length; // step 0 is prefill, 1..N
      const stepPromises = [];
      for (let s = 0; s <= totalSteps; s++) {
        stepPromises.push(
          fetch(`${API_BASE}/api/session/${sessId}/rwkv_state?step=${s}&layer=${targetLayer}`).then(
            (res) => {
              if (!res.ok) throw new Error(`回填 Step ${s} 失败`);
              return res.json();
            }
          )
        );
      }
      const results = await Promise.all(stepPromises);
      const newSummaries: number[][] = [];
      const newDeltas: number[][] = [];
      for (let s = 0; s < results.length; s++) {
        const state = results[s].state as InternalState | undefined;
        const norms: number[] =
          (state?.kind === 'recurrent_state' ? state.head_norms : undefined) ??
          results[s].head_norms ??
          [];
        newSummaries.push(norms);
        if (s === 0) {
          newDeltas.push(new Array(16).fill(0));
        } else {
          const prev = newSummaries[s - 1];
          newDeltas.push(norms.map((v, idx) => Math.round((v - prev[idx]) * 1e6) / 1e6));
        }
      }
      setRwkvSummaries(newSummaries);
      setRwkvDeltas(newDeltas);
      setRwkvIncrementalRow(null);
    } catch (err: any) {
      setError(err.message || '回填 RWKV 状态数据失败');
    } finally {
      setHeatmapLoading(false);
    }
  };

  const handleLayerChange = async (newLayer: number) => {
    setCurrentLayer(newLayer);
    // If active session exists and generation is finished/stopped, fetch Level 2 data to backfill
    if (activeSessionId && (streamStatus === 'finished' || streamStatus === 'stopped')) {
      if (modelArch === 'transformer') {
        await handleRefetchSessionAttention(activeSessionId, newLayer, currentHead);
      } else if (modelArch === 'rwkv') {
        await handleRefetchRwkvLayer(activeSessionId, newLayer);
      }
    } else if (inspectData && !isStreaming && modelArch === 'transformer') {
      handleRunInspect(newLayer, currentHead);
    }
  };

  const handleHeadChange = async (newHead: number) => {
    setCurrentHead(newHead);
    if (activeSessionId && (streamStatus === 'finished' || streamStatus === 'stopped')) {
      if (modelArch === 'transformer') {
        await handleRefetchSessionAttention(activeSessionId, currentLayer, newHead);
      }
    } else if (inspectData && !isStreaming && modelArch === 'transformer') {
      handleRunInspect(currentLayer, newHead);
    }
  };

  // Token Chip Click Inspector: fetch single-step Level 2 attention detail with debounce
  const handleTokenClick = (stepNum: number) => {
    if (isStreaming) {
      setTokenClickMessage(
        `流式生成进行中 (当前第 ${currentStep} 步)。已为您聚焦该 Token；生成完成后可点击任意 Token 深度回溯状态全景。`
      );
      setTimeout(() => setTokenClickMessage(null), 4000);
      return;
    }

    if (!activeSessionId) return;

    if (debounceTimerRef.current) {
      clearTimeout(debounceTimerRef.current);
    }

    debounceTimerRef.current = setTimeout(async () => {
      setInspectedStep(stepNum);

      if (modelArch === 'mamba') {
        setHeatmapLoading(true);
        setHeatmapLoadingMessage(`正在提取 Step ${stepNum} 的 Mamba 递归状态摘要...`);
        try {
          const res = await fetch(
            `${API_BASE}/api/mamba/session/${activeSessionId}/state?step=${stepNum}&layer=${currentLayer}`
          );
          if (!res.ok) throw new Error(`拉取失败 (${res.status})`);
          const data: { state?: InternalState } = await res.json();
          if (data.state) {
            setMambaState(data.state);
            setMambaStates((prev) =>
              [...prev.filter((snapshot) => snapshot.step !== data.state!.step), data.state!].sort(
                (a, b) => a.step - b.step
              )
            );
          }
        } catch (err: any) {
          setError(err.message || '拉取 Mamba 状态失败');
        } finally {
          setHeatmapLoading(false);
        }
        return;
      }

      if (modelArch === 'rwkv') {
        setHeatmapLoading(true);
        setHeatmapLoadingMessage(`正在提取 Step ${stepNum} 隐状态详细矩阵...`);
        try {
          const res = await fetch(
            `${API_BASE}/api/session/${activeSessionId}/rwkv_state?step=${stepNum}&layer=${currentLayer}&head=${currentHead}`
          );
          if (!res.ok) throw new Error(`拉取失败 (${res.status})`);
          const data: RWKVStateResponse = await res.json();
          const unified = data.state;
          const stateMatrix =
            unified?.kind === 'recurrent_state' && Array.isArray(unified.matrix)
              ? (unified.matrix as number[][])
              : null;
          setRwkvModalMatrix(stateMatrix ?? (data.matrix as number[][]));
          setRwkvModalNorm(
            (unified?.kind === 'recurrent_state' ? unified.head_norms?.[currentHead] : undefined) ??
              data.head_norms?.[currentHead]
          );
          setIsRwkvModalOpen(true);
        } catch (err: any) {
          setError(err.message || '拉取 RWKV 状态矩阵失败');
        } finally {
          setHeatmapLoading(false);
        }
        return;
      }

      // Transformer branch
      setHeatmapLoading(true);
      setHeatmapLoadingMessage(`正在拉取 Step ${stepNum} 的注意力全景快照...`);
      try {
        const res = await fetch(
          `${API_BASE}/api/session/${activeSessionId}/attention?step=${stepNum}&layer=${currentLayer}&head=${currentHead}`
        );
        if (!res.ok) {
          const errJson = await res.json().catch(() => ({}));
          throw new Error(errJson.detail || `拉取失败 (${res.status})`);
        }
        const data: SessionAttentionResponse = await res.json();
        setHeatmapMatrix(data.full_matrix);
        setHeatmapTokens(data.tokens);
        setIncrementalRow(null);
      } catch (err: any) {
        setError(err.message || '拉取步注意力数据失败');
      } finally {
        setHeatmapLoading(false);
      }
    }, 150);
  };

  const handleMambaSelectStep = (step: number) => {
    const snapshot = mambaStates.find((item) => item.step === step);
    if (snapshot) {
      setMambaState(snapshot);
      setInspectedStep(step);
    }
  };

  // Computed timing statistics
  const avgArrivalDelta =
    timingMetrics.length > 1
      ? Math.round(
          (timingMetrics.slice(1).reduce((sum, m) => sum + m.arrivalDeltaMs, 0) /
            (timingMetrics.length - 1)) *
            10
        ) / 10
      : 0;
  const avgRenderDelta =
    timingMetrics.length > 1
      ? Math.round(
          (timingMetrics.slice(1).reduce((sum, m) => sum + m.renderDeltaMs, 0) /
            (timingMetrics.length - 1)) *
            10
        ) / 10
      : 0;
  const maxObservedBacklog = timingMetrics.reduce((max, m) => Math.max(max, m.queueBacklog), 0);

  // Status badge config
  const statusBadges: Record<
    StreamStatus,
    { label: string; bg: string; text: string; border: string; pulse?: boolean }
  > = {
    idle: { label: '空闲就绪', bg: 'bg-slate-800', text: 'text-slate-300', border: 'border-slate-700' },
    creating_session: {
      label: 'Prefill 会话初始化中...',
      bg: 'bg-indigo-950',
      text: 'text-indigo-300',
      border: 'border-indigo-800',
      pulse: true,
    },
    connecting: {
      label: 'WebSocket 连接握手中...',
      bg: 'bg-sky-950',
      text: 'text-sky-300',
      border: 'border-sky-800',
      pulse: true,
    },
    streaming: {
      label: '自回归流式生成中',
      bg: 'bg-emerald-950',
      text: 'text-emerald-300',
      border: 'border-emerald-700',
      pulse: true,
    },
    finished: { label: '流式生成已完成', bg: 'bg-blue-950', text: 'text-blue-300', border: 'border-blue-800' },
    stopped: { label: '已手动中止', bg: 'bg-amber-950', text: 'text-amber-300', border: 'border-amber-800' },
    error: { label: '生成异常中断', bg: 'bg-rose-950', text: 'text-rose-300', border: 'border-rose-800' },
  };
  const activeBadge = statusBadges[streamStatus];

  const knownDevice =
    modelMeta?.device ||
    Object.values(modelMetaByArch).find((meta) => meta?.device)?.device;
  const engineStatusLabel =
    engineStatus === 'ready'
      ? '已加载'
      : engineStatus === 'loading'
        ? '加载中'
        : engineStatus === 'busy'
          ? '后端忙碌,稍后重试'
          : engineStatus === 'error'
            ? '加载失败'
            : '未加载';
  const engineDotClass =
    engineStatus === 'ready'
      ? 'bg-emerald-400 animate-pulse'
      : engineStatus === 'loading'
        ? 'bg-sky-400 animate-pulse'
        : engineStatus === 'busy' || engineStatus === 'error'
          ? 'bg-rose-400'
          : 'bg-amber-400';

  const backendStatusLabel =
    backendStatus === 'connected'
      ? `已连接${knownDevice ? ` · ${knownDevice.toUpperCase()}` : ''}`
      : backendStatus === 'checking'
        ? '连接中...'
        : '无法连接后端';
  const backendDotClass =
    backendStatus === 'connected'
      ? 'bg-emerald-400 animate-pulse'
      : backendStatus === 'checking'
        ? 'bg-sky-400 animate-pulse'
        : 'bg-rose-400';

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      {/* Top Navbar */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-40 px-4 xl:px-6 py-3 flex items-center justify-between gap-4 flex-nowrap">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-9 h-9 shrink-0 rounded-lg bg-gradient-to-br from-indigo-500 via-purple-500 to-sky-500 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <Sparkles className="w-5 h-5 text-white" />
          </div>
          <div className="min-w-0">
            <h1 className="text-base font-bold tracking-tight text-white whitespace-nowrap">
              LLM 可解释性交互工坊
            </h1>
            <p className="text-[11px] text-slate-400 whitespace-nowrap">
              {modelArch === 'transformer'
                ? '混合注意力 · Canvas · 60 FPS'
                : modelArch === 'rwkv'
                  ? 'WKV 状态演化 · Level 2 探针'
                  : '递归状态 · conv_state / ssm_state'}
            </p>
          </div>
        </div>

        {/* Architecture Switcher Tabs */}
        <div className="flex items-center shrink-0 bg-slate-950 p-1 rounded-xl border border-slate-800 shadow-inner">
          <button
            onClick={() => handleArchSwitch('transformer')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-2 transition-all cursor-pointer ${
              !showConceptLab && modelArch === 'transformer'
                ? 'bg-indigo-600 text-white shadow-md shadow-indigo-600/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span className="whitespace-nowrap">Qwen3.5 混合</span>
          </button>
          <button
            onClick={() => handleArchSwitch('rwkv')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-2 transition-all cursor-pointer ${
              !showConceptLab && modelArch === 'rwkv'
                ? 'bg-gradient-to-r from-emerald-600 to-teal-600 text-white shadow-md shadow-emerald-600/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Activity className="w-3.5 h-3.5" />
            <span className="whitespace-nowrap">RWKV-7</span>
          </button>
          <button
            onClick={() => handleArchSwitch('mamba')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-2 transition-all cursor-pointer ${
              !showConceptLab && modelArch === 'mamba'
                ? 'bg-gradient-to-r from-cyan-600 to-blue-600 text-white shadow-md shadow-cyan-600/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Cpu className="w-3.5 h-3.5" />
            <span className="whitespace-nowrap">Mamba</span>
          </button>
          <button
            onClick={handleOpenConceptLab}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-2 transition-all cursor-pointer ${
              showConceptLab
                ? 'bg-gradient-to-r from-amber-600 to-rose-600 text-white shadow-md shadow-amber-600/30'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <FlaskConical className="w-3.5 h-3.5" />
            <span className="whitespace-nowrap">概念实验室</span>
          </button>
        </div>

        {/* Model Meta Badge */}
        <div className="flex items-center gap-3 text-xs shrink-0">
          <div
            className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800"
            title={
              modelMeta?.model_id
                ? `完整模型路径（已脱敏）: ${redactUserPath(modelMeta.model_id)}`
                : '模型尚未加载；首次生成或检查时加载'
            }
          >
            <Cpu className="w-3.5 h-3.5 text-sky-400" />
            <span className="font-mono text-sky-300 font-semibold whitespace-nowrap">
              {MODEL_DISPLAY_NAMES[modelArch]}
            </span>
            <span className="flex items-center gap-1 text-slate-300 font-mono text-[11px] whitespace-nowrap">
              <span className={`w-2 h-2 rounded-full ${engineDotClass}`} />
              {engineStatusLabel}
            </span>
          </div>

          <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800">
            <div className={`w-2 h-2 rounded-full ${backendDotClass}`} />
            <span className="text-slate-300 font-mono text-[11px] whitespace-nowrap">
              {backendStatusLabel}
            </span>
          </div>
        </div>
      </header>

      {/* Main Container */}
      {showConceptLab ? (
        <ConceptLab apiBase={API_BASE} />
      ) : (
        <main className="flex-1 max-w-7xl w-full mx-auto p-6 space-y-6">
        {/* Prompt Input & Control Card */}
        <section className="bg-slate-900/60 rounded-xl border border-slate-800/80 p-5 shadow-xl space-y-4">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <label className="text-sm font-semibold text-slate-200 flex items-center gap-2">
              <Sliders className="w-4 h-4 text-indigo-400" />
              <span>输入推理 Prompt</span>
            </label>

            <div className="flex items-center gap-2 text-xs text-slate-400 flex-wrap">
              <span>快捷预设:</span>
              {presets.map((preset) => (
                <button
                  key={preset.label}
                  onClick={() => setPrompt(preset.text)}
                  disabled={isStreaming}
                  className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors disabled:opacity-50"
                  title={preset.text}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex gap-3">
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              disabled={isStreaming}
              placeholder="请输入一段文本，支持单步 Forward Hook 抓取与自回归增量流式生成..."
              className="flex-1 bg-slate-950 border border-slate-800 rounded-lg p-3 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500 transition-colors resize-none font-sans disabled:opacity-60"
            />

            {/* Action Buttons */}
            <div className="flex flex-col gap-2 shrink-0">
              {!isStreaming ? (
                <button
                  onClick={handleStartStreaming}
                  disabled={!prompt.trim() || singleLoading}
                  className="px-5 py-2 rounded-lg bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 font-semibold text-white text-sm shadow-lg shadow-emerald-600/25 flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed transition-all"
                >
                  <Play className="w-4 h-4 fill-white" />
                  <span>流式生成 (WS)</span>
                </button>
              ) : (
                <button
                  onClick={handleStopStreaming}
                  className="px-5 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 font-semibold text-white text-sm shadow-lg shadow-rose-600/25 flex items-center justify-center gap-2 transition-all animate-pulse"
                >
                  <Square className="w-4 h-4 fill-white" />
                  <span>停止生成</span>
                </button>
              )}

              {modelArch === 'transformer' && (
                <button
                  onClick={() => handleRunInspect(currentLayer, currentHead)}
                  disabled={singleLoading || isStreaming || !prompt.trim()}
                  className="px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 font-medium text-slate-300 text-xs border border-slate-700 flex items-center justify-center gap-1.5 disabled:opacity-50 disabled:cursor-not-allowed transition-all"
                >
                  {singleLoading ? (
                    <>
                      <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                      <span>Hooking...</span>
                    </>
                  ) : (
                    <>
                      <Zap className="w-3.5 h-3.5 text-amber-400" />
                      <span>单步 Hook 分析</span>
                    </>
                  )}
                </button>
              )}
            </div>
          </div>

          {modelArch === 'mamba' && (
            <div className="text-[11px] text-amber-300/90 bg-amber-500/10 border border-amber-500/25 rounded-lg px-3 py-2">
              Mamba-130M 主要支持英文：该基座模型以英文语料为主，建议使用英文 prompt；中文输出质量可能较差。
            </div>
          )}

          {/* Quick max_new_tokens slider */}
          <div className="flex items-center gap-4 text-xs border-t border-slate-800/80 pt-3">
            <span className="text-slate-400">最大生成 Token 数 (max_new_tokens):</span>
            <input
              type="range"
              min={5}
              max={modelArch === 'mamba' ? 128 : 150}
              step={5}
              value={maxNewTokens}
              onChange={(e) => setMaxNewTokens(parseInt(e.target.value))}
              disabled={isStreaming}
              className="w-48 accent-emerald-500 bg-slate-800 rounded-lg cursor-pointer h-1.5"
            />
            <span className="font-mono text-emerald-400 font-bold bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
              {maxNewTokens} tokens
            </span>
            {modelArch === 'mamba' && (
              <>
                <span className="text-[10px] text-amber-300/90">
                  纯 PyTorch 参考路径：prompt ≤ 512 tokens，max_new_tokens ≤ 128
                </span>
                <span className="text-[10px] text-slate-500">
                  （无 mamba-ssm / causal-conv1d 加速，速度较慢）
                </span>
              </>
            )}
          </div>

          {error && (
            <div className="p-3 bg-rose-500/10 border border-rose-500/30 rounded-lg text-xs text-rose-300 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </section>

        {streamStatus === 'creating_session' && (
          <section className="bg-indigo-500/10 rounded-xl border border-indigo-500/30 p-4 shadow-lg" aria-live="polite">
            <div className="flex items-start gap-3">
              <RefreshCw className="w-5 h-5 text-indigo-300 animate-spin shrink-0 mt-0.5" />
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-3 text-xs">
                  <span className="font-semibold text-indigo-200">
                    正在加载模型并初始化会话...
                  </span>
                  <span className="font-mono text-[10px] text-indigo-300/80 whitespace-nowrap">
                    {MODEL_DISPLAY_NAMES[modelArch]} · {engineStatusLabel}
                  </span>
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-indigo-950">
                  <div className="h-full w-1/2 rounded-full bg-gradient-to-r from-indigo-500 via-sky-400 to-indigo-500 animate-pulse" />
                </div>
                <p className="mt-2 text-[10px] text-slate-400">
                  首次生成需要加载模型权重，可能等待 10-30 秒；加载完成后会自动开始生成，请勿重复点击。
                </p>
              </div>
            </div>
          </section>
        )}

        {/* AI Response Status Banner */}
        <section className="bg-slate-900/80 rounded-xl border border-slate-800 p-4 shadow-lg flex items-center justify-between flex-wrap gap-4">
          <div className="flex items-center gap-3">
            <div
              className={`px-3 py-1.5 rounded-lg border text-xs font-semibold flex items-center gap-2 ${activeBadge.bg} ${activeBadge.text} ${activeBadge.border}`}
            >
              <div
                className={`w-2 h-2 rounded-full ${activeBadge.pulse ? 'bg-current animate-ping' : 'bg-current'}`}
              />
              <span>{activeBadge.label}</span>
            </div>

            {/* Token Progress Counter */}
            <div className="text-xs flex items-center gap-1.5 px-3 py-1.5 bg-slate-950 rounded-lg border border-slate-800">
              <Activity className="w-3.5 h-3.5 text-sky-400" />
              <span className="text-slate-400">进度:</span>
              <span className="font-mono font-bold text-sky-300">
                {currentStep} / {maxNewTokens}
              </span>
              <span className="text-slate-500 text-[11px]">tokens</span>
            </div>

            {/* Queue Backlog Indicator */}
            <div className="text-xs flex items-center gap-1.5 px-3 py-1.5 bg-slate-950 rounded-lg border border-slate-800">
              <Gauge className="w-3.5 h-3.5 text-indigo-400" />
              <span className="text-slate-400">队列积压:</span>
              <span
                className={`font-mono font-bold ${
                  queueBacklog > 5 ? 'text-amber-400 animate-pulse' : 'text-slate-200'
                }`}
              >
                {queueBacklog}
              </span>
              <span className="text-slate-500 text-[11px]">tokens</span>
            </div>

            {/* Adaptive Pace Mode Badge */}
            <div
              className={`text-[11px] font-mono px-2.5 py-1 rounded-md border ${
                queueBacklog > 5
                  ? 'bg-amber-500/10 text-amber-300 border-amber-500/30'
                  : 'bg-slate-800 text-slate-400 border-slate-700'
              }`}
            >
              {queueBacklog > 5 ? '⚡ 追帧调速中 (15ms)' : '平稳调速 (~40ms)'}
            </div>
          </div>

          {/* Timing Stats in Banner */}
          <div className="flex items-center gap-4 text-xs font-mono text-slate-400">
            {latestMetric && (
              <>
                <div className="flex items-center gap-1">
                  <Clock className="w-3.5 h-3.5 text-emerald-400" />
                  <span>到帧: {latestMetric.arrivalDeltaMs}ms</span>
                </div>
                <div className="flex items-center gap-1">
                  <Activity className="w-3.5 h-3.5 text-sky-400" />
                  <span>渲染: {latestMetric.renderDeltaMs}ms</span>
                </div>
              </>
            )}
            <button
              onClick={() => setShowMetricsLog(!showMetricsLog)}
              className="text-xs text-indigo-400 hover:text-indigo-300 flex items-center gap-1 bg-indigo-500/10 px-2 py-1 rounded border border-indigo-500/20"
            >
              <span>{showMetricsLog ? '收起测速详情' : '展开测速详情'}</span>
              {showMetricsLog ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </button>
          </div>
        </section>

        {/* Real-time Metrics Inspector Panel (Collapsible) */}
        {showMetricsLog && (
          <section className="bg-slate-900/90 rounded-xl border border-slate-800 p-4 space-y-3 shadow-xl">
            <div className="flex items-center justify-between text-xs text-slate-300 border-b border-slate-800 pb-2">
              <span className="font-semibold flex items-center gap-1.5">
                <Gauge className="w-4 h-4 text-sky-400" />
                <span>流式渲染队列测速指标 (SmoothRenderPipeline Telemetry)</span>
              </span>
              <div className="flex items-center gap-4 font-mono text-[11px]">
                <span>
                  平均到达间隔: <b className="text-emerald-400">{avgArrivalDelta}ms</b>
                </span>
                <span>
                  平均消费间隔: <b className="text-sky-400">{avgRenderDelta}ms</b>
                </span>
                <span>
                  峰值队列积压: <b className="text-amber-400">{maxObservedBacklog}</b>
                </span>
              </div>
            </div>

            {/* Timing Table */}
            <div className="max-h-48 overflow-y-auto font-mono text-[11px] border border-slate-800/80 rounded bg-slate-950 p-2">
              {timingMetrics.length === 0 ? (
                <div className="text-slate-600 text-center py-4">
                  暂无测速记录，启动流式生成后将记录每步 token 时间间隔...
                </div>
              ) : (
                <table className="w-full text-left">
                  <thead>
                    <tr className="text-slate-500 border-b border-slate-800 text-[10px]">
                      <th className="py-1 px-2">Step</th>
                      <th className="py-1 px-2">Token</th>
                      <th className="py-1 px-2">到达间隔 (Δt Arrive)</th>
                      <th className="py-1 px-2">渲染间隔 (Δt Render)</th>
                      <th className="py-1 px-2">消费时积压</th>
                      <th className="py-1 px-2">生效调度策略</th>
                    </tr>
                  </thead>
                  <tbody>
                    {timingMetrics.slice(-20).map((m, index) => (
                      <tr key={`${m.step}-${index}`} className="border-b border-slate-900/60 hover:bg-slate-900/50">
                        <td className="py-0.5 px-2 text-slate-400">{m.step}</td>
                        <td className="py-0.5 px-2 text-sky-300 font-bold">
                          {m.token.replace(/\n/g, '\\n').replace(/ /g, '␣')}
                        </td>
                        <td className="py-0.5 px-2 text-emerald-400">{m.arrivalDeltaMs} ms</td>
                        <td className="py-0.5 px-2 text-sky-400">{m.renderDeltaMs} ms</td>
                        <td className="py-0.5 px-2">
                          <span
                            className={`px-1 rounded ${
                              m.queueBacklog > 5
                                ? 'bg-amber-500/20 text-amber-300 font-bold'
                                : 'text-slate-400'
                            }`}
                          >
                            {m.queueBacklog}
                          </span>
                        </td>
                        <td className="py-0.5 px-2 text-slate-400">
                          {m.renderIntervalUsed === 15 ? (
                            <span className="text-amber-400 font-semibold">⚡ 加速 15ms</span>
                          ) : (
                            <span className="text-slate-400">常规 40ms</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </section>
        )}

        {/* Live Streaming Generated Text Display */}
        <section className="bg-slate-900/60 rounded-xl border border-slate-800/80 p-5 shadow-xl space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-400 border-b border-slate-800 pb-2">
            <span className="font-semibold text-slate-200 flex items-center gap-1.5">
              <Activity className="w-4 h-4 text-emerald-400" />
              <span>自回归增量生成文本 (Live Token Stream):</span>
            </span>
            <span className="font-mono text-[11px] text-slate-500">已生成 {currentStep} tokens</span>
          </div>

          <div className="bg-slate-950 rounded-lg p-4 font-mono text-sm leading-relaxed border border-slate-800 min-h-[90px] max-h-56 overflow-y-auto">
            <span className="text-slate-500">{prompt}</span>
            {tokenList.length > 0 ? (
              tokenList.map((t, index) => (
                <span
                  key={`${t.step}-${index}`}
                  onClick={() => handleTokenClick(t.step)}
                  className={`cursor-pointer px-0.5 rounded transition-all inline-block ${
                    inspectedStep === t.step
                      ? 'bg-sky-500/30 text-sky-200 ring-1 ring-sky-400 font-bold'
                      : 'hover:bg-slate-800 hover:text-emerald-200 text-emerald-300 font-semibold'
                  }`}
                  title={
                    modelArch === 'transformer'
                      ? `点击查看 Step ${t.step} [${t.token.replace(/\n/g, '\\n')}] 注意力矩阵快照`
                      : modelArch === 'rwkv'
                        ? `点击下钻查看 Step ${t.step} [${t.token.replace(/\n/g, '\\n')}] 64x64 隐状态矩阵`
                        : `点击查看 Step ${t.step} [${t.token.replace(/\n/g, '\\n')}] Mamba 递归状态摘要`
                  }
                >
                  {t.token}
                </span>
              ))
            ) : (
              <span className="text-emerald-300 font-semibold ml-1">{generatedText}</span>
            )}
            {isStreaming && (
              <span className="inline-block w-2 h-4 bg-emerald-400 ml-1 animate-pulse align-middle" />
            )}
            {!generatedText && !isStreaming && (
              <span className="text-slate-600 text-xs italic ml-2">
                {modelArch === 'transformer'
                  ? '(点击"流式生成 (WS)"体验自回归增量生成与双层 Canvas 动态热力图...)'
                  : modelArch === 'rwkv'
                    ? '(点击"流式生成 (WS)"体验 RWKV-7 隐藏状态模长与差分时序瀑布流...)'
                    : '(点击"流式生成 (WS)"查看 Mamba conv_state / ssm_state 逐层状态摘要...)'}
              </span>
            )}
            <div ref={textEndRef} />
          </div>

          {tokenClickMessage && (
            <div className="p-2 bg-indigo-500/10 border border-indigo-500/30 rounded text-xs text-indigo-300 animate-fade-in flex items-center gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-indigo-400" />
              <span>{tokenClickMessage}</span>
            </div>
          )}
        </section>

        {/* Two Columns: Visualizer and Controls */}
        <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left 2 Cols: Dual-Canvas Incremental Heatmap or RWKV Dual-Ribbon Waterfall */}
          <div className="lg:col-span-2 space-y-4">
            {modelArch === 'transformer' ? (
              heatmapMatrix ? (
                <AttentionHeatmap
                  matrix={heatmapMatrix}
                  tokens={heatmapTokens}
                  layer={currentLayer}
                  head={currentHead}
                  incrementalRow={incrementalRow}
                  isStreaming={isStreaming}
                  isLoading={heatmapLoading}
                  loadingMessage={heatmapLoadingMessage}
                />
              ) : (
                <div className="h-96 rounded-xl border border-dashed border-slate-800 flex flex-col items-center justify-center text-slate-500 space-y-3 p-6 text-center">
                  <div className="w-12 h-12 rounded-full bg-slate-900 flex items-center justify-center text-slate-600 border border-slate-800">
                    <Layers className="w-6 h-6" />
                  </div>
                  <div>
                    <p className="text-sm text-slate-300 font-medium">Attention 热力图就绪</p>
                    <p className="text-xs text-slate-500 mt-1">
                      点击"流式生成 (WS)"或"单步 Hook 分析"，Canvas 将实时展现自回归注意力矩阵！
                    </p>
                  </div>
                </div>
              )
            ) : modelArch === 'rwkv' ? (
              /* RWKV Mode: Waterfall or Empty State */
              rwkvSummaries.length > 0 || rwkvIncrementalRow || isStreaming ? (
                <RWKVWaterfall
                  layer={currentLayer}
                  head={currentHead}
                  tokens={rwkvTokens}
                  initialSummaries={rwkvSummaries}
                  initialDeltas={rwkvDeltas}
                  incrementalRow={rwkvIncrementalRow}
                  isStreaming={isStreaming}
                  isLoading={heatmapLoading}
                  loadingMessage={heatmapLoadingMessage}
                  onStepClick={handleTokenClick}
                  inspectedStep={inspectedStep}
                />
              ) : (
                <div className="h-96 rounded-xl border border-dashed border-slate-800 flex flex-col items-center justify-center text-slate-500 space-y-3 p-6 text-center">
                  <div className="w-12 h-12 rounded-full bg-slate-900 flex items-center justify-center text-emerald-400/80 border border-slate-800">
                    <Activity className="w-6 h-6" />
                  </div>
                  <div>
                    <p className="text-sm text-slate-300 font-medium">RWKV-7 状态瀑布流就绪</p>
                    <p className="text-xs text-slate-500 mt-1">
                      点击"流式生成 (WS)"，Canvas 将实时展现 16 头隐藏状态能量演化与单步差分！
                    </p>
                  </div>
                </div>
              )
            ) : (
              <MambaStatePanel
                state={mambaState}
                states={mambaStates}
                currentLayer={currentLayer}
                inspectedStep={inspectedStep}
                onSelectStep={handleMambaSelectStep}
                isLoading={heatmapLoading}
                loadingMessage={heatmapLoadingMessage}
              />
            )}
          </div>

          {/* Right 1 Col: Selector & Real-Time Top-K Bar Chart */}
          <div className="space-y-4">
            <LayerHeadSelector
              numLayers={modelMeta?.num_layers || STATIC_MODEL_STRUCTURE[modelArch].numLayers}
              numHeads={
                modelMeta?.num_heads ??
                STATIC_MODEL_STRUCTURE[modelArch].numHeads
              }
              showHead={modelArch !== 'mamba'}
              currentLayer={currentLayer}
              currentHead={currentHead}
              onLayerChange={handleLayerChange}
              onHeadChange={handleHeadChange}
              temperature={temperature}
              onTemperatureChange={setTemperature}
              topK={topK}
              onTopKChange={setTopK}
              repetitionPenalty={repetitionPenalty}
              onRepetitionPenaltyChange={setRepetitionPenalty}
              fullAttnLayers={
                modelArch === 'transformer'
                  ? modelMeta?.full_attn_layers ?? [...STATIC_MODEL_STRUCTURE.transformer.fullAttnLayers]
                  : undefined
              }
              disabled={isStreaming || singleLoading}
              isStreaming={isStreaming}
              modelType={modelArch}
            />

            {/* Show Top-K Candidates from either live stream or single step */}
            {streamTopK.length > 0 && streamNextToken ? (
              <TopKBarChart candidates={streamTopK} nextToken={streamNextToken} />
            ) : inspectData ? (
              <TopKBarChart candidates={inspectData.top_k_candidates} nextToken={inspectData.next_token} />
            ) : null}
          </div>
        </section>
        </main>
      )}

      {/* RWKV Level 2 State Inspection Modal */}
      {isRwkvModalOpen && rwkvModalMatrix && (
        <RWKVStateModal
          isOpen={isRwkvModalOpen}
          onClose={() => setIsRwkvModalOpen(false)}
          step={inspectedStep ?? 0}
          layer={currentLayer}
          head={currentHead}
          token={tokenList.find((t) => t.step === inspectedStep)?.token}
          matrix={rwkvModalMatrix}
          headNorm={rwkvModalNorm}
        />
      )}

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-slate-900/40 py-3 text-center text-xs text-slate-500">
        传智杯 Vibe Coding 挑战赛 • LLM 可解释性交互工坊 • 模块解耦架构
      </footer>
    </div>
  );
}

export default App;
