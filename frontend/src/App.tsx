import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  BrainCircuit,
  PanelLeft,
  PanelRight,
  RotateCcw,
  Settings,
  Workflow,
  X,
} from 'lucide-react';
import {
  askQuestionLive,
  clearAllDocuments,
  clearQAHistory,
  deleteDocument,
  fetchDocumentChunks,
  fetchDocuments,
  fetchExecutionDetail,
  fetchExecutions,
  fetchHealth,
  fetchQAHistory,
  fetchUploadJob,
  loadSampleCorpus,
  pasteDocumentText,
  resetSettings,
  subscribeExecutionStream,
  updateSettings,
  uploadFilesWithProgress,
} from './api';
import { ChatPanel } from './components/ChatPanel';
import { LeftSidebar } from './components/LeftSidebar';
import { LiveProcessPage } from './components/live/LiveProcessPage';
import { RightInspector } from './components/RightInspector';
import type {
  ChatTurn,
  CorpusStatus,
  DocumentChunkItem,
  DocumentSummary,
  EngineSettings,
  ExecutionDetail,
  ExecutionSummary,
  HealthResponse,
  UploadJobStatus,
} from './types';

const DEFAULT_SETTINGS: EngineSettings = {
  model_name: 'openai/gpt-oss-20b',
  answer_temperature: 0.0,
  sc_temperature: 0.7,
  retriever_method: 'bm25',
  theta_fast: 0.8,
  theta_gap: 0.6,
  theta_abs: 0.4,
  theta_contradiction: 0.8,
  theta_s: 0.5,
  theta_c: 0.5,
  verification_mode: 'safe',
  max_reasoning_hops: 4,
  max_sc_samples: 5,
  max_pool_size: 15,
  max_llm_calls: 12,
  max_nli_ops: 40,
  max_wall_clock_s: 60.0,
  use_cache: true,
};

const EMPTY_CORPUS: CorpusStatus = {
  documents: [],
  total_docs: 0,
  total_chunks: 0,
  total_words: 0,
  retriever_method: 'bm25',
  index_ready: false,
};

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [corpus, setCorpus] = useState<CorpusStatus>(EMPTY_CORPUS);
  const [settings, setSettings] = useState<EngineSettings>(DEFAULT_SETTINGS);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);

  const [uploadJob, setUploadJob] = useState<UploadJobStatus | null>(null);
  const [uploadTransferPct, setUploadTransferPct] = useState(0);
  const [isUploading, setIsUploading] = useState(false);
  const [isAsking, setIsAsking] = useState(false);
  const [isUpdatingSettings, setIsUpdatingSettings] = useState(false);
  const [bannerError, setBannerError] = useState<string | null>(null);

  const [inspectedDoc, setInspectedDoc] = useState<{
    doc: DocumentSummary;
    chunks: DocumentChunkItem[];
  } | null>(null);

  // Active page & live execution visualization state
  const [activePage, setActivePage] = useState<'workspace' | 'live'>('workspace');
  const [executions, setExecutions] = useState<ExecutionSummary[]>([]);
  const [executionDetails, setExecutionDetails] = useState<Record<string, ExecutionDetail>>({});
  const [activeExecutionId, setActiveExecutionId] = useState<string | null>(null);
  const streamCleanupRef = useRef<(() => void) | null>(null);

  // Model & Temperature Settings modal
  const [modelSettingsOpen, setModelSettingsOpen] = useState(false);
  const [draftModelName, setDraftModelName] = useState(DEFAULT_SETTINGS.model_name);
  const [draftAnswerTemp, setDraftAnswerTemp] = useState(DEFAULT_SETTINGS.answer_temperature);
  const [draftScTemp, setDraftScTemp] = useState(DEFAULT_SETTINGS.sc_temperature);

  // Mobile/tablet responsive drawers & expanded trace modal
  const [mobileLeftOpen, setMobileLeftOpen] = useState(false);
  const [mobileRightOpen, setMobileRightOpen] = useState(false);
  const [traceModalOpen, setTraceModalOpen] = useState(false);
  const [inspectorPulse, setInspectorPulse] = useState(false);

  const pollTimerRef = useRef<number | null>(null);

  const triggerInspectorPulse = useCallback(() => {
    setInspectorPulse(true);
    window.setTimeout(() => setInspectorPulse(false), 600);
  }, []);

  const loadInitialState = useCallback(async () => {
    try {
      const [h, c, hist, execList] = await Promise.all([
        fetchHealth(),
        fetchDocuments(),
        fetchQAHistory(),
        fetchExecutions(),
      ]);
      setHealth(h);
      setSettings(h.settings);
      setDraftModelName(h.settings.model_name);
      setDraftAnswerTemp(h.settings.answer_temperature);
      setDraftScTemp(h.settings.sc_temperature);
      setCorpus(c);
      if (execList?.items) {
        setExecutions(execList.items);
        if (execList.items.length > 0) {
          setActiveExecutionId((prev) => prev || execList.items[0].execution_id);
        }
      }
      if (hist.items && hist.items.length > 0) {
        const loadedTurns: ChatTurn[] = hist.items.map((item) => ({
          id: item.question_id,
          executionId: (item as { execution_id?: string }).execution_id || item.question_id,
          question: item.question,
          status: 'done',
          trace: item,
        }));
        setTurns(loadedTurns);
        setSelectedTurnId(loadedTurns[loadedTurns.length - 1].id);
      }
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Unable to reach E-RAG backend API.');
    }
  }, []);

  useEffect(() => {
    loadInitialState();
    return () => {
      if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
      if (streamCleanupRef.current !== null) streamCleanupRef.current();
    };
  }, [loadInitialState]);

  useEffect(() => {
    if (!traceModalOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setTraceModalOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [traceModalOpen]);

  const handleUploadFiles = async (files: File[]) => {
    if (files.length === 0) return;
    setBannerError(null);
    setIsUploading(true);
    setUploadTransferPct(5);
    setUploadJob(null);

    try {
      const initialJob = await uploadFilesWithProgress(files, (pct) => {
        setUploadTransferPct(Math.max(5, Math.min(25, Math.round(pct * 0.25))));
      });
      setUploadJob(initialJob);

      if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = window.setInterval(async () => {
        try {
          const status = await fetchUploadJob(initialJob.job_id);
          setUploadJob(status);
          if (status.done) {
            if (pollTimerRef.current !== null) {
              window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
            }
            setIsUploading(false);
            if (status.corpus) {
              setCorpus(status.corpus);
            } else {
              const latest = await fetchDocuments();
              setCorpus(latest);
            }
            if (status.error) {
              setBannerError(status.error);
            }
          }
        } catch (err) {
          if (pollTimerRef.current !== null) {
            window.clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          }
          setIsUploading(false);
          setBannerError(err instanceof Error ? err.message : 'Error polling upload status.');
        }
      }, 150);
    } catch (err) {
      setIsUploading(false);
      setBannerError(err instanceof Error ? err.message : 'File upload failed.');
    }
  };

  const handleLoadSample = async () => {
    setBannerError(null);
    setIsUploading(true);
    try {
      const updated = await loadSampleCorpus();
      setCorpus(updated);
      setUploadJob({
        job_id: 'sample',
        stage: 'completed',
        percent: 100,
        current_file: null,
        processed_files: updated.total_docs,
        total_files: updated.total_docs,
        chunks_created: updated.total_chunks,
        message: `Loaded sample corpus (${updated.total_docs} files, ${updated.total_chunks} chunks).`,
        done: true,
        error: null,
        added_documents: updated.documents,
        corpus: updated,
      });
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to load sample corpus.');
    } finally {
      setIsUploading(false);
    }
  };

  const handlePasteText = async (payload: {
    title?: string;
    content: string;
    format: 'txt' | 'md' | 'json' | 'csv';
  }): Promise<boolean> => {
    setBannerError(null);
    setIsUploading(true);
    try {
      const updated = await pasteDocumentText(payload);
      setCorpus(updated);
      const latestDoc = updated.documents[updated.documents.length - 1];
      setUploadJob({
        job_id: `paste_${Date.now()}`,
        stage: 'completed',
        percent: 100,
        current_file: latestDoc?.filename || null,
        processed_files: 1,
        total_files: 1,
        chunks_created: latestDoc?.chunk_count || updated.total_chunks,
        message: `Indexed pasted text (${latestDoc?.filename || 'text'}) into ${latestDoc?.chunk_count || 1} chunk(s).`,
        done: true,
        error: null,
        added_documents: latestDoc ? [latestDoc] : [],
        corpus: updated,
      });
      return true;
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to index pasted text.');
      return false;
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteDoc = async (docId: string) => {
    setBannerError(null);
    try {
      const updated = await deleteDocument(docId);
      setCorpus(updated);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to remove document.');
    }
  };

  const handleClearDocs = async () => {
    setBannerError(null);
    try {
      const updated = await clearAllDocuments(false);
      setCorpus(updated);
      setUploadJob(null);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to clear documents.');
    }
  };

  const handleInspectChunks = async (doc: DocumentSummary) => {
    try {
      const res = await fetchDocumentChunks(doc.doc_id);
      setInspectedDoc({ doc, chunks: res.chunks });
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to load document chunks.');
    }
  };

  const handleUpdateSettings = async (partial: Partial<EngineSettings>) => {
    setBannerError(null);
    setIsUpdatingSettings(true);
    try {
      const updated = await updateSettings(partial);
      setSettings(updated);
      setDraftModelName(updated.model_name);
      setDraftAnswerTemp(updated.answer_temperature);
      setDraftScTemp(updated.sc_temperature);
      setHealth((prev) => (prev ? { ...prev, model_name: updated.model_name, settings: updated } : prev));
      const updatedCorpus = await fetchDocuments();
      setCorpus(updatedCorpus);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to update settings.');
    } finally {
      setIsUpdatingSettings(false);
    }
  };

  const handleResetSettings = async () => {
    setBannerError(null);
    setIsUpdatingSettings(true);
    try {
      const updated = await resetSettings();
      setSettings(updated);
      setDraftModelName(updated.model_name);
      setDraftAnswerTemp(updated.answer_temperature);
      setDraftScTemp(updated.sc_temperature);
      setHealth((prev) => (prev ? { ...prev, model_name: updated.model_name, settings: updated } : prev));
      const updatedCorpus = await fetchDocuments();
      setCorpus(updatedCorpus);
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to reset settings.');
    } finally {
      setIsUpdatingSettings(false);
    }
  };

  const handleAsk = async (question: string) => {
    const tempId = `turn_${Date.now()}`;
    const loadingTurn: ChatTurn = { id: tempId, question, status: 'loading' };
    setTurns((prev) => [...prev, loadingTurn]);
    setSelectedTurnId(tempId);
    setIsAsking(true);
    setBannerError(null);

    try {
      const liveStart = await askQuestionLive(question);
      const execId = liveStart.execution_id;

      setTurns((prev) =>
        prev.map((t) => (t.id === tempId ? { ...t, executionId: execId } : t))
      );

      const initialDetail: ExecutionDetail = {
        execution_id: execId,
        question,
        retriever_method: settings.retriever_method,
        model_name: health?.model_name || 'openai/gpt-oss-20b',
        created_at: new Date().toISOString(),
        status: 'running',
        event_count: 0,
        final_answer: null,
        abstained: null,
        answer_confidence: null,
        total_hops: null,
        wall_clock_ms: null,
        stop_reason: null,
        error: null,
        events: [],
        trace: null,
      };
      setExecutionDetails((prev) => ({ ...prev, [execId]: initialDetail }));
      setExecutions((prev) => [initialDetail, ...prev]);
      setActiveExecutionId(execId);

      if (streamCleanupRef.current) {
        streamCleanupRef.current();
      }
      streamCleanupRef.current = subscribeExecutionStream(execId, {
        onEvent: (ev) => {
          setExecutionDetails((prev) => {
            const existing = prev[execId];
            if (!existing) return prev;
            if (existing.events.some((e) => e.seq === ev.seq)) return prev;
            return {
              ...prev,
              [execId]: {
                ...existing,
                event_count: existing.events.length + 1,
                events: [...existing.events, ev],
              },
            };
          });
        },
        onComplete: (trace) => {
          setExecutionDetails((prev) => {
            const existing = prev[execId];
            if (!existing) return prev;
            return {
              ...prev,
              [execId]: {
                ...existing,
                status: 'completed',
                final_answer: trace.final_answer,
                abstained: trace.abstained,
                answer_confidence: trace.epistemic_state.answer_confidence,
                total_hops: trace.total_hops,
                wall_clock_ms: trace.budget_trace.wall_clock_ms,
                stop_reason: trace.stop_reason,
                trace,
              },
            };
          });
          setExecutions((prev) =>
            prev.map((ex) =>
              ex.execution_id === execId
                ? {
                    ...ex,
                    status: 'completed',
                    final_answer: trace.final_answer,
                    abstained: trace.abstained,
                    answer_confidence: trace.epistemic_state.answer_confidence,
                    total_hops: trace.total_hops,
                    wall_clock_ms: trace.budget_trace.wall_clock_ms,
                    stop_reason: trace.stop_reason,
                  }
                : ex
            )
          );
          setTurns((prev) =>
            prev.map((t) =>
              t.id === tempId
                ? { id: trace.question_id, executionId: execId, question, status: 'done', trace }
                : t
            )
          );
          setSelectedTurnId(trace.question_id);
          setIsAsking(false);
          fetchHealth().then(setHealth).catch(() => {});
        },
        onError: (errMsg) => {
          setExecutionDetails((prev) => {
            const existing = prev[execId];
            if (!existing) return prev;
            return {
              ...prev,
              [execId]: { ...existing, status: 'failed', error: errMsg },
            };
          });
          setExecutions((prev) =>
            prev.map((ex) =>
              ex.execution_id === execId ? { ...ex, status: 'failed', error: errMsg } : ex
            )
          );
          setTurns((prev) =>
            prev.map((t) =>
              t.id === tempId ? { ...t, status: 'error', error: errMsg } : t
            )
          );
          setIsAsking(false);
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Question answering failed.';
      setTurns((prev) =>
        prev.map((t) => (t.id === tempId ? { ...t, status: 'error', error: msg } : t))
      );
      setIsAsking(false);
    }
  };

  const handleOpenLiveArchitecture = async (executionId?: string) => {
    const targetId = executionId || activeExecutionId || executions[0]?.execution_id || null;
    if (targetId) {
      setActiveExecutionId(targetId);
      if (!executionDetails[targetId]) {
        try {
          const detail = await fetchExecutionDetail(targetId);
          setExecutionDetails((prev) => ({ ...prev, [targetId]: detail }));
        } catch {
          // ignore if unavailable
        }
      }
    }
    setActivePage('live');
  };

  const handleClearChat = async () => {
    try {
      await clearQAHistory();
    } catch {
      // ignore
    }
    setTurns([]);
    setSelectedTurnId(null);
    setExecutions([]);
    setExecutionDetails({});
    setActiveExecutionId(null);
  };

  const selectedTurn = turns.find((t) => t.id === selectedTurnId) || null;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-slate-50 text-slate-900">
      {/* Top Navigation Bar */}
      <header className="flex h-13 shrink-0 items-center justify-between border-b border-blue-100 bg-white px-4 shadow-2xs z-20">
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => setMobileLeftOpen(!mobileLeftOpen)}
            className="lg:hidden p-1.5 rounded-lg border border-blue-100 text-slate-600 hover:bg-blue-50"
            title="Toggle documents sidebar"
          >
            <PanelLeft className="h-4 w-4" />
          </button>

          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-xl bg-gradient-to-br from-blue-600 to-sky-500 text-white flex items-center justify-center shadow-xs">
              <BrainCircuit className="h-4.5 w-4.5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-tight text-slate-900">
                  E-RAG Adaptive
                </h1>
                <span className="hidden sm:inline-flex items-center rounded-full bg-blue-50 border border-blue-200 px-2 py-0.5 text-[10px] font-semibold text-blue-700">
                  Live Research Demo
                </span>
              </div>
              <p className="hidden md:block text-[11px] text-slate-500">
                Enhanced Retrieval-Augmented Generation · Epistemic Belief Graph & Selective Natural Language Inference
              </p>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() =>
              activePage === 'live'
                ? setActivePage('workspace')
                : handleOpenLiveArchitecture()
            }
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition-colors ${
              activePage === 'live'
                ? 'border-blue-600 bg-blue-600 text-white shadow-xs'
                : 'border-blue-200 bg-blue-50/70 text-blue-700 hover:bg-blue-100'
            }`}
          >
            <Workflow className="h-3.5 w-3.5" />
            Live Architecture
            {isAsking && (
              <span className="h-2 w-2 rounded-full bg-emerald-400 animate-ping" />
            )}
          </button>

          <div className="hidden sm:flex items-center gap-2 rounded-full border border-blue-100 bg-blue-50/50 px-3 py-1 text-[11px] text-slate-700">
            <Activity className="h-3.5 w-3.5 text-blue-600" />
            <span>
              Language Model: <strong>{settings.model_name || health?.model_name || 'openai/gpt-oss-20b'}</strong>
            </span>
            <span className="text-slate-300">|</span>
            <span className="font-mono text-slate-600">
              Temp: {settings.answer_temperature.toFixed(2)}
            </span>
            <span className="text-slate-300">|</span>
            <span
              className={
                health === null
                  ? 'text-rose-700 font-semibold'
                  : health.groq_configured
                  ? 'text-emerald-700 font-semibold'
                  : 'text-amber-700 font-semibold'
              }
            >
              {health === null
                ? 'Backend Offline'
                : health.groq_configured
                ? 'Groq Ready'
                : 'API Key Missing'}
            </span>
          </div>

          <button
            type="button"
            onClick={() => {
              setDraftModelName(settings.model_name);
              setDraftAnswerTemp(settings.answer_temperature);
              setDraftScTemp(settings.sc_temperature);
              setModelSettingsOpen(true);
            }}
            className="inline-flex items-center gap-1.5 rounded-xl border border-blue-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-blue-50 hover:text-blue-700 transition-colors"
            title="Configure Language Model & Temperature"
          >
            <Settings className="h-3.5 w-3.5 text-blue-600" />
            <span className="hidden sm:inline">Settings</span>
          </button>

          {activePage === 'workspace' && (
            <button
              type="button"
              onClick={() => setMobileRightOpen(!mobileRightOpen)}
              className="xl:hidden inline-flex items-center gap-1 rounded-lg border border-blue-100 bg-blue-50/50 px-2.5 py-1.5 text-xs font-medium text-blue-700 hover:bg-blue-100/70"
              title="Toggle trace inspector"
            >
              <PanelRight className="h-4 w-4" />
              <span className="hidden sm:inline">Inspector</span>
            </button>
          )}
        </div>
      </header>

      {/* Error Toast Banner */}
      {bannerError && (
        <div className="flex items-center justify-between bg-rose-50 border-b border-rose-200 px-4 py-2 text-xs text-rose-800">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 text-rose-600 shrink-0" />
            <span>{bannerError}</span>
          </div>
          <button
            type="button"
            onClick={() => setBannerError(null)}
            className="p-0.5 rounded hover:bg-rose-100"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Main Content: Live Architecture Page OR 3-Column Workspace */}
      {activePage === 'live' ? (
        <LiveProcessPage
          executions={executions}
          activeExecution={activeExecutionId ? executionDetails[activeExecutionId] || null : null}
          onSelectExecution={(id) => handleOpenLiveArchitecture(id)}
          onBackToChat={() => setActivePage('workspace')}
        />
      ) : (
        <div className="relative flex flex-1 min-h-0 overflow-hidden">
          {/* Mobile drawer backdrop */}
          {(mobileLeftOpen || mobileRightOpen) && (
            <div
              onClick={() => {
                setMobileLeftOpen(false);
                setMobileRightOpen(false);
              }}
              className="fixed inset-0 top-13 z-20 bg-slate-900/30 xl:hidden"
            />
          )}

          {/* Left Sidebar (Desktop fixed, Mobile drawer) */}
          <div
            className={`${
              mobileLeftOpen ? 'fixed top-13 bottom-0 left-0 z-30 w-80 shadow-xl' : 'hidden'
            } lg:static lg:block lg:w-80 xl:w-84 shrink-0 h-full`}
          >
            <LeftSidebar
              corpus={corpus}
              settings={settings}
              uploadJob={uploadJob}
              uploadTransferPct={uploadTransferPct}
              isUploading={isUploading}
              isUpdatingSettings={isUpdatingSettings}
              onUploadFiles={handleUploadFiles}
              onPasteText={handlePasteText}
              onLoadSample={handleLoadSample}
              onDeleteDoc={handleDeleteDoc}
              onClearDocs={handleClearDocs}
              onInspectChunks={handleInspectChunks}
              onUpdateSettings={handleUpdateSettings}
              onResetSettings={handleResetSettings}
              inspectedDoc={inspectedDoc}
              onCloseInspect={() => setInspectedDoc(null)}
            />
          </div>

          {/* Center ChatGPT-style QA Panel */}
          <div className="flex-1 min-w-0 h-full">
            <ChatPanel
              corpus={corpus}
              turns={turns}
              selectedTurnId={selectedTurnId}
              isAsking={isAsking}
              groqConfigured={health?.groq_configured ?? true}
              onAsk={handleAsk}
              onSelectTurn={(id) => {
                setSelectedTurnId(id);
                triggerInspectorPulse();
                setMobileRightOpen(true);
              }}
              onInspectTrace={(id) => {
                setSelectedTurnId(id);
                triggerInspectorPulse();
                setTraceModalOpen(true);
              }}
              onViewLiveProcess={(execId) => handleOpenLiveArchitecture(execId)}
              onClearChat={handleClearChat}
            />
          </div>

          {/* Right Research Trace Inspector */}
          <div
            className={`${
              mobileRightOpen ? 'fixed top-13 bottom-0 right-0 z-30 w-[92vw] sm:w-[440px] shadow-xl' : 'hidden'
            } xl:static xl:block xl:w-[440px] 2xl:w-[480px] shrink-0 h-full`}
          >
            <RightInspector
              trace={selectedTurn?.trace || null}
              highlightPulse={inspectorPulse}
              isExpanded={traceModalOpen}
              onToggleExpand={() => {
                if (selectedTurn?.trace) setTraceModalOpen((v) => !v);
              }}
              onClose={mobileRightOpen ? () => setMobileRightOpen(false) : undefined}
            />
          </div>
        </div>
      )}

      {/* Expanded Full-Width Epistemic Trace Modal */}
      {traceModalOpen && selectedTurn?.trace && (
        <div
          onClick={() => setTraceModalOpen(false)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 backdrop-blur-[1px] p-3 sm:p-6"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-5xl h-[88vh] rounded-2xl overflow-hidden shadow-2xl border border-blue-200 bg-white"
          >
            <RightInspector
              trace={selectedTurn.trace}
              isExpanded={true}
              onToggleExpand={() => setTraceModalOpen(false)}
              onClose={() => setTraceModalOpen(false)}
            />
          </div>
        </div>
      )}

      {/* Language Model & Temperature Settings Modal */}
      {modelSettingsOpen && (
        <div
          onClick={() => setModelSettingsOpen(false)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 backdrop-blur-[1px] p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-md rounded-2xl border border-blue-200 bg-white shadow-2xl overflow-hidden"
          >
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-blue-100 bg-gradient-to-r from-blue-50/80 to-white">
              <div className="flex items-center gap-2">
                <Settings className="h-4 w-4 text-blue-600" />
                <h3 className="text-sm font-bold text-slate-900">
                  Language Model & Temperature Settings
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setModelSettingsOpen(false)}
                className="p-1 rounded-lg text-slate-500 hover:bg-white hover:text-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <form
              onSubmit={async (e) => {
                e.preventDefault();
                await handleUpdateSettings({
                  model_name: draftModelName.trim() || DEFAULT_SETTINGS.model_name,
                  answer_temperature: draftAnswerTemp,
                  sc_temperature: draftScTemp,
                });
                setModelSettingsOpen(false);
              }}
              className="p-5 space-y-4 text-xs"
            >
              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="font-semibold text-slate-800">Groq Language Model Name</label>
                  <span className="text-[10.5px] text-slate-500">
                    Default: <code>openai/gpt-oss-20b</code>
                  </span>
                </div>
                <input
                  type="text"
                  value={draftModelName}
                  onChange={(e) => setDraftModelName(e.target.value)}
                  placeholder="openai/gpt-oss-20b"
                  className="w-full rounded-xl border border-blue-200 bg-slate-50/60 px-3 py-2 text-xs font-mono text-slate-900 focus:border-blue-500 focus:bg-white focus:outline-none"
                />
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {[
                    'openai/gpt-oss-20b',
                    'llama-3.3-70b-versatile',
                    'llama-3.1-8b-instant',
                    'meta-llama/llama-4-scout-17b-16e-instruct',
                  ].map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => setDraftModelName(preset)}
                      className={`rounded-lg border px-2 py-0.5 text-[10.5px] font-mono transition-colors ${
                        draftModelName === preset
                          ? 'border-blue-500 bg-blue-50 text-blue-700 font-semibold'
                          : 'border-slate-200 bg-white text-slate-600 hover:border-blue-300'
                      }`}
                    >
                      {preset}
                    </button>
                  ))}
                </div>
              </div>

              <div className="rounded-xl border border-blue-100 bg-blue-50/30 p-3 space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="font-semibold text-slate-800">
                    Answering Temperature (After Retrieval)
                  </label>
                  <span className="font-mono font-bold text-blue-700">
                    {draftAnswerTemp.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="1.5"
                  step="0.05"
                  value={draftAnswerTemp}
                  onChange={(e) => setDraftAnswerTemp(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
                <p className="text-[10.5px] text-slate-500">
                  Default: <strong>0.00</strong> (deterministic greedy answering for initial and multi-hop drafts).
                </p>
              </div>

              <div className="rounded-xl border border-blue-100 bg-blue-50/30 p-3 space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="font-semibold text-slate-800">
                    Self-Consistency Sampling Temperature
                  </label>
                  <span className="font-mono font-bold text-blue-700">
                    {draftScTemp.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="1.5"
                  step="0.05"
                  value={draftScTemp}
                  onChange={(e) => setDraftScTemp(parseFloat(e.target.value))}
                  className="w-full accent-blue-600"
                />
                <p className="text-[10.5px] text-slate-500">
                  Default: <strong>0.70</strong> (used only when conditional self-consistency triggers).
                </p>
              </div>

              <div className="flex items-center justify-between pt-2 border-t border-slate-100">
                <button
                  type="button"
                  disabled={isUpdatingSettings}
                  onClick={async () => {
                    await handleResetSettings();
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset Defaults
                </button>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setModelSettingsOpen(false)}
                    className="rounded-xl border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={isUpdatingSettings || !draftModelName.trim()}
                    className="rounded-xl bg-blue-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:bg-slate-300"
                  >
                    {isUpdatingSettings ? 'Saving...' : 'Save & Apply'}
                  </button>
                </div>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
