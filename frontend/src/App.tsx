import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  BrainCircuit,
  PanelLeft,
  PanelRight,
  X,
} from 'lucide-react';
import {
  askQuestion,
  clearAllDocuments,
  clearQAHistory,
  deleteDocument,
  fetchDocumentChunks,
  fetchDocuments,
  fetchHealth,
  fetchQAHistory,
  fetchUploadJob,
  loadSampleCorpus,
  pasteDocumentText,
  resetSettings,
  updateSettings,
  uploadFilesWithProgress,
} from './api';
import { ChatPanel } from './components/ChatPanel';
import { LeftSidebar } from './components/LeftSidebar';
import { RightInspector } from './components/RightInspector';
import type {
  ChatTurn,
  CorpusStatus,
  DocumentChunkItem,
  DocumentSummary,
  EngineSettings,
  HealthResponse,
  UploadJobStatus,
} from './types';

const DEFAULT_SETTINGS: EngineSettings = {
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
      const [h, c, hist] = await Promise.all([
        fetchHealth(),
        fetchDocuments(),
        fetchQAHistory(),
      ]);
      setHealth(h);
      setSettings(h.settings);
      setCorpus(c);
      if (hist.items && hist.items.length > 0) {
        const loadedTurns: ChatTurn[] = hist.items.map((item) => ({
          id: item.question_id,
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
      const trace = await askQuestion(question);
      setTurns((prev) =>
        prev.map((t) =>
          t.id === tempId ? { id: trace.question_id, question, status: 'done', trace } : t
        )
      );
      setSelectedTurnId(trace.question_id);
      // Refresh health badge (e.g. nli_loaded)
      fetchHealth().then(setHealth).catch(() => {});
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Question answering failed.';
      setTurns((prev) =>
        prev.map((t) => (t.id === tempId ? { ...t, status: 'error', error: msg } : t))
      );
    } finally {
      setIsAsking(false);
    }
  };

  const handleClearChat = async () => {
    try {
      await clearQAHistory();
    } catch {
      // ignore
    }
    setTurns([]);
    setSelectedTurnId(null);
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
          <div className="hidden sm:flex items-center gap-2 rounded-full border border-blue-100 bg-blue-50/50 px-3 py-1 text-[11px] text-slate-700">
            <Activity className="h-3.5 w-3.5 text-blue-600" />
            <span>
              Language Model: <strong>{health?.model_name || 'openai/gpt-oss-20b'}</strong>
            </span>
            <span className="text-slate-300">|</span>
            <span
              className={
                health?.groq_configured ? 'text-emerald-700 font-semibold' : 'text-amber-700 font-semibold'
              }
            >
              {health?.groq_configured ? 'Groq Ready' : 'API Key Missing'}
            </span>
          </div>

          <button
            type="button"
            onClick={() => setMobileRightOpen(!mobileRightOpen)}
            className="xl:hidden inline-flex items-center gap-1 rounded-lg border border-blue-100 bg-blue-50/50 px-2.5 py-1.5 text-xs font-medium text-blue-700 hover:bg-blue-100/70"
            title="Toggle trace inspector"
          >
            <PanelRight className="h-4 w-4" />
            <span className="hidden sm:inline">Inspector</span>
          </button>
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

      {/* 3-Column Research Workspace */}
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
    </div>
  );
}

export default App;
