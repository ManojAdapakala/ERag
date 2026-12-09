import React, { useRef, useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardPaste,
  Database,
  Eye,
  FileCode,
  FileSpreadsheet,
  FileText,
  FolderOpen,
  Loader2,
  PlusCircle,
  RotateCcw,
  Settings2,
  Sparkles,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react';
import type {
  CorpusStatus,
  DocumentChunkItem,
  DocumentSummary,
  EngineSettings,
  UploadJobStatus,
} from '../types';

interface LeftSidebarProps {
  corpus: CorpusStatus;
  settings: EngineSettings;
  uploadJob: UploadJobStatus | null;
  uploadTransferPct: number;
  isUploading: boolean;
  isUpdatingSettings: boolean;
  onUploadFiles: (files: File[]) => void;
  onPasteText: (payload: {
    title?: string;
    content: string;
    format: 'txt' | 'md' | 'json' | 'csv';
  }) => Promise<boolean>;
  onLoadSample: () => void;
  onDeleteDoc: (docId: string) => void;
  onClearDocs: () => void;
  onInspectChunks: (doc: DocumentSummary) => void;
  onUpdateSettings: (partial: Partial<EngineSettings>) => Promise<void> | void;
  onResetSettings: () => void;
  inspectedDoc: { doc: DocumentSummary; chunks: DocumentChunkItem[] } | null;
  onCloseInspect: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function fileIcon(fileType: string) {
  const ft = fileType.toLowerCase();
  if (ft === 'csv' || ft === 'tsv') {
    return <FileSpreadsheet className="h-4 w-4 text-sky-600 shrink-0" />;
  }
  if (ft === 'json' || ft === 'jsonl' || ft === 'html' || ft === 'htm' || ft === 'md' || ft === 'markdown') {
    return <FileCode className="h-4 w-4 text-blue-600 shrink-0" />;
  }
  return <FileText className="h-4 w-4 text-blue-600 shrink-0" />;
}

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  corpus,
  settings,
  uploadJob,
  uploadTransferPct,
  isUploading,
  isUpdatingSettings,
  onUploadFiles,
  onPasteText,
  onLoadSample,
  onDeleteDoc,
  onClearDocs,
  onInspectChunks,
  onUpdateSettings,
  onResetSettings,
  inspectedDoc,
  onCloseInspect,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [inputMode, setInputMode] = useState<'upload' | 'paste'>('upload');
  const [pasteTitle, setPasteTitle] = useState('');
  const [pasteFormat, setPasteFormat] = useState<'txt' | 'md' | 'json' | 'csv'>('txt');
  const [pasteContent, setPasteContent] = useState('');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [pendingRetriever, setPendingRetriever] = useState<string | null>(null);

  const handlePasteSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pasteContent.trim() || isUploading) return;
    const ok = await onPasteText({
      title: pasteTitle.trim() || undefined,
      content: pasteContent,
      format: pasteFormat,
    });
    if (ok) {
      setPasteTitle('');
      setPasteContent('');
    }
  };

  const handleFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    onUploadFiles(Array.from(fileList));
  };

  const progressPct = uploadJob ? uploadJob.percent : uploadTransferPct;

  return (
    <aside className="flex h-full flex-col bg-white border-r border-blue-100 overflow-hidden">
      {/* Sidebar Header */}
      <div className="px-4 py-3 border-b border-blue-100 bg-gradient-to-r from-blue-50/80 to-white">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="h-7 w-7 rounded-lg bg-blue-600 text-white flex items-center justify-center shadow-xs">
              <Database className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Knowledge Corpus</h2>
              <p className="text-[11px] text-slate-500">
                {corpus.total_docs} file{corpus.total_docs === 1 ? '' : 's'} · {corpus.total_chunks} chunks
              </p>
            </div>
          </div>
          {corpus.total_docs > 0 && (
            <button
              type="button"
              onClick={onClearDocs}
              title="Clear all documents"
              className="text-xs text-slate-400 hover:text-rose-600 px-2 py-1 rounded-md hover:bg-rose-50 transition-colors"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
        {/* Upload Files / Paste Text Switcher */}
        <div>
          <div className="grid grid-cols-2 gap-1 rounded-xl bg-blue-50/70 p-1 border border-blue-100 mb-2.5">
            <button
              type="button"
              onClick={() => setInputMode('upload')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-semibold transition-colors ${
                inputMode === 'upload'
                  ? 'bg-white text-blue-700 shadow-2xs border border-blue-100'
                  : 'text-slate-600 hover:text-blue-700'
              }`}
            >
              <UploadCloud className="h-3.5 w-3.5" />
              Upload Files
            </button>
            <button
              type="button"
              onClick={() => setInputMode('paste')}
              className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-semibold transition-colors ${
                inputMode === 'paste'
                  ? 'bg-white text-blue-700 shadow-2xs border border-blue-100'
                  : 'text-slate-600 hover:text-blue-700'
              }`}
            >
              <ClipboardPaste className="h-3.5 w-3.5" />
              Paste Text
            </button>
          </div>

          {inputMode === 'upload' ? (
            <>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".pdf,.txt,.md,.markdown,.json,.jsonl,.csv,.tsv,.docx,.html,.htm,.rst,.log"
                className="hidden"
                onChange={(e) => {
                  handleFiles(e.target.files);
                  e.target.value = '';
                }}
              />
              <div
                tabIndex={0}
                onPaste={(e) => {
                  const files = e.clipboardData?.files;
                  if (files && files.length > 0) {
                    e.preventDefault();
                    handleFiles(files);
                    return;
                  }
                  const pasted = e.clipboardData?.getData('text/plain');
                  if (pasted && pasted.trim()) {
                    e.preventDefault();
                    setPasteContent(pasted);
                    setInputMode('paste');
                  }
                }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  handleFiles(e.dataTransfer.files);
                }}
                onClick={() => !isUploading && fileInputRef.current?.click()}
                className={`cursor-pointer rounded-xl border-2 border-dashed p-4 text-center transition-all focus:outline-none focus:ring-2 focus:ring-blue-200 ${
                  isDragging
                    ? 'border-blue-500 bg-blue-50/90 scale-[1.01]'
                    : 'border-blue-200 bg-blue-50/40 hover:border-blue-400 hover:bg-blue-50/70'
                } ${isUploading ? 'opacity-70 pointer-events-none' : ''}`}
              >
                <div className="mx-auto mb-2 h-9 w-9 rounded-full bg-white border border-blue-100 shadow-xs flex items-center justify-center text-blue-600">
                  {isUploading ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <UploadCloud className="h-4 w-4" />
                  )}
                </div>
                <p className="text-xs font-semibold text-slate-800">
                  {isUploading ? 'Processing & Indexing...' : 'Drop files or click to upload'}
                </p>
                <p className="mt-1 text-[11px] text-slate-500 leading-relaxed">
                  PDF, DOCX, TXT, MD, JSON, CSV, HTML
                </p>
              </div>
            </>
          ) : (
            <form
              onSubmit={handlePasteSubmit}
              className="rounded-xl border border-blue-200 bg-blue-50/30 p-3 space-y-2"
            >
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={pasteTitle}
                  disabled={isUploading}
                  onChange={(e) => setPasteTitle(e.target.value)}
                  placeholder="Optional title (e.g. Paper Notes)"
                  className="flex-1 min-w-0 rounded-lg border border-blue-200 bg-white px-2.5 py-1.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none"
                />
                <select
                  value={pasteFormat}
                  disabled={isUploading}
                  onChange={(e) => setPasteFormat(e.target.value as 'txt' | 'md' | 'json' | 'csv')}
                  className="rounded-lg border border-blue-200 bg-white px-2 py-1.5 text-xs font-medium text-slate-700 focus:border-blue-500 focus:outline-none"
                >
                  <option value="txt">Text</option>
                  <option value="md">Markdown</option>
                  <option value="json">JSON</option>
                  <option value="csv">CSV</option>
                </select>
              </div>
              <textarea
                rows={5}
                value={pasteContent}
                disabled={isUploading}
                onChange={(e) => setPasteContent(e.target.value)}
                placeholder="Paste or type your text content here..."
                className="w-full rounded-lg border border-blue-200 bg-white px-2.5 py-2 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-500 focus:outline-none resize-y"
              />
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] text-slate-500">
                  {pasteContent.trim()
                    ? `${pasteContent.trim().split(/\s+/).length} words`
                    : 'Ready for text'}
                </span>
                <button
                  type="submit"
                  disabled={isUploading || !pasteContent.trim()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed transition-colors"
                >
                  {isUploading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <PlusCircle className="h-3.5 w-3.5" />
                  )}
                  Upload & Index Text
                </button>
              </div>
            </form>
          )}

          {/* Sample Corpus Quick Load */}
          <button
            type="button"
            disabled={isUploading}
            onClick={onLoadSample}
            className="mt-2 w-full flex items-center justify-center gap-1.5 rounded-lg border border-blue-200 bg-white px-3 py-1.5 text-xs font-medium text-blue-700 hover:bg-blue-50 transition-colors disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Load Sample Multi-Hop Documents
          </button>
        </div>

        {/* Live Upload & Indexing Progress */}
        {(isUploading || uploadJob) && (
          <div
            className={`rounded-xl border p-3 text-xs ${
              uploadJob?.stage === 'failed'
                ? 'border-rose-200 bg-rose-50 text-rose-800'
                : uploadJob?.stage === 'completed'
                ? 'border-emerald-200 bg-emerald-50/70 text-emerald-800'
                : 'border-blue-200 bg-blue-50/80 text-blue-900'
            }`}
          >
            <div className="flex items-center justify-between mb-1.5">
              <span className="font-semibold capitalize flex items-center gap-1.5">
                {uploadJob?.stage === 'completed' ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                ) : uploadJob?.stage !== 'failed' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                ) : null}
                {uploadJob ? uploadJob.stage : 'Uploading'}
              </span>
              <span className="font-mono text-[11px] font-semibold">{progressPct}%</span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-white/80 overflow-hidden mb-1.5">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  uploadJob?.stage === 'failed'
                    ? 'bg-rose-500'
                    : uploadJob?.stage === 'completed'
                    ? 'bg-emerald-500'
                    : 'bg-blue-600'
                }`}
                style={{ width: `${Math.max(4, progressPct)}%` }}
              />
            </div>
            <p className="text-[11px] leading-snug opacity-90">
              {uploadJob?.error || uploadJob?.message || 'Transferring files to backend...'}
            </p>
          </div>
        )}

        {/* Uploaded Documents List */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Indexed Files ({corpus.documents.length})
            </span>
            {corpus.total_words > 0 && (
              <span className="text-[11px] text-slate-400">
                {corpus.total_words.toLocaleString()} words
              </span>
            )}
          </div>

          {corpus.documents.length === 0 ? (
            <div className="rounded-xl border border-slate-200/80 bg-slate-50/60 p-4 text-center">
              <FolderOpen className="h-5 w-5 text-slate-300 mx-auto mb-1.5" />
              <p className="text-xs text-slate-500">No documents indexed yet.</p>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Upload files or load sample documents to begin.
              </p>
            </div>
          ) : (
            <ul className="space-y-2">
              {corpus.documents.map((doc) => (
                <li
                  key={doc.doc_id}
                  className="group rounded-xl border border-blue-100 bg-white p-2.5 shadow-2xs hover:border-blue-300 transition-colors"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-start gap-2 min-w-0">
                      <div className="mt-0.5">{fileIcon(doc.file_type)}</div>
                      <div className="min-w-0">
                        <p className="text-xs font-medium text-slate-800 truncate" title={doc.filename}>
                          {doc.filename}
                        </p>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] text-slate-500">
                          <span className="rounded bg-blue-50 px-1.5 py-0.5 font-semibold uppercase text-blue-700">
                            {doc.file_type}
                          </span>
                          <span>{doc.chunk_count} chunks</span>
                          {doc.page_count ? <span>· {doc.page_count} pages</span> : null}
                          <span>· {formatBytes(doc.size_bytes)}</span>
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() => onInspectChunks(doc)}
                        title="Preview cleaned chunks"
                        className="p-1 rounded-md text-slate-400 hover:text-blue-600 hover:bg-blue-50 transition-colors"
                      >
                        <Eye className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteDoc(doc.doc_id)}
                        title="Remove document"
                        className="p-1 rounded-md text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition-colors"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* Engine Settings Accordion */}
        <div className="rounded-xl border border-blue-100 bg-slate-50/70 overflow-hidden">
          <button
            type="button"
            onClick={() => setSettingsOpen(!settingsOpen)}
            className="w-full flex items-center justify-between px-3 py-2.5 text-left hover:bg-blue-50/50 transition-colors"
          >
            <div className="flex items-center gap-2">
              <Settings2 className="h-4 w-4 text-blue-600" />
              <span className="text-xs font-semibold text-slate-800">E-RAG Engine Settings</span>
            </div>
            {settingsOpen ? (
              <ChevronUp className="h-4 w-4 text-slate-400" />
            ) : (
              <ChevronDown className="h-4 w-4 text-slate-400" />
            )}
          </button>

          {/* Always-visible quick retriever selector */}
          <div className="px-3 pb-3 pt-1 border-t border-blue-100/70 space-y-3">
            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="block text-[11px] font-medium text-slate-600">
                  Retriever Backend
                </label>
                {isUpdatingSettings && pendingRetriever && (
                  <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-blue-600">
                    <Loader2 className="h-3 w-3 animate-spin" />
                    Indexing {pendingRetriever.toUpperCase()}...
                  </span>
                )}
              </div>
              <select
                disabled={isUpdatingSettings}
                value={isUpdatingSettings && pendingRetriever ? pendingRetriever : settings.retriever_method}
                onChange={async (e) => {
                  const nextMethod = e.target.value as EngineSettings['retriever_method'];
                  setPendingRetriever(nextMethod);
                  try {
                    await onUpdateSettings({ retriever_method: nextMethod });
                  } finally {
                    setPendingRetriever(null);
                  }
                }}
                className="w-full rounded-lg border border-blue-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-blue-500 focus:outline-none disabled:opacity-60"
              >
                <option value="bm25">BM25Plus (Paper Default · Sparse)</option>
                <option value="minilm">all-MiniLM-L6-v2 (Dense FAISS)</option>
                <option value="bge">BGE-base-en-v1.5 (Dense FAISS)</option>
                <option value="e5">E5-base-v2 (Dense FAISS)</option>
              </select>
            </div>

            {settingsOpen && (
              <div className="space-y-2.5 pt-1 border-t border-blue-100/70">
                <div className="grid grid-cols-1 gap-2">
                  <div>
                    <label className="block text-[10px] text-slate-500 mb-0.5">
                      Fast-Path Confidence Threshold ({settings.theta_fast.toFixed(2)})
                    </label>
                    <input
                      type="range"
                      min="0.50"
                      max="0.95"
                      step="0.05"
                      value={settings.theta_fast}
                      onChange={(e) => onUpdateSettings({ theta_fast: parseFloat(e.target.value) })}
                      className="w-full accent-blue-600"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-500 mb-0.5">
                      Abstention Confidence Threshold ({settings.theta_abs.toFixed(2)})
                    </label>
                    <input
                      type="range"
                      min="0.20"
                      max="0.75"
                      step="0.05"
                      value={settings.theta_abs}
                      onChange={(e) => onUpdateSettings({ theta_abs: parseFloat(e.target.value) })}
                      className="w-full accent-blue-600"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-500 mb-0.5">
                      Retrieval Gap Threshold ({settings.theta_gap.toFixed(2)})
                    </label>
                    <input
                      type="range"
                      min="0.30"
                      max="0.85"
                      step="0.05"
                      value={settings.theta_gap}
                      onChange={(e) => onUpdateSettings({ theta_gap: parseFloat(e.target.value) })}
                      className="w-full accent-blue-600"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-500 mb-0.5">
                      Contradiction Veto Threshold ({settings.theta_contradiction.toFixed(2)})
                    </label>
                    <input
                      type="range"
                      min="0.50"
                      max="0.95"
                      step="0.05"
                      value={settings.theta_contradiction}
                      onChange={(e) =>
                        onUpdateSettings({ theta_contradiction: parseFloat(e.target.value) })
                      }
                      className="w-full accent-blue-600"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-1.5">
                  <div>
                    <label className="block text-[10px] text-slate-500 mb-0.5">Maximum Reasoning Hops</label>
                    <input
                      type="number"
                      min={1}
                      max={8}
                      value={settings.max_reasoning_hops}
                      onChange={(e) =>
                        onUpdateSettings({ max_reasoning_hops: Number(e.target.value) || 4 })
                      }
                      className="w-full rounded border border-blue-200 bg-white px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-500 mb-0.5">Maximum Self-Consistency Samples</label>
                    <input
                      type="number"
                      min={1}
                      max={8}
                      value={settings.max_sc_samples}
                      onChange={(e) =>
                        onUpdateSettings({ max_sc_samples: Number(e.target.value) || 5 })
                      }
                      className="w-full rounded border border-blue-200 bg-white px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-500 mb-0.5">Maximum Evidence Pool Size</label>
                    <input
                      type="number"
                      min={3}
                      max={30}
                      value={settings.max_pool_size}
                      onChange={(e) =>
                        onUpdateSettings({ max_pool_size: Number(e.target.value) || 15 })
                      }
                      className="w-full rounded border border-blue-200 bg-white px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-500 mb-0.5">Maximum Wall-Clock Time (seconds)</label>
                    <input
                      type="number"
                      min={5}
                      max={300}
                      step={5}
                      value={settings.max_wall_clock_s}
                      onChange={(e) =>
                        onUpdateSettings({ max_wall_clock_s: Number(e.target.value) || 60 })
                      }
                      className="w-full rounded border border-blue-200 bg-white px-2 py-1 text-xs"
                    />
                  </div>
                </div>

                <div className="flex items-center justify-between pt-1">
                  <label className="flex items-center gap-1.5 text-[11px] text-slate-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={settings.use_cache}
                      onChange={(e) => onUpdateSettings({ use_cache: e.target.checked })}
                      className="rounded border-blue-300 text-blue-600 focus:ring-blue-500"
                    />
                    Language Model Response Cache
                  </label>
                  <button
                    type="button"
                    onClick={onResetSettings}
                    className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-600 hover:text-blue-800"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Paper Defaults
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Chunk Preview Modal */}
      {inspectedDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 backdrop-blur-[1px] p-4">
          <div className="w-full max-w-2xl max-h-[80vh] flex flex-col rounded-2xl bg-white border border-blue-100 shadow-xl overflow-hidden">
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-blue-100 bg-blue-50/60">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Cleaned Chunks · {inspectedDoc.doc.filename}
                </h3>
                <p className="text-xs text-slate-500">
                  {inspectedDoc.chunks.length} indexed chunks · {inspectedDoc.doc.word_count} words
                </p>
              </div>
              <button
                type="button"
                onClick={onCloseInspect}
                className="p-1.5 rounded-lg text-slate-500 hover:bg-white hover:text-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-4 space-y-3">
              {inspectedDoc.chunks.map((ch) => (
                <div
                  key={ch.passage_id}
                  className="rounded-xl border border-slate-200 bg-slate-50/50 p-3"
                >
                  <div className="flex items-center justify-between text-[11px] text-slate-500 mb-1.5">
                    <span className="font-semibold text-blue-700">{ch.title}</span>
                    <span>
                      {ch.page ? `Page ${ch.page} · ` : ''}
                      {ch.word_count} words · {ch.sentences.length} sentences
                    </span>
                  </div>
                  <p className="text-xs text-slate-700 leading-relaxed">
                    {ch.sentences.join(' ')}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </aside>
  );
};
