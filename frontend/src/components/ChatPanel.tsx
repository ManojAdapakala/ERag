import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  CheckCircle2,
  Clock,
  Cpu,
  GitBranch,
  HelpCircle,
  Loader2,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  User,
} from 'lucide-react';
import type { ChatTurn, CorpusStatus } from '../types';

interface ChatPanelProps {
  corpus: CorpusStatus;
  turns: ChatTurn[];
  selectedTurnId: string | null;
  isAsking: boolean;
  groqConfigured: boolean;
  onAsk: (question: string) => void;
  onSelectTurn: (turnId: string) => void;
  onInspectTrace: (turnId: string) => void;
  onViewLiveProcess: (executionId: string) => void;
  onClearChat: () => void;
}

const SAMPLE_PROMPTS = [
  {
    label: 'Direct Lookup',
    question: 'What cryogenic temperature does the Aurora Deep-Space Observatory mirror operate at?',
  },
  {
    label: 'Bridge Reasoning',
    question: 'Where did the designer of the Aurora Deep-Space Observatory complete her doctorate?',
  },
  {
    label: 'Multi-Hop Chain',
    question: 'In which city is the manufacturer of the Helios-IR detector array headquartered?',
  },
  {
    label: 'Comparison',
    question: 'Which company was founded earlier, Nordik Photonics or Vanguard CryoSystems?',
  },
  {
    label: 'Abstention Test',
    question: 'What was the total launch cost in USD of the Aurora Deep-Space Observatory?',
  },
];

function reasoningBadgeColor(rType: string): string {
  switch (rType) {
    case 'direct':
      return 'bg-sky-50 text-sky-700 border-sky-200';
    case 'bridge':
      return 'bg-indigo-50 text-indigo-700 border-indigo-200';
    case 'comparison':
      return 'bg-violet-50 text-violet-700 border-violet-200';
    case 'compositional':
      return 'bg-blue-50 text-blue-700 border-blue-200';
    default:
      return 'bg-slate-50 text-slate-700 border-slate-200';
  }
}

export const ChatPanel: React.FC<ChatPanelProps> = ({
  corpus,
  turns,
  selectedTurnId,
  isAsking,
  groqConfigured,
  onAsk,
  onSelectTurn,
  onInspectTrace,
  onViewLiveProcess,
  onClearChat,
}) => {
  const [input, setInput] = useState('');
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns.length, isAsking]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const q = input.trim();
    if (!q || isAsking || !corpus.index_ready) return;
    setInput('');
    onAsk(q);
  };

  return (
    <main className="flex h-full flex-col bg-gradient-to-b from-slate-50/70 to-blue-50/30 overflow-hidden">
      {/* Main Header */}
      <div className="flex items-center justify-between px-5 py-3 bg-white border-b border-blue-100">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Epistemic Question Answering
          </h2>
          <p className="text-[11px] text-slate-500">
            Query-conditioned multi-hop retrieval, Natural Language Inference verification & calibrated abstention
          </p>
        </div>
        {turns.length > 0 && (
          <button
            type="button"
            onClick={onClearChat}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-rose-600 hover:border-rose-200 transition-colors"
          >
            <Trash2 className="h-3.5 w-3.5" />
            New Session
          </button>
        )}
      </div>

      {/* Warning banner if GROQ_API_KEY missing */}
      {!groqConfigured && (
        <div className="mx-5 mt-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0" />
          <span>
            <strong>GROQ_API_KEY</strong> is not set in <code>.env</code>. Add your Groq API key and restart the backend to run live inference.
          </span>
        </div>
      )}

      {/* Conversation Stream */}
      <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5">
        {turns.length === 0 ? (
          <div className="mx-auto max-w-2xl py-6">
            <div className="rounded-2xl border border-blue-100 bg-white p-6 shadow-xs">
              <div className="flex items-center gap-3 mb-3">
                <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-blue-600 to-sky-500 text-white flex items-center justify-center shadow-sm">
                  <Sparkles className="h-5 w-5" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    E-RAG Adaptive Research Demonstration
                  </h3>
                  <p className="text-xs text-slate-500">
                    Enhanced Retrieval-Augmented Generation with Epistemic Belief Graphs
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 my-4">
                <div className="rounded-xl bg-blue-50/70 border border-blue-100 p-3">
                  <p className="text-xs font-semibold text-blue-900">1. Adaptive Retrieval</p>
                  <p className="mt-1 text-[11px] text-slate-600">
                    <code>QueryAnalyzer</code> profiles direct, bridge, comparison, and multi-hop queries.
                  </p>
                </div>
                <div className="rounded-xl bg-blue-50/70 border border-blue-100 p-3">
                  <p className="text-xs font-semibold text-blue-900">2. Natural Language Inference Graph</p>
                  <p className="mt-1 text-[11px] text-slate-600">
                    Decomposes claims into a dependency graph and verifies them with DeBERTa-v3 Natural Language Inference.
                  </p>
                </div>
                <div className="rounded-xl bg-blue-50/70 border border-blue-100 p-3">
                  <p className="text-xs font-semibold text-blue-900">3. Calibrated Abstention</p>
                  <p className="mt-1 text-[11px] text-slate-600">
                    Weakest-link propagation abstains with <strong>Unknown</strong> when evidence lacks support.
                  </p>
                </div>
              </div>

              {!corpus.index_ready ? (
                <div className="rounded-xl border border-dashed border-blue-200 bg-slate-50/80 p-4 text-center text-xs text-slate-600">
                  Upload your documents in the left sidebar (or click <strong>Load Sample Multi-Hop Documents</strong>) to start asking questions.
                </div>
              ) : (
                <div>
                  <p className="text-xs font-semibold text-slate-700 mb-2">
                    Try sample questions (or ask anything about your uploaded documents):
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {SAMPLE_PROMPTS.map((sp) => (
                      <button
                        key={sp.label}
                        type="button"
                        onClick={() => onAsk(sp.question)}
                        className="text-left rounded-xl border border-blue-200 bg-blue-50/40 hover:bg-blue-50 px-3 py-2 text-xs transition-colors"
                      >
                        <span className="block font-semibold text-blue-700 text-[10px] uppercase tracking-wide">
                          {sp.label}
                        </span>
                        <span className="text-slate-700">{sp.question}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        ) : (
          turns.map((turn) => {
            const isSelected = turn.id === selectedTurnId;
            const tr = turn.trace;
            const conf = tr ? tr.epistemic_state.answer_confidence : 0;
            const suff = tr ? tr.epistemic_state.evidence_sufficiency : 0;

            return (
              <div key={turn.id} className="mx-auto max-w-3xl space-y-3">
                {/* User Question */}
                <div className="flex justify-end">
                  <div className="flex items-start gap-2.5 max-w-[85%]">
                    <div className="rounded-2xl rounded-tr-sm bg-blue-600 text-white px-4 py-2.5 text-sm shadow-xs">
                      {turn.question}
                    </div>
                    <div className="h-7 w-7 rounded-full bg-blue-100 text-blue-700 flex items-center justify-center shrink-0 mt-0.5">
                      <User className="h-4 w-4" />
                    </div>
                  </div>
                </div>

                {/* Assistant / Engine Response */}
                <div className="flex items-start gap-2.5">
                  <div className="h-7 w-7 rounded-full bg-gradient-to-br from-blue-600 to-sky-500 text-white flex items-center justify-center shrink-0 mt-1 shadow-xs">
                    <Bot className="h-4 w-4" />
                  </div>

                  {turn.status === 'loading' ? (
                    <div className="flex-1 rounded-2xl rounded-tl-sm border border-blue-200 bg-white p-4 shadow-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2.5 text-sm font-medium text-blue-800">
                          <Loader2 className="h-4 w-4 animate-spin text-blue-600" />
                          Running E-RAG Adaptive Engine...
                        </div>
                        {turn.executionId && (
                          <button
                            type="button"
                            onClick={() => onViewLiveProcess(turn.executionId!)}
                            className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-700 transition-colors"
                          >
                            <Cpu className="h-3 w-3" />
                            View Live Process
                          </button>
                        )}
                      </div>
                      <p className="mt-1.5 text-xs text-slate-500">
                        Profiling query → Retrieving passages → Decomposing claims → DeBERTa-v3 Natural Language Inference verification → Adaptive multi-hop check
                      </p>
                    </div>
                  ) : turn.status === 'error' ? (
                    <div className="flex-1 rounded-2xl rounded-tl-sm border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
                      <div className="flex items-center gap-2 font-semibold mb-1">
                        <AlertTriangle className="h-4 w-4 text-rose-600" />
                        Execution Error
                      </div>
                      <p>{turn.error}</p>
                    </div>
                  ) : tr ? (
                    <div
                      onClick={() => onSelectTurn(turn.id)}
                      className={`flex-1 cursor-pointer rounded-2xl rounded-tl-sm border bg-white p-4 shadow-xs transition-all ${
                        isSelected
                          ? 'border-blue-500 ring-2 ring-blue-100'
                          : 'border-blue-100 hover:border-blue-300'
                      }`}
                    >
                      {/* Answer Header */}
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                        <div className="flex items-center gap-2">
                          {tr.abstained ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 border border-amber-200 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
                              <ShieldAlert className="h-3.5 w-3.5 text-amber-600" />
                              Abstained · Insufficient / Contradicted Evidence
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-800">
                              <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
                              Evidence Verified
                            </span>
                          )}
                          <span
                            className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize ${reasoningBadgeColor(
                              tr.query_profile.reasoning_type
                            )}`}
                          >
                            {tr.query_profile.reasoning_type}
                          </span>
                        </div>

                        <span className="text-[11px] font-mono text-slate-400">
                          {tr.budget_trace.wall_clock_ms.toFixed(0)} milliseconds
                        </span>
                      </div>

                      {/* Final Answer Text */}
                      <div className="my-2">
                        <p
                          className={`text-base font-semibold leading-snug ${
                            tr.abstained ? 'text-amber-900' : 'text-slate-900'
                          }`}
                        >
                          {tr.final_answer}
                        </p>
                        {tr.abstained && tr.draft_answer && tr.draft_answer.toLowerCase() !== 'unknown' && (
                          <p className="mt-1 text-xs text-slate-500">
                            Unverified draft was <span className="italic">"{tr.draft_answer}"</span> — suppressed by{' '}
                            <code className="text-[11px] bg-slate-100 px-1 rounded">{tr.output_reason}</code>
                          </p>
                        )}
                      </div>

                      {/* Inline Telemetry Pills */}
                      <div className="mt-3 flex flex-wrap items-center gap-2 text-[11px]">
                        <span className="inline-flex items-center gap-1 rounded-lg bg-slate-50 border border-slate-200 px-2 py-1 text-slate-700">
                          <CheckCircle2 className="h-3 w-3 text-blue-600" />
                          Confidence: <strong>{(conf * 100).toFixed(1)}%</strong>
                        </span>
                        <span className="inline-flex items-center gap-1 rounded-lg bg-slate-50 border border-slate-200 px-2 py-1 text-slate-700">
                          <GitBranch className="h-3 w-3 text-blue-600" />
                          Retrieval Hops: <strong>{tr.total_hops}</strong>
                        </span>
                        <span className="inline-flex items-center gap-1 rounded-lg bg-slate-50 border border-slate-200 px-2 py-1 text-slate-700">
                          Evidence Sufficiency: <strong>{(suff * 100).toFixed(0)}%</strong>
                        </span>
                        <span className="inline-flex items-center gap-1 rounded-lg bg-slate-50 border border-slate-200 px-2 py-1 text-slate-700">
                          <Cpu className="h-3 w-3 text-blue-600" />
                          Self-Consistency:{' '}
                          <strong>
                            {tr.self_consistency.triggered
                              ? `${tr.self_consistency.samples_allocated} samples`
                              : 'Skipped'}
                          </strong>
                        </span>
                        <span className="inline-flex items-center gap-1 rounded-lg bg-slate-50 border border-slate-200 px-2 py-1 text-slate-700">
                          <Clock className="h-3 w-3 text-slate-400" />
                          {tr.budget_trace.llm_calls} Language Model Calls · {tr.budget_trace.nli_ops} Verification Pairs
                        </span>
                      </div>

                      {/* Footer action */}
                      <div className="mt-3 pt-2.5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <span className="text-slate-500 truncate">
                          Stopping Reason: <code className="text-slate-700">{tr.stop_reason}</code>
                        </span>
                        <div className="flex items-center gap-1.5 shrink-0">
                          {(turn.executionId || tr.question_id) && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onViewLiveProcess(turn.executionId || tr.question_id);
                              }}
                              className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-sky-50 px-2.5 py-1 font-semibold text-sky-700 hover:bg-sky-100 transition-colors"
                            >
                              <Cpu className="h-3 w-3" />
                              View Live Process
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onInspectTrace(turn.id);
                            }}
                            className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 font-semibold transition-colors ${
                              isSelected
                                ? 'bg-blue-600 text-white hover:bg-blue-700'
                                : 'bg-blue-50 text-blue-700 hover:bg-blue-100'
                            }`}
                          >
                            {isSelected ? 'Open Full Trace View' : 'Inspect Reasoning Trace'}
                            <ArrowRight className="h-3 w-3" />
                          </button>
                        </div>
                      </div>
                    </div>
                  ) : null}
                </div>
              </div>
            );
          })
        )}
        <div ref={endRef} />
      </div>

      {/* Question Input Bar */}
      <div className="border-t border-blue-100 bg-white px-5 py-3.5">
        <form onSubmit={handleSubmit} className="mx-auto max-w-3xl">
          <div className="flex items-center gap-2 rounded-2xl border border-blue-200 bg-slate-50/70 px-3.5 py-2 focus-within:border-blue-500 focus-within:bg-white focus-within:ring-2 focus-within:ring-blue-100 transition-all">
            <HelpCircle className="h-4 w-4 text-blue-500 shrink-0" />
            <input
              type="text"
              value={input}
              disabled={!corpus.index_ready || isAsking}
              onChange={(e) => setInput(e.target.value)}
              placeholder={
                corpus.index_ready
                  ? 'Ask a direct, bridge, comparison, or multi-hop question about your documents...'
                  : 'Upload documents on the left to enable question answering...'
              }
              className="flex-1 bg-transparent text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed"
            />
            <button
              type="submit"
              disabled={!corpus.index_ready || isAsking || !input.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed transition-colors"
            >
              {isAsking ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Reasoning
                </>
              ) : (
                <>
                  <Send className="h-3.5 w-3.5" />
                  Ask
                </>
              )}
            </button>
          </div>
        </form>
      </div>
    </main>
  );
};
