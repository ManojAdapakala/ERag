import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  FileSearch,
  Layers,
  Scale,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import type {
  ArchitectureStageId,
  ExecutionEvent,
  GraphSnapshot,
  QATraceResponse,
} from '../../types';
import { EpistemicDAG } from '../EpistemicDAG';

interface StageDetailsPanelProps {
  selectedStage: ArchitectureStageId;
  eventsUpToCursor: ExecutionEvent[];
  trace: QATraceResponse | null;
  question: string;
}

function lastEventFor(
  events: ExecutionEvent[],
  stage: ArchitectureStageId,
  opFilter?: (op: string) => boolean
): ExecutionEvent | undefined {
  for (let i = events.length - 1; i >= 0; i--) {
    const ev = events[i];
    if (ev.stage === stage && (!opFilter || opFilter(ev.operation))) {
      return ev;
    }
  }
  return undefined;
}

function eventsFor(
  events: ExecutionEvent[],
  stage: ArchitectureStageId,
  opFilter?: (op: string) => boolean
): ExecutionEvent[] {
  return events.filter(
    (ev) => ev.stage === stage && (!opFilter || opFilter(ev.operation))
  );
}

const EmptyStageBox: React.FC<{ title: string }> = ({ title }) => (
  <div className="rounded-xl border border-dashed border-blue-200 bg-blue-50/30 p-5 text-center text-xs text-slate-500">
    <strong>{title}</strong> has not executed yet at this point in the trace.
  </div>
);

const STAGE_TITLES: Record<ArchitectureStageId, string> = {
  query_profiling: '01 · Query Profiling',
  budget_allocation: '02 · Adaptive Budget Allocation',
  document_retrieval: '03 · Document Retrieval',
  initial_answer: '04 · Answer Draft Generation',
  claim_decomposition: '05 · Atomic Claim Decomposition',
  dag_construction: '06 · Epistemic Dependency DAG',
  nli_verification: '07 · Dual-Granularity NLI Verification',
  belief_propagation: '08 · Belief & Confidence Propagation',
  adaptive_control: '09 · Adaptive Retrieval & Self-Consistency',
  final_decision: '10 · Final Answer / Abstention Gate',
};

export const StageDetailsPanel: React.FC<StageDetailsPanelProps> = ({
  selectedStage,
  eventsUpToCursor,
  trace,
  question,
}) => {
  const [showContext, setShowContext] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = 0;
    }
  }, [selectedStage]);

  const queryProfileEv = lastEventFor(eventsUpToCursor, 'query_profiling', (o) => o === 'query_profiled');
  const budgetAllocEv = lastEventFor(eventsUpToCursor, 'budget_allocation', (o) => o === 'initial_budget_allocated');
  const retrievalEvents = eventsFor(eventsUpToCursor, 'document_retrieval', (o) => o === 'retrieval_completed');
  const draftEvents = eventsFor(eventsUpToCursor, 'initial_answer', (o) => o.endsWith('_generated'));
  const decompEvents = eventsFor(eventsUpToCursor, 'claim_decomposition', (o) => o === 'claims_decomposed');
  const dagEv = lastEventFor(eventsUpToCursor, 'dag_construction', (o) => o === 'dag_built');
  const nliPairEvents = eventsFor(eventsUpToCursor, 'nli_verification', (o) => o === 'nli_pair_verified');
  const nliJointEvents = eventsFor(eventsUpToCursor, 'nli_verification', (o) => o === 'nli_compositional_joint');
  const beliefEv = lastEventFor(eventsUpToCursor, 'belief_propagation', (o) => o === 'belief_updated');
  const hopGateEvents = eventsFor(eventsUpToCursor, 'adaptive_control', (o) => o === 'budget_hop_gate');
  const scEv = lastEventFor(eventsUpToCursor, 'adaptive_control', (o) => o === 'sc_evaluated');
  const stopEv = lastEventFor(eventsUpToCursor, 'adaptive_control', (o) => o === 'hop_stop_evaluated');
  const finalEv = lastEventFor(eventsUpToCursor, 'final_decision', (o) => o === 'answer_decided');

  return (
    <div className="flex h-full flex-col rounded-2xl border border-blue-100 bg-white overflow-hidden">
      <div className="px-4 py-3 border-b border-blue-100 bg-gradient-to-r from-white to-blue-50/70">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-900">Stage Inspection Panel</h3>
          <span className="rounded-full bg-blue-600 text-white px-2.5 py-0.5 text-[10px] font-semibold truncate max-w-[200px]">
            {STAGE_TITLES[selectedStage]}
          </span>
        </div>
        <p className="text-[11px] text-slate-500 mt-0.5">
          Real inputs, outputs, and mathematical calculations from the E-RAG Adaptive engine
        </p>
      </div>

      <div ref={scrollRef} className="flex-1 overflow-y-auto p-4 space-y-4">
        {/* A. Query Profiling */}
        {selectedStage === 'query_profiling' && (
          queryProfileEv ? (
            <div className="space-y-3">
              <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-3">
                <span className="text-[10px] font-semibold uppercase text-blue-700">Original Question</span>
                <p className="mt-0.5 text-xs font-semibold text-slate-900">{question}</p>
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-xl border border-blue-100 p-2.5">
                  <span className="text-[10px] text-slate-500">Detected Question Type</span>
                  <p className="font-bold text-blue-700 capitalize">
                    {queryProfileEv.output_data.reasoning_type}
                  </p>
                </div>
                <div className="rounded-xl border border-blue-100 p-2.5">
                  <span className="text-[10px] text-slate-500">Initial Retrieval Depth (k₀)</span>
                  <p className="font-bold text-slate-900">
                    {queryProfileEv.output_data.initial_k} passages
                  </p>
                </div>
                <div className="rounded-xl border border-blue-100 p-2.5">
                  <span className="text-[10px] text-slate-500">Bridge Risk Indicator</span>
                  <p className="font-bold text-slate-900">
                    {((queryProfileEv.output_data.bridge_risk ?? 0) * 100).toFixed(0)}%
                  </p>
                </div>
                <div className="rounded-xl border border-blue-100 p-2.5">
                  <span className="text-[10px] text-slate-500">Ambiguity Score</span>
                  <p className="font-bold text-slate-900">
                    {((queryProfileEv.output_data.ambiguity_score ?? 0) * 100).toFixed(0)}%
                  </p>
                </div>
              </div>

              <div className="rounded-xl border border-blue-100 p-3 text-xs space-y-1.5">
                <span className="font-semibold text-slate-800">Identified Entities</span>
                {Array.isArray(queryProfileEv.output_data.entities) &&
                queryProfileEv.output_data.entities.length > 0 ? (
                  <div className="flex flex-wrap gap-1.5">
                    {queryProfileEv.output_data.entities.map((e: string) => (
                      <span
                        key={e}
                        className="rounded-md bg-blue-50 border border-blue-200 px-2 py-0.5 text-[11px] font-medium text-blue-800"
                      >
                        {e}
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="text-slate-500 text-[11px]">No capitalized or quoted entities extracted.</p>
                )}
              </div>

              {budgetAllocEv && (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-3 text-xs space-y-1">
                  <span className="font-semibold text-emerald-900">Allocated Operating Budget</span>
                  <p className="text-[11px] text-slate-700">
                    Complexity Tier: <strong className="uppercase">{budgetAllocEv.output_data.operating_budget?.complexity_tier}</strong> ·{' '}
                    Soft Language Model Calls: <strong>{budgetAllocEv.output_data.operating_budget?.soft_llm_calls}</strong> ·{' '}
                    Retrieval Ops: <strong>{budgetAllocEv.output_data.operating_budget?.soft_retrieval_ops}</strong> ·{' '}
                    NLI Ops: <strong>{budgetAllocEv.output_data.operating_budget?.soft_nli_ops}</strong>
                  </p>
                </div>
              )}

              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-[11px] text-slate-600 leading-relaxed">
                <strong>How QueryAnalyzer decides:</strong> Zero-LLM rule heuristics scan comparison keywords (e.g., <em>both, earlier, which</em>), relational bridge cues (e.g., <em>director of, author who</em>), and entity count to classify queries as <code>direct</code>, <code>bridge</code>, <code>comparison</code>, or <code>compositional</code>.
              </div>
            </div>
          ) : (
            <EmptyStageBox title="Query Profiling" />
          )
        )}

        {/* B. Budget Allocation */}
        {selectedStage === 'budget_allocation' && (
          budgetAllocEv ? (
            <div className="space-y-3 text-xs">
              <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-3">
                <span className="text-[10px] font-semibold uppercase text-blue-700">Complexity Tier & Initial Uncertainty</span>
                <p className="mt-1 text-base font-bold text-slate-900 uppercase">
                  {budgetAllocEv.output_data.operating_budget?.complexity_tier} Tier
                </p>
                <p className="text-[11px] text-slate-600 mt-0.5">
                  Initial Uncertainty Score: <strong>{((budgetAllocEv.calculations?.initial_uncertainty ?? 0) * 100).toFixed(1)}%</strong>
                </p>
              </div>

              <div className="rounded-xl border border-blue-100 p-3 space-y-1.5">
                <h4 className="font-semibold text-slate-800">Soft Operating Budget</h4>
                <div className="grid grid-cols-2 gap-y-1 text-[11px]">
                  <span className="text-slate-500">Soft Language Model Calls:</span>
                  <span className="font-mono font-semibold">{budgetAllocEv.output_data.operating_budget?.soft_llm_calls}</span>
                  <span className="text-slate-500">Soft Retrieval Operations:</span>
                  <span className="font-mono font-semibold">{budgetAllocEv.output_data.operating_budget?.soft_retrieval_ops}</span>
                  <span className="text-slate-500">Soft Self-Consistency Samples:</span>
                  <span className="font-mono font-semibold">{budgetAllocEv.output_data.operating_budget?.soft_sc_samples}</span>
                  <span className="text-slate-500">Soft NLI Operations:</span>
                  <span className="font-mono font-semibold">{budgetAllocEv.output_data.operating_budget?.soft_nli_ops}</span>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-1.5">
                <h4 className="font-semibold text-slate-800">Emergency Safety Ceilings</h4>
                <div className="grid grid-cols-2 gap-y-1 text-[11px]">
                  <span className="text-slate-500">Max Language Model Calls:</span>
                  <span className="font-mono">{budgetAllocEv.output_data.emergency_ceilings?.max_llm_calls}</span>
                  <span className="text-slate-500">Max Reasoning Hops:</span>
                  <span className="font-mono">{budgetAllocEv.output_data.emergency_ceilings?.max_reasoning_hops}</span>
                  <span className="text-slate-500">Max Pool Size:</span>
                  <span className="font-mono">{budgetAllocEv.output_data.emergency_ceilings?.max_pool_size}</span>
                  <span className="text-slate-500">Max NLI Operations:</span>
                  <span className="font-mono">{budgetAllocEv.output_data.emergency_ceilings?.max_nli_ops}</span>
                  <span className="text-slate-500">Max Wall-Clock Seconds:</span>
                  <span className="font-mono">{budgetAllocEv.output_data.emergency_ceilings?.max_wall_clock_s}s</span>
                </div>
              </div>
            </div>
          ) : (
            <EmptyStageBox title="Adaptive Budget Allocation" />
          )
        )}

        {/* C. Document Retrieval */}
        {selectedStage === 'document_retrieval' && (
          retrievalEvents.length > 0 ? (
            <div className="space-y-3">
              {retrievalEvents.map((rev, idx) => {
                const passages = (rev.output_data.passages || []) as Array<{
                  rank: number;
                  passage_id: string;
                  title: string;
                  filename: string;
                  page: number | null;
                  score: number;
                  is_novel: boolean;
                  text: string;
                }>;
                const reason = rev.input_data.reason as Record<string, any> | null;
                return (
                  <div key={rev.seq} className="rounded-xl border border-blue-100 bg-white p-3 space-y-2.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold text-blue-800 flex items-center gap-1.5">
                        <FileSearch className="h-3.5 w-3.5" />
                        Hop {rev.hop} Retrieval (Search #{idx + 1})
                      </span>
                      <span className="text-[10px] font-mono bg-blue-50 text-blue-700 px-2 py-0.5 rounded-full uppercase">
                        {rev.input_data.retriever_method} · k={rev.input_data.k_requested} · {rev.input_data.total_chunks} total chunks
                      </span>
                    </div>

                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2 text-[11px]">
                      <span className="text-slate-500">Query: </span>
                      <strong className="text-slate-900">{rev.input_data.query}</strong>
                      {reason && (
                        <p className="mt-1 text-[10.5px] text-blue-700">
                          Formulation source: <code>{reason.source}</code>
                          {reason.target_claim_text ? ` · Target gap: "${reason.target_claim_text}"` : ''}
                        </p>
                      )}
                    </div>

                    <div className="space-y-2">
                      {passages.map((p) => (
                        <div
                          key={`${rev.seq}-${p.passage_id}-${p.rank}`}
                          className={`rounded-lg border p-2.5 text-[11px] ${
                            p.is_novel
                              ? 'border-emerald-200 bg-emerald-50/40'
                              : 'border-slate-200 bg-slate-50/50'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2 mb-1">
                            <span className="font-semibold text-slate-900 truncate">
                              #{p.rank} · {p.title}
                            </span>
                            <div className="flex items-center gap-1.5 shrink-0">
                              {p.is_novel && (
                                <span className="rounded bg-emerald-600 text-white px-1.5 py-0.5 text-[9px] font-bold">
                                  NEW
                                </span>
                              )}
                              <span className="font-mono text-[10px] text-blue-700 font-semibold">
                                Score: {p.score.toFixed(4)}
                              </span>
                            </div>
                          </div>
                          <p className="text-[10px] text-slate-500 mb-1">
                            Source: {p.filename} {p.page ? `· Page ${p.page}` : ''} · ID: <code>{p.passage_id}</code>
                          </p>
                          <p className="text-slate-700 leading-relaxed">{p.text}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <EmptyStageBox title="Document Retrieval" />
          )
        )}

        {/* D. Answer Draft Generation */}
        {selectedStage === 'initial_answer' && (
          draftEvents.length > 0 ? (
            <div className="space-y-3">
              {draftEvents.map((dev, idx) => (
                <div key={dev.seq} className="rounded-xl border border-blue-100 p-3 space-y-2.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-slate-900">
                      Draft #{idx + 1} ({dev.input_data.role === 'initial_draft' ? 'Initial Hop 0 Draft' : `Hop ${dev.hop} Draft`})
                    </span>
                    <span className="text-[10px] font-mono text-blue-700 bg-blue-50 px-2 py-0.5 rounded-full">
                      {dev.input_data.model_name}
                    </span>
                  </div>

                  <div
                    className={`rounded-lg border p-3 ${
                      dev.output_data.is_unknown
                        ? 'border-amber-200 bg-amber-50 text-amber-900'
                        : 'border-emerald-200 bg-emerald-50/50 text-slate-900'
                    }`}
                  >
                    <span className="block text-[10px] uppercase font-semibold opacity-70">Draft Output</span>
                    <p className="mt-0.5 text-sm font-bold">{dev.output_data.draft_answer}</p>
                    {dev.output_data.is_unknown && (
                      <p className="mt-1 text-[11px]">
                        Model indicated <code>unknown</code> because the retrieved context did not establish an answer.
                      </p>
                    )}
                  </div>

                  <div className="grid grid-cols-3 gap-2 text-[11px]">
                    <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                      <span className="block text-[10px] text-slate-500">Input Tokens</span>
                      <span className="font-mono font-semibold">{dev.output_data.in_tokens}</span>
                    </div>
                    <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                      <span className="block text-[10px] text-slate-500">Output Tokens</span>
                      <span className="font-mono font-semibold">{dev.output_data.out_tokens}</span>
                    </div>
                    <div className="rounded-lg bg-slate-50 p-2 border border-slate-200">
                      <span className="block text-[10px] text-slate-500">Cache Status</span>
                      <span className="font-semibold">{dev.output_data.cache_hit ? 'Cache Hit' : 'Live Groq API'}</span>
                    </div>
                  </div>

                  <div>
                    <button
                      type="button"
                      onClick={() => setShowContext(!showContext)}
                      className="inline-flex items-center gap-1 text-[11px] font-semibold text-blue-600 hover:text-blue-800"
                    >
                      {showContext ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                      {showContext ? 'Hide Context Passed to Language Model' : 'Show Exact Context Passed to Language Model'}
                    </button>
                    {showContext && (
                      <pre className="mt-2 max-h-56 overflow-auto rounded-lg bg-slate-900 text-slate-100 p-3 text-[10.5px] whitespace-pre-wrap">
                        {dev.input_data.prompt_preview}
                      </pre>
                    )}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <EmptyStageBox title="Answer Draft Generation" />
          )
        )}

        {/* E. Atomic Claim Decomposition */}
        {selectedStage === 'claim_decomposition' && (
          decompEvents.length > 0 ? (
            <div className="space-y-3">
              {decompEvents.map((cev, idx) => {
                const claims = (cev.output_data.claims || []) as Array<{
                  text: string;
                  answer_bearing: boolean;
                  depends_on: number[];
                  is_bridge?: boolean;
                }>;
                return (
                  <div key={cev.seq} className="rounded-xl border border-blue-100 p-3 space-y-2.5 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-slate-900 flex items-center gap-1.5">
                        <Layers className="h-3.5 w-3.5 text-blue-600" />
                        Decomposition Pass #{idx + 1} (Hop {cev.hop})
                      </span>
                      <span className="text-[10px] font-mono text-slate-500">
                        {cev.output_data.used_llm ? 'LLM JSON Extraction' : 'Fast Declarative Path'}
                      </span>
                    </div>

                    <div className="rounded-lg bg-blue-50/50 border border-blue-100 p-2 text-[11px]">
                      <span className="text-slate-500">Draft Input: </span>
                      <strong className="text-slate-800">"{cev.input_data.draft}"</strong>
                    </div>

                    {cev.output_data.skipped_reason && (
                      <div className="rounded-lg bg-amber-50 border border-amber-200 p-2 text-[11px] text-amber-900">
                        LLM decomposition skipped: <code>{cev.output_data.skipped_reason}</code>
                      </div>
                    )}

                    <div className="space-y-2">
                      {claims.map((c, cIdx) => (
                        <div
                          key={cIdx}
                          className="rounded-lg border border-blue-100 bg-white p-2.5 shadow-2xs transition-all"
                        >
                          <div className="flex items-center justify-between mb-1">
                            <span className="font-bold text-blue-700">Claim C{cIdx}</span>
                            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-700">
                              {c.answer_bearing ? 'Answer-Bearing Conclusion' : c.is_bridge ? 'Bridge Premise' : 'Atomic Premise'}
                            </span>
                          </div>
                          <p className="text-xs text-slate-800">{c.text}</p>
                          {c.depends_on && c.depends_on.length > 0 && (
                            <p className="mt-1 text-[10.5px] text-blue-600 font-medium">
                              Depends on: {c.depends_on.map((d) => `C${d}`).join(', ')}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <EmptyStageBox title="Atomic Claim Decomposition" />
          )
        )}

        {/* F. Epistemic Dependency DAG */}
        {selectedStage === 'dag_construction' && (
          (() => {
            const graphToShow: GraphSnapshot | null =
              (beliefEv?.input_data?.graph_snapshot as GraphSnapshot | undefined) ||
              (dagEv?.output_data?.graph_snapshot as GraphSnapshot | undefined) ||
              trace?.graph_snapshot ||
              null;
            return graphToShow ? (
              <div className="space-y-3">
                <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-3 text-[11px] text-slate-700">
                  Live <strong>AdaptiveBeliefGraph</strong> showing actual claim nodes, parent-child dependencies, evidence links, and weakest-link effective confidence propagation.
                </div>
                <EpistemicDAG graph={graphToShow} />
              </div>
            ) : (
              <EmptyStageBox title="Epistemic Dependency DAG" />
            );
          })()
        )}

        {/* G. Dual-Granularity NLI Verification */}
        {selectedStage === 'nli_verification' && (
          nliPairEvents.length > 0 || nliJointEvents.length > 0 ? (
            <div className="space-y-3">
              {nliPairEvents.map((nev) => {
                const ent = Number(nev.output_data.effective_ent ?? 0);
                const neu = Number(nev.output_data.p_neu ?? 0);
                const con = Number(nev.output_data.effective_con ?? 0);
                const rescue = nev.input_data.single_sentence_rescue as {
                  p_ent_window2?: number;
                  p_ent_single_sentence?: number;
                  rescued?: boolean;
                } | null;
                const windows = (nev.input_data.windows || []) as string[];
                const filterNote = nev.output_data.filter_note as string | null;

                return (
                  <div key={nev.seq} className="rounded-xl border border-blue-100 bg-white p-3 space-y-2.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold text-slate-900">
                        {String(nev.input_data.claim_id || '').toUpperCase()} vs {nev.input_data.passage_title}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          nev.output_data.decision === 'SUPPORTS'
                            ? 'bg-emerald-100 text-emerald-800'
                            : nev.output_data.decision === 'CONTRADICTS'
                            ? 'bg-rose-100 text-rose-800'
                            : 'bg-slate-100 text-slate-700'
                        }`}
                      >
                        {nev.output_data.decision}
                      </span>
                    </div>

                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2 text-[11px] space-y-1">
                      <p><strong className="text-slate-700">Claim:</strong> {nev.input_data.claim_text}</p>
                      <p className="text-slate-600"><strong>Evidence:</strong> {nev.input_data.evidence_text}</p>
                    </div>

                    {/* Animated Probability Bars */}
                    <div className="space-y-1.5 text-[11px]">
                      <div>
                        <div className="flex justify-between mb-0.5">
                          <span className="font-medium text-emerald-700">Entailment Probability</span>
                          <span className="font-mono font-semibold text-emerald-700">{(ent * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                          <div className="h-full bg-emerald-500 transition-all duration-500" style={{ width: `${Math.min(100, ent * 100)}%` }} />
                        </div>
                      </div>
                      <div>
                        <div className="flex justify-between mb-0.5">
                          <span className="font-medium text-slate-600">Neutral Probability</span>
                          <span className="font-mono font-semibold text-slate-600">{(neu * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                          <div className="h-full bg-slate-400 transition-all duration-500" style={{ width: `${Math.min(100, neu * 100)}%` }} />
                        </div>
                      </div>
                      <div>
                        <div className="flex justify-between mb-0.5">
                          <span className="font-medium text-rose-700">Contradiction Probability</span>
                          <span className="font-mono font-semibold text-rose-700">{(con * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                          <div className="h-full bg-rose-500 transition-all duration-500" style={{ width: `${Math.min(100, con * 100)}%` }} />
                        </div>
                      </div>
                    </div>

                    {windows.length > 0 && (
                      <div className="text-[10.5px] text-slate-600 bg-blue-50/40 border border-blue-100 rounded-lg p-2">
                        <strong>2-Sentence Sliding Windows ({windows.length}):</strong>
                        <ul className="mt-1 list-disc list-inside space-y-0.5">
                          {windows.slice(0, 3).map((w, wi) => (
                            <li key={wi} className="truncate" title={w}>{w}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {rescue && (
                      <div className="rounded-lg border border-sky-200 bg-sky-50 p-2 text-[10.5px] text-sky-900">
                        <strong>Single-Sentence Neutral Rescue:</strong> Window-2 Entailment was{' '}
                        <code>{(rescue.p_ent_window2 ?? 0).toFixed(3)}</code>; single-sentence check scored{' '}
                        <code>{(rescue.p_ent_single_sentence ?? 0).toFixed(3)}</code>{' '}
                        ({rescue.rescued ? 'Rescued!' : 'No higher entailment found'}).
                      </div>
                    )}

                    {filterNote && (
                      <div className="rounded-lg border border-amber-200 bg-amber-50 p-2 text-[10.5px] text-amber-900">
                        <strong>Contradiction Guard Triggered:</strong> <code>{filterNote}</code> (raw contradiction{' '}
                        <code>{Number(nev.output_data.raw_con ?? 0).toFixed(3)}</code> suppressed to{' '}
                        <code>{con.toFixed(3)}</code>).
                      </div>
                    )}

                    <p className="text-[11px] text-slate-600">{nev.explanation}</p>
                  </div>
                );
              })}

              {nliJointEvents.map((jev) => (
                <div key={jev.seq} className="rounded-xl border border-indigo-200 bg-indigo-50/40 p-3 text-xs space-y-1.5">
                  <span className="font-bold text-indigo-900">Cross-Passage Compositional Joint Verification</span>
                  <p className="text-[11px] text-slate-700">{jev.explanation}</p>
                </div>
              ))}
            </div>
          ) : (
            <EmptyStageBox title="Dual-Granularity NLI Verification" />
          )
        )}

        {/* H. Belief Propagation & Mathematical Calculations */}
        {selectedStage === 'belief_propagation' && (
          beliefEv && beliefEv.calculations?.claims ? (
            <div className="space-y-3">
              <div className="rounded-xl border border-blue-200 bg-blue-50/50 p-3 text-[11px] space-y-1">
                <p className="font-bold text-blue-900">Belief Update Equations</p>
                <p className="font-mono text-slate-800">
                  zᵢ = clip(logit(c₀) + 1.8 × ΣSupport − 2.5 × ΣContradiction, −6, +6)
                </p>
                <p className="font-mono text-slate-800">
                  Confidence = sigmoid(zᵢ) · Effective Confidence = min(Claim Confidence, Parent Effective Confidences)
                </p>
              </div>

              {(beliefEv.calculations.claims as Array<Record<string, any>>).map((cc) => (
                <div key={cc.claim_id} className="rounded-xl border border-blue-100 bg-white p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-slate-900">
                      Claim {String(cc.claim_id).toUpperCase()} ({cc.status})
                    </span>
                    <span className="font-bold text-blue-700">
                      Effective: {(Number(cc.effective_conf) * 100).toFixed(1)}%
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-700">{cc.text}</p>

                  <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5 font-mono text-[10.5px] space-y-1">
                    <div>Prior belief c₀ = {cc.c0} → logit(c₀) = {cc.logit_c0}</div>
                    <div className="text-emerald-700">
                      + {cc.w_s} × ΣSupport ({cc.sum_support}) = +{cc.weighted_support}
                    </div>
                    <div className="text-rose-700">
                      − {cc.w_c} × ΣContradiction ({cc.sum_contradiction}) = −{cc.weighted_contradiction}
                    </div>
                    <div className="pt-1 border-t border-slate-200 font-semibold text-slate-900">
                      Updated Logit z = clip({cc.unclipped_z}, −{cc.clip}, +{cc.clip}) = {cc.updated_logit}
                    </div>
                    <div className="text-blue-700 font-semibold">
                      Claim Confidence = sigmoid({cc.updated_logit}) = {(Number(cc.sigmoid_conf) * 100).toFixed(2)}%
                    </div>
                    {Array.isArray(cc.parent_constraints) && cc.parent_constraints.length > 0 && (
                      <div className="text-amber-800">
                        Parent constraints: min(
                        {cc.parent_constraints
                          .map((pc: { parent_id: string; parent_eff: number }) => `${pc.parent_id}: ${(pc.parent_eff * 100).toFixed(1)}%`)
                          .join(', ')}
                        ) → Effective = {(Number(cc.effective_conf) * 100).toFixed(2)}%
                      </div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <EmptyStageBox title="Belief & Confidence Propagation" />
          )
        )}

        {/* I. Adaptive Retrieval & Self-Consistency */}
        {selectedStage === 'adaptive_control' && (
          hopGateEvents.length > 0 || scEv || stopEv ? (
            <div className="space-y-3">
              {hopGateEvents.map((hg, idx) => {
                const calc = (hg.calculations || {}) as Record<string, any>;
                const inp = hg.input_data || {};
                const ceil = inp.emergency_ceilings || {};
                return (
                  <div key={hg.seq} className="rounded-xl border border-blue-100 p-3 space-y-2 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-slate-900 flex items-center gap-1.5">
                        <Scale className="h-3.5 w-3.5 text-blue-600" />
                        Adaptive Budget Decision #{idx + 1}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          hg.output_data.authorized ? 'bg-amber-100 text-amber-800' : 'bg-emerald-100 text-emerald-800'
                        }`}
                      >
                        {hg.output_data.authorized ? 'Continue Retrieval' : 'Stop Hops'}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-600">{hg.explanation}</p>
                    <div className="grid grid-cols-2 gap-1.5 text-[11px] bg-slate-50 rounded-lg p-2.5 border border-slate-200">
                      <span>Expected Benefit:</span>
                      <span className="font-mono font-semibold">
                        {calc.expected_benefit !== undefined ? calc.expected_benefit : 'Not available'}
                      </span>
                      <span>Marginal Cost:</span>
                      <span className="font-mono font-semibold">
                        {calc.marginal_cost !== undefined ? calc.marginal_cost : 'Not available'}
                      </span>
                      <span>Utility Ratio:</span>
                      <span className="font-mono font-semibold">
                        {calc.utility_ratio !== undefined ? calc.utility_ratio : 'Not available'}
                      </span>
                      <span>Used / Max Language Model Calls:</span>
                      <span className="font-mono">{inp.llm_calls} / {ceil.max_llm_calls}</span>
                      <span>Used / Max Retrieval Ops:</span>
                      <span className="font-mono">{inp.retrieval_ops} / {ceil.max_retrieval_ops}</span>
                      <span>Used / Max NLI Ops:</span>
                      <span className="font-mono">{inp.nli_ops} / {ceil.max_nli_ops}</span>
                    </div>
                  </div>
                );
              })}

              {scEv && (
                <div className="rounded-xl border border-blue-100 p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-slate-900 flex items-center gap-1.5">
                      <Cpu className="h-3.5 w-3.5 text-blue-600" />
                      Conditional Self-Consistency
                    </span>
                    <span className="rounded-full bg-blue-50 text-blue-700 px-2 py-0.5 text-[10px] font-semibold">
                      {scEv.output_data.triggered ? `${scEv.output_data.samples_allocated} Samples Drawn` : 'Skipped'}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-600">{scEv.explanation}</p>
                  {Array.isArray(scEv.output_data.samples) && scEv.output_data.samples.length > 0 && (
                    <div className="space-y-1">
                      {scEv.output_data.samples.map((s: { sample_idx: number; answer: string }) => (
                        <div key={s.sample_idx} className="rounded bg-slate-50 border border-slate-200 px-2.5 py-1 text-[11px]">
                          Sample #{s.sample_idx + 1}: <strong>{s.answer}</strong>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {stopEv && (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-3 text-xs">
                  <span className="font-bold text-emerald-900">Loop Stopping Decision: </span>
                  <code>{stopEv.output_data.stop_reason}</code>
                </div>
              )}
            </div>
          ) : (
            <EmptyStageBox title="Adaptive Retrieval & Self-Consistency" />
          )
        )}

        {/* J. Final Answer / Abstention Gate */}
        {selectedStage === 'final_decision' && (
          finalEv ? (
            <div className="space-y-3 text-xs">
              <div
                className={`rounded-xl border p-3.5 ${
                  finalEv.output_data.abstained
                    ? 'border-rose-200 bg-rose-50/60'
                    : 'border-emerald-200 bg-emerald-50/60'
                }`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="font-bold uppercase text-[10px] tracking-wider text-slate-600">
                    Final Decision
                  </span>
                  {finalEv.output_data.abstained ? (
                    <span className="inline-flex items-center gap-1 font-bold text-rose-700">
                      <ShieldAlert className="h-3.5 w-3.5" /> Abstained
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 font-bold text-emerald-700">
                      <ShieldCheck className="h-3.5 w-3.5" /> Accepted
                    </span>
                  )}
                </div>
                <p className="text-base font-bold text-slate-900">{finalEv.output_data.final_answer}</p>
                <p className="mt-1 text-[11px] text-slate-600">{finalEv.explanation}</p>
              </div>

              <div className="rounded-xl border border-blue-100 p-3 space-y-1.5 text-[11px]">
                <div className="flex justify-between">
                  <span className="text-slate-500">Initial Draft Answer:</span>
                  <span className="font-semibold text-slate-800">{finalEv.output_data.draft_answer}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Heuristic Belief Confidence:</span>
                  <span className="font-bold text-blue-700">
                    {((finalEv.output_data.answer_confidence ?? 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Calibrated Probability?</span>
                  <span className="text-slate-700">No (bounded logit-sigmoid heuristic score)</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Critical Chain Verified:</span>
                  <span className="font-semibold">
                    {finalEv.output_data.critical_chain_verified ? 'Yes' : 'No'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Contradiction Veto Triggered:</span>
                  <span className="font-semibold">
                    {finalEv.output_data.has_contradiction_veto ? 'Yes' : 'No'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Output Gate Reason:</span>
                  <code className="text-slate-800">{finalEv.output_data.output_reason}</code>
                </div>
              </div>
            </div>
          ) : (
            <EmptyStageBox title="Final Answer / Abstention Gate" />
          )
        )}
      </div>
    </div>
  );
};
