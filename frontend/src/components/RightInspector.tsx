import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileSearch,
  Gauge,
  GitBranch,
  Layers,
  Maximize2,
  Minimize2,
  Network,
  ShieldAlert,
  ShieldCheck,
  X,
  XCircle,
} from 'lucide-react';
import type { QATraceResponse } from '../types';
import { EpistemicDAG } from './EpistemicDAG';

interface RightInspectorProps {
  trace: QATraceResponse | null;
  highlightPulse?: boolean;
  isExpanded?: boolean;
  onToggleExpand?: () => void;
  onClose?: () => void;
}

type TabKey = 'overview' | 'dag' | 'claims' | 'evidence' | 'budget';

function statusBadge(status: string) {
  switch (status) {
    case 'supported':
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[10px] font-semibold text-emerald-700">
          <CheckCircle2 className="h-3 w-3" />
          Supported
        </span>
      );
    case 'refuted':
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 border border-rose-200 px-2 py-0.5 text-[10px] font-semibold text-rose-700">
          <XCircle className="h-3 w-3" />
          Refuted
        </span>
      );
    case 'ambiguous':
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-[10px] font-semibold text-amber-700">
          <AlertCircle className="h-3 w-3" />
          Ambiguous
        </span>
      );
    default:
      return (
        <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 border border-slate-200 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
          Unverified
        </span>
      );
  }
}

export const RightInspector: React.FC<RightInspectorProps> = ({
  trace,
  highlightPulse = false,
  isExpanded = false,
  onToggleExpand,
  onClose,
}) => {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [expandedEvidenceIdx, setExpandedEvidenceIdx] = useState<number | null>(0);
  const bodyRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setExpandedEvidenceIdx(0);
    if (bodyRef.current) {
      bodyRef.current.scrollTop = 0;
    }
  }, [trace?.question_id]);

  if (!trace) {
    return (
      <aside className="flex h-full flex-col bg-white border-l border-blue-100 overflow-hidden">
        <div className="px-4 py-3 border-b border-blue-100 bg-gradient-to-r from-white to-blue-50/80">
          <h2 className="text-sm font-semibold text-slate-900">Epistemic Trace Inspector</h2>
          <p className="text-[11px] text-slate-500">
            Belief graph, Natural Language Inference verification, hops & budget telemetry
          </p>
        </div>
        <div className="flex-1 flex flex-col items-center justify-center p-6 text-center">
          <div className="h-12 w-12 rounded-2xl bg-blue-50 border border-blue-100 text-blue-600 flex items-center justify-center mb-3">
            <Network className="h-6 w-6" />
          </div>
          <p className="text-sm font-semibold text-slate-800">No Reasoning Trace Selected</p>
          <p className="mt-1 text-xs text-slate-500 max-w-xs leading-relaxed">
            Ask a question in the center chat panel to inspect the live Epistemic Dependency Directed Acyclic Graph, DeBERTa-v3 Natural Language Inference scores, multi-hop retrieval trace, and confidence calibration.
          </p>
        </div>
      </aside>
    );
  }

  const es = trace.epistemic_state;
  const bt = trace.budget_trace;
  const qp = trace.query_profile;

  const tabs: Array<{ key: TabKey; label: string; icon: React.ReactNode }> = [
    { key: 'overview', label: 'Overview', icon: <Gauge className="h-3.5 w-3.5" /> },
    { key: 'dag', label: 'Dependency Graph', icon: <Network className="h-3.5 w-3.5" /> },
    { key: 'claims', label: `Claims (${trace.claims.length})`, icon: <Layers className="h-3.5 w-3.5" /> },
    { key: 'evidence', label: `Sources (${trace.evidence_sources.length})`, icon: <FileSearch className="h-3.5 w-3.5" /> },
    { key: 'budget', label: 'Budget', icon: <Activity className="h-3.5 w-3.5" /> },
  ];

  return (
    <aside
      className={`flex h-full flex-col bg-white border-l border-blue-100 overflow-hidden transition-shadow ${
        highlightPulse ? 'ring-2 ring-inset ring-blue-400' : ''
      }`}
    >
      {/* Inspector Header */}
      <div className="px-4 py-3 border-b border-blue-100 bg-gradient-to-r from-white to-blue-50/80">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">Epistemic Trace Inspector</h2>
          <div className="flex items-center gap-1.5">
            <span className="rounded-full bg-blue-50 border border-blue-200 px-2 py-0.5 text-[10px] font-semibold text-blue-700 uppercase">
              {trace.retriever}
            </span>
            {onToggleExpand && (
              <button
                type="button"
                onClick={onToggleExpand}
                title={isExpanded ? 'Exit expanded view' : 'Expand trace inspector'}
                className="p-1 rounded-lg text-slate-500 hover:text-blue-700 hover:bg-blue-50 transition-colors"
              >
                {isExpanded ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
              </button>
            )}
            {onClose && (
              <button
                type="button"
                onClick={onClose}
                title="Close inspector"
                className="p-1 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-100 transition-colors"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
        <p className="mt-0.5 text-[11px] text-slate-500 truncate" title={trace.question}>
          Question: {trace.question}
        </p>
      </div>

      {/* Tab Navigation */}
      <div className="flex items-center gap-1 px-2.5 py-2 border-b border-blue-100 bg-slate-50/70 overflow-x-auto">
        {tabs.map((tab) => (
          <button
            key={tab.key}
            type="button"
            onClick={() => setActiveTab(tab.key)}
            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors ${
              activeTab === tab.key
                ? 'bg-blue-600 text-white shadow-xs'
                : 'text-slate-600 hover:bg-blue-50 hover:text-blue-700'
            }`}
          >
            {tab.icon}
            {tab.label}
          </button>
        ))}
      </div>

      {/* Tab Body */}
      <div ref={bodyRef} className="flex-1 overflow-y-auto p-4 space-y-4">
        {activeTab === 'overview' && (
          <>
            {/* Final Decision Card */}
            <div
              className={`rounded-xl border p-3.5 ${
                trace.abstained
                  ? 'border-amber-200 bg-amber-50/60'
                  : 'border-emerald-200 bg-emerald-50/50'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-600">
                  Final Answer Decision
                </span>
                {trace.abstained ? (
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-amber-800">
                    <ShieldAlert className="h-3.5 w-3.5" /> Abstained
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-emerald-800">
                    <ShieldCheck className="h-3.5 w-3.5" /> Answered
                  </span>
                )}
              </div>
              <p className="text-base font-bold text-slate-900">{trace.final_answer}</p>
              <div className="mt-2 grid grid-cols-2 gap-2 text-[11px]">
                <div className="rounded-lg bg-white/80 px-2.5 py-1.5 border border-slate-200/70">
                  <span className="block text-[10px] text-slate-500">Output Gate Reason</span>
                  <code className="font-semibold text-slate-800">{trace.output_reason}</code>
                </div>
                <div className="rounded-lg bg-white/80 px-2.5 py-1.5 border border-slate-200/70">
                  <span className="block text-[10px] text-slate-500">Loop Stop Reason</span>
                  <code className="font-semibold text-slate-800">{trace.stop_reason}</code>
                </div>
              </div>
            </div>

            {/* 4 Core Epistemic Metrics */}
            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-3">
                <span className="text-[11px] font-medium text-slate-500">Answer Confidence</span>
                <p className="mt-0.5 text-xl font-bold text-blue-700">
                  {(es.answer_confidence * 100).toFixed(1)}%
                </p>
                <p className="mt-0.5 text-[10px] text-slate-500">
                  Weakest-link minimum (Claim {es.answer_confidence_detail?.limiting_claim_id || 'none'})
                </p>
              </div>

              <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-3">
                <span className="text-[11px] font-medium text-slate-500">Evidence Sufficiency</span>
                <p className="mt-0.5 text-xl font-bold text-slate-900">
                  {(es.evidence_sufficiency * 100).toFixed(0)}%
                </p>
                <p className="mt-0.5 text-[10px] text-slate-500">
                  {es.evidence_sufficiency_detail?.supported_critical_claims ?? 0} /{' '}
                  {es.evidence_sufficiency_detail?.total_critical_claims ?? 0} critical claims
                </p>
              </div>

              <div className="rounded-xl border border-blue-100 bg-white p-3">
                <span className="text-[11px] font-medium text-slate-500">Dependency Chain</span>
                <p
                  className={`mt-0.5 text-sm font-bold ${
                    es.dependency_completeness ? 'text-emerald-700' : 'text-amber-700'
                  }`}
                >
                  {es.dependency_completeness ? 'Complete' : 'Incomplete'}
                </p>
                <p className="mt-0.5 text-[10px] text-slate-500">
                  Hops executed: {trace.total_hops}
                </p>
              </div>

              <div className="rounded-xl border border-blue-100 bg-white p-3">
                <span className="text-[11px] font-medium text-slate-500">Contradiction Risk</span>
                <p
                  className={`mt-0.5 text-sm font-bold ${
                    es.contradiction_risk >= 0.8 ? 'text-rose-700' : 'text-slate-900'
                  }`}
                >
                  {(es.contradiction_risk * 100).toFixed(1)}%
                </p>
                <p className="mt-0.5 text-[10px] text-slate-500">
                  Veto threshold: {(trace.settings_used.theta_contradiction * 100).toFixed(0)}%
                </p>
              </div>
            </div>

            {/* Self-Consistency & Query Profile */}
            <div className="rounded-xl border border-blue-100 bg-white p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
                  <Cpu className="h-3.5 w-3.5 text-blue-600" />
                  Conditional Self-Consistency
                </span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    trace.self_consistency.triggered
                      ? 'bg-blue-100 text-blue-800'
                      : 'bg-slate-100 text-slate-600'
                  }`}
                >
                  {trace.self_consistency.triggered
                    ? `Triggered (${trace.self_consistency.samples_allocated} samples)`
                    : 'Not Triggered'}
                </span>
              </div>
              <p className="text-[11px] text-slate-500">
                Self-Consistency Decision: <code className="text-slate-700">{trace.self_consistency.stop_reason}</code>
              </p>
            </div>

            <div className="rounded-xl border border-blue-100 bg-white p-3.5 space-y-2">
              <h3 className="text-xs font-semibold text-slate-800">Query Analyzer Profile</h3>
              <div className="grid grid-cols-2 gap-y-1.5 text-[11px]">
                <span className="text-slate-500">Reasoning Type:</span>
                <span className="font-semibold text-slate-800 capitalize">{qp.reasoning_type}</span>
                <span className="text-slate-500">Estimated Hops:</span>
                <span className="font-semibold text-slate-800">{qp.estimated_hops}</span>
                <span className="text-slate-500">Initial Retrieval Top-k:</span>
                <span className="font-semibold text-slate-800">{qp.initial_k}</span>
                <span className="text-slate-500">Bridge Risk:</span>
                <span className="font-semibold text-slate-800">{(qp.bridge_risk * 100).toFixed(0)}%</span>
                <span className="text-slate-500">Ambiguity Score:</span>
                <span className="font-semibold text-slate-800">{(qp.ambiguity_score * 100).toFixed(0)}%</span>
              </div>
              {qp.entities.length > 0 && (
                <div className="pt-1">
                  <span className="text-[10px] text-slate-500 block mb-1">Extracted Entities:</span>
                  <div className="flex flex-wrap gap-1">
                    {qp.entities.map((ent) => (
                      <span
                        key={ent}
                        className="rounded-md bg-blue-50 border border-blue-100 px-1.5 py-0.5 text-[10px] font-medium text-blue-800"
                      >
                        {ent}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Unresolved Requirements */}
            {es.unresolved_requirements.length > 0 && (
              <div className="rounded-xl border border-amber-200 bg-amber-50/50 p-3.5 space-y-2">
                <h3 className="text-xs font-semibold text-amber-900">
                  Unresolved Epistemic Requirements ({es.unresolved_requirements.length})
                </h3>
                {es.unresolved_requirements.map((ur) => (
                  <div key={ur.claim_id} className="rounded-lg bg-white border border-amber-100 p-2 text-[11px]">
                    <div className="flex items-center justify-between font-semibold text-slate-800">
                      <span>{ur.claim_id.toUpperCase()}</span>
                      <span className="text-amber-700">{ur.reason}</span>
                    </div>
                    <p className="mt-0.5 text-slate-600">{ur.text}</p>
                  </div>
                ))}
              </div>
            )}
          </>
        )}

        {activeTab === 'dag' && <EpistemicDAG graph={trace.graph_snapshot} />}

        {activeTab === 'claims' && (
          <div className="space-y-4">
            <div className="space-y-2.5">
              <h3 className="text-xs font-semibold text-slate-800">
                Atomic & Bridge Claims ({trace.claims.length})
              </h3>
              {trace.claims.length === 0 ? (
                <p className="text-xs text-slate-500 rounded-xl border border-slate-200 p-3 bg-slate-50">
                  No claims were decomposed because the draft answer was unknown.
                </p>
              ) : (
                trace.claims.map((cl) => (
                  <div key={cl.id} className="rounded-xl border border-blue-100 bg-white p-3 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <span className="text-xs font-bold text-slate-900">{cl.id.toUpperCase()}</span>
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                          {cl.is_answer_bearing ? 'answer-bearing' : cl.claim_type}
                        </span>
                      </div>
                      {statusBadge(cl.status)}
                    </div>
                    <p className="text-xs text-slate-800 leading-relaxed">{cl.text}</p>
                    <div className="flex flex-wrap items-center gap-3 text-[10px] font-mono text-slate-500">
                      <span>Effective Confidence: {(cl.eff * 100).toFixed(1)}%</span>
                      <span>Local Confidence: {(cl.conf * 100).toFixed(1)}%</span>
                      <span>Prior Confidence: {cl.c0.toFixed(2)}</span>
                      <span>Logit Score: {cl.raw_logit.toFixed(2)}</span>
                      {cl.depends_on.length > 0 && (
                        <span className="text-blue-700">Depends On: {cl.depends_on.join(', ')}</span>
                      )}
                    </div>
                    {cl.supporting_evidence.length > 0 && (
                      <div className="text-[11px] text-emerald-800 bg-emerald-50/70 rounded-lg px-2.5 py-1.5">
                        {cl.supporting_evidence.map((s) => (
                          <div key={s.evidence_id}>
                            + <strong>{s.title}</strong> (entailment: {(s.score * 100).toFixed(1)}%)
                          </div>
                        ))}
                      </div>
                    )}
                    {cl.contradicting_evidence.length > 0 && (
                      <div className="text-[11px] text-rose-800 bg-rose-50/70 rounded-lg px-2.5 py-1.5">
                        {cl.contradicting_evidence.map((s) => (
                          <div key={s.evidence_id}>
                            − <strong>{s.title}</strong> (contradiction: {(s.score * 100).toFixed(1)}%)
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>

            {/* NLI Verification Audit Table */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-800">Natural Language Inference Verification Log</h3>
                <span className="text-[11px] text-slate-500">
                  {trace.nli_summary.pairs_verified} verified · {trace.nli_summary.pairs_skipped} skipped
                </span>
              </div>

              {trace.nli_summary.audit_log.length === 0 ? (
                <p className="text-xs text-slate-500">No Natural Language Inference pairs evaluated.</p>
              ) : (
                <div className="overflow-x-auto rounded-xl border border-blue-100">
                  <table className="w-full text-left text-[11px]">
                    <thead className="bg-blue-50/70 text-slate-600">
                      <tr>
                        <th className="px-2.5 py-2 font-semibold">Claim</th>
                        <th className="px-2.5 py-2 font-semibold">Passage</th>
                        <th className="px-2.5 py-2 font-semibold">Entailment</th>
                        <th className="px-2.5 py-2 font-semibold">Contradiction</th>
                        <th className="px-2.5 py-2 font-semibold">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white">
                      {trace.nli_summary.audit_log.map((row, idx) => (
                        <tr key={idx}>
                          <td className="px-2.5 py-1.5 font-mono font-semibold text-slate-700">
                            {row.claim_id}
                          </td>
                          <td className="px-2.5 py-1.5 text-slate-700 max-w-[140px] truncate" title={row.passage_title}>
                            {row.passage_title}
                          </td>
                          <td className="px-2.5 py-1.5 font-mono text-emerald-700">
                            {row.action === 'verified' && row.effective_ent !== undefined
                              ? row.effective_ent.toFixed(2)
                              : '—'}
                          </td>
                          <td className="px-2.5 py-1.5 font-mono text-rose-700">
                            {row.action === 'verified' && row.effective_con !== undefined
                              ? row.effective_con.toFixed(2)
                              : '—'}
                          </td>
                          <td className="px-2.5 py-1.5 text-[10px]">
                            {row.action === 'skipped' ? (
                              <span className="text-slate-400">{row.skip_reason}</span>
                            ) : row.filter_note ? (
                              <span className="text-amber-700" title={row.filter_note}>
                                filtered
                              </span>
                            ) : (
                              <span className="text-blue-700 font-medium">verified</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === 'evidence' && (
          <div className="space-y-4">
            {/* Multi-hop trace */}
            <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
                  <GitBranch className="h-3.5 w-3.5 text-blue-600" />
                  Adaptive Retrieval Hops ({trace.total_hops})
                </span>
                <span className="text-[10px] font-mono text-slate-500">
                  Top-k sequence: [{trace.dynamic_k_per_retrieval.join(', ')}]
                </span>
              </div>

              {trace.hop_decisions.length === 0 ? (
                <p className="text-[11px] text-slate-600">
                  Resolved at Hop 0 (initial retrieval only; zero extra hops needed).
                </p>
              ) : (
                <div className="space-y-2">
                  {trace.hop_decisions.map((hd) => (
                    <div key={hd.hop} className="rounded-lg bg-white border border-blue-100 p-2.5 text-[11px]">
                      <div className="flex items-center justify-between font-semibold text-blue-800">
                        <span>Hop {hd.hop} · Top-k={hd.dynamic_k}</span>
                        <span>+{hd.novel_passages.length} novel passages</span>
                      </div>
                      <p className="mt-1 text-slate-700">
                        <strong>Query:</strong> {hd.query}
                      </p>
                      {hd.target_claim && (
                        <p className="mt-0.5 text-slate-500">
                          <strong>Target gap:</strong> {hd.target_claim}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Retrieved Document Sources */}
            <div className="space-y-2">
              <h3 className="text-xs font-semibold text-slate-800">
                Retrieved Evidence Pool ({trace.evidence_sources.length})
              </h3>
              {trace.evidence_sources.map((src, idx) => {
                const isOpen = expandedEvidenceIdx === idx;
                return (
                  <div
                    key={`${src.title}-${idx}`}
                    className="rounded-xl border border-blue-100 bg-white overflow-hidden"
                  >
                    <button
                      type="button"
                      onClick={() => setExpandedEvidenceIdx(isOpen ? null : idx)}
                      className="w-full flex items-center justify-between gap-2 px-3 py-2.5 text-left hover:bg-blue-50/40 transition-colors"
                    >
                      <div className="min-w-0">
                        <p className="text-xs font-semibold text-slate-800 truncate">{src.title}</p>
                        <p className="text-[10px] text-slate-500">
                          {src.filename}
                          {src.page ? ` · Page ${src.page}` : ''}
                          {src.chunk_index ? ` · Chunk ${src.chunk_index}` : ''}
                          {src.verified_in_nli ? ' · Natural Language Inference Verified' : ''}
                        </p>
                      </div>
                      {isOpen ? (
                        <ChevronUp className="h-4 w-4 text-slate-400 shrink-0" />
                      ) : (
                        <ChevronDown className="h-4 w-4 text-slate-400 shrink-0" />
                      )}
                    </button>
                    {isOpen && (
                      <div className="px-3 pb-3 pt-1 border-t border-slate-100 text-xs text-slate-700 leading-relaxed bg-slate-50/40">
                        {src.sentences && src.sentences.length > 0 ? src.sentences.join(' ') : src.text}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {activeTab === 'budget' && (
          <div className="space-y-3.5">
            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-3">
                <span className="text-[10px] text-slate-500">Execution Latency</span>
                <p className="text-lg font-bold text-slate-900">
                  {(bt.wall_clock_ms / 1000).toFixed(2)} seconds
                </p>
                <span className="text-[10px] text-slate-500">{bt.wall_clock_ms.toFixed(0)} milliseconds total</span>
              </div>
              <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-3">
                <span className="text-[10px] text-slate-500">Estimated API Cost</span>
                <p className="text-lg font-bold text-blue-700">
                  ${bt.api_cost_usd.toFixed(5)}
                </p>
                <span className="text-[10px] text-slate-500">{bt.total_tokens.toLocaleString()} tokens</span>
              </div>
            </div>

            <div className="rounded-xl border border-blue-100 bg-white p-3.5 space-y-2 text-xs">
              <h3 className="font-semibold text-slate-800">12-Dimension Resource Telemetry</h3>
              <div className="grid grid-cols-2 gap-y-1.5 text-[11px]">
                <span className="text-slate-500">Total Language Model Calls:</span>
                <span className="font-mono font-semibold text-slate-800">{bt.llm_calls}</span>
                <span className="text-slate-500">Initial Draft / Decomposition Calls:</span>
                <span className="font-mono text-slate-800">
                  {bt.initial_draft_calls} / {bt.decomposition_calls}
                </span>
                <span className="text-slate-500">Self-Consistency / Query Reformulations:</span>
                <span className="font-mono text-slate-800">
                  {bt.sc_samples} / {bt.query_reformulation_calls}
                </span>
                <span className="text-slate-500">Tokens (Input / Output):</span>
                <span className="font-mono text-slate-800">
                  {bt.in_tokens.toLocaleString()} / {bt.out_tokens.toLocaleString()}
                </span>
                <span className="text-slate-500">Retrieval Operations / Candidates:</span>
                <span className="font-mono text-slate-800">
                  {bt.retrieval_ops} / {bt.retrieval_candidates}
                </span>
                <span className="text-slate-500">Evidence Pool Size:</span>
                <span className="font-mono text-slate-800">{bt.pool_size}</span>
                <span className="text-slate-500">Natural Language Inference Operations:</span>
                <span className="font-mono text-slate-800">{bt.nli_ops}</span>
                <span className="text-slate-500">Reasoning Hops:</span>
                <span className="font-mono text-slate-800">{bt.reasoning_hops}</span>
              </div>
            </div>

            {bt.operating_budget && (
              <div className="rounded-xl border border-blue-100 bg-white p-3.5 space-y-1.5 text-[11px]">
                <h3 className="text-xs font-semibold text-slate-800">Adaptive Operating Budget</h3>
                <div className="flex justify-between">
                  <span className="text-slate-500">Complexity Tier:</span>
                  <span className="font-semibold uppercase text-blue-700">
                    {bt.operating_budget.complexity_tier || 'low'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Dynamic Reallocations:</span>
                  <span className="font-mono text-slate-800">
                    {bt.operating_budget.reallocations_count ?? 0}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Safety Ceiling Breached:</span>
                  <span className={bt.ceiling_breached ? 'font-semibold text-rose-600' : 'text-emerald-700'}>
                    {bt.ceiling_breached ? bt.breached_dimension : 'No'}
                  </span>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
