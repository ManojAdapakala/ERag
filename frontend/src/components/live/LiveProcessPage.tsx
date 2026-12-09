import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Clock,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
} from 'lucide-react';
import type {
  ArchitectureStageId,
  ExecutionDetail,
  ExecutionEvent,
  ExecutionSummary,
  StageVisualStatus,
} from '../../types';
import { ArchitectureGraph, type StageNodeState } from './ArchitectureGraph';
import { StageDetailsPanel } from './StageDetailsPanel';

interface LiveProcessPageProps {
  executions: ExecutionSummary[];
  activeExecution: ExecutionDetail | null;
  onSelectExecution: (executionId: string) => void;
  onBackToChat: () => void;
}

const ALL_STAGES: ArchitectureStageId[] = [
  'query_profiling',
  'budget_allocation',
  'document_retrieval',
  'initial_answer',
  'claim_decomposition',
  'dag_construction',
  'nli_verification',
  'belief_propagation',
  'adaptive_control',
  'final_decision',
];

function formatElapsed(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000);
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  const millis = Math.floor(ms % 1000);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(millis).padStart(3, '0')}`;
}

function summarizeObj(obj: Record<string, any> | null | undefined): string {
  if (!obj) return 'Not available';
  const keys = Object.keys(obj);
  if (keys.length === 0) return 'None';
  const parts: string[] = [];
  for (const k of keys.slice(0, 4)) {
    const v = obj[k];
    if (v === null || v === undefined) continue;
    if (typeof v === 'string') {
      parts.push(`${k}: "${v.length > 48 ? v.slice(0, 47) + '…' : v}"`);
    } else if (typeof v === 'number' || typeof v === 'boolean') {
      parts.push(`${k}: ${v}`);
    } else if (Array.isArray(v)) {
      parts.push(`${k}: [${v.length} item(s)]`);
    } else {
      parts.push(`${k}: {…}`);
    }
  }
  return parts.join(' · ') || 'Structured payload';
}

export const LiveProcessPage: React.FC<LiveProcessPageProps> = ({
  executions,
  activeExecution,
  onSelectExecution,
  onBackToChat,
}) => {
  const events = activeExecution?.events || [];
  const isLiveRunning = activeExecution?.status === 'running';

  // Visual playback state: when followLive=true, cursor tracks latest event automatically.
  const [followLive, setFollowLive] = useState(true);
  const [cursor, setCursor] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);
  const [selectedStage, setSelectedStage] = useState<ArchitectureStageId>('query_profiling');
  const [manualStageSelect, setManualStageSelect] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);

  // Reset playback state when switching executions
  useEffect(() => {
    setIsPlaying(false);
    setManualStageSelect(false);
    if (activeExecution?.status === 'running') {
      setFollowLive(true);
      setCursor(activeExecution.events.length);
    } else if (activeExecution) {
      setFollowLive(true);
      setCursor(activeExecution.events.length);
    } else {
      setCursor(0);
    }
  }, [activeExecution?.execution_id]);

  // Follow live events smoothly unless user paused playback
  useEffect(() => {
    if (followLive) {
      setCursor(events.length);
    }
  }, [events.length, followLive]);

  // Auto-follow active stage unless user clicked a node manually
  const visibleEvents = useMemo(
    () => events.slice(0, Math.min(cursor, events.length)),
    [events, cursor]
  );

  const currentEvent: ExecutionEvent | null =
    visibleEvents.length > 0 ? visibleEvents[visibleEvents.length - 1] : null;

  useEffect(() => {
    if (!manualStageSelect && currentEvent) {
      setSelectedStage(currentEvent.stage);
    }
  }, [currentEvent?.seq, manualStageSelect]);

  // Recorded trace step-by-step replay timer
  useEffect(() => {
    if (!isPlaying) return;
    if (cursor >= events.length) {
      setIsPlaying(false);
      return;
    }
    const intervalMs = Math.max(180, Math.round(750 / playbackSpeed));
    const timer = window.setTimeout(() => {
      setFollowLive(false);
      setManualStageSelect(false);
      setCursor((c) => Math.min(events.length, c + 1));
    }, intervalMs);
    return () => window.clearTimeout(timer);
  }, [isPlaying, cursor, events.length, playbackSpeed]);

  // Compute node visual states & active edge animations from visibleEvents
  const { stageStates, activeEdges, currentHop, completedOps } = useMemo(() => {
    const states: Record<ArchitectureStageId, StageNodeState> = {
      query_profiling: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      budget_allocation: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      document_retrieval: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      initial_answer: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      claim_decomposition: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      dag_construction: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      nli_verification: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      belief_propagation: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      adaptive_control: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
      final_decision: { status: 'idle', subtitle: 'Waiting...', durationMs: null, count: 0 },
    };

    const hotEdges = new Set<string>();
    let prevStage: ArchitectureStageId | null = null;
    let hop = 0;
    let ops = 0;

    for (const ev of visibleEvents) {
      hop = Math.max(hop, ev.hop ?? 0);
      ops = Math.max(ops, ev.operations_completed ?? 0);
      const st = states[ev.stage];
      if (!st) continue;
      st.status = ev.status as StageVisualStatus;
      st.count += 1;
      if (ev.duration_ms !== null && ev.duration_ms !== undefined) {
        st.durationMs = ev.duration_ms;
      }

      // Concise live subtitle per stage
      if (ev.stage === 'query_profiling' && ev.output_data.reasoning_type) {
        st.subtitle = `${ev.output_data.reasoning_type} · k₀=${ev.output_data.initial_k}`;
      } else if (ev.stage === 'budget_allocation' && ev.output_data.operating_budget) {
        st.subtitle = `${ev.output_data.operating_budget.complexity_tier} tier`;
      } else if (ev.stage === 'document_retrieval' && ev.output_data.retrieved_count !== undefined) {
        st.subtitle = `${ev.output_data.retrieved_count} retrieved (Hop ${ev.hop})`;
      } else if (ev.stage === 'initial_answer' && ev.output_data.draft_answer) {
        st.subtitle = String(ev.output_data.draft_answer);
      } else if (ev.stage === 'claim_decomposition' && Array.isArray(ev.output_data.claims)) {
        st.subtitle = `${ev.output_data.claims.length} claim(s)`;
      } else if (ev.stage === 'dag_construction' && ev.output_data.graph_snapshot) {
        st.subtitle = `${ev.output_data.graph_snapshot.claims?.length ?? 0} nodes`;
      } else if (ev.stage === 'nli_verification') {
        st.subtitle = ev.operation === 'nli_pair_verified'
          ? `${String(ev.input_data.claim_id || '').toUpperCase()} → ${ev.output_data.decision}`
          : ev.operation;
      } else if (ev.stage === 'belief_propagation' && ev.output_data.answer_confidence !== undefined) {
        st.subtitle = `Confidence ${(ev.output_data.answer_confidence * 100).toFixed(1)}%`;
      } else if (ev.stage === 'adaptive_control') {
        st.subtitle = ev.operation.replace(/_/g, ' ');
      } else if (ev.stage === 'final_decision' && ev.output_data.final_answer) {
        st.subtitle = String(ev.output_data.final_answer);
      } else {
        st.subtitle = ev.operation.replace(/_/g, ' ');
      }

      if (prevStage && prevStage !== ev.stage) {
        const edgeMap: Record<string, string> = {
          'query_profiling->budget_allocation': 'e_1_2',
          'budget_allocation->document_retrieval': 'e_2_3',
          'document_retrieval->initial_answer': 'e_3_4',
          'initial_answer->claim_decomposition': 'e_4_5',
          'claim_decomposition->dag_construction': 'e_5_6',
          'dag_construction->nli_verification': 'e_6_7',
          'nli_verification->belief_propagation': 'e_7_8',
          'belief_propagation->adaptive_control': 'e_8_9',
          'adaptive_control->final_decision': 'e_9_10',
          'adaptive_control->document_retrieval': 'e_loop_9_3',
          'initial_answer->adaptive_control': 'e_skip_4_9',
        };
        const eid = edgeMap[`${prevStage}->${ev.stage}`];
        if (eid) hotEdges.add(eid);
      }
      prevStage = ev.stage;
    }

    // If adaptive_control authorized another hop and retrieval ran again, light up loop edge
    if (hop > 0) {
      hotEdges.add('e_loop_9_3');
    }

    return { stageStates: states, activeEdges: hotEdges, currentHop: hop, completedOps: ops };
  }, [visibleEvents]);

  const handleTogglePlay = () => {
    if (isLiveRunning && followLive) {
      // Pause visual updates while backend continues safely
      setFollowLive(false);
      setIsPlaying(false);
      return;
    }
    if (isPlaying) {
      setIsPlaying(false);
      return;
    }
    // Start replay from beginning if currently at the end
    if (cursor >= events.length) {
      setCursor(0);
    }
    setFollowLive(false);
    setManualStageSelect(false);
    setIsPlaying(true);
  };

  const handleStep = (delta: number) => {
    setIsPlaying(false);
    setFollowLive(false);
    setManualStageSelect(false);
    setCursor((c) => Math.max(0, Math.min(events.length, c + delta)));
  };

  const handleResetView = () => {
    setIsPlaying(false);
    setFollowLive(true);
    setManualStageSelect(false);
    setCursor(events.length);
    setResetSignal((s) => s + 1);
  };

  const bt = activeExecution?.trace?.budget_trace;

  return (
    <div className="flex flex-1 min-h-0 flex-col bg-slate-50 overflow-hidden">
      {/* Page Sub-Header & Replay Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-blue-100 bg-white px-4 py-2.5">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onBackToChat}
            className="inline-flex items-center gap-1.5 rounded-xl border border-blue-200 bg-blue-50/50 px-3 py-1.5 text-xs font-semibold text-blue-700 hover:bg-blue-100 transition-colors shrink-0"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Workspace
          </button>

          <div className="min-w-0">
            <h2 className="text-sm font-bold text-slate-900">Live Process Visualization</h2>
            <p className="text-[11px] text-slate-500 truncate">
              Real-time execution & historical trace replay of E-RAG Adaptive
            </p>
          </div>
        </div>

        {/* Execution Selector + Playback Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={activeExecution?.execution_id || ''}
            onChange={(e) => onSelectExecution(e.target.value)}
            disabled={executions.length === 0}
            className="max-w-[270px] rounded-xl border border-blue-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800 focus:border-blue-500 focus:outline-none"
          >
            {executions.length === 0 ? (
              <option value="">No executions recorded yet</option>
            ) : (
              executions.map((ex) => (
                <option key={ex.execution_id} value={ex.execution_id}>
                  [{ex.status.toUpperCase()}] {ex.question.slice(0, 42)}
                  {ex.question.length > 42 ? '…' : ''}
                </option>
              ))
            )}
          </select>

          <div className="flex items-center gap-1 rounded-xl border border-blue-100 bg-blue-50/40 px-1.5 py-1">
            <button
              type="button"
              onClick={() => handleStep(-1)}
              disabled={cursor <= 0 || events.length === 0}
              title="Previous event"
              className="p-1 rounded-lg text-slate-600 hover:bg-white disabled:opacity-40"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={handleTogglePlay}
              disabled={events.length === 0}
              title={isPlaying || (isLiveRunning && followLive) ? 'Pause visual playback' : 'Play recorded trace'}
              className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:bg-slate-300"
            >
              {isPlaying || (isLiveRunning && followLive) ? (
                <>
                  <Pause className="h-3 w-3" /> Pause
                </>
              ) : (
                <>
                  <Play className="h-3 w-3" /> Play
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => handleStep(1)}
              disabled={cursor >= events.length}
              title="Next event"
              className="p-1 rounded-lg text-slate-600 hover:bg-white disabled:opacity-40"
            >
              <ChevronRight className="h-4 w-4" />
            </button>

            <input
              type="range"
              min={0}
              max={Math.max(1, events.length)}
              value={cursor}
              disabled={events.length === 0}
              onChange={(e) => {
                setIsPlaying(false);
                setFollowLive(false);
                setManualStageSelect(false);
                setCursor(Number(e.target.value));
              }}
              className="w-24 mx-1 accent-blue-600"
              title="Timeline scrub slider"
            />
            <span className="text-[10.5px] font-mono text-slate-600 px-1">
              {cursor}/{events.length}
            </span>

            <select
              value={playbackSpeed}
              onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
              className="rounded-lg border border-blue-200 bg-white px-1.5 py-0.5 text-[10.5px] font-semibold text-slate-700"
              title="Replay speed"
            >
              <option value={0.5}>0.5x</option>
              <option value={1}>1x</option>
              <option value={2}>2x</option>
              <option value={4}>4x</option>
            </select>

            <button
              type="button"
              onClick={handleResetView}
              title="Reset view & jump to latest"
              className="p-1 rounded-lg text-slate-600 hover:bg-white"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* No Execution Yet State */}
      {!activeExecution ? (
        <div className="flex-1 flex items-center justify-center p-6">
          <div className="max-w-lg rounded-2xl border border-blue-100 bg-white p-6 text-center shadow-xs">
            <div className="mx-auto mb-3 h-12 w-12 rounded-2xl bg-blue-50 border border-blue-100 text-blue-600 flex items-center justify-center">
              <Sparkles className="h-6 w-6" />
            </div>
            <h3 className="text-base font-bold text-slate-900">No Execution Selected</h3>
            <p className="mt-1.5 text-xs text-slate-600 leading-relaxed">
              Ask a question on the main Q&A workspace, then click <strong>View Live Process</strong> or <strong>Live Architecture</strong> to watch the real 10-stage E-RAG Adaptive pipeline execute step by step.
            </p>
            <button
              type="button"
              onClick={onBackToChat}
              className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Go Ask a Question
            </button>
          </div>
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col p-3 gap-3 overflow-y-auto">
          {/* TOP BANNER: What E-RAG Is Doing Right Now */}
          <div className="shrink-0 rounded-2xl border border-blue-200 bg-gradient-to-r from-white via-blue-50/60 to-sky-50/50 px-4 py-3 shadow-2xs">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1 flex-1 min-w-[260px]">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[10.5px] font-bold uppercase tracking-wider text-blue-700">
                    What E-RAG Is Doing Right Now
                  </span>
                  <span className="rounded-full bg-blue-600 text-white px-2.5 py-0.5 text-[10.5px] font-semibold">
                    Current Stage: {currentEvent ? currentEvent.stage_label : 'Initialized'}
                  </span>
                  {isLiveRunning && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-blue-100 text-blue-800 px-2 py-0.5 text-[10px] font-semibold animate-pulse">
                      Live Streaming
                    </span>
                  )}
                </div>
                <p className="text-sm font-semibold text-slate-900">
                  {currentEvent
                    ? currentEvent.explanation
                    : `Preparing to process question: "${activeExecution.question}"`}
                </p>
                {currentEvent && (
                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-600 pt-0.5">
                    <span>
                      <strong>Operation:</strong> <code>{currentEvent.operation}</code>
                    </span>
                    <span>
                      <strong>Input:</strong> {summarizeObj(currentEvent.input_data)}
                    </span>
                    <span>
                      <strong>Output:</strong> {summarizeObj(currentEvent.output_data)}
                    </span>
                    {currentEvent.calculations?.equation && (
                      <span>
                        <strong>Formula:</strong> <code>{currentEvent.calculations.equation}</code>
                      </span>
                    )}
                  </div>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2 text-[11px] shrink-0">
                <div className="rounded-xl bg-white border border-blue-100 px-3 py-1.5 text-center">
                  <span className="block text-[9.5px] text-slate-400 uppercase">Retrieval Hop</span>
                  <span className="font-bold text-slate-900">{currentHop}</span>
                </div>
                <div className="rounded-xl bg-white border border-blue-100 px-3 py-1.5 text-center">
                  <span className="block text-[9.5px] text-slate-400 uppercase">Completed Ops</span>
                  <span className="font-bold text-blue-700">{completedOps}</span>
                </div>
                <div className="rounded-xl bg-white border border-blue-100 px-3 py-1.5 text-center">
                  <span className="block text-[9.5px] text-slate-400 uppercase">Duration</span>
                  <span className="font-mono font-bold text-slate-900">
                    {currentEvent ? formatElapsed(currentEvent.elapsed_ms) : '00:00.000'}
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* CENTER + RIGHT: Interactive Architecture Diagram & Stage Detail Inspector */}
          <div
            className={`${
              isFullscreen
                ? 'fixed inset-3 z-50 bg-white rounded-2xl shadow-2xl p-3 grid grid-cols-1 lg:grid-cols-12 gap-3'
                : 'grid grid-cols-1 lg:grid-cols-12 gap-3 h-[430px] xl:h-[470px] shrink-0'
            }`}
          >
            <div className={isFullscreen ? 'lg:col-span-8 h-full min-h-0' : 'lg:col-span-7 xl:col-span-8 h-[430px] xl:h-[470px]'}>
              <ArchitectureGraph
                stageStates={stageStates}
                selectedStage={selectedStage}
                activeEdges={activeEdges}
                currentHop={currentHop}
                isFullscreen={isFullscreen}
                resetSignal={resetSignal}
                onSelectStage={(stage) => {
                  setManualStageSelect(true);
                  setSelectedStage(stage);
                }}
                onToggleFullscreen={() => setIsFullscreen((f) => !f)}
              />
            </div>

            <div className={isFullscreen ? 'lg:col-span-4 h-full min-h-0' : 'lg:col-span-5 xl:col-span-4 h-[430px] xl:h-[470px] min-h-0'}>
              <StageDetailsPanel
                selectedStage={selectedStage}
                eventsUpToCursor={visibleEvents}
                trace={activeExecution.trace}
                question={activeExecution.question}
              />
            </div>
          </div>

          {/* BOTTOM: Chronological Execution Timeline & Performance Metrics */}
          <div className="shrink-0 rounded-2xl border border-blue-100 bg-white p-3.5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Clock className="h-4 w-4 text-blue-600" />
                <h3 className="text-xs font-bold text-slate-900">
                  Live Execution Timeline ({visibleEvents.length} events)
                </h3>
              </div>

              {bt && (
                <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-600">
                  <span className="inline-flex items-center gap-1">
                    <Activity className="h-3.5 w-3.5 text-blue-600" />
                    Language Model Calls: <strong>{bt.llm_calls}</strong>
                  </span>
                  <span>
                    Tokens: <strong>{bt.total_tokens.toLocaleString()}</strong>
                  </span>
                  <span>
                    Retrieval Operations: <strong>{bt.retrieval_ops}</strong>
                  </span>
                  <span>
                    Natural Language Inference Ops: <strong>{bt.nli_ops}</strong>
                  </span>
                  <span>
                    Total Time: <strong>{(bt.wall_clock_ms / 1000).toFixed(2)} seconds</strong>
                  </span>
                </div>
              )}
            </div>

            {/* Stage Quick-Filter Pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              {ALL_STAGES.map((st, idx) => (
                <button
                  key={st}
                  type="button"
                  onClick={() => {
                    setManualStageSelect(true);
                    setSelectedStage(st);
                  }}
                  className={`rounded-lg px-2 py-0.5 text-[10px] font-semibold transition-colors ${
                    selectedStage === st
                      ? 'bg-blue-600 text-white'
                      : stageStates[st].count > 0
                      ? 'bg-blue-50 text-blue-700 hover:bg-blue-100'
                      : 'bg-slate-100 text-slate-400'
                  }`}
                >
                  {idx + 1}. {st.replace(/_/g, ' ')}
                </button>
              ))}
            </div>

            <div className="max-h-44 overflow-y-auto divide-y divide-slate-100 rounded-xl border border-slate-200/80">
              {visibleEvents.length === 0 ? (
                <div className="p-3 text-center text-xs text-slate-400">
                  Waiting for execution events...
                </div>
              ) : (
                visibleEvents.map((ev, idx) => {
                  const isActiveRow = idx === visibleEvents.length - 1;
                  return (
                    <button
                      key={ev.seq}
                      type="button"
                      onClick={() => {
                        setIsPlaying(false);
                        setFollowLive(false);
                        setCursor(idx + 1);
                        setManualStageSelect(true);
                        setSelectedStage(ev.stage);
                      }}
                      className={`w-full flex items-center justify-between gap-3 px-3 py-1.5 text-left text-[11px] hover:bg-blue-50/60 transition-colors ${
                        isActiveRow ? 'bg-blue-50/80 font-medium' : ''
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span className="font-mono text-[10.5px] text-slate-500 shrink-0">
                          {formatElapsed(ev.elapsed_ms)}
                        </span>
                        <span className="rounded bg-blue-100/70 text-blue-800 px-1.5 py-0.5 text-[9.5px] font-semibold shrink-0">
                          {ev.stage_label}
                        </span>
                        <span className="text-slate-800 truncate">{ev.explanation}</span>
                      </div>
                      <div className="flex items-center gap-2 shrink-0 text-[10px] text-slate-500">
                        <span>Hop {ev.hop}</span>
                        {ev.duration_ms !== null && (
                          <span className="font-mono">{ev.duration_ms.toFixed(0)} ms</span>
                        )}
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
