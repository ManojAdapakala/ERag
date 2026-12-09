import React, { useEffect } from 'react';
import {
  Background,
  BaseEdge,
  Controls,
  EdgeLabelRenderer,
  type EdgeProps,
  Handle,
  MarkerType,
  MiniMap,
  type Node,
  type NodeProps,
  Position,
  ReactFlow,
  type Edge,
  getSmoothStepPath,
  useEdgesState,
  useNodesState,
  useReactFlow,
  ReactFlowProvider,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import {
  Activity,
  Brain,
  CheckCircle2,
  Cpu,
  FileSearch,
  GitBranch,
  Layers,
  Maximize2,
  Minimize2,
  Network,
  Scale,
  Search,
  ShieldCheck,
} from 'lucide-react';
import type { ArchitectureStageId, StageVisualStatus } from '../../types';

export interface StageNodeState {
  status: StageVisualStatus;
  subtitle: string;
  durationMs: number | null;
  count: number;
}

interface StageNodeData extends Record<string, unknown> {
  stageId: ArchitectureStageId;
  stepNumber: string;
  title: string;
  moduleName: string;
  visualState: StageNodeState;
  isSelected: boolean;
  onSelect?: (stageId: ArchitectureStageId) => void;
}

const STAGE_ICONS: Record<ArchitectureStageId, React.ReactNode> = {
  query_profiling: <Search className="h-4 w-4" />,
  budget_allocation: <Scale className="h-4 w-4" />,
  document_retrieval: <FileSearch className="h-4 w-4" />,
  initial_answer: <Brain className="h-4 w-4" />,
  claim_decomposition: <Layers className="h-4 w-4" />,
  dag_construction: <Network className="h-4 w-4" />,
  nli_verification: <ShieldCheck className="h-4 w-4" />,
  belief_propagation: <Activity className="h-4 w-4" />,
  adaptive_control: <GitBranch className="h-4 w-4" />,
  final_decision: <CheckCircle2 className="h-4 w-4" />,
};

function statusStyles(status: StageVisualStatus, isSelected: boolean): string {
  const ringSelected = isSelected ? 'ring-2 ring-offset-2 ring-blue-600' : '';
  switch (status) {
    case 'active':
      return `bg-blue-50 border-blue-500 text-blue-950 shadow-md shadow-blue-200/70 ring-4 ring-blue-200/70 animate-pulse ${ringSelected}`;
    case 'completed':
      return `bg-emerald-50/95 border-emerald-500 text-emerald-950 shadow-sm ${ringSelected}`;
    case 'waiting_evidence':
      return `bg-amber-50 border-amber-500 text-amber-950 shadow-sm ring-2 ring-amber-200 ${ringSelected}`;
    case 'alert':
      return `bg-rose-50 border-rose-500 text-rose-950 shadow-sm ring-2 ring-rose-200 ${ringSelected}`;
    default:
      return `bg-slate-50 border-slate-300 text-slate-600 ${ringSelected}`;
  }
}

function statusPill(status: StageVisualStatus): { label: string; cls: string } {
  switch (status) {
    case 'active':
      return { label: 'Processing', cls: 'bg-blue-600 text-white' };
    case 'completed':
      return { label: 'Completed', cls: 'bg-emerald-600 text-white' };
    case 'waiting_evidence':
      return { label: 'Needs Evidence', cls: 'bg-amber-500 text-white' };
    case 'alert':
      return { label: 'Alert / Abstained', cls: 'bg-rose-600 text-white' };
    default:
      return { label: 'Not Started', cls: 'bg-slate-200 text-slate-600' };
  }
}

const StageCardNode: React.FC<NodeProps<Node<StageNodeData>>> = ({ data }) => {
  const pill = statusPill(data.visualState.status);
  return (
    <div
      role="button"
      tabIndex={0}
      onClick={(e) => {
        e.stopPropagation();
        data.onSelect?.(data.stageId);
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          data.onSelect?.(data.stageId);
        }
      }}
      className={`nodrag w-[215px] rounded-2xl border-2 px-3.5 py-2.5 transition-all duration-300 cursor-pointer hover:shadow-md ${statusStyles(
        data.visualState.status,
        data.isSelected
      )}`}
    >
      <Handle type="target" position={Position.Left} id="left" className="!w-2 !h-2 !bg-blue-500 !border-white" />
      <Handle type="target" position={Position.Top} id="top" className="!w-2 !h-2 !bg-blue-500 !border-white" />
      <Handle type="target" position={Position.Right} id="right-in" className="!w-2 !h-2 !bg-blue-500 !border-white" />
      <Handle type="target" position={Position.Bottom} id="bottom-in" className="!w-2 !h-2 !bg-amber-500 !border-white" />

      <div className="flex items-center justify-between gap-1.5 mb-1">
        <span className="inline-flex items-center gap-1 text-[10px] font-bold tracking-wider uppercase opacity-80">
          {STAGE_ICONS[data.stageId]}
          {data.stepNumber}
        </span>
        <span className={`rounded-full px-2 py-0.5 text-[9.5px] font-semibold ${pill.cls}`}>
          {pill.label}
        </span>
      </div>

      <p className="text-xs font-bold leading-snug text-slate-900">{data.title}</p>
      <p className="text-[10px] font-mono opacity-75 truncate">{data.moduleName}</p>

      <div className="mt-1.5 pt-1.5 border-t border-black/10 flex items-center justify-between text-[10px]">
        <span className="truncate max-w-[140px]" title={data.visualState.subtitle}>
          {data.visualState.subtitle}
        </span>
        {data.visualState.durationMs !== null && (
          <span className="font-mono font-semibold shrink-0">
            {data.visualState.durationMs.toFixed(0)} ms
          </span>
        )}
      </div>

      <Handle type="source" position={Position.Right} id="right" className="!w-2 !h-2 !bg-blue-500 !border-white" />
      <Handle type="source" position={Position.Bottom} id="bottom" className="!w-2 !h-2 !bg-blue-500 !border-white" />
      <Handle type="source" position={Position.Left} id="left-out" className="!w-2 !h-2 !bg-blue-500 !border-white" />
      <Handle type="source" position={Position.Top} id="top-out" className="!w-2 !h-2 !bg-amber-500 !border-white" />
    </div>
  );
};

const LabeledEdge: React.FC<EdgeProps> = ({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  style = {},
  markerEnd,
  label,
  data,
}) => {
  const [edgePath, labelX, labelY] = getSmoothStepPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
    borderRadius: 16,
  });

  const isHighlighted = Boolean((data as { highlighted?: boolean } | undefined)?.highlighted);

  return (
    <>
      <BaseEdge id={id} path={edgePath} markerEnd={markerEnd} style={style} />
      {label && (
        <EdgeLabelRenderer>
          <div
            style={{
              position: 'absolute',
              transform: `translate(-50%, -50%) translate(${labelX}px,${labelY}px)`,
              pointerEvents: 'none',
            }}
            className={`rounded-full px-2 py-0.5 text-[9.5px] font-semibold border shadow-2xs ${
              isHighlighted
                ? 'bg-amber-50 border-amber-400 text-amber-800'
                : 'bg-white/95 border-blue-200 text-slate-600'
            }`}
          >
            {label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  );
};

const NODE_TYPES = { stageCard: StageCardNode };
const EDGE_TYPES = { labeled: LabeledEdge };

interface ArchitectureGraphProps {
  stageStates: Record<ArchitectureStageId, StageNodeState>;
  selectedStage: ArchitectureStageId;
  activeEdges: Set<string>;
  currentHop: number;
  isFullscreen: boolean;
  resetSignal: number;
  onSelectStage: (stage: ArchitectureStageId) => void;
  onToggleFullscreen: () => void;
}

const STAGE_SPECS: Array<{
  id: ArchitectureStageId;
  step: string;
  title: string;
  module: string;
  x: number;
  y: number;
}> = [
  { id: 'query_profiling', step: '01', title: 'Query Profiling', module: 'QueryAnalyzer', x: 20, y: 40 },
  { id: 'budget_allocation', step: '02', title: 'Budget Allocation', module: 'AdaptiveBudgetManager', x: 280, y: 40 },
  { id: 'document_retrieval', step: '03', title: 'Document Retrieval', module: 'BM25+ / Dense FAISS', x: 540, y: 40 },
  { id: 'initial_answer', step: '04', title: 'Answer Draft Generation', module: 'Groq Language Model', x: 800, y: 40 },
  { id: 'claim_decomposition', step: '05', title: 'Atomic Claim Decomposition', module: 'Claim Parser & Bridge', x: 1060, y: 40 },
  { id: 'dag_construction', step: '06', title: 'Epistemic Dependency DAG', module: 'AdaptiveBeliefGraph', x: 1060, y: 245 },
  { id: 'nli_verification', step: '07', title: 'Dual-Granularity NLI', module: 'DeBERTa-v3 Cross-Encoder', x: 800, y: 245 },
  { id: 'belief_propagation', step: '08', title: 'Belief Propagation', module: 'Logit-Sigmoid + Weakest-Link', x: 540, y: 245 },
  { id: 'adaptive_control', step: '09', title: 'Adaptive & Self-Consistency', module: 'Retrieval + SC Controller', x: 280, y: 245 },
  { id: 'final_decision', step: '10', title: 'Final Answer / Abstention', module: 'AnswerAbstentionController', x: 20, y: 245 },
];

const ArchitectureGraphInner: React.FC<ArchitectureGraphProps> = ({
  stageStates,
  selectedStage,
  activeEdges,
  currentHop,
  isFullscreen,
  resetSignal,
  onSelectStage,
  onToggleFullscreen,
}) => {
  const { fitView } = useReactFlow();

  const buildNodes = (): Array<Node<StageNodeData>> =>
    STAGE_SPECS.map((spec) => ({
      id: spec.id,
      type: 'stageCard',
      position: { x: spec.x, y: spec.y },
      initialWidth: 215,
      initialHeight: 112,
      data: {
        stageId: spec.id,
        stepNumber: spec.step,
        title: spec.title,
        moduleName: spec.module,
        visualState: stageStates[spec.id],
        isSelected: selectedStage === spec.id,
        onSelect: onSelectStage,
      },
    }));

  const buildEdges = (): Edge[] => {
    const mkEdge = (
      id: string,
      source: ArchitectureStageId,
      target: ArchitectureStageId,
      sourceHandle: string,
      targetHandle: string,
      label?: string,
      isLoop = false,
      isConditional = false
    ): Edge => {
      const hot = activeEdges.has(id);
      const color = isLoop
        ? hot
          ? '#d97706'
          : '#94a3b8'
        : hot
        ? '#2563eb'
        : '#94a3b8';
      return {
        id,
        source,
        target,
        sourceHandle,
        targetHandle,
        type: 'labeled',
        animated: hot,
        label,
        data: { highlighted: hot && isLoop },
        style: {
          stroke: color,
          strokeWidth: hot ? 2.8 : 1.7,
          strokeDasharray: isConditional || isLoop ? '6 4' : undefined,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color,
          width: 16,
          height: 16,
        },
      };
    };

    return [
      mkEdge('e_1_2', 'query_profiling', 'budget_allocation', 'right', 'left'),
      mkEdge('e_2_3', 'budget_allocation', 'document_retrieval', 'right', 'left'),
      mkEdge('e_3_4', 'document_retrieval', 'initial_answer', 'right', 'left'),
      mkEdge('e_4_5', 'initial_answer', 'claim_decomposition', 'right', 'left'),
      mkEdge('e_5_6', 'claim_decomposition', 'dag_construction', 'bottom', 'top'),
      mkEdge('e_6_7', 'dag_construction', 'nli_verification', 'left-out', 'right-in'),
      mkEdge('e_7_8', 'nli_verification', 'belief_propagation', 'left-out', 'right-in'),
      mkEdge('e_8_9', 'belief_propagation', 'adaptive_control', 'left-out', 'right-in'),
      mkEdge('e_9_10', 'adaptive_control', 'final_decision', 'left-out', 'right-in'),
      mkEdge(
        'e_loop_9_3',
        'adaptive_control',
        'document_retrieval',
        'top-out',
        'bottom-in',
        currentHop > 0 ? `Retrieval Hop ${currentHop} Loop` : 'Next Hop Loop',
        true
      ),
      mkEdge(
        'e_skip_4_9',
        'initial_answer',
        'adaptive_control',
        'bottom',
        'top',
        'Draft Unknown',
        false,
        true
      ),
    ];
  };

  const [nodes, setNodes, onNodesChange] = useNodesState<Node<StageNodeData>>(buildNodes());
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(buildEdges());

  useEffect(() => {
    setNodes((prev) =>
      prev.map((n) => {
        const spec = STAGE_SPECS.find((s) => s.id === n.id);
        if (!spec) return n;
        return {
          ...n,
          data: {
            stageId: spec.id,
            stepNumber: spec.step,
            title: spec.title,
            moduleName: spec.module,
            visualState: stageStates[spec.id],
            isSelected: selectedStage === spec.id,
            onSelect: onSelectStage,
          },
        };
      })
    );
  }, [stageStates, selectedStage, onSelectStage, setNodes]);

  useEffect(() => {
    setEdges(buildEdges());
  }, [activeEdges, currentHop, setEdges]);

  useEffect(() => {
    const t = window.setTimeout(() => {
      fitView({ padding: 0.14, duration: 250 });
    }, 80);
    return () => window.clearTimeout(t);
  }, [resetSignal, isFullscreen, fitView]);

  return (
    <div data-theme="light" className="light relative h-full w-full rounded-2xl border border-blue-100 bg-gradient-to-br from-white to-blue-50/40 overflow-hidden">
      {/* Legend & Fullscreen Overlay */}
      <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-2 rounded-xl border border-blue-100 bg-white/95 backdrop-blur-xs px-3 py-1.5 text-[10.5px] text-slate-700 shadow-xs">
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-slate-300" /> Not Started
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-blue-500 animate-pulse" /> Processing
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" /> Completed
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-amber-500" /> Needs Evidence
        </span>
        <span className="inline-flex items-center gap-1">
          <span className="h-2.5 w-2.5 rounded-full bg-rose-500" /> Contradiction / Abstained
        </span>
      </div>

      <button
        type="button"
        onClick={onToggleFullscreen}
        className="absolute top-3 right-3 z-10 inline-flex items-center gap-1.5 rounded-xl border border-blue-200 bg-white/95 px-2.5 py-1.5 text-xs font-medium text-blue-700 shadow-xs hover:bg-blue-50 transition-colors"
        title={isFullscreen ? 'Exit full screen' : 'Full screen architecture'}
      >
        {isFullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
        {isFullscreen ? 'Exit Full Screen' : 'Full Screen'}
      </button>

      <ReactFlow
        forceColorMode="light"
        nodes={nodes}
        edges={edges}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        nodeTypes={NODE_TYPES}
        edgeTypes={EDGE_TYPES}
        onNodeClick={(_, node) => onSelectStage(node.id as ArchitectureStageId)}
        fitView
        fitViewOptions={{ padding: 0.14 }}
        minZoom={0.35}
        maxZoom={1.75}
        nodesDraggable={false}
        nodesConnectable={false}
        style={{ background: '#f8fbff' }}
        proOptions={{ hideAttribution: true }}
      >
        <Background color="#cbd5e1" gap={20} size={1} />
        <Controls position="bottom-left" showInteractive={false} />
        <MiniMap
          position="bottom-right"
          pannable
          zoomable
          className="!border !border-blue-100 !rounded-xl !bg-white/90"
          nodeColor={(n) => {
            const st = (n.data as StageNodeData | undefined)?.visualState?.status;
            if (st === 'active') return '#3b82f6';
            if (st === 'completed') return '#10b981';
            if (st === 'waiting_evidence') return '#f59e0b';
            if (st === 'alert') return '#ef4444';
            return '#cbd5e1';
          }}
        />
      </ReactFlow>

      <div className="pointer-events-none absolute bottom-3 left-14 rounded-full bg-white/95 border border-blue-100 px-3 py-1 text-[10.5px] text-slate-600 shadow-2xs flex items-center gap-1.5">
        <Cpu className="h-3 w-3 text-blue-600" />
        Click any stage card to inspect inputs, outputs, and calculations
      </div>
    </div>
  );
};

export const ArchitectureGraph: React.FC<ArchitectureGraphProps> = (props) => (
  <ReactFlowProvider>
    <ArchitectureGraphInner {...props} />
  </ReactFlowProvider>
);
