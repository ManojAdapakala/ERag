import React, { useMemo, useState } from 'react';
import { Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import type { GraphClaimNode, GraphEdge, GraphEvidenceNode, GraphSnapshot } from '../types';

interface EpistemicDAGProps {
  graph: GraphSnapshot;
}

interface PositionedNode {
  id: string;
  kind: 'evidence' | 'claim';
  x: number;
  y: number;
  w: number;
  h: number;
  data: GraphEvidenceNode | GraphClaimNode;
}

function truncateText(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  return text.slice(0, maxLen - 1) + '…';
}

function claimColors(status: string): { fill: string; stroke: string; badgeBg: string; badgeText: string } {
  switch (status) {
    case 'supported':
      return { fill: '#f0fdf4', stroke: '#10b981', badgeBg: '#dcfce7', badgeText: '#065f46' };
    case 'refuted':
      return { fill: '#fef2f2', stroke: '#ef4444', badgeBg: '#fee2e2', badgeText: '#991b1b' };
    case 'ambiguous':
      return { fill: '#fffbeb', stroke: '#f59e0b', badgeBg: '#fef3c7', badgeText: '#92400e' };
    default:
      return { fill: '#f8fafc', stroke: '#94a3b8', badgeBg: '#e2e8f0', badgeText: '#334155' };
  }
}

export const EpistemicDAG: React.FC<EpistemicDAGProps> = ({ graph }) => {
  const [zoom, setZoom] = useState(1);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const layout = useMemo(() => {
    const claims = graph.claims || [];
    const edges = graph.edges || [];

    // Filter evidence to those referenced in edges (or up to 6 if no edges)
    const connectedEvIds = new Set(
      edges
        .filter((e) => e.type === 'SUPPORTS' || e.type === 'CONTRADICTS')
        .map((e) => e.source)
    );
    const evNodes = (graph.evidence || []).filter(
      (ev) => connectedEvIds.size === 0 || connectedEvIds.has(ev.id)
    );

    // Compute topological depth of each claim along DEPENDS_ON (source=child, target=parent)
    const parentMap = new Map<string, string[]>();
    for (const c of claims) parentMap.set(c.id, []);
    for (const e of edges) {
      if (e.type === 'DEPENDS_ON' && parentMap.has(e.source)) {
        parentMap.get(e.source)!.push(e.target);
      }
    }

    const depthMemo = new Map<string, number>();
    const getDepth = (cid: string, visiting = new Set<string>()): number => {
      if (depthMemo.has(cid)) return depthMemo.get(cid)!;
      if (visiting.has(cid)) return 0;
      visiting.add(cid);
      const parents = parentMap.get(cid) || [];
      const d = parents.length === 0 ? 0 : 1 + Math.max(...parents.map((p) => getDepth(p, visiting)));
      depthMemo.set(cid, d);
      return d;
    };

    for (const c of claims) getDepth(c.id);

    const nodeW = 210;
    const evH = 66;
    const claimH = 84;
    const colGap = 95;
    const rowGap = 24;
    const padX = 24;
    const padY = 28;

    const nodes: PositionedNode[] = [];
    const nodeMap = new Map<string, PositionedNode>();

    // Column 0: Evidence nodes
    const hasEv = evNodes.length > 0;
    evNodes.forEach((ev, idx) => {
      const p: PositionedNode = {
        id: ev.id,
        kind: 'evidence',
        x: padX,
        y: padY + idx * (evH + rowGap),
        w: nodeW,
        h: evH,
        data: ev,
      };
      nodes.push(p);
      nodeMap.set(ev.id, p);
    });

    // Claim columns grouped by topological depth
    const claimsByDepth = new Map<number, GraphClaimNode[]>();
    for (const c of claims) {
      const d = depthMemo.get(c.id) ?? 0;
      if (!claimsByDepth.has(d)) claimsByDepth.set(d, []);
      claimsByDepth.get(d)!.push(c);
    }

    const maxDepth = Math.max(0, ...Array.from(claimsByDepth.keys()));
    const claimStartCol = hasEv ? 1 : 0;

    for (let d = 0; d <= maxDepth; d++) {
      const colClaims = claimsByDepth.get(d) || [];
      colClaims.forEach((c, idx) => {
        const p: PositionedNode = {
          id: c.id,
          kind: 'claim',
          x: padX + (claimStartCol + d) * (nodeW + colGap),
          y: padY + idx * (claimH + rowGap),
          w: nodeW,
          h: claimH,
          data: c,
        };
        nodes.push(p);
        nodeMap.set(c.id, p);
      });
    }

    const totalCols = claimStartCol + (claims.length > 0 ? maxDepth + 1 : 0);
    const svgW = Math.max(460, padX * 2 + totalCols * nodeW + Math.max(0, totalCols - 1) * colGap);
    const maxY = nodes.reduce((acc, n) => Math.max(acc, n.y + n.h), 180);
    const svgH = Math.max(220, maxY + padY);

    return { nodes, nodeMap, edges, svgW, svgH };
  }, [graph]);

  const selectedNode = selectedId ? layout.nodeMap.get(selectedId) : null;

  if ((graph.claims || []).length === 0 && (graph.evidence || []).length === 0) {
    return (
      <div className="rounded-xl border border-blue-100 bg-blue-50/40 p-5 text-center text-xs text-slate-600">
        No epistemic belief graph was constructed for this turn because the preliminary draft could not extract any grounded answer from the retrieved pool (abstained cleanly as <strong>Unknown</strong>).
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {/* Toolbar & Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-blue-100 bg-white px-3 py-2">
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
            Supports Claim
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
            Contradicts Claim
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 bg-blue-600 inline-block" />
            Depends On
          </span>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.6, +(z - 0.15).toFixed(2)))}
            className="p-1 rounded hover:bg-slate-100 text-slate-600"
            title="Zoom out"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="text-[11px] font-mono text-slate-500 w-10 text-center">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(1.6, +(z + 0.15).toFixed(2)))}
            className="p-1 rounded hover:bg-slate-100 text-slate-600"
            title="Zoom in"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            className="p-1 rounded hover:bg-slate-100 text-slate-600"
            title="Reset zoom"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* SVG Canvas */}
      <div className="overflow-auto rounded-xl border border-blue-100 bg-gradient-to-br from-white to-blue-50/40 p-2">
        <svg
          width={layout.svgW * zoom}
          height={layout.svgH * zoom}
          viewBox={`0 0 ${layout.svgW} ${layout.svgH}`}
          className="block select-none"
        >
          <defs>
            <marker id="arrow-sup" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
              <polygon points="0 0, 8 3, 0 6" fill="#10b981" />
            </marker>
            <marker id="arrow-con" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
              <polygon points="0 0, 8 3, 0 6" fill="#ef4444" />
            </marker>
            <marker id="arrow-dep" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
              <polygon points="0 0, 8 3, 0 6" fill="#2563eb" />
            </marker>
          </defs>

          {/* Edges */}
          {layout.edges.map((edge: GraphEdge, idx: number) => {
            // For DEPENDS_ON, graph edge is child -> parent. Draw visually parent -> child left-to-right.
            const fromId = edge.type === 'DEPENDS_ON' ? edge.target : edge.source;
            const toId = edge.type === 'DEPENDS_ON' ? edge.source : edge.target;
            const fromNode = layout.nodeMap.get(fromId);
            const toNode = layout.nodeMap.get(toId);
            if (!fromNode || !toNode) return null;

            const x1 = fromNode.x + fromNode.w;
            const y1 = fromNode.y + fromNode.h / 2;
            const x2 = toNode.x;
            const y2 = toNode.y + toNode.h / 2;
            const dx = Math.max(36, (x2 - x1) * 0.5);
            const pathD = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;

            const stroke =
              edge.type === 'SUPPORTS'
                ? '#10b981'
                : edge.type === 'CONTRADICTS'
                ? '#ef4444'
                : '#2563eb';
            const marker =
              edge.type === 'SUPPORTS'
                ? 'url(#arrow-sup)'
                : edge.type === 'CONTRADICTS'
                ? 'url(#arrow-con)'
                : 'url(#arrow-dep)';

            const midX = (x1 + x2) / 2;
            const midY = (y1 + y2) / 2;

            return (
              <g key={`${edge.source}-${edge.target}-${edge.type}-${idx}`}>
                <path
                  d={pathD}
                  fill="none"
                  stroke={stroke}
                  strokeWidth={edge.type === 'DEPENDS_ON' ? 2 : 2.2}
                  strokeDasharray={edge.type === 'DEPENDS_ON' ? '5 4' : undefined}
                  markerEnd={marker}
                  opacity={0.85}
                />
                {edge.type !== 'DEPENDS_ON' && (
                  <g transform={`translate(${midX}, ${midY})`}>
                    <rect
                      x={-17}
                      y={-9}
                      width={34}
                      height={18}
                      rx={6}
                      fill="#ffffff"
                      stroke={stroke}
                      strokeWidth={1}
                    />
                    <text
                      textAnchor="middle"
                      dominantBaseline="central"
                      fontSize="9.5"
                      fontWeight="700"
                      fill={stroke}
                    >
                      {edge.weight.toFixed(2)}
                    </text>
                  </g>
                )}
              </g>
            );
          })}

          {/* Nodes */}
          {layout.nodes.map((node) => {
            const isSelected = selectedId === node.id;
            if (node.kind === 'evidence') {
              const ev = node.data as GraphEvidenceNode;
              return (
                <g
                  key={node.id}
                  transform={`translate(${node.x}, ${node.y})`}
                  onClick={() => setSelectedId(node.id)}
                  className="cursor-pointer"
                >
                  <rect
                    width={node.w}
                    height={node.h}
                    rx={10}
                    fill="#eff6ff"
                    stroke={isSelected ? '#1d4ed8' : '#93c5fd'}
                    strokeWidth={isSelected ? 2.5 : 1.5}
                  />
                  <rect x={8} y={8} width={62} height={16} rx={5} fill="#dbeafe" />
                  <text x={39} y={16} textAnchor="middle" dominantBaseline="central" fontSize="9" fontWeight="700" fill="#1d4ed8">
                    EVIDENCE
                  </text>
                  <text x={12} y={37} fontSize="10.5" fontWeight="600" fill="#0f172a">
                    {truncateText(ev.title || ev.id, 27)}
                  </text>
                  <text x={12} y={53} fontSize="9.5" fill="#475569">
                    {truncateText(ev.text || '', 30)}
                  </text>
                </g>
              );
            }

            const cl = node.data as GraphClaimNode;
            const colors = claimColors(cl.status);
            return (
              <g
                key={node.id}
                transform={`translate(${node.x}, ${node.y})`}
                onClick={() => setSelectedId(node.id)}
                className="cursor-pointer"
              >
                {cl.is_answer_bearing && (
                  <rect
                    x={-3}
                    y={-3}
                    width={node.w + 6}
                    height={node.h + 6}
                    rx={13}
                    fill="none"
                    stroke="#2563eb"
                    strokeWidth={1.5}
                    strokeDasharray="4 2"
                  />
                )}
                <rect
                  width={node.w}
                  height={node.h}
                  rx={10}
                  fill={colors.fill}
                  stroke={isSelected ? '#1d4ed8' : colors.stroke}
                  strokeWidth={isSelected ? 2.5 : 1.8}
                />
                {/* ID + Status Badge */}
                <text x={10} y={19} fontSize="10.5" fontWeight="700" fill="#0f172a">
                  {cl.id.toUpperCase()} {cl.is_answer_bearing ? '★ ANSWER' : `· ${cl.claim_type.toUpperCase()}`}
                </text>
                <rect
                  x={node.w - 72}
                  y={8}
                  width={62}
                  height={16}
                  rx={5}
                  fill={colors.badgeBg}
                />
                <text
                  x={node.w - 41}
                  y={16}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fontSize="8.5"
                  fontWeight="700"
                  fill={colors.badgeText}
                >
                  {cl.status.toUpperCase()}
                </text>

                {/* Claim text wrapped to 2 lines */}
                <text x={10} y={39} fontSize="10.5" fontWeight="500" fill="#1e293b">
                  {truncateText(cl.text, 31)}
                </text>
                {cl.text.length > 31 && (
                  <text x={10} y={53} fontSize="10" fill="#475569">
                    {truncateText(cl.text.slice(31).trim(), 31)}
                  </text>
                )}

                {/* Confidence footer */}
                <text x={10} y={73} fontSize="9.2" fontWeight="600" fill="#334155">
                  Effective: {(cl.eff * 100).toFixed(1)}% · Local: {(cl.conf * 100).toFixed(1)}%
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Clicked Node Detail Drawer */}
      {selectedNode ? (
        <div className="rounded-xl border border-blue-200 bg-white p-3 text-xs shadow-2xs">
          {selectedNode.kind === 'evidence' ? (
            (() => {
              const ev = selectedNode.data as GraphEvidenceNode;
              return (
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-semibold text-blue-700">Evidence · {ev.title}</span>
                    <span className="text-[10px] font-mono text-slate-400">{ev.id}</span>
                  </div>
                  <p className="text-slate-700 leading-relaxed">{ev.text}</p>
                </div>
              );
            })()
          ) : (
            (() => {
              const cl = selectedNode.data as GraphClaimNode;
              return (
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-semibold text-slate-900">
                      Claim {cl.id.toUpperCase()} ({cl.status})
                    </span>
                    <span className="text-[11px] font-mono text-blue-700">
                      Effective Confidence={(cl.eff * 100).toFixed(1)}% · Local Confidence={(cl.conf * 100).toFixed(1)}% · Prior={cl.c0.toFixed(2)} · Logit={cl.raw_logit.toFixed(2)}
                    </span>
                  </div>
                  <p className="text-slate-700 leading-relaxed">{cl.text}</p>
                </div>
              );
            })()
          )}
        </div>
      ) : (
        <p className="text-[11px] text-slate-400 text-center">
          Click any claim or evidence node in the Directed Acyclic Graph above to inspect its full text and confidence scores.
        </p>
      )}
    </div>
  );
};
