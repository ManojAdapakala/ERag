export interface DocumentSummary {
  doc_id: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  page_count: number | null;
  word_count: number;
  char_count: number;
  chunk_count: number;
  sha256: string;
  uploaded_at: string;
}

export interface DocumentChunkItem {
  passage_id: string;
  paragraph_idx: number;
  title: string;
  page: number | null;
  section: string | null;
  word_count: number;
  sentences: string[];
  text: string;
}

export interface CorpusStatus {
  documents: DocumentSummary[];
  total_docs: number;
  total_chunks: number;
  total_words: number;
  retriever_method: string;
  index_ready: boolean;
}

export interface UploadJobStatus {
  job_id: string;
  stage: 'queued' | 'extracting' | 'chunking' | 'indexing' | 'completed' | 'failed';
  percent: number;
  current_file: string | null;
  processed_files: number;
  total_files: number;
  chunks_created: number;
  message: string;
  done: boolean;
  error: string | null;
  added_documents: DocumentSummary[];
  corpus: CorpusStatus | null;
}

export interface EngineSettings {
  model_name: string;
  answer_temperature: number;
  sc_temperature: number;
  retriever_method: 'bm25' | 'minilm' | 'bge' | 'e5';
  theta_fast: number;
  theta_gap: number;
  theta_abs: number;
  theta_contradiction: number;
  theta_s: number;
  theta_c: number;
  verification_mode: 'safe' | 'lexical_prefilter';
  max_reasoning_hops: number;
  max_sc_samples: number;
  max_pool_size: number;
  max_llm_calls: number;
  max_nli_ops: number;
  max_wall_clock_s: number;
  use_cache: boolean;
}

export interface HealthResponse {
  status: string;
  groq_configured: boolean;
  model_name: string;
  nli_model: string;
  nli_loaded: boolean;
  embedders_loaded: string[];
  supported_extensions: string[];
  settings: EngineSettings;
}

export interface ClaimEvidenceLink {
  evidence_id: string;
  title: string;
  score: number;
}

export interface ClaimItem {
  id: string;
  text: string;
  claim_type: string;
  is_answer_bearing: boolean;
  status: 'supported' | 'refuted' | 'ambiguous' | 'unverified';
  c0: number;
  conf: number;
  eff: number;
  raw_logit: number;
  missing_deps: boolean;
  declared_missing_ids: string[];
  depends_on: string[];
  supporting_evidence: ClaimEvidenceLink[];
  contradicting_evidence: ClaimEvidenceLink[];
}

export interface EvidenceSourceItem {
  passage_id: string | null;
  paragraph_idx: number | null;
  title: string;
  evidence_id: string | null;
  filename: string;
  file_type: string;
  page: number | null;
  section: string | null;
  chunk_index: number | null;
  text: string;
  sentences: string[];
  verified_in_nli: boolean;
}

export interface GraphClaimNode {
  id: string;
  text: string;
  claim_type: string;
  is_answer_bearing: boolean;
  c0: number;
  raw_logit: number;
  conf: number;
  eff: number;
  status: 'supported' | 'refuted' | 'ambiguous' | 'unverified';
  missing_deps: boolean;
  declared_missing_ids: string[];
}

export interface GraphEvidenceNode {
  id: string;
  title: string;
  text: string;
  source_retriever: string;
  retrieval_hop: number;
  score: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  type: 'SUPPORTS' | 'CONTRADICTS' | 'DEPENDS_ON' | 'DERIVED_FROM' | 'RETRIEVED_FROM';
  weight: number;
}

export interface GraphSnapshot {
  claims: GraphClaimNode[];
  evidence: GraphEvidenceNode[];
  edges: GraphEdge[];
}

export interface NLIAuditEntry {
  claim_id: string;
  passage_key: string;
  passage_title: string;
  action: 'verified' | 'skipped';
  is_critical?: boolean;
  skip_reason?: string;
  raw_ent?: number;
  raw_con?: number;
  effective_ent?: number;
  effective_con?: number;
  p_neu?: number;
  theta_s?: number;
  theta_c?: number;
  filter_note?: string;
}

export interface HopDecision {
  hop: number;
  target_claim: string | null;
  query: string;
  dynamic_k: number;
  novel_passages: string[];
}

export interface QATraceResponse {
  question_id: string;
  timestamp: string;
  question: string;
  final_answer: string;
  raw_prediction: string;
  draft_answer: string;
  abstained: boolean;
  completed_by_evidence: boolean;
  output_reason: string;
  stop_reason: string;
  retriever: string;
  total_hops: number;
  self_consistency: {
    triggered: boolean;
    samples_allocated: number;
    stop_reason: string;
  };
  query_profile: {
    reasoning_type: string;
    estimated_hops: number;
    entities: string[];
    bridge_risk: number;
    ambiguity_score: number;
    initial_k: number;
  };
  epistemic_state: {
    answer_confidence: number;
    answer_confidence_detail: {
      aggregation?: string;
      answer_claim_id?: string | null;
      limiting_claim_id?: string | null;
      limiting_eff?: number;
    };
    evidence_sufficiency: number;
    evidence_sufficiency_detail: {
      supported_critical_claims?: number;
      total_critical_claims?: number;
      unsupported_claim_ids?: string[];
    };
    dependency_completeness: boolean;
    dependency_completeness_detail: {
      is_complete?: boolean;
      individual_status?: Record<string, string>;
      missing_dependency_ids?: string[];
      unverified_critical_paths?: string[][];
    };
    contradiction_risk: number;
    contradiction_risk_detail: {
      peak_critical_contradiction?: number;
      per_claim_max_contradiction?: Record<string, number>;
      contradicting_evidence?: Array<{
        claim_id: string;
        evidence_id: string;
        contradiction_prob: number;
      }>;
    };
    unresolved_requirements: Array<{
      claim_id: string;
      text: string;
      claim_type: string;
      status: string;
      effective_conf: number;
      reason: string;
    }>;
    claim_confidences: Record<string, number>;
  };
  claims: ClaimItem[];
  evidence_sources: EvidenceSourceItem[];
  graph_snapshot: GraphSnapshot;
  hop_decisions: HopDecision[];
  dynamic_k_per_retrieval: number[];
  nli_summary: {
    pairs_verified: number;
    pairs_skipped: number;
    audit_log: NLIAuditEntry[];
  };
  budget_trace: {
    llm_calls: number;
    initial_draft_calls: number;
    decomposition_calls: number;
    sc_samples: number;
    query_reformulation_calls: number;
    in_tokens: number;
    out_tokens: number;
    total_tokens: number;
    api_cost_usd: number;
    retrieval_ops: number;
    retrieval_candidates: number;
    pool_size: number;
    nli_ops: number;
    reasoning_hops: number;
    wall_clock_ms: number;
    cache_hits?: number;
    api_latency_s?: number;
    operating_budget?: {
      soft_llm_calls?: number;
      soft_retrieval_ops?: number;
      soft_sc_samples?: number;
      soft_nli_ops?: number;
      complexity_tier?: string;
      initial_uncertainty?: number;
      reallocations_count?: number;
    };
    allocation_history?: Array<Record<string, unknown>>;
    reallocation_log?: Array<Record<string, unknown>>;
    ceiling_breached: boolean;
    breached_dimension: string | null;
    final_outcome?: Record<string, unknown>;
  };
  settings_used: EngineSettings;
}

export interface ChatTurn {
  id: string;
  executionId?: string;
  question: string;
  status: 'loading' | 'done' | 'error';
  trace?: QATraceResponse;
  error?: string;
}

export type ArchitectureStageId =
  | 'query_profiling'
  | 'budget_allocation'
  | 'document_retrieval'
  | 'initial_answer'
  | 'claim_decomposition'
  | 'dag_construction'
  | 'nli_verification'
  | 'belief_propagation'
  | 'adaptive_control'
  | 'final_decision';

export type StageVisualStatus =
  | 'idle'
  | 'active'
  | 'completed'
  | 'waiting_evidence'
  | 'alert';

export interface ExecutionEvent {
  seq: number;
  execution_id: string;
  timestamp: string;
  elapsed_ms: number;
  stage: ArchitectureStageId;
  stage_label: string;
  operation: string;
  status: 'active' | 'completed' | 'waiting_evidence' | 'alert';
  hop: number;
  duration_ms: number | null;
  operations_completed: number;
  explanation: string;
  input_data: Record<string, any>;
  output_data: Record<string, any>;
  calculations: Record<string, any> | null;
}

export interface ExecutionSummary {
  execution_id: string;
  question: string;
  retriever_method: string;
  model_name: string;
  created_at: string;
  status: 'running' | 'completed' | 'failed';
  event_count: number;
  final_answer: string | null;
  abstained: boolean | null;
  answer_confidence: number | null;
  total_hops: number | null;
  wall_clock_ms: number | null;
  stop_reason: string | null;
  error: string | null;
}

export interface ExecutionDetail extends ExecutionSummary {
  events: ExecutionEvent[];
  trace: (QATraceResponse & { execution_id?: string }) | null;
}
