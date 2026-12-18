export interface Study {
  snapshot: string;
  market: string;
  language: string;
  frozen_at: string | null;
  counts: { prompts: number; frozen_documents: number; failed_crawl_records: number };
  relevance_validation: Record<string, string>;
  integrity: 'verified' | 'unavailable';
  missing_files: string[];
  corpus_available: boolean;
}

export interface Run {
  id: string;
  name: string;
  status: string;
  query_count: number;
  progress: { retrieval: number; rerank: number; generation: number; failed: number };
  retrieval_k: number | null;
  generation_k: number | null;
  reranker_provider: string | null;
  score_kind: 'azure_grade' | 'not_recorded';
  snapshot_match: 'matched' | 'mismatch' | 'not_recorded';
}

export type PhaseStatus = 'complete' | 'not_run' | 'failed';
export type Stage = 'corpus' | 'retrieval' | 'rerank' | 'generation';

export interface Prompt {
  id: string;
  prompt: string;
  dimension_name: string;
  retrieval_status: PhaseStatus;
  rerank_status: PhaseStatus;
  generation_status: PhaseStatus;
  retrieved_count: number;
  context_count: number;
}

export interface DocumentSummary {
  id: string;
  title: string;
  link: string;
  domain: string;
  is_manulife: boolean;
  captured: boolean;
  body_characters: number | null;
  missing_fields: string[] | null;
  query_ids: string[];
}

export interface CapturedDocument {
  _id: string;
  title: string;
  link: string;
  meta_description: string;
  headings: string[];
  jsonld: unknown[];
  body_text: string;
  aliases: string[];
}

export interface Passage {
  id: string;
  doc_id: string;
  title: string;
  link: string;
  domain: string;
  is_manulife: boolean;
  retrieval_rank: number | null;
  retrieval_score: number | null;
  rerank_rank: number | null;
  rerank_score: number | null;
  context_position: number | null;
  citation_rank: number | null;
  reranker_text: string | null;
  generation_text: string | null;
}

export interface PromptResults {
  prompt: Prompt;
  passages: Passage[];
  generation: {
    response: string | null;
    reasoning: string | null;
    error: string | null;
    context_passages: { passage_id: string; doc_id: string; text: string; title: string; link: string }[];
  } | null;
  citation_order: number[];
  invalid_citations: number[];
  model_prompt: string | null;
  mapping_source: string;
}

export interface Review {
  status: 'unreviewed' | 'relevant' | 'investigate';
  notes: string;
}
