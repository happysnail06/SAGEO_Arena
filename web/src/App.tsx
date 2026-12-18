import { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { download, passageCsv, useResource } from './api';
import type { CapturedDocument, DocumentSummary, Passage, PhaseStatus, Prompt, PromptResults, Review, Run, Stage, Study } from './types';

const STAGES: { id: Stage; label: string; description: string }[] = [
  { id: 'corpus', label: 'Corpus', description: 'Captured sources' },
  { id: 'retrieval', label: 'Retrieval', description: 'BM25 passage ranking' },
  { id: 'rerank', label: 'Reranking', description: 'Relevance ranking' },
  { id: 'generation', label: 'Generation', description: 'Answer & citations' },
];
const REVIEW_KEY = 'gmai-analyst-reviews-v1';
const EMPTY_REVIEW: Review = { status: 'unreviewed', notes: '' };

function Status({ value }: { value: PhaseStatus }) {
  return <span className={`status ${value}`}>{value === 'not_run' ? 'Not run' : value === 'failed' ? 'Failed' : 'Complete'}</span>;
}

function Notice({ children, error = false }: { children: React.ReactNode; error?: boolean }) {
  return <div className={`notice ${error ? 'error' : ''}`} role={error ? 'alert' : 'status'}>{children}</div>;
}

function SourceLink({ link }: { link: string }) {
  if (!/^https?:\/\//i.test(link)) return <span>Source URL unavailable</span>;
  return <a className="source-link" href={link} target="_blank" rel="noreferrer">Open live source ↗</a>;
}

function loadReviews(): { reviews: Record<string, Review>; error: string | null } {
  try {
    const raw = localStorage.getItem(REVIEW_KEY);
    if (raw === null) return { reviews: {}, error: null };
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) throw new Error('Invalid review storage');
    const reviews: Record<string, Review> = {};
    for (const [key, value] of Object.entries(parsed)) {
      if (typeof value !== 'object' || value === null || !('status' in value) || !('notes' in value)
        || !['unreviewed', 'relevant', 'investigate'].includes(String(value.status)) || typeof value.notes !== 'string') {
        throw new Error('Invalid review storage');
      }
      if (value.status === 'unreviewed' || value.status === 'relevant' || value.status === 'investigate') {
        reviews[key] = { status: value.status, notes: value.notes };
      }
    }
    return { reviews, error: null };
  } catch (error) {
    return { reviews: {}, error: `Cannot load browser reviews: ${error instanceof Error ? error.message : String(error)}. Existing storage has not been overwritten.` };
  }
}

function ReviewForm({ review, onSave }: { review: Review; onSave: (review: Review) => boolean }) {
  const [draft, setDraft] = useState(review);
  const [saved, setSaved] = useState(false);
  useEffect(() => { setDraft(review); }, [review]);
  return <section className="review">
    <h3>Analyst review</h3>
    <p className="muted">Separate from execution status. Saved in this browser only.</p>
    <label htmlFor="review-assessment">Assessment</label>
    <select id="review-assessment" value={draft.status} onChange={event => {
      const status = event.target.value;
      if (status === 'unreviewed' || status === 'relevant' || status === 'investigate') {
        setDraft({ ...draft, status }); setSaved(false);
      }
    }}>
      <option value="unreviewed">Unreviewed</option>
      <option value="relevant">Relevant / supported</option>
      <option value="investigate">Needs investigation</option>
    </select>
    <label htmlFor="review-notes">Notes</label>
    <textarea id="review-notes" rows={4} placeholder="What is relevant, missing, or unsupported?" value={draft.notes}
      onChange={event => { setDraft({ ...draft, notes: event.target.value }); setSaved(false); }} />
    <button className="primary" onClick={() => setSaved(onSave(draft))}>Save review</button>
    {saved && <span className="muted" role="status"> Saved in this browser</span>}
  </section>;
}

function DocumentFields({ document }: { document: CapturedDocument }) {
  const [field, setField] = useState('body');
  return <>
    <div className="field-tabs" aria-label="Captured fields">
      {['body', 'structure', 'schema'].map(item => <button key={item} aria-pressed={field === item} onClick={() => setField(item)}>
        {item === 'body' ? 'Body' : item === 'structure' ? 'Structure' : 'JSON-LD'}
      </button>)}
    </div>
    {field === 'body' && <pre className="captured-text">{document.body_text || 'No captured body text.'}</pre>}
    {field === 'structure' && <div className="structure">
      <h3>Title</h3><p>{document.title || 'Missing'}</p>
      <h3>Meta description</h3><p>{document.meta_description || 'Missing'}</p>
      <h3>Headings</h3>{document.headings.length ? <ul>{document.headings.map((heading, index) => <li key={index}>{heading}</li>)}</ul> : <p>Missing</p>}
    </div>}
    {field === 'schema' && <pre className="captured-text">{JSON.stringify(document.jsonld, null, 2)}</pre>}
  </>;
}

function Inspector({ documentId, passage, generationStatus, review, onSave }: {
  documentId: string | null; passage: Passage | null; generationStatus: PhaseStatus;
  review: Review; onSave: (review: Review) => boolean;
}) {
  const inspectorRef = useRef<HTMLElement>(null);
  const document = useResource<CapturedDocument>(documentId ? `/api/documents/${encodeURIComponent(documentId)}` : null);
  useEffect(() => {
    if (documentId && window.matchMedia('(max-width: 1200px)').matches) {
      inspectorRef.current?.scrollIntoView({ block: 'start' });
    }
  }, [documentId, passage?.id]);
  if (!documentId) return <aside className="inspector"><div className="empty inspector-empty">
    <span className="empty-icon">↗</span><h3>Inspect the evidence</h3><p>Select a document or passage to see its captured content and review it.</p>
  </div></aside>;
  return <aside className="inspector" ref={inspectorRef}>
    <div className="inspector-heading">
      <span className="eyebrow">{passage ? 'Passage inspector' : 'Document inspector'}</span>
      <h2>{passage?.title || document.data?.title || 'Captured source'}</h2>
      <SourceLink link={passage?.link || document.data?.link || ''} />
      <p className="muted">Live pages may differ from the frozen capture.</p>
      <code className="identifier">{passage?.id || documentId}</code>
    </div>
    {passage && <section className="passage-details">
      <div className="rank-grid">
        <div><span>Retrieval</span><strong>{passage.retrieval_rank ?? '—'}</strong></div>
        <div><span>Reranking</span><strong>{passage.rerank_rank ?? '—'}</strong></div>
        <div><span>Context</span><strong>{generationStatus !== 'complete' ? 'Not generated' : passage.context_position ? `[${passage.context_position}]` : 'Not included'}</strong></div>
        <div><span>First citation rank</span><strong>{generationStatus !== 'complete' ? 'Unavailable' : passage.citation_rank ?? 'Not cited'}</strong></div>
      </div>
      {passage.generation_text !== null && <details open><summary>Saved generation context [{passage.context_position}]</summary>
        <pre className="captured-text">{passage.generation_text}</pre></details>}
      <details open={passage.generation_text === null}><summary>Saved reranker passage input</summary>
        {passage.reranker_text !== null ? <pre className="captured-text">{passage.reranker_text}</pre>
          : <Notice>Passage input not recorded or unavailable. The document body is not a substitute for this chunk.</Notice>}
      </details>
    </section>}
    {document.loading && <p className="loading">Loading captured document…</p>}
    {document.error && <Notice error>{document.error}</Notice>}
    {document.data && <details className="document-fields" open={!passage}><summary>Full captured document</summary>
      <DocumentFields key={documentId} document={document.data} />
    </details>}
    <ReviewForm key={passage?.id || documentId} review={review} onSave={onSave} />
  </aside>;
}

function CorpusTable({ documents, selectedId, onSelect }: {
  documents: DocumentSummary[]; selectedId: string | null; onSelect: (id: string) => void;
}) {
  return <div className="table-scroll"><table>
    <thead><tr><th>Source / document</th><th>Capture</th><th>Body chars</th><th>Prompts</th></tr></thead>
    <tbody>{documents.map(document => <tr key={document.id} className={selectedId === document.id ? 'selected' : ''}>
      <td><button className="row-link" onClick={() => onSelect(document.id)}>
        <span className="domain">{document.domain}{document.is_manulife && <span className="brand-tag">Manulife</span>}</span>
        <span>{document.title || 'Title unavailable'}</span>
      </button></td>
      <td>{!document.captured ? <span className="warning-text">Unavailable</span> : document.missing_fields?.length
        ? <span title={document.missing_fields.join(', ')}>{document.missing_fields.length} missing fields</span>
        : <span className="muted">All fields present</span>}</td>
      <td className="numeric">{document.body_characters?.toLocaleString() ?? '—'}</td><td className="numeric">{document.query_ids.length}</td>
    </tr>)}</tbody>
  </table>{!documents.length && <div className="empty">No documents match these filters.</div>}</div>;
}

function PassageTable({ passages, stage, generationStatus, selectedId, onSelect }: {
  passages: Passage[]; stage: Stage; generationStatus: PhaseStatus;
  selectedId: string | null; onSelect: (id: string) => void;
}) {
  return <div className="table-scroll"><table>
    <thead><tr><th>{stage === 'generation' ? 'Context' : 'Rank'}</th><th>Source / passage</th>
      <th>{stage === 'rerank' ? 'Movement' : stage === 'generation' ? 'Citation rank' : 'Rerank'}</th>
      {stage !== 'generation' && <th>Score</th>}<th>Outcome</th></tr></thead>
    <tbody>{passages.map(passage => {
      const rank = stage === 'retrieval' ? passage.retrieval_rank : stage === 'rerank' ? passage.rerank_rank : passage.context_position;
      const delta = passage.retrieval_rank !== null && passage.rerank_rank !== null ? passage.retrieval_rank - passage.rerank_rank : null;
      return <tr key={passage.id} className={selectedId === passage.id ? 'selected' : ''}>
        <td className="numeric rank">{stage === 'generation' ? `[${rank}]` : rank}</td>
        <td><button className="row-link" onClick={() => onSelect(passage.id)}>
          <span className="domain">{passage.domain || 'Source unavailable'}{passage.is_manulife && <span className="brand-tag">Manulife</span>}</span>
          <span>{passage.title || passage.doc_id}</span><code>{passage.id.split('_chunk_').at(-1) !== passage.id ? `Chunk ${passage.id.split('_chunk_').at(-1)}` : passage.id}</code>
        </button></td>
        <td className="numeric">{stage === 'rerank' ? delta === null ? '—' : <span className={delta > 0 ? 'up' : delta < 0 ? 'down' : 'muted'}>
          {delta > 0 ? `↑ ${delta}` : delta < 0 ? `↓ ${-delta}` : 'No change'}</span>
          : stage === 'generation' ? passage.citation_rank ?? 'Not cited' : passage.rerank_rank ?? '—'}</td>
        {stage !== 'generation' && <td className="numeric">{(stage === 'rerank' ? passage.rerank_score : passage.retrieval_score)?.toFixed(3) ?? '—'}</td>}
        <td>{generationStatus !== 'complete' ? <span className="muted">{generationStatus === 'failed' ? 'Generation failed' : 'Not generated'}</span>
          : passage.citation_rank !== null ? <span className="outcome cited">Cited</span> : passage.context_position !== null
          ? <span className="outcome context">In context</span> : <span className="muted">Outside context</span>}</td>
      </tr>;
    })}</tbody>
  </table>{!passages.length && <div className="empty">No passages match these filters.</div>}</div>;
}

function Answer({ results, onCitation }: { results: PromptResults; onCitation: (position: number) => void }) {
  const generation = results.generation;
  if (!generation || generation.error) return null;
  const markdown = (generation.response ?? '').replace(/\[(\d+)\]/g, (original, value: string) => {
    const position = Number(value);
    return position >= 1 && position <= generation.context_passages.length ? `[${value}](#citation-${value})` : original;
  });
  return <section className="answer">
    <div className="section-heading"><h2>Generated answer</h2><span className="muted">Citations link to saved passages</span></div>
    {results.invalid_citations.length > 0 && <Notice error>Unresolved citation positions: {results.invalid_citations.join(', ')}.</Notice>}
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={{
      table({ children }) { return <div className="answer-table"><table>{children}</table></div>; },
      a({ href, children }) {
        const citation = href?.match(/^#citation-(\d+)$/);
        if (citation) return <button className="citation" onClick={() => onCitation(Number(citation[1]))}
          aria-label={`Inspect citation ${citation[1]}`}>[{children}]</button>;
        return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
      },
    }}>{markdown}</ReactMarkdown>
    {generation.reasoning && <details><summary>Model-provided rationale (not analyst validation)</summary><p>{generation.reasoning}</p></details>}
    <details><summary>Model instructions / full prompt</summary><p>{results.model_prompt ?? 'Exact model prompt not recorded. Saved context is shown without reconstructing the original instructions.'}</p></details>
  </section>;
}

export default function App() {
  const [revision, setRevision] = useState(0);
  const study = useResource<Study>('/api/study');
  const runs = useResource<Run[]>('/api/runs', revision);
  const documents = useResource<DocumentSummary[]>('/api/documents');
  const [runId, setRunId] = useState('');
  const selectedRunId = runId || runs.data?.[0]?.id || '';
  const run = runs.data?.find(item => item.id === selectedRunId);
  const prompts = useResource<Prompt[]>(selectedRunId ? `/api/runs/${selectedRunId}/prompts` : null, revision);
  const [queryId, setQueryId] = useState('');
  const selectedQueryId = queryId || prompts.data?.[0]?.id || '';
  const results = useResource<PromptResults>(selectedRunId && selectedQueryId ? `/api/runs/${selectedRunId}/prompts/${selectedQueryId}` : null, revision);
  const [view, setView] = useState<'corpus' | 'analysis'>('analysis');
  const [stage, setStage] = useState<Stage>('retrieval');
  const [search, setSearch] = useState('');
  const [promptSearch, setPromptSearch] = useState('');
  const [manulifeOnly, setManulifeOnly] = useState(false);
  const [documentId, setDocumentId] = useState<string | null>(null);
  const [passageId, setPassageId] = useState<string | null>(null);
  const [reviewState, setReviewState] = useState(loadReviews);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [storageBlocked] = useState(Boolean(reviewState.error));
  const selectedPassage = view === 'analysis' && stage !== 'corpus'
    ? results.data?.passages.find(item => item.id === passageId) ?? null : null;
  const inspectorId = selectedPassage?.doc_id ?? documentId;
  const reviewKey = inspectorId ? view === 'corpus'
    ? `${study.data?.snapshot}:document:${inspectorId}`
    : `${study.data?.snapshot}:${selectedRunId}:${selectedQueryId}:${selectedPassage?.id ?? inspectorId}` : '';
  const review = reviewState.reviews[reviewKey] ?? EMPTY_REVIEW;
  const needle = search.trim().toLowerCase();
  const corpusRows = (documents.data ?? []).filter(item => (!manulifeOnly || item.is_manulife)
    && `${item.title} ${item.domain} ${item.link}`.toLowerCase().includes(needle)
    && (view === 'corpus' || item.query_ids.includes(selectedQueryId)));
  const rankKey = stage === 'retrieval' ? 'retrieval_rank' : stage === 'rerank' ? 'rerank_rank' : 'context_position';
  const stagePassages = (results.data?.passages ?? []).filter(item => item[rankKey] !== null);
  const passageRows = stagePassages.filter(item => (!manulifeOnly || item.is_manulife)
    && `${item.title} ${item.domain} ${item.reranker_text ?? ''} ${item.generation_text ?? ''}`.toLowerCase().includes(needle))
    .sort((a, b) => (a[rankKey] ?? Infinity) - (b[rankKey] ?? Infinity));
  const currentStatus: PhaseStatus = stage === 'corpus' ? 'complete'
    : results.data?.prompt[stage === 'retrieval' ? 'retrieval_status' : stage === 'rerank' ? 'rerank_status' : 'generation_status'] ?? 'not_run';
  const manulifePassages = results.data?.passages.filter(item => item.is_manulife) ?? [];
  const manulifeRetrievalRanks = manulifePassages.flatMap(item => item.retrieval_rank !== null ? [item.retrieval_rank] : []);
  const manulifeRerankRanks = manulifePassages.flatMap(item => item.rerank_rank !== null ? [item.rerank_rank] : []);

  function selectPrompt(id: string) {
    setQueryId(id); setPassageId(null); setDocumentId(null); setSearch(''); setManulifeOnly(false);
  }
  function saveReview(value: Review): boolean {
    if (storageBlocked) { setSaveError('Cannot save while existing review storage is unreadable. Resolve browser storage first.'); return false; }
    try {
      const reviews = { ...reviewState.reviews, [reviewKey]: value };
      localStorage.setItem(REVIEW_KEY, JSON.stringify(reviews));
      setReviewState({ reviews, error: null }); setSaveError(null);
      return true;
    } catch (error) {
      setSaveError(`Review not saved: ${error instanceof Error ? error.message : String(error)}.`);
      return false;
    }
  }
  function selectCitation(position: number) {
    const passage = results.data?.passages.find(item => item.context_position === position);
    if (passage) { setPassageId(passage.id); setSearch(''); setManulifeOnly(false); }
  }
  function exportPassages() {
    const rows = passageRows.map(item => ({
      id: item.id, doc_id: item.doc_id, title: item.title, link: item.link,
      retrieval_rank: item.retrieval_rank, rerank_rank: item.rerank_rank,
      context_position: item.context_position, citation_rank: item.citation_rank,
    }));
    download(`${selectedQueryId}-${stage}.csv`, passageCsv(rows), 'text/csv;charset=utf-8');
  }

  return <div className="app">
    <header className="topbar">
      <div className="brand"><span className="brand-mark">G</span><div><strong>GMAI</strong><span>Analyst workspace</span></div></div>
      <nav className="main-nav" aria-label="Workspace">
        <button aria-current={view === 'analysis' ? 'page' : undefined} onClick={() => { setView('analysis'); setDocumentId(null); }}>Prompt analysis</button>
        <button aria-current={view === 'corpus' ? 'page' : undefined} onClick={() => { setView('corpus'); setDocumentId(null); setSearch(''); }}>Corpus library</button>
      </nav>
      <span className="readonly"><span />Read-only pipeline</span>
      <button className="secondary compact" onClick={() => setRevision(value => value + 1)}
        disabled={runs.loading || prompts.loading || results.loading}>Refresh results</button>
      <button className="secondary compact" onClick={() => download('gmai-analyst-reviews.json', JSON.stringify(reviewState.reviews, null, 2), 'application/json')}>Export reviews</button>
    </header>

    <section className="study-bar">
      <div><span className="eyebrow">Frozen study</span><h1>{study.data ? `${study.data.market} · ${study.data.language}` : 'Evidence workspace'}</h1>
        <span className="muted snapshot">{study.data?.snapshot ?? 'Loading study…'}</span></div>
      <div className="study-stat"><strong>{study.data?.counts.frozen_documents ?? '—'}</strong><span>Documents</span></div>
      <div className="study-stat"><strong>{study.data?.counts.prompts ?? '—'}</strong><span>Prompts</span></div>
      <div className="study-stat"><strong>{prompts.data?.filter(item => item.generation_status === 'complete').length ?? '—'}</strong><span>Answers in this run</span></div>
      <label className="run-picker">Saved run<select aria-label="Saved run" value={selectedRunId} onChange={event => {
        setRunId(event.target.value); setQueryId(''); setPassageId(null); setDocumentId(null);
      }}>
        {!runs.data?.length && <option value="">No saved runs</option>}
        {runs.data?.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select></label>
    </section>
    {run && <section className="run-coverage" aria-label="Run coverage">
      <strong>{run.query_count}-prompt run</strong>
      <span>Retrieval <b>{run.progress.retrieval}/{run.query_count}</b></span>
      <span>Reranking <b>{run.progress.rerank}/{run.query_count}</b></span>
      <span>Answers <b>{run.progress.generation}/{run.query_count}</b></span>
      {run.progress.failed > 0 && <span className="warning-text">{run.progress.failed} failed</span>}
      <span className="muted">{run.status.replaceAll('_', ' ')} · Refresh to load newly saved results</span>
    </section>}
    <div className="global-notices">
      {[study.error, runs.error, documents.error, prompts.error, reviewState.error, saveError].filter(Boolean).map((error, index) => <Notice key={index} error>{error}</Notice>)}
      {study.data?.integrity === 'unavailable' && <Notice>Full snapshot verification unavailable: {study.data.missing_files.length} input files missing. Present files retain hash verification; restore the complete approved capture. <details><summary>Missing inputs</summary>{study.data.missing_files.join(', ')}</details></Notice>}
      {run?.snapshot_match === 'mismatch' && <Notice error>This run references a different snapshot manifest. Do not compare it with this corpus.</Notice>}
    </div>

    <div className={`workspace ${view === 'corpus' ? 'corpus-workspace' : ''}`}>
      {view === 'analysis' && <aside className="prompt-sidebar">
        <div className="sidebar-heading"><h2>Prompts</h2><span>{prompts.data?.length ?? 0}</span></div>
        <input type="search" aria-label="Search prompts" placeholder="Search prompts…" value={promptSearch} onChange={event => setPromptSearch(event.target.value)} />
        {prompts.loading && <p className="loading">Loading prompts…</p>}
        <div className="prompt-list">{prompts.data?.filter(item => `${item.id} ${item.prompt}`.toLowerCase().includes(promptSearch.toLowerCase())).map((item, index) => (
          <button key={item.id} className={`prompt-item ${selectedQueryId === item.id ? 'active' : ''}`} aria-pressed={selectedQueryId === item.id} onClick={() => selectPrompt(item.id)}>
            <span className="prompt-id"><span>{item.id}</span><span className={`phase-dot ${item.generation_status}`} title={item.generation_status.replace('_', ' ')} /></span>
            <span className="prompt-copy">{item.prompt}</span><span className="prompt-dimension">{item.dimension_name}</span>
            <span className="sr-only">Prompt {index + 1}, {item.generation_status.replace('_', ' ')}</span>
          </button>
        ))}</div>
        {!prompts.loading && prompts.data?.length === 0 && <Notice>No prompts found in the snapshot.</Notice>}
        <p className="sidebar-footnote"><span className="phase-dot complete" /> Answer saved <span className="phase-dot not_run" /> Not run</p>
      </aside>}

      <main className="content">
        <div className="content-heading"><span className="eyebrow">{view === 'corpus' ? 'Captured evidence' : results.data?.prompt.dimension_name ?? 'Prompt analysis'}</span>
          <h2>{view === 'corpus' ? 'Corpus library' : results.data?.prompt.prompt ?? (results.loading ? 'Loading prompt…' : 'Select a saved run')}</h2>
          <p className="muted">{view === 'corpus' ? 'Browse the saved captures, not the live web.' : selectedQueryId}</p>
        </div>
        {view === 'analysis' && <nav className="stepper" aria-label="Pipeline stages">
          {STAGES.map((item, index) => <button key={item.id} aria-current={stage === item.id ? 'step' : undefined} onClick={() => { setStage(item.id); setSearch(''); }}>
            <span className="step-number">{index + 1}</span><span><strong>{item.label}</strong><small>{item.description}</small></span>
          </button>)}
        </nav>}
        {view === 'analysis' && results.error && <Notice error>{results.error}</Notice>}
        {view === 'analysis' && results.loading && <p className="loading">Loading saved stage results…</p>}
        {view === 'analysis' && run && <p className="run-metadata">
          Snapshot: {run.snapshot_match.replace('_', ' ')} · Reranker: {run.reranker_provider ?? 'not recorded'} · Run status: {run.status.replaceAll('_', ' ')}
        </p>}

        {(view === 'corpus' || stage === 'corpus') && <Notice>
          {view === 'analysis' ? 'These documents were captured for this prompt. Retrieval searches the entire frozen corpus, not just these associations. ' : ''}
          Language and market relevance: {study.data?.relevance_validation.english ?? 'not recorded'} / {study.data?.relevance_validation.hong_kong ?? 'not recorded'}.
          Capture success does not establish relevance.
        </Notice>}
        {view === 'analysis' && stage !== 'corpus' && results.data && <div className="stage-summary">
          <div><strong>{stagePassages.length}</strong><span>{stage === 'generation' ? 'Context passages' : 'Ranked passages'}</span></div>
          <div><strong>{new Set(stagePassages.map(item => item.doc_id)).size}</strong><span>Unique documents</span></div>
          <div><strong>{stagePassages.filter(item => item.is_manulife).length}</strong><span>Manulife passages</span></div>
          <Status value={currentStatus} />
        </div>}
        {view === 'analysis' && stage !== 'corpus' && results.data?.prompt.retrieval_status === 'complete' && <div className="visibility-trace">
          <strong>Manulife visibility</strong>
          <span>Best retrieval: {manulifeRetrievalRanks.length ? Math.min(...manulifeRetrievalRanks) : 'Not retrieved'}</span><span>→</span>
          <span>Best reranking: {results.data.prompt.rerank_status === 'not_run' ? 'Not run' : manulifeRerankRanks.length ? Math.min(...manulifeRerankRanks) : 'No ranked passage'}</span><span>→</span>
          <span>{results.data.prompt.generation_status === 'complete' ? `${manulifePassages.filter(item => item.context_position !== null).length} in context` : 'Context unavailable'}</span><span>→</span>
          <span>{results.data.prompt.generation_status === 'complete' ? `${manulifePassages.filter(item => item.citation_rank !== null).length} cited` : 'Citations unavailable'}</span>
        </div>}

        {view === 'analysis' && stage === 'generation' && results.data && <Answer results={results.data} onCitation={selectCitation} />}
        <div className="results-heading"><h2>{view === 'corpus' || stage === 'corpus' ? 'Documents' : stage === 'generation' ? 'Ordered answer context' : 'Ranked passages'}</h2>
          {view === 'analysis' && stage !== 'corpus' && <button className="secondary compact" onClick={exportPassages} disabled={!passageRows.length}>Export CSV</button>}
        </div>
        <div className="filters">
          <input type="search" aria-label="Search evidence" placeholder="Search sources or content…" value={search} onChange={event => setSearch(event.target.value)} />
          <label className="checkbox"><input type="checkbox" checked={manulifeOnly} onChange={event => setManulifeOnly(event.target.checked)} />Manulife only</label>
          <span className="muted">{view === 'corpus' || stage === 'corpus' ? corpusRows.length : passageRows.length} shown</span>
        </div>
        {view === 'analysis' && stage === 'rerank' && <p className="table-note">
          {run?.score_kind === 'azure_grade' ? 'Azure relevance grades (0–4, divided by 4), not confidence probabilities.' : 'Score semantics not recorded here; do not interpret scores as confidence.'}
          {' '}Movement compares the same passage across stages. ↑ means improvement.
        </p>}
        {view === 'analysis' && stage === 'retrieval' && <p className="table-note">Scores are fused retrieval scores. Rows are passages; multiple chunks can belong to one document.</p>}
        {view === 'corpus' || stage === 'corpus'
          ? <>{documents.loading && <p className="loading">Loading corpus…</p>}<CorpusTable documents={corpusRows} selectedId={documentId} onSelect={id => { setDocumentId(id); setPassageId(null); }} /></>
          : results.data && currentStatus === 'complete'
            ? <PassageTable passages={passageRows} stage={stage} generationStatus={results.data.prompt.generation_status} selectedId={passageId} onSelect={id => { setPassageId(id); setDocumentId(null); }} />
            : results.data && <div className="empty"><h3>{currentStatus === 'failed' ? 'Generation failed' : 'This stage has not run'}</h3>
              <p>{results.data?.generation?.error ?? 'No saved output for this prompt. This read-only interface does not launch pipeline jobs.'}</p></div>}
      </main>
      <Inspector documentId={inspectorId} passage={selectedPassage} generationStatus={results.data?.prompt.generation_status ?? 'not_run'} review={review} onSave={saveReview} />
    </div>
    <footer>GMAI GEO Simulation <span>Saved artifacts only · No model calls · Corpus remains unchanged</span></footer>
  </div>;
}
