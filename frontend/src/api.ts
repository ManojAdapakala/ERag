import type {
  CorpusStatus,
  DocumentChunkItem,
  EngineSettings,
  ExecutionDetail,
  ExecutionEvent,
  ExecutionSummary,
  HealthResponse,
  QATraceResponse,
  UploadJobStatus,
} from './types';

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  return handleJson<HealthResponse>(res);
}

export async function fetchDocuments(): Promise<CorpusStatus> {
  const res = await fetch('/api/documents');
  return handleJson<CorpusStatus>(res);
}

export async function fetchDocumentChunks(docId: string): Promise<{ doc_id: string; chunks: DocumentChunkItem[] }> {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/chunks`);
  return handleJson(res);
}

export async function loadSampleCorpus(): Promise<CorpusStatus> {
  const res = await fetch('/api/documents/load-sample', { method: 'POST' });
  return handleJson<CorpusStatus>(res);
}

export async function pasteDocumentText(payload: {
  title?: string;
  content: string;
  format: 'txt' | 'md' | 'json' | 'csv';
}): Promise<CorpusStatus> {
  const res = await fetch('/api/documents/paste', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleJson<CorpusStatus>(res);
}

export async function deleteDocument(docId: string): Promise<CorpusStatus> {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, { method: 'DELETE' });
  return handleJson<CorpusStatus>(res);
}

export async function clearAllDocuments(clearHistory = false): Promise<CorpusStatus> {
  const res = await fetch(`/api/documents?clear_history=${clearHistory}`, { method: 'DELETE' });
  return handleJson<CorpusStatus>(res);
}

export function uploadFilesWithProgress(
  files: File[],
  onUploadPercent: (pct: number) => void
): Promise<UploadJobStatus> {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    for (const file of files) {
      formData.append('files', file);
    }

    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/documents/upload');

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && ev.total > 0) {
        onUploadPercent(Math.round((ev.loaded / ev.total) * 100));
      }
    };

    xhr.onload = () => {
      try {
        const parsed = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed as UploadJobStatus);
        } else {
          reject(new Error(parsed?.detail || `Upload failed (HTTP ${xhr.status})`));
        }
      } catch {
        reject(new Error(`Upload failed (HTTP ${xhr.status})`));
      }
    };

    xhr.onerror = () => reject(new Error('Network error during file upload.'));
    xhr.send(formData);
  });
}

export async function fetchUploadJob(jobId: string): Promise<UploadJobStatus> {
  const res = await fetch(`/api/documents/jobs/${encodeURIComponent(jobId)}`);
  return handleJson<UploadJobStatus>(res);
}

export async function updateSettings(partial: Partial<EngineSettings>): Promise<EngineSettings> {
  const res = await fetch('/api/settings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(partial),
  });
  return handleJson<EngineSettings>(res);
}

export async function resetSettings(): Promise<EngineSettings> {
  const res = await fetch('/api/settings/reset', { method: 'POST' });
  return handleJson<EngineSettings>(res);
}

export async function askQuestion(question: string): Promise<QATraceResponse> {
  const res = await fetch('/api/qa/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
  return handleJson<QATraceResponse>(res);
}

export async function fetchQAHistory(): Promise<{ items: QATraceResponse[] }> {
  const res = await fetch('/api/qa/history');
  return handleJson(res);
}

export async function clearQAHistory(): Promise<{ cleared: boolean }> {
  const res = await fetch('/api/qa/history', { method: 'DELETE' });
  return handleJson(res);
}

export async function askQuestionLive(
  question: string
): Promise<{ execution_id: string; question: string; status: string }> {
  const res = await fetch('/api/qa/ask-live', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  });
  return handleJson(res);
}

export async function fetchExecutions(): Promise<{ items: ExecutionSummary[] }> {
  const res = await fetch('/api/executions');
  return handleJson(res);
}

export async function fetchExecutionDetail(executionId: string): Promise<ExecutionDetail> {
  const res = await fetch(`/api/executions/${encodeURIComponent(executionId)}`);
  return handleJson(res);
}

export function subscribeExecutionStream(
  executionId: string,
  handlers: {
    onEvent: (ev: ExecutionEvent) => void;
    onComplete: (trace: QATraceResponse) => void;
    onError: (errMsg: string) => void;
  }
): () => void {
  const es = new EventSource(`/api/executions/${encodeURIComponent(executionId)}/stream`);
  let closed = false;

  es.addEventListener('stage_event', (msg) => {
    try {
      const parsed = JSON.parse((msg as MessageEvent).data) as ExecutionEvent;
      handlers.onEvent(parsed);
    } catch {
      // ignore malformed frame
    }
  });

  es.addEventListener('execution_complete', (msg) => {
    closed = true;
    es.close();
    try {
      const parsed = JSON.parse((msg as MessageEvent).data) as { trace: QATraceResponse };
      handlers.onComplete(parsed.trace);
    } catch {
      handlers.onError('Malformed completion payload from server.');
    }
  });

  es.addEventListener('execution_error', (msg) => {
    closed = true;
    es.close();
    try {
      const parsed = JSON.parse((msg as MessageEvent).data) as { error?: string };
      handlers.onError(parsed.error || 'Execution failed.');
    } catch {
      handlers.onError('Execution failed.');
    }
  });

  es.onerror = () => {
    if (!closed && es.readyState === EventSource.CLOSED) {
      handlers.onError('Live execution stream disconnected.');
    }
  };

  return () => {
    closed = true;
    es.close();
  };
}
