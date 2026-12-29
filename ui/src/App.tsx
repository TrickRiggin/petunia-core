import { useEffect, useRef, useState } from 'preact/hooks';

type Route =
  | { view: 'attention' }
  | { view: 'runs' }
  | { view: 'run_detail'; id: string }
  | { view: 'request_detail'; id: string }
  | { view: 'reconciliation' }
  | { view: 'usage' }
  | { view: 'skills' }
  | { view: 'users' };

type StreamHealth = 'live' | 'reconnecting' | 'polling';

function parseRoute(pathname: string): Route {
  const clean = pathname.replace(/^\/admin\/?/, '').replace(/\/+$/, '');
  const parts = clean ? clean.split('/') : [];
  if (parts.length === 0 || parts[0] === 'attention') return { view: 'attention' };
  if (parts[0] === 'runs' && parts[1]) return { view: 'run_detail', id: decodeURIComponent(parts[1]) };
  if (parts[0] === 'runs') return { view: 'runs' };
  if (parts[0] === 'requests' && parts[1]) return { view: 'request_detail', id: decodeURIComponent(parts[1]) };
  if (parts[0] === 'reconciliation') return { view: 'reconciliation' };
  if (parts[0] === 'usage') return { view: 'usage' };
  if (parts[0] === 'skills') return { view: 'skills' };
  if (parts[0] === 'users') return { view: 'users' };
  return { view: 'attention' };
}

function getAuthHeaders(token: string, email: string): Record<string, string> {
  const h: Record<string, string> = {};
  if (token.trim()) h['Authorization'] = `Bearer ${token.trim()}`;
  if (email.trim()) h['X-Petunia-Admin-Email'] = email.trim();
  return h;
}

export function App() {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.pathname));
  const [token, setToken] = useState<string>(() => sessionStorage.getItem('petunia_admin_token') || '');
  const [email, setEmail] = useState<string>(() => sessionStorage.getItem('petunia_admin_email') || '');
  const [streamHealth, setStreamHealth] = useState<StreamHealth>('reconnecting');
  const [lastEventId, setLastEventId] = useState<string>('0');
  const [recentEvents, setRecentEvents] = useState<Array<Record<string, unknown>>>([]);
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [steerMsg, setSteerMsg] = useState('');
  const [reconcileClaim, setReconcileClaim] = useState<any>(null);
  const [recAction, setRecAction] = useState<'confirm_completed' | 'confirm_not_executed' | 'keep_open'>('confirm_completed');
  const [recReceipt, setRecReceipt] = useState('');
  const [recEvidence, setRecEvidence] = useState('');
  const [recRequeue, setRecRequeue] = useState(true);
  const [proposalModal, setProposalModal] = useState<{ proposal: any; approve: boolean } | null>(null);
  const [proposalNote, setProposalNote] = useState('');
  const refreshTimer = useRef<number | null>(null);

  const navigate = (path: string) => {
    window.history.pushState({}, '', path);
    setRoute(parseRoute(path));
  };

  useEffect(() => {
    const onPop = () => setRoute(parseRoute(window.location.pathname));
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const apiFetch = async (path: string, init?: RequestInit) => {
    const headers: Record<string, string> = {
      ...getAuthHeaders(token, email),
      ...(init?.headers as Record<string, string> | undefined),
    };
    if (init?.body && !headers['Content-Type']) headers['Content-Type'] = 'application/json';
    const res = await fetch(path, { ...init, headers });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`HTTP ${res.status}: ${txt}`);
    }
    return res.json();
  };

  const loadCurrentView = async () => {
    try {
      setErr(null);
      if (route.view === 'attention' || route.view === 'reconciliation') {
        setData(await apiFetch('/v1/admin/needs-attention'));
      } else if (route.view === 'runs') {
        setData(await apiFetch('/v1/admin/runs'));
      } else if (route.view === 'run_detail') {
        setData(await apiFetch(`/v1/admin/runs/${encodeURIComponent(route.id)}`));
      } else if (route.view === 'request_detail') {
        setData(await apiFetch(`/v1/admin/requests/${encodeURIComponent(route.id)}`));
      } else if (route.view === 'usage') {
        setData(await apiFetch('/v1/admin/usage'));
      } else if (route.view === 'skills') {
        setData(await apiFetch('/v1/admin/skills'));
      } else if (route.view === 'users') {
        setData(await apiFetch('/v1/admin/users'));
      }
    } catch (e: any) {
      setErr(e?.message || String(e));
    }
  };

  useEffect(() => {
    loadCurrentView();
  }, [route, token, email]);

  // Live durable SSE stream with Last-Event-ID resume & automatic 5s polling fallback (`SPEC.md` §8.2)
  useEffect(() => {
    const abort = new AbortController();
    let fallbackPoll: number | null = null;
    let lastId = lastEventId;

    const startPollingFallback = () => {
      setStreamHealth('polling');
      if (fallbackPoll == null) {
        fallbackPoll = window.setInterval(() => {
          loadCurrentView();
        }, 5000);
      }
    };

    const sseUrl =
      route.view === 'run_detail'
        ? `/v1/admin/runs/${encodeURIComponent(route.id)}/events`
        : '/v1/admin/events';

    (async () => {
      try {
        setStreamHealth('reconnecting');
        const headers = getAuthHeaders(token, email);
        if (lastId && lastId !== '0') headers['Last-Event-ID'] = lastId;
        const res = await fetch(sseUrl, { headers, signal: abort.signal });
        if (!res.ok || !res.body) {
          startPollingFallback();
          return;
        }
        setStreamHealth('live');
        if (fallbackPoll != null) {
          clearInterval(fallbackPoll);
          fallbackPoll = null;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';
        let curId = '';
        let curEvent = 'message';
        let curData = '';

        while (!abort.signal.aborted) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split('\n');
          buf = lines.pop() || '';
          for (const rawLine of lines) {
            const line = rawLine.replace(/\r$/, '');
            if (line === '') {
              if (curData) {
                try {
                  const parsed = JSON.parse(curData);
                  if (curId) {
                    lastId = curId;
                    setLastEventId(curId);
                  }
                  setRecentEvents((prev) => [{ id: curId, event: curEvent, ...parsed }, ...prev].slice(0, 25));
                  if (refreshTimer.current == null) {
                    refreshTimer.current = window.setTimeout(() => {
                      refreshTimer.current = null;
                      loadCurrentView();
                    }, 300);
                  }
                } catch {
                  // ignore non-JSON frame
                }
              }
              curId = '';
              curEvent = 'message';
              curData = '';
            } else if (line.startsWith('id:')) {
              curId = line.slice(3).trim();
            } else if (line.startsWith('event:')) {
              curEvent = line.slice(6).trim();
            } else if (line.startsWith('data:')) {
              curData += (curData ? '\n' : '') + line.slice(5).trim();
            }
          }
        }
        if (!abort.signal.aborted) startPollingFallback();
      } catch {
        if (!abort.signal.aborted) startPollingFallback();
      }
    })();

    return () => {
      abort.abort();
      if (fallbackPoll != null) clearInterval(fallbackPoll);
      if (refreshTimer.current != null) clearTimeout(refreshTimer.current);
    };
  }, [route, token, email]);

  const submitSteer = async (runId: string) => {
    if (!steerMsg.trim()) return;
    await apiFetch(`/v1/admin/runs/${encodeURIComponent(runId)}/steer`, {
      method: 'POST',
      body: JSON.stringify({ message: steerMsg }),
    });
    setSteerMsg('');
    await loadCurrentView();
  };

  const submitCancel = async (runId: string) => {
    await apiFetch(`/v1/admin/runs/${encodeURIComponent(runId)}/cancel`, {
      method: 'POST',
      body: JSON.stringify({}),
    });
    await loadCurrentView();
  };

  const submitReconciliation = async () => {
    if (!reconcileClaim) return;
    await apiFetch(
      `/v1/admin/reconciliation/${encodeURIComponent(reconcileClaim.effect_claim_id)}/resolve`,
      {
        method: 'POST',
        body: JSON.stringify({
          action: recAction,
          external_receipt_id: recAction === 'confirm_completed' ? recReceipt.trim() || null : null,
          evidence: recEvidence.trim(),
          requeue_run_if_clear: recRequeue,
        }),
      }
    );
    setReconcileClaim(null);
    setRecReceipt('');
    setRecEvidence('');
    await loadCurrentView();
  };

  const submitProposalDecision = async () => {
    if (!proposalModal) return;
    const action = proposalModal.approve ? 'approve' : 'reject';
    await apiFetch(
      `/v1/admin/skills/proposals/${encodeURIComponent(proposalModal.proposal.proposal_id)}/${action}`,
      {
        method: 'POST',
        body: JSON.stringify({ review_note: proposalNote.trim() || action }),
      }
    );
    setProposalModal(null);
    setProposalNote('');
    await loadCurrentView();
  };

  const clearGuard = async (guardKey: string) => {
    const reason = window.prompt(`Audit reason to clear breaker for ${guardKey}:`);
    if (!reason || !reason.trim()) return;
    await apiFetch(`/v1/admin/guards/${encodeURIComponent(guardKey)}/clear`, {
      method: 'POST',
      body: JSON.stringify({ reason: reason.trim() }),
    });
    await loadCurrentView();
  };

  const resolveOutbox = async (
    outboxId: string,
    action: 'confirm_sent' | 'confirm_not_sent_retry' | 'mark_failed'
  ) => {
    const evidence = window.prompt(`Audit evidence for outbox ${action}:`);
    if (!evidence || !evidence.trim()) return;
    let receipt: string | null = null;
    if (action === 'confirm_sent') {
      receipt = window.prompt('Optional platform receipt ID:')?.trim() || null;
    }
    await apiFetch(`/v1/admin/outbox/${encodeURIComponent(outboxId)}/resolve`, {
      method: 'POST',
      body: JSON.stringify({ action, platform_receipt_id: receipt, evidence: evidence.trim() }),
    });
    await loadCurrentView();
  };

  const saveAuth = (newToken: string, newEmail: string) => {
    setToken(newToken);
    setEmail(newEmail);
    sessionStorage.setItem('petunia_admin_token', newToken);
    sessionStorage.setItem('petunia_admin_email', newEmail);
  };

  const pillClass =
    streamHealth === 'live' ? 'pill live' : streamHealth === 'polling' ? 'pill warn' : 'pill err';
  const pillLabel =
    streamHealth === 'live'
      ? `Live SSE (#${lastEventId})`
      : streamHealth === 'polling'
      ? 'Polling Fallback (5s)'
      : 'Reconnecting SSE';

  return (
    <div>
      <header>
        <div class="row">
          <strong>Petunia Governance</strong>
          <nav>
            {[
              ['attention', '/admin', 'Needs Attention'],
              ['runs', '/admin/runs', 'Runs'],
              ['reconciliation', '/admin/reconciliation', 'Reconciliation'],
              ['usage', '/admin/usage', 'Usage & Cache'],
              ['skills', '/admin/skills', 'Skills & Proposals'],
              ['users', '/admin/users', 'Users'],
            ].map(([key, href, label]) => (
              <a
                key={key}
                href={href}
                class={route.view === key ? 'active' : ''}
                onClick={(e) => {
                  e.preventDefault();
                  navigate(href);
                }}
              >
                {label}
              </a>
            ))}
          </nav>
        </div>
        <div class="row">
          <span class={pillClass}>{pillLabel}</span>
          <input
            type="email"
            placeholder="Admin email"
            value={email}
            onInput={(e) => saveAuth(token, (e.target as HTMLInputElement).value)}
            style="width:170px"
          />
          <input
            type="password"
            placeholder="Admin bearer token"
            value={token}
            onInput={(e) => saveAuth((e.target as HTMLInputElement).value, email)}
            style="width:170px"
          />
          <button class="secondary" onClick={loadCurrentView}>Refresh</button>
        </div>
      </header>

      <main>
        {err && (
          <div class="card" style="border-color: var(--err);">
            <strong>API Error</strong>
            <div class="muted">{err}</div>
          </div>
        )}

        {(route.view === 'attention' || route.view === 'reconciliation') && data && (
          <div>
            <div class="card">
              <h2>Open Reconciliation Claims ({data.open_reconciliation_claims?.length || 0})</h2>
              {data.open_reconciliation_claims?.length ? (
                <table>
                  <thead>
                    <tr>
                      <th>Claim ID</th><th>Run</th><th>Tool</th><th>Mode</th><th>Guard</th><th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.open_reconciliation_claims.map((c: any) => (
                      <tr key={c.effect_claim_id}>
                        <td><code>{c.effect_claim_id}</code></td>
                        <td>
                          <a href={`/admin/runs/${c.run_id}`} onClick={(e) => { e.preventDefault(); navigate(`/admin/runs/${c.run_id}`); }}>
                            {c.run_id}
                          </a>
                        </td>
                        <td><code>{c.canonical_tool_id}</code></td>
                        <td>{c.ownership_mode}</td>
                        <td>{c.guard_key || '—'}</td>
                        <td>
                          <button onClick={() => setReconcileClaim(c)}>Resolve</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div class="muted">No open reconciliation claims.</div>
              )}
            </div>

            <div class="card">
              <h2>Outbox Reconciliation ({data.outbox_reconciliation?.length || 0})</h2>
              {data.outbox_reconciliation?.length ? (
                <table>
                  <thead>
                    <tr>
                      <th>Outbox ID</th><th>Request</th><th>Channel</th><th>Status</th><th>Last Error</th><th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.outbox_reconciliation.map((o: any) => (
                      <tr key={o.outbox_id}>
                        <td><code>{o.outbox_id}</code></td>
                        <td>
                          <a href={`/admin/requests/${o.request_id}`} onClick={(e) => { e.preventDefault(); navigate(`/admin/requests/${o.request_id}`); }}>
                            {o.request_id}
                          </a>
                        </td>
                        <td>{o.channel}</td>
                        <td><span class="pill err">{o.status}</span></td>
                        <td class="muted">{o.last_error || '—'}</td>
                        <td class="row">
                          <button onClick={() => resolveOutbox(o.outbox_id, 'confirm_sent')}>Confirm Sent</button>
                          <button class="secondary" onClick={() => resolveOutbox(o.outbox_id, 'confirm_not_sent_retry')}>Retry (Not Sent)</button>
                          <button class="danger" onClick={() => resolveOutbox(o.outbox_id, 'mark_failed')}>Mark Failed</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div class="muted">No parked channel outbox deliveries.</div>
              )}
            </div>

            {route.view === 'attention' && (
              <div class="grid">
                <div class="card">
                  <h3>Suspended / Open Lane Guards ({data.suspended_or_open_guards?.length || 0})</h3>
                  {data.suspended_or_open_guards?.length ? (
                    <table>
                      <thead><tr><th>Guard</th><th>State</th><th>Used</th><th>Action</th></tr></thead>
                      <tbody>
                        {data.suspended_or_open_guards.map((g: any) => (
                          <tr key={g.guard_key}>
                            <td><code>{g.guard_key}</code></td>
                            <td><span class="pill err">{g.breaker_state}</span></td>
                            <td>{g.consumed_units}/{g.daily_limit_units ?? '∞'}</td>
                            <td><button class="secondary" onClick={() => clearGuard(g.guard_key)}>Clear</button></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : <div class="muted">All credential lanes closed & healthy.</div>}
                </div>

                <div class="card">
                  <h3>Pending Skill Proposals ({data.pending_skill_proposals?.length || 0})</h3>
                  {data.pending_skill_proposals?.length ? (
                    <table>
                      <thead><tr><th>Slug</th><th>Scope</th><th>Risk Flags</th><th>Decision</th></tr></thead>
                      <tbody>
                        {data.pending_skill_proposals.map((p: any) => (
                          <tr key={p.proposal_id}>
                            <td><code>{p.target_slug}</code></td>
                            <td>{p.scope}</td>
                            <td>{(p.risk_flags || []).join(', ') || 'none'}</td>
                            <td class="row">
                              <button onClick={() => setProposalModal({ proposal: p, approve: true })}>Approve</button>
                              <button class="danger" onClick={() => setProposalModal({ proposal: p, approve: false })}>Reject</button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : <div class="muted">No pending skill proposals.</div>}
                </div>

                <div class="card">
                  <h3>Stuck Leases ({data.stuck_leases?.length || 0})</h3>
                  {data.stuck_leases?.length ? (
                    <table>
                      <thead><tr><th>Run</th><th>User</th><th>Owner</th></tr></thead>
                      <tbody>
                        {data.stuck_leases.map((s: any) => (
                          <tr key={s.run_id}>
                            <td><a href={`/admin/runs/${s.run_id}`} onClick={(e) => { e.preventDefault(); navigate(`/admin/runs/${s.run_id}`); }}>{s.run_id}</a></td>
                            <td>{s.user_email}</td>
                            <td><code>{s.lease_owner}</code></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : <div class="muted">Zero stuck leases.</div>}
                </div>

                <div class="card">
                  <h3>Failed / Unpriced Runs ({data.failed_or_unpriced_runs?.length || 0})</h3>
                  {data.failed_or_unpriced_runs?.length ? (
                    <table>
                      <thead><tr><th>Run</th><th>Status</th><th>Unpriced</th></tr></thead>
                      <tbody>
                        {data.failed_or_unpriced_runs.map((r: any) => (
                          <tr key={r.run_id}>
                            <td><a href={`/admin/runs/${r.run_id}`} onClick={(e) => { e.preventDefault(); navigate(`/admin/runs/${r.run_id}`); }}>{r.run_id}</a></td>
                            <td>{r.status}</td>
                            <td>{r.has_unpriced ? 'Yes' : 'No'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : <div class="muted">Zero failed or unpriced runs.</div>}
                </div>
              </div>
            )}
          </div>
        )}

        {route.view === 'runs' && Array.isArray(data) && (
          <div class="card">
            <h2>Recent Primary Runs</h2>
            <table>
              <thead><tr><th>Run ID</th><th>Request</th><th>User</th><th>Channel</th><th>Status</th><th>Turns</th></tr></thead>
              <tbody>
                {data.map((r: any) => (
                  <tr key={r.run_id}>
                    <td><a href={`/admin/runs/${r.run_id}`} onClick={(e) => { e.preventDefault(); navigate(`/admin/runs/${r.run_id}`); }}>{r.run_id}</a></td>
                    <td><a href={`/admin/requests/${r.request_id}`} onClick={(e) => { e.preventDefault(); navigate(`/admin/requests/${r.request_id}`); }}>{r.request_id}</a></td>
                    <td>{r.user_email}</td>
                    <td>{r.channel}{r.ingested_untrusted_external ? ' (external)' : ''}</td>
                    <td><code>{r.status}</code></td>
                    <td>{r.turn_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {route.view === 'run_detail' && data?.run && (
          <div>
            <div class="card">
              <div class="row" style="justify-content: space-between;">
                <h2>Run <code>{data.run.run_id}</code> ({data.run.status})</h2>
                <div class="row">
                  <input
                    placeholder="Steer active run..."
                    value={steerMsg}
                    onInput={(e) => setSteerMsg((e.target as HTMLInputElement).value)}
                    style="width:280px"
                  />
                  <button onClick={() => submitSteer(data.run.run_id)}>Send Steer</button>
                  <button class="danger" onClick={() => submitCancel(data.run.run_id)}>Cancel Run</button>
                </div>
              </div>
              <div class="muted">
                Request: <a href={`/admin/requests/${data.run.request_id}`} onClick={(e) => { e.preventDefault(); navigate(`/admin/requests/${data.run.request_id}`); }}>{data.run.request_id}</a>
                {' · '}User: {data.run.user_email} ({data.run.authority})
                {' · '}Channel: {data.run.channel}
              </div>
            </div>

            <div class="card">
              <h3>Effect Claims & Receipts ({data.effect_claims?.length || 0})</h3>
              <pre>{JSON.stringify(data.effect_claims || [], null, 2)}</pre>
            </div>

            <div class="card">
              <h3>Subagent Tree ({data.subagents?.length || 0})</h3>
              <pre>{JSON.stringify(data.subagents || [], null, 2)}</pre>
            </div>

            <div class="card">
              <h3>Transcript ({data.transcripts?.length || 0} rows)</h3>
              <pre>{JSON.stringify(data.transcripts || [], null, 2)}</pre>
            </div>

            <div class="card">
              <h3>AI Usage ({data.ai_usage?.length || 0} calls)</h3>
              <pre>{JSON.stringify(data.ai_usage || [], null, 2)}</pre>
            </div>
          </div>
        )}

        {route.view === 'request_detail' && data?.request_id && (
          <div class="card">
            <h2>Request <code>{data.request_id}</code></h2>
            <pre>{JSON.stringify(data, null, 2)}</pre>
          </div>
        )}

        {route.view === 'usage' && data && (
          <div class="grid">
            <div class="card">
              <h2>Cost & Cache Hit Analytics by Call Kind</h2>
              <table>
                <thead><tr><th>Call Kind</th><th>Calls</th><th>Uncached</th><th>Cache Read</th><th>Cache Write</th><th>Hit %</th><th>Cost USD</th></tr></thead>
                <tbody>
                  {(data.by_call_kind || []).map((row: any) => (
                    <tr key={row.call_kind}>
                      <td><code>{row.call_kind}</code></td>
                      <td>{row.calls}</td>
                      <td>{row.uncached_input_tokens}</td>
                      <td>{row.cache_read_tokens}</td>
                      <td>{row.cache_write_tokens}</td>
                      <td>{((row.cache_hit_ratio || 0) * 100).toFixed(1)}%</td>
                      <td>${row.cost_usd}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div class="card">
              <h2>Cache-Write TTL Buckets</h2>
              <table>
                <thead><tr><th>TTL Bucket</th><th>Tokens</th></tr></thead>
                <tbody>
                  {(data.by_cache_write_ttl || []).map((b: any) => (
                    <tr key={b.ttl_bucket}>
                      <td><code>{b.ttl_bucket}</code></td>
                      <td>{b.tokens}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {route.view === 'skills' && data && (
          <div>
            <div class="card">
              <h2>Skill Proposals ({data.proposals?.length || 0})</h2>
              <table>
                <thead><tr><th>Slug</th><th>Scope</th><th>Status</th><th>Risk Flags</th><th>Evidence</th><th>Actions</th></tr></thead>
                <tbody>
                  {(data.proposals || []).map((p: any) => (
                    <tr key={p.proposal_id}>
                      <td><code>{p.target_slug}</code></td>
                      <td>{p.scope}</td>
                      <td><code>{p.status}</code></td>
                      <td>{(p.risk_flags || []).join(', ') || 'none'}</td>
                      <td><code>{JSON.stringify(p.evidence).slice(0, 120)}</code></td>
                      <td>
                        {p.status === 'pending' && (
                          <div class="row">
                            <button onClick={() => setProposalModal({ proposal: p, approve: true })}>Approve</button>
                            <button class="danger" onClick={() => setProposalModal({ proposal: p, approve: false })}>Reject</button>
                          </div>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div class="card">
              <h2>Active Company Skills ({data.company_skills?.length || 0})</h2>
              <pre>{JSON.stringify(data.company_skills || [], null, 2)}</pre>
            </div>
          </div>
        )}

        {route.view === 'users' && Array.isArray(data) && (
          <div class="card">
            <h2>Enrolled Users ({data.length})</h2>
            <table>
              <thead><tr><th>Email</th><th>Authority</th><th>Status</th><th>Sandbox Profile</th><th>SSH Key</th></tr></thead>
              <tbody>
                {data.map((u: any) => (
                  <tr key={u.email}>
                    <td>{u.email}</td>
                    <td><code>{u.authority}</code></td>
                    <td><code>{u.status}</code></td>
                    <td><code>{u.sandbox_profile}</code></td>
                    <td>{u.has_sandbox_key ? 'Provisioned' : 'Pending'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div class="card">
          <h3>Live Admin Event Stream (last {recentEvents.length})</h3>
          {recentEvents.length ? (
            <pre>{JSON.stringify(recentEvents.slice(0, 10), null, 2)}</pre>
          ) : (
            <div class="muted">Waiting for live events…</div>
          )}
        </div>
      </main>

      {reconcileClaim && (
        <div class="modal-backdrop">
          <div class="modal">
            <h3>Audited Claim Reconciliation</h3>
            <div class="muted">Claim <code>{reconcileClaim.effect_claim_id}</code> ({reconcileClaim.canonical_tool_id})</div>
            <label>Outcome (explicit audited action — never unconstrained retry)</label>
            <select value={recAction} onChange={(e) => setRecAction((e.target as HTMLSelectElement).value as any)}>
              <option value="confirm_completed">confirm_completed (verified external receipt)</option>
              <option value="confirm_not_executed">confirm_not_executed (proven absence)</option>
              <option value="keep_open">keep_open (record note & keep parked)</option>
            </select>
            {recAction === 'confirm_completed' && (
              <>
                <label>External Receipt ID</label>
                <input value={recReceipt} onInput={(e) => setRecReceipt((e.target as HTMLInputElement).value)} placeholder="rcpt_..." />
              </>
            )}
            <label>Audit Evidence / Reason (required)</label>
            <textarea rows={3} value={recEvidence} onInput={(e) => setRecEvidence((e.target as HTMLTextAreaElement).value)} />
            <label class="row" style="margin-top:10px;">
              <input type="checkbox" checked={recRequeue} onChange={(e) => setRecRequeue((e.target as HTMLInputElement).checked)} style="width:auto;" />
              Requeue run if no other reconciliation claims remain
            </label>
            <div class="row" style="justify-content:flex-end;margin-top:14px;">
              <button class="secondary" onClick={() => setReconcileClaim(null)}>Cancel</button>
              <button disabled={!recEvidence.trim()} onClick={submitReconciliation}>Commit Resolution</button>
            </div>
          </div>
        </div>
      )}

      {proposalModal && (
        <div class="modal-backdrop">
          <div class="modal">
            <h3>{proposalModal.approve ? 'Approve & Promote' : 'Reject'} Skill Proposal</h3>
            <div class="muted">
              Slug: <code>{proposalModal.proposal.target_slug}</code> ({proposalModal.proposal.scope}) ·
              Risk Flags: <strong>{(proposalModal.proposal.risk_flags || []).join(', ') || 'none'}</strong>
            </div>
            <pre>{proposalModal.proposal.proposed_body}</pre>
            <label>Admin Review Note</label>
            <textarea rows={2} value={proposalNote} onInput={(e) => setProposalNote((e.target as HTMLTextAreaElement).value)} />
            <div class="row" style="justify-content:flex-end;margin-top:14px;">
              <button class="secondary" onClick={() => setProposalModal(null)}>Cancel</button>
              <button class={proposalModal.approve ? '' : 'danger'} onClick={submitProposalDecision}>
                {proposalModal.approve ? 'Approve & Publish' : 'Reject Proposal'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
