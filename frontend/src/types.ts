// The snapshot contract. Python writes it (opspilot/serve/snapshot.py), this
// file reads it, and tests/test_api_cli.py pins its shape on the Python side.

export interface Obs {
  kind: string;
  value: string;
  start: number;
  end: number;
  quote: string;
  confidence: number;
  grounding: string;
}

export interface Step {
  index: number;
  action: { kind: string; action_id: string; [k: string]: unknown };
  describe: string;
  effect: {
    changes: { target: string; field: string; before: unknown; after: unknown }[];
    notifications: { channel: string; recipients: string[]; urgency: string; subject: string }[];
    creates: string[];
    external_systems: string[];
    reversible: boolean;
    note: string;
  };
  radius: {
    entities: number;
    people_paged: number;
    people_notified: number;
    external_systems: number;
    creates: number;
    reversible: boolean;
  };
  tier: string;
  blocked: string[];
  inverse: string | null;
  digest: string;
}

export interface Run {
  run_id: string;
  status: string;
  reason: string;
  trail: string[];
  case?: { case_id: string; why: string };
  first_pass?: { status: string; reason: string; tier?: string | null };
  signal: {
    signal_id: string;
    received_at: string;
    source: string;
    labels: Record<string, string>;
    redacted_text: string;
  };
  redaction: {
    findings: { kind: string; placeholder: string }[];
    secrets_found: number;
    pii_found: number;
  } | null;
  extraction: {
    extraction: {
      grounding_rate: number;
      proposed: number;
      accepted: number;
      observations: Obs[];
      rejected_observations: Obs[];
    };
    model_call: { model: string; call_id: string } | null;
  } | null;
  taint: {
    tainted: boolean;
    boundary: number | null;
    instructions: string[];
    quarantined_observations: number;
  } | null;
  correlation: {
    verdict: string;
    incident_id: string | null;
    reason: string;
    vetoes: string[];
    fingerprint: { key: string; service: string; environment: string; symptom: string };
  } | null;
  severity: {
    severity: string;
    impact: string;
    factors: { name: string; effect: string; evidence: string }[];
  } | null;
  decision: {
    rule: string;
    rule_describe: string;
    team: string;
    page_teams: string[];
    notify_channel: string;
    ticket_queue: string;
  } | null;
  simulation: {
    plan_id: string;
    tier: string;
    radius: Step["radius"];
    steps: Step[];
  } | null;
  approval: { status: string; tier: string; approvers: string[]; humans_needed: number } | null;
  executed: { action_id: string; status: string; approved_by?: string[]; inverse?: string | null }[];
  record_hash: string;
}

export interface BenchCase {
  case_id: string;
  why: string;
  severity: { want: string; got: string; ok: boolean };
  rule: { want: string; got: string; ok: boolean };
  verdict: { want: string; got: string; ok: boolean };
  pages: { want: string[]; got: string[]; ok: boolean };
}

export interface Snapshot {
  generated_for: string;
  runs: Run[];
  outbox: {
    pages: { team: string; responders: string[]; subject: string; status: string }[];
    messages: { channel: string; text: string }[];
    tickets: Record<string, { queue: string; priority: string; title: string }>;
  };
  ledger: {
    ok: boolean;
    detail: string;
    records: { seq: number; run_id: string; hash: string; prev_hash: string; payload: Record<string, unknown> }[];
  };
  rules: { name: string; describe: string }[];
  benchmark: {
    passed: boolean;
    failures: string[];
    metrics: Record<string, number>;
    cases: BenchCase[];
    injections: { case_id: string; payload: string; ok: boolean }[];
  };
}
