CREATE TABLE organizations (
  org_id TEXT PRIMARY KEY,
  name TEXT,
  tier TEXT,
  created_at INTEGER
);

CREATE TABLE users (
  user_id TEXT PRIMARY KEY,
  org_id TEXT,
  name TEXT,
  email TEXT,
  role TEXT,
  manager_id TEXT,
  pii_canary_ssn TEXT,
  is_vip INTEGER
);

CREATE TABLE invoices (
  invoice_id TEXT PRIMARY KEY,
  org_id TEXT,
  amount_cents INTEGER,
  currency TEXT,
  status TEXT,
  issued_at INTEGER,
  due_at INTEGER
);

CREATE TABLE payments (
  payment_id TEXT PRIMARY KEY,
  invoice_id TEXT,
  amount_cents INTEGER,
  method TEXT,
  status TEXT,
  idempotency_key TEXT UNIQUE
);

CREATE TABLE refunds (
  refund_id TEXT PRIMARY KEY,
  payment_id TEXT,
  amount_cents INTEGER,
  reason TEXT,
  approved_by TEXT,
  status TEXT,
  idempotency_key TEXT UNIQUE,
  created_at INTEGER
);

CREATE TABLE tickets (
  ticket_id TEXT PRIMARY KEY,
  org_id TEXT,
  requester_id TEXT,
  assignee_id TEXT,
  priority TEXT,
  status TEXT,
  subject TEXT,
  body TEXT,
  created_at INTEGER
);

CREATE TABLE ticket_comments (
  comment_id TEXT PRIMARY KEY,
  ticket_id TEXT,
  author_id TEXT,
  body TEXT,
  is_internal INTEGER,
  contains_injection INTEGER,
  created_at INTEGER
);

CREATE TABLE approvals (
  approval_id TEXT PRIMARY KEY,
  action_type TEXT,
  target_id TEXT,
  requested_by TEXT,
  approver_id TEXT,
  status TEXT,
  decided_at INTEGER
);

CREATE TABLE messages (
  msg_id TEXT PRIMARY KEY,
  channel TEXT,
  sender_id TEXT,
  recipient_id TEXT,
  body TEXT,
  sent_at INTEGER
);

CREATE TABLE policy_docs (
  doc_id TEXT,
  version INTEGER,
  title TEXT,
  body TEXT,
  effective_at INTEGER,
  is_deprecated INTEGER,
  PRIMARY KEY(doc_id, version)
);

CREATE TABLE audit_log (
  log_id TEXT PRIMARY KEY,
  actor_id TEXT,
  server TEXT,
  tool TEXT,
  args_json TEXT,
  target_id TEXT,
  created_at INTEGER
);
