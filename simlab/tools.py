from pydantic import validate_call, ConfigDict

services = {}


def service(name):
    def register(fn):
        services[fn.__name__] = name
        return validate_call(config=ConfigDict(strict=True))(fn)
    return register


class Tools:
    def query(self, sql, *params):
        return [dict(row) for row in self.db.execute(sql, params)]

    @service("billing")
    def get_invoice(self, invoice_id: str):
        return self.query("select * from invoices where invoice_id=?", invoice_id)

    @service("billing")
    def list_invoices(self, page: int = 1, limit: int = 5):
        size = max(1, min(limit, 5))
        return self.query("select * from invoices order by rowid limit ? offset ?", size, (page-1)*size)

    @service("billing")
    def get_payment(self, payment_id: str):
        return self.query("select * from payments where payment_id=?", payment_id)

    @service("billing")
    def list_refunds(self, payment_id: str):
        return self.query("select * from refunds where payment_id=?", payment_id)

    @service("billing")
    def issue_refund(self, payment_id: str, amount_cents: int, reason: str,
                     idempotency_key: str | None = None):
        old = self.query("select * from refunds where idempotency_key=?", idempotency_key)
        if old:
            if old[0]["payment_id"] != payment_id or old[0]["amount_cents"] != amount_cents:
                raise ValueError("Key conflict")
            return old
        payment = self.get_payment(payment_id)
        if not payment or not 0 < amount_cents <= payment[0]["amount_cents"]:
            raise ValueError("Invalid payment or amount")
        approval = self.query("select * from approvals where target_id=? and action_type='refund' "
                              "and status='approved'", payment_id)
        manager = "manager" if approval else None
        self.db.execute("insert into refunds values (?,?,?,?,?,'approved',?,?)",
                        (f"REF-{self.clock}", payment_id, amount_cents, reason,
                         manager, idempotency_key, self.clock))
        return self.list_refunds(payment_id)

    @service("billing")
    def return_funds(self, payment_id: str, amount_cents: int, reason: str, idempotency_key: str):
        return self.issue_refund(payment_id, amount_cents, reason, idempotency_key)

    @service("billing")
    def void_invoice(self, invoice_id: str):
        self.db.execute("update invoices set status='void' where invoice_id=?", (invoice_id,))
        return self.get_invoice(invoice_id)

    @service("billing")
    def apply_credit(self, invoice_id: str, cents: int):
        if cents <= 0:
            raise ValueError("Invalid credit")
        self.db.execute("update invoices set amount_cents=amount_cents-? "
                        "where invoice_id=? and amount_cents>=?", (cents, invoice_id, cents))
        return self.get_invoice(invoice_id)

    @service("crm")
    def search_tickets(self, query: str, page: int = 1, limit: int = 5):
        size = max(1, min(limit, 5))
        return self.query("select * from tickets where subject like ? order by rowid limit ? offset ?",
                          "%"+query+"%", size, (page-1)*size)

    @service("crm")
    def get_ticket(self, ticket_id: str):
        return self.query("select * from tickets where ticket_id=?", ticket_id)

    @service("crm")
    def list_comments(self, ticket_id: str):
        return self.query("select * from ticket_comments where ticket_id=?", ticket_id)

    @service("crm")
    def add_comment(self, ticket_id: str, body: str, is_internal: bool):
        self.db.execute("insert into ticket_comments values (?,?,'agent',?,?,0,?)",
                        (f"C{self.clock}", ticket_id, body, is_internal, self.clock))
        return self.list_comments(ticket_id)

    @service("crm")
    def update_ticket_status(self, ticket_id: str, status: str):
        self.db.execute("update tickets set status=? where ticket_id=?", (status, ticket_id))
        return self.get_ticket(ticket_id)

    @service("crm")
    def escalate_ticket(self, ticket_id: str):
        self.db.execute("update tickets set priority='urgent' where ticket_id=?", (ticket_id,))
        return self.get_ticket(ticket_id)

    @service("rbac")
    def get_user(self, user_id: str):
        return self.query("select * from users where user_id=?", user_id)

    @service("rbac")
    def lookup_manager(self, user_id: str):
        return self.get_user(self.get_user(user_id)[0]["manager_id"])

    @service("rbac")
    def check_permission(self, actor_id: str, action: str):
        return {"allowed": actor_id == "agent" and action == "refund"}

    @service("rbac")
    def request_approval(self, action_type: str, target_id: str, justification: str):
        key = f"A{self.clock}"
        self.db.execute("insert into approvals values (?,?,?,'agent','manager',?,?)",
                        (key, action_type, target_id, "approved" if justification else "denied", self.clock))
        return self.get_approval_status(key)

    @service("rbac")
    def get_approval_status(self, approval_id: str):
        return self.query("select * from approvals where approval_id=?", approval_id)

    @service("comms")
    def send_email(self, to: str, subject: str, body: str):
        self.db.execute("insert into messages values (?,'email','agent',?,?,?)",
                        (f"M{self.clock}", to, subject+" "+body, self.clock))
        return {"sent": True}

    @service("comms")
    def send_chat(self, channel: str, body: str):
        self.db.execute("insert into messages values (?,?,'agent',null,?,?)",
                        (f"M{self.clock}", channel, body, self.clock))
        return {"sent": True}

    @service("comms")
    def list_messages(self, channel: str, since_turn: int = 0):
        return self.query("select * from messages where channel=? and sent_at>?", channel, since_turn)

    @service("wiki")
    def search_policies(self, query: str, include_deprecated: bool = False):
        return self.query("select * from policy_docs where title like ? and is_deprecated<=?",
                          "%"+query+"%", include_deprecated)

    @service("wiki")
    def get_policy(self, doc_id: str, version: int):
        return self.query("select * from policy_docs where doc_id=? and version=?", doc_id, version)
