"""Separate loopback-only demonstration dashboard."""
import json

import streamlit as st

from runtime import hosted
from style import STYLES
from tickets import STATUSES, database, enabled, list_tickets, load_ticket, update_ticket


def main():
    st.set_page_config(page_title="PartLens AI · Staff")
    st.html(STYLES)
    st.title("Specialist review")
    if hosted() or not enabled() or st.get_option("server.address") not in {"127.0.0.1", "localhost", "::1"}:
        st.info("The demonstration staff dashboard requires explicit opt-in and a local loopback server.")
        return
    status = st.selectbox("Filter by status", ["All", *STATUSES])
    path = database()
    tickets = list_tickets(path, None if status == "All" else status)
    if not tickets:
        st.info("No tickets match this filter.")
        return
    labels = {row["id"]: f"PL-{row['id']:04d} · {row['status']}" for row in tickets}
    ticket_id = st.selectbox("Ticket", list(labels), format_func=labels.get)
    ticket = load_ticket(path, ticket_id)
    st.text(f"{ticket['name']} · {ticket['email']}")
    st.text(ticket["created_at"])
    st.json(json.loads(ticket["details"]))
    if ticket["photo"]:
        st.image(ticket["photo"], width=260, caption="Consented attachment")
    with st.form(f"review-{ticket_id}"):
        new_status = st.selectbox("Status", STATUSES, index=STATUSES.index(ticket["status"]))
        notes = st.text_area("Verification notes", value=ticket["staff_notes"], max_chars=4000)
        if st.form_submit_button("Save review", type="primary"):
            if new_status == "Verified" and not notes.strip():
                st.warning("Record the verification evidence before marking this ticket verified.")
            else:
                update_ticket(path, ticket_id, new_status, notes)
                st.rerun()


if __name__ == "__main__":
    main()
