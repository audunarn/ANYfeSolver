# Historical records

Dated plans, briefs, reviews, checkpoints and measurement notes that no test,
script or source record depends on. They describe the state on their date and are
not current guidance. Start from the [documentation guide](../README.md) and the
[current status](../STATUS.md).

| Folder | Contents |
|---|---|
| [general_contact/](general_contact/) | Contact programme histories, restart snapshots, implementation briefs and reviews (September to October 2026). |
| [ge_beam3/](ge_beam3/) | Gate status notes and reviews for the geometrically exact beam (G1 to G7). |
| [e4_pl/](e4_pl/) | Outcome notes for the bounded E4-PL proof attempts (Q1W to Q1Z). |
| [prepared_static/](prepared_static/) | Milestone measurements for the prepared static evaluator (M2 to M31). |
| [performance/](performance/) | Dated speed and convergence studies. |
| [maintenance/](maintenance/) | Cleanup, merge and handover notes. |

These files were moved here on 2026-12-17 from `docs/` and the repository root.
Their file names did not change and only link targets were updated. Older records
that mention a file as `docs/NAME.md` or `NAME.md` therefore still identify it:
if it is not at that path, look for the same name here. They keep the former
package name `anysolver`.

Other dated records stay in `docs/` because tests, scripts or recorded file
hashes use their exact path. Do not move or edit those without updating the
consumer.
