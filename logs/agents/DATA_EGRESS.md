# Data-egress inventory (what was sent to external services)

| service | what was sent | what was NOT sent |
|---|---|---|
| Claude Code (Anthropic), Track S | course documents (`course_requirement.md`, `grading criteria.md`), the group-discussion notes (`disscusion.md`; contains only project discussion), the public arXiv paper source/PDF, all repository code, logs, run metrics and figures; teammate's Track Q repository (code + documents) for integration | credentials or tokens (none exist); dataset contents beyond small log excerpts; personal data of third parties; restricted or confidential material |
| Hugging Face Hub | anonymous download requests only | no uploads |
| PyPI / PyTorch index | anonymous package downloads (clean-environment check) | no uploads |
| Track Q agent use | to be completed by the Track Q owner | — |

The user's e-mail address appears in git author fields of commits made in this session. It was not sent to any other service.
