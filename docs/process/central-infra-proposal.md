# Proposal: central repo management with gh-infra

Status: **deferred** (Jason, 2027-01-01). We manage one repo, so python-to-rust keeps managing itself with `.github/infra.yaml`. Revisit when one of the triggers below fires. Tracking: #46.

## When to revisit

- A second project repo is created in `sparks-and-grease`, or
- the same settings, rulesets, or workflows are being copied into a second repo by hand.

With a single repo, a dedicated config repo adds a repo, a token scope, and a second environment for no gain. The gh-infra docs say the same: "You only manage 1–2 repos — the overhead of a dedicated config repo isn't worth it" ([Managing Repos Centrally](https://babarot.me/gh-infra/patterns/central/)).

## Proposed layout

It follows gh-infra's [central pattern](https://babarot.me/gh-infra/patterns/central/).

| Repo | Visibility | Holds |
| --- | --- | --- |
| `sparks-and-grease/infra` (or `github-config`) | public | `repos/repositories.yaml` (one `RepositorySet`), the reusable `label-bot-items` workflow, and the gated `infra-apply`, `infra-drift`, and `validate` workflows |
| `sparks-and-grease/.github` | public | the org's default issue and PR templates |

Both must be public on the free plan:
- Environments with required reviewers, environment secrets, and deployment branch policies work only in public repos. Without them, Jason's approval gate on apply is lost.
- A public repo can only call reusable workflows that live in a public repo.

"Admin-only" comes from the rulesets: Jason is the only admin, and "Protect main" requires his review.

**Shared through the set's defaults:** labels, features, merge strategy, security, Actions settings, the bot-labeling Actions policy, "Bot branches only", and "No tags".

**Per repo:** description, visibility, `fork_pr_approval`, and "Protect main: <repo>", because required checks differ by repo.

**Deliberate differences from the docs pattern:**
- One `RepositorySet` file instead of one file per repo. Shared defaults live in one set, so splitting it would copy the shared rules into every file.
- No `files/` (FileSet) directory. FileSet opens PRs from `gh-infra/...` branches, which "Bot branches only" blocks, and the org `.github` repo already supplies the templates. Add it, with a branch exemption, when there are enough shared files to justify it.

## Rolling out a new repo under this layout

1. Add one entry to `repos/repositories.yaml`.
2. Add a one-line `.github/workflows/label-bot-items.yaml` caller that pins the infra repo's reusable workflow by full commit SHA, never `@main`. It runs under `pull_request_target` with a write token, so a moving ref would let any infra change reach every repo without that repo's review (CISO, 2027-01-01).
3. Add `.github/CODEOWNERS` (`* @fordjm`). Org defaults cannot supply CODEOWNERS.
4. Link the org board to the repo: `gh project link 1 --owner sparks-and-grease --repo sparks-and-grease/<repo>`. Then add an Auto-add workflow for the repo in the board's Workflows tab. gh-infra doesn't manage project links, and `gh project copy` doesn't carry them over.
5. Jason plans, merges, and approves the apply.

## Cutover steps (when adopted)

1. Jason creates both public repos and gives botatorium push access.
2. DevOps Doctor opens the PRs, and CISO reviews them.
3. Jason grants the infra tokens access to every managed repo, then recreates the `infra` (reviewer fordjm, main only) and `infra-read` (main only) environments and their secrets in the infra repo.
4. Jason's local `gh infra plan repos/` must show **no changes** for python-to-rust before the first apply.
5. After the central apply is verified, remove python-to-rust's `.github/infra.yaml`, `infra-apply.yaml`, and `infra-drift.yaml`, and switch its labeler to the caller. Two configs must never manage one repo.

## Open risks (to check at adoption)

- Inferred: `github.event_name` inside the reusable workflow is the caller's event. Check on the first labeled PR.
- Inferred: the "selected actions" setting allows same-org reusable workflows. If not, add the infra workflow path to the allowed patterns.
- Fine-grained tokens limited to selected repos need each new repo added.

## Phase 2 decisions (CISO, 2027-01-01)

- **Per-role GitHub Apps: not now.** All bots run as the same OS user on the shared box, so any bot could read any App private key. The split would buy attribution, not isolation, and App keys never expire, unlike the 30-day fine-grained token, which stays. Revisit once the bots run as separate OS users or a secret broker holds the keys.
- **`owner:*` labels from an `Assigned to:` line: approved, not yet built.** Use the same controls as `bot:*`: no PR checkout, allowlisted values, and the body read through `env` or github-script. No `owner:jason`; `needs-jason` stays the one signal that Jason must act.

The drafted files are on DevOps Doctor's computer under `/workspace/dd13/` and can be turned into PRs when this is adopted.
