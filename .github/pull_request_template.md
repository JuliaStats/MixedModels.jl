<!--
Thanks for contributing!

Did behavior change? Did you add new features? If so, please update NEWS.md
-->
- [ ] I've added an entry in NEWS.md, ending with the placeholder `[#PR]`
<!--
Write the placeholder literally as [#PR]; you don't need to know the number of this PR.
After you open this PR, CI replaces the placeholder with the number, updates the cross-references at the end of NEWS.md and pushes a commit to your branch.
The CI runs for that commit only start after someone with write access selects "Approve workflows to run" on the PR page.
Run `git pull --rebase` before you push again.

CI can't push to forks. If this PR comes from a fork, then the "NEWS references" check fails until you
1. replace [#PR] with the number of this PR, e.g. [#123], and
2. run `julia docs/NEWS-update.jl` from the root of the repository and push the result.

Should we release your changes right away? If so, bump the version:
-->
- [ ] I've bumped the version appropriately
