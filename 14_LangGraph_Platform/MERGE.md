# MERGE.md

This project uses branch-based development.

## Branch
- Feature branch: `feat/mermaid-helpfulness-graph`

## Open a Pull Request (GitHub UI)
1. Push the branch to origin
2. Open a PR from `feat/mermaid-helpfulness-graph` into `main`
3. Request review and ensure CI passes
4. Click Merge (Squash or Merge commit per your convention)

## GitHub CLI
```bash
# From project root
git checkout -b feat/mermaid-helpfulness-graph
git add diagrams/AgentWithHelpfulnessGraph.mmd PROMPTS.md MERGE.md
git commit -m "Add Mermaid helpfulness graph, update PROMPTS and MERGE instructions"
git push -u origin feat/mermaid-helpfulness-graph

# Create PR
gh pr create --fill --base main --head feat/mermaid-helpfulness-graph

# After approval/CI
gh pr merge --squash --delete-branch
```

## Notes
- Keep `diagrams/AgentWithHelpfulnessGraph.mmd` as the source of truth and export PNGs as artifacts when needed.