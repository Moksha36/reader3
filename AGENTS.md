# Reader 3 updates

In a checkout opted into GitHub sync with `git config --local reader3.syncRemote`, finish each requested code update by default as follows.

1. Check the branch and working tree. Fetch the latest changes from the configured origin and fast-forward the current branch if it is safe to do so.
2. Run the relevant tests. Review the diff and commit only the files or hunks for the completed task. Leave unrelated edits, credentials, books, and personal data out of the commit.
3. The installed post-commit hook pushes the current branch. Verify the branch tip on GitHub matches the local commit. If needed, retry a normal push to the same branch and report any unresolved divergence. Never force-push.

Follow the user's instructions if they ask to keep work local or change this workflow. For a local-only commit, set `READER3_SKIP_PUSH=1` for that commit.
